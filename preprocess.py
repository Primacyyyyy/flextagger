from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import signal
import sys
from bisect import bisect_right
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import pandas as pd
import torch
from tqdm import tqdm
from typing import Any, Dict, List, Sequence, Tuple

from utils.constants import (
    F_TYPE, F_TIME, F_VALUE, F_DURATION, F_VELOCITY, F_INSTRUMENT, N_FIELDS,
    TYPE_PAD, TYPE_BOS, TYPE_SEP, TYPE_EOS, TYPE_NOTE, TYPE_EXPR, TYPE_SUMMARY,
    TYPE_NAMES, VALUE_SPECIAL, VALUE_NOTE_OFFSET, VALUE_EXPR_OFFSET,
    CTRL_PRES_NONE, CTRL_PRES_IN_WINDOW, CTRL_PRES_CENTER,
    CTRL_WIN_NONE, CTRL_WIN_BEFORE, CTRL_WIN_CENTER, CTRL_WIN_AFTER,
)
from utils.score_parse import (
    ParseTimeoutError, eprint, import_muspy, parse_bool_series, require_column,
    optional_column, clean_rel_path, relative_under_mxl, resolve_mxl_path,
    get_attr, safe_float, safe_int, RawNote, RawExpr, RawExample,
    TimeConverter, MetricConverter, stringify_expr_annotation,
    annotation_time_duration, annotations_to_exprs, parse_one_file_tracklevel,
    parse_one_file_with_timeout, raw_example_to_dict,
)
from utils.encoding import (
    load_expr_vocab, quantize_time, chunk_from_sort_key, special, get_metric_ids,
    pitch_to_proxy_fields, choose_expr_pitch_proxy, encode_event_note,
    encode_event_expr, encode_summary, encode_example,
)


# ═══ task: pdmx ══════════════════════════════════════════════════


def select_score_files(args: argparse.Namespace) -> Tuple[pd.DataFrame, List[Tuple[int, Path]], Dict[str, Any]]:
    df = pd.read_csv(args.csv, low_memory=False)
    mxl_col = require_column(df, ["mxl", "mxl_path", "path:mxl", "musicxml", "musicxml_path"], "MXL path")

    mask = pd.Series([True] * len(df), index=df.index)
    columns_used = {"mxl_column": mxl_col}

    if args.score_subset == "deduplicated":
        dedup_col = require_column(df, ["subset:deduplicated", "is_best_unique_arrangement", "deduplicated"], "deduplicated subset")
        mask &= parse_bool_series(df[dedup_col])
        columns_used["deduplicated_column"] = dedup_col
    elif args.score_subset != "all":
        raise ValueError(f"Unsupported score subset: {args.score_subset}")

    ann_col = optional_column(df, ["has_annotations", "has_annotation", "contains_annotations"])
    if ann_col and not args.no_csv_has_annotations_filter:
        mask &= parse_bool_series(df[ann_col])
        columns_used["has_annotations_column"] = ann_col

    selected = df.loc[mask].copy()
    if args.limit_scores is not None:
        selected = selected.head(args.limit_scores).copy()

    resolved: List[Tuple[int, Path]] = []
    missing: List[str] = []
    for csv_index, row in selected.iterrows():
        src, _ = resolve_mxl_path(row[mxl_col], args.mxl_root, args.dataset_root)
        if src is None:
            missing.append(str(row[mxl_col]))
            continue
        resolved.append((int(csv_index), src.resolve()))

    info = {
        "total_csv_rows": int(len(df)),
        "selected_score_rows_before_file_check": int(len(selected)),
        "resolved_score_files": int(len(resolved)),
        "missing_score_files": int(len(missing)),
        "columns_used": columns_used,
        "missing_paths": missing,
    }
    return selected, resolved, info


def parse_to_raw_all(args: argparse.Namespace, muspy: Any, files: List[Tuple[int, Path]], raw_all_path: Path, manifest_path: Path) -> Dict[str, Any]:
    aggregate = {
        "score_files_attempted": 0,
        "score_files_failed_parse": 0,
        "tracks_seen": 0,
        "eligible_annotation_tracks_before_truncation": 0,
        "written_examples": 0,
        "tracks_without_notes_after_truncation": 0,
        "tracks_without_expr_after_truncation": 0,
    }
    errors: List[str] = []

    with raw_all_path.open("w", encoding="utf-8") as raw_f, manifest_path.open("w", encoding="utf-8", newline="") as man_f:
        writer = csv.DictWriter(
            man_f,
            fieldnames=[
                "line_index", "source", "csv_index", "track_index", "track_name", "program", "is_drum",
                "n_notes", "n_exprs_after_truncation", "n_track_annotations_before_truncation",
                "n_score_annotations_before_truncation",
            ],
        )
        writer.writeheader()
        line_index = 0

        for csv_index, path in tqdm(files, desc="parse MXL/XML with MusPyExpress + metric metadata"):
            aggregate["score_files_attempted"] += 1
            try:
                examples, stats = parse_one_file_with_timeout(
                    muspy=muspy,
                    path=path,
                    csv_index=csv_index,
                    annotation_source=args.annotation_source,
                    max_seconds=args.max_seconds,
                    min_notes=args.min_notes,
                    keep_empty_after_truncation=not args.drop_empty_after_truncation,
                    timeout_seconds=args.parse_timeout,
                    metric_pos_bins=args.metric_pos_bins,
                )
            except Exception as exc:
                aggregate["score_files_failed_parse"] += 1
                errors.append(f"{path}\t{type(exc).__name__}: {exc}")
                continue

            for k in [
                "tracks_seen", "eligible_annotation_tracks_before_truncation", "written_examples",
                "tracks_without_notes_after_truncation", "tracks_without_expr_after_truncation",
            ]:
                aggregate[k] += int(stats.get(k, 0))

            for ex in examples:
                raw_f.write(json.dumps(raw_example_to_dict(ex), ensure_ascii=False) + "\n")
                writer.writerow({
                    "line_index": line_index,
                    "source": ex.source,
                    "csv_index": ex.csv_index,
                    "track_index": ex.track_index,
                    "track_name": ex.track_name,
                    "program": ex.program,
                    "is_drum": ex.is_drum,
                    "n_notes": len(ex.notes),
                    "n_exprs_after_truncation": len(ex.exprs),
                    "n_track_annotations_before_truncation": ex.n_track_annotations_before_truncation,
                    "n_score_annotations_before_truncation": ex.n_score_annotations_before_truncation,
                })
                line_index += 1

    if errors:
        err_path = raw_all_path.parent / "parse_errors.tsv"
        err_path.write_text("\n".join(errors) + "\n", encoding="utf-8")
        aggregate["parse_errors_path"] = str(err_path)
    return aggregate


def split_raw_all(raw_all_path: Path, out: Path, n_examples: int, seed: int, train_ratio: float, val_ratio: float, test_ratio: float) -> Dict[str, int]:
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-8:
        raise ValueError(f"Split ratios must sum to 1.0; got {total_ratio}")

    indices = list(range(n_examples))
    random.Random(seed).shuffle(indices)
    n_train = int(n_examples * train_ratio)
    n_val = int(n_examples * val_ratio)

    assignment = ["test"] * n_examples
    for i in indices[:n_train]:
        assignment[i] = "train"
    for i in indices[n_train:n_train + n_val]:
        assignment[i] = "val"

    paths = {split: out / f"raw_{split}.jsonl" for split in ["train", "val", "test"]}
    handles = {split: paths[split].open("w", encoding="utf-8") for split in paths}
    counts = {"train": 0, "val": 0, "test": 0}
    try:
        with raw_all_path.open("r", encoding="utf-8") as f:
            for line_index, line in enumerate(f):
                split = assignment[line_index]
                handles[split].write(line)
                counts[split] += 1
    finally:
        for h in handles.values():
            h.close()

    split_assign_path = out / "split_assignment.csv"
    with split_assign_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["line_index", "split"])
        for i, split in enumerate(assignment):
            writer.writerow([i, split])
    return counts


def encode_raw_split(raw_path: Path, out_pt: Path, expr_to_id: Dict[str, int], args: argparse.Namespace) -> Dict[str, int]:
    tokens_list = []
    masks_list = []
    chunk_list = []
    summary_list = []
    abs_time_list = []
    metric_bar_list = []
    metric_pos_list = []
    pitch_proxy_list = []
    pitch_class_list = []
    octave_list = []
    has_pitch_list = []
    n_raw = 0
    n_skipped = 0

    with raw_path.open("r", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"encode {raw_path.stem}"):
            n_raw += 1
            ex = json.loads(line)
            item = encode_example(
                ex=ex,
                expr_to_id=expr_to_id,
                time_quant=args.time_quant,
                duration_quant=args.duration_quant,
                max_seconds=args.max_seconds,
                max_seq_len=args.max_seq_len,
                max_notes=args.max_notes,
                allow_empty_exprs=not args.drop_empty_after_truncation,
                anticipation_delta=args.anticipation_delta,
                interleave_mode=args.interleave_mode,
                chunk_seconds=args.chunk_seconds,
                add_summary_tokens=not args.no_summary_tokens,
                expr_pitch_proxy_mode=args.expr_pitch_proxy,
                expr_pitch_onset_window=args.expr_pitch_onset_window,
                expr_pitch_fallback_window=args.expr_pitch_fallback_window,
            )
            if item is None:
                n_skipped += 1
                continue
            tok, mask, ch, is_sum, abs_bin, metric_bar, metric_pos, pitch_proxy, pitch_class, octave, has_pitch = item
            tokens_list.append(tok)
            masks_list.append(mask)
            chunk_list.append(ch)
            summary_list.append(is_sum)
            abs_time_list.append(abs_bin)
            metric_bar_list.append(metric_bar)
            metric_pos_list.append(metric_pos)
            pitch_proxy_list.append(pitch_proxy)
            pitch_class_list.append(pitch_class)
            octave_list.append(octave)
            has_pitch_list.append(has_pitch)

    if tokens_list:
        obj = {
            "tokens": torch.stack(tokens_list, dim=0),
            "loss_mask": torch.stack(masks_list, dim=0),
            "chunk_ids": torch.stack(chunk_list, dim=0),
            "is_summary": torch.stack(summary_list, dim=0),
            "abs_time_bins": torch.stack(abs_time_list, dim=0),
            "metric_bar_ids": torch.stack(metric_bar_list, dim=0),
            "metric_pos_ids": torch.stack(metric_pos_list, dim=0),
            "pitch_proxy_ids": torch.stack(pitch_proxy_list, dim=0),
            "pitch_class_ids": torch.stack(pitch_class_list, dim=0),
            "octave_ids": torch.stack(octave_list, dim=0),
            "has_pitch_ids": torch.stack(has_pitch_list, dim=0),
        }
    else:
        obj = {
            "tokens": torch.empty((0, args.max_seq_len, N_FIELDS), dtype=torch.int32),
            "loss_mask": torch.empty((0, args.max_seq_len), dtype=torch.bool),
            "chunk_ids": torch.empty((0, args.max_seq_len), dtype=torch.int16),
            "is_summary": torch.empty((0, args.max_seq_len), dtype=torch.bool),
            "abs_time_bins": torch.empty((0, args.max_seq_len), dtype=torch.int32),
            "metric_bar_ids": torch.empty((0, args.max_seq_len), dtype=torch.int32),
            "metric_pos_ids": torch.empty((0, args.max_seq_len), dtype=torch.int16),
            "pitch_proxy_ids": torch.empty((0, args.max_seq_len), dtype=torch.int16),
            "pitch_class_ids": torch.empty((0, args.max_seq_len), dtype=torch.int16),
            "octave_ids": torch.empty((0, args.max_seq_len), dtype=torch.int16),
            "has_pitch_ids": torch.empty((0, args.max_seq_len), dtype=torch.bool),
        }

    torch.save(obj, out_pt)
    return {
        "raw_examples": n_raw,
        "encoded_examples": int(obj["tokens"].shape[0]),
        "skipped_examples": n_skipped,
    }


def main_pdmx() -> None:
    parser = argparse.ArgumentParser(description="Build Anticipatory FineCoarse cache with cyclic-time metric metadata.")
    # Relative defaults, overridable by FLEXTAGGER_DATA. The originals hard-coded an
    # absolute server path here, which is both non-portable and a double-blind leak.
    _root = Path(os.environ.get("FLEXTAGGER_DATA", "data/raw/pdmx"))
    parser.add_argument("--csv", type=Path, default=_root / "PDMX.csv")
    parser.add_argument("--mxl-root", type=Path, default=_root / "mxl")
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--score-subset", choices=["all", "deduplicated"], default="all")
    parser.add_argument("--annotation-source", choices=["track_only", "track_plus_score", "track_or_score"], default="track_only")
    parser.add_argument("--no-csv-has-annotations-filter", action="store_true")
    parser.add_argument("--expected-tracks", type=int, default=357749)
    parser.add_argument("--allow-count-mismatch", action="store_true")

    parser.add_argument("--time-quant", type=float, default=0.1)
    parser.add_argument("--duration-quant", type=float, default=0.1)
    parser.add_argument("--interleave-mode", choices=["anticipatory", "chronological"], default="anticipatory")
    parser.add_argument("--anticipation-delta", type=float, default=4.0)
    parser.add_argument("--max-seconds", type=float, default=60.0)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--max-notes", type=int, default=768)
    parser.add_argument("--min-notes", type=int, default=1)
    parser.add_argument("--expr-min-freq", type=int, default=1)
    parser.add_argument("--drop-empty-after-truncation", action="store_true")

    parser.add_argument("--chunk-seconds", type=float, default=4.0)
    parser.add_argument("--no-summary-tokens", action="store_true")
    parser.add_argument("--metric-pos-bins", type=int, default=48,
                        help="Number of within-bar position bins. metric_pos_ids use 1..bins; 0 is special/pad.")
    parser.add_argument("--expr-pitch-proxy", choices=["none", "top_note", "melody_score"], default="top_note",
                        help="How to assign pitch proxy to EXPR tokens for full CirRel time+pitch ablations.")
    parser.add_argument("--expr-pitch-onset-window", type=float, default=0.25,
                        help="Seconds tolerance for onset-aligned top-note EXPR pitch proxy.")
    parser.add_argument("--expr-pitch-fallback-window", type=float, default=2.0,
                        help="Seconds fallback window for EXPR pitch proxy search.")

    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit-scores", type=int, default=None)
    parser.add_argument("--raw-only", action="store_true", help="Stop after raw_all.jsonl and split raw jsonl files; do not encode .pt tensors.")
    parser.add_argument("--parse-timeout", type=int, default=300)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.csv.is_file():
        raise FileNotFoundError(f"CSV not found: {args.csv}")
    if not args.mxl_root.is_dir():
        raise NotADirectoryError(f"MXL root not found: {args.mxl_root}")

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if not args.overwrite and (out / "build_summary.json").exists():
        raise FileExistsError(f"Output already exists: {out}. Use --overwrite.")

    muspy = import_muspy()

    print(f"Reading CSV: {args.csv}")
    _, score_files, select_info = select_score_files(args)
    print(json.dumps({k: v for k, v in select_info.items() if k != "missing_paths"}, indent=2, ensure_ascii=False))
    if select_info["missing_score_files"]:
        missing_path = out / "missing_mxl_paths.txt"
        missing_path.write_text("\n".join(select_info["missing_paths"]) + "\n", encoding="utf-8")
        print(f"Missing score files written to: {missing_path}")

    raw_all_path = out / "raw_all.jsonl"
    track_manifest_path = out / "track_manifest.csv"
    parse_stats = parse_to_raw_all(args, muspy, score_files, raw_all_path, track_manifest_path)
    n_eligible = int(parse_stats["eligible_annotation_tracks_before_truncation"])
    n_examples = int(parse_stats["written_examples"])

    if args.expected_tracks and n_eligible != args.expected_tracks:
        msg = (
            f"Eligible track count before truncation = {n_eligible:,}, "
            f"but --expected-tracks = {args.expected_tracks:,}."
        )
        if args.allow_count_mismatch:
            print("WARN:", msg)
        else:
            raise ValueError(msg + " Add --allow-count-mismatch if this is intentional.")

    split_counts = split_raw_all(
        raw_all_path=raw_all_path,
        out=out,
        n_examples=n_examples,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )

    raw_paths = [out / f"raw_{split}.jsonl" for split in ["train", "val", "test"]]
    expr_to_id, expr_counts = load_expr_vocab(raw_paths, min_freq=args.expr_min_freq)
    id_to_expr = {str(v): k for k, v in expr_to_id.items()}

    max_time_id = int(math.ceil(args.max_seconds / args.time_quant)) + 1
    max_duration_id = int(math.ceil(args.max_seconds / args.duration_quant)) + 1
    field_vocab_sizes = {
        "type": len(TYPE_NAMES),
        "time": max_time_id + 1,
        "value": max(expr_to_id.values()) + 1,
        "duration": max_duration_id + 1,
        "velocity": 129,
        "instrument": 130,
    }

    vocab = {
        "type_names": TYPE_NAMES,
        "constants": {
            "TYPE_PAD": TYPE_PAD,
            "TYPE_BOS": TYPE_BOS,
            "TYPE_SEP": TYPE_SEP,
            "TYPE_EOS": TYPE_EOS,
            "TYPE_NOTE": TYPE_NOTE,
            "TYPE_EXPR": TYPE_EXPR,
            "TYPE_SUMMARY": TYPE_SUMMARY,
            "VALUE_NOTE_OFFSET": VALUE_NOTE_OFFSET,
            "VALUE_EXPR_OFFSET": VALUE_EXPR_OFFSET,
        },
        "expr_to_id": expr_to_id,
        "id_to_expr": id_to_expr,
        "expr_counts": expr_counts,
        "field_vocab_sizes": field_vocab_sizes,
        "time_quant": args.time_quant,
        "duration_quant": args.duration_quant,
        "max_seconds": args.max_seconds,
        "fine_coarse_attention": {
            "enabled": True,
            "chunk_seconds": args.chunk_seconds,
            "chunk_id_basis": "anticipatory_sort_key",
            "summary_token_type": TYPE_SUMMARY,
            "summary_tokens_inserted": not args.no_summary_tokens,
            "summary_mode_compatible": ["note_only", "causal_all"],
        },
        "cyclic_time": {
            "enabled": True,
            "metric_bar_field": "metric_bar_ids",
            "metric_pos_field": "metric_pos_ids",
            "metric_pos_bins": args.metric_pos_bins,
            "metric_basis": "MusicXML/MusPy metrical ticks + time signatures; 0 reserved for special/pad",
        },
        "cyclic_pitch": {
            "enabled": args.expr_pitch_proxy != "none",
            "expr_pitch_proxy": args.expr_pitch_proxy,
            "pitch_proxy_field": "pitch_proxy_ids",
            "pitch_class_field": "pitch_class_ids",
            "octave_field": "octave_ids",
            "has_pitch_field": "has_pitch_ids",
            "note_pitch_basis": "MIDI pitch from NOTE value",
            "expr_pitch_basis": "top_note or density-weighted melody-score proxy around EXPR time",
        },
    }
    (out / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")

    encode_stats: Dict[str, Any] = {}
    if not args.raw_only:
        for split in ["train", "val", "test"]:
            stats = encode_raw_split(out / f"raw_{split}.jsonl", out / f"{split}.pt", expr_to_id, args)
            encode_stats[split] = stats

    summary = {
        "task": "Anticipatory Expression Tagging with FineCoarse metadata and full CirRel time+pitch ids",
        "paper_alignment": {
            "parser": "muspy.read_musicxml from MusPyExpress/MusPy expressive branch",
            "unit": "track-level examples",
            "condition": "tracks with at least one annotation before real-time truncation",
            "interleaving": "Anticipatory: BOS interleave(NOTE shifted by delta, EXPR)... EOS",
            "timing": "token time uses real-time seconds; metric_bar_ids/metric_pos_ids and pitch proxy ids are extra CirRel metadata",
        },
        "args": vars(args),
        "selection": {k: v for k, v in select_info.items() if k != "missing_paths"},
        "parse_stats": parse_stats,
        "split_counts": split_counts,
        "encode_stats": encode_stats,
        "vocab": {
            "unique_expr_values_total": len(expr_counts),
            "expr_vocab_size_with_oov": len(expr_to_id),
            "field_vocab_sizes": field_vocab_sizes,
            "metric_pos_bins": args.metric_pos_bins,
        },
        "outputs": {
            "raw_all": str(raw_all_path),
            "track_manifest": str(track_manifest_path),
            "split_assignment": str(out / "split_assignment.csv"),
            "raw_train": str(out / "raw_train.jsonl"),
            "raw_val": str(out / "raw_val.jsonl"),
            "raw_test": str(out / "raw_test.jsonl"),
            "train_pt": None if args.raw_only else str(out / "train.pt"),
            "val_pt": None if args.raw_only else str(out / "val.pt"),
            "test_pt": None if args.raw_only else str(out / "test.pt"),
            "vocab": str(out / "vocab.json"),
            "summary": str(out / "build_summary.json"),
        },
    }
    (out / "build_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    print("Done.")
    print(json.dumps({
        "eligible_tracks_before_truncation": n_eligible,
        "written_track_examples": n_examples,
        "split_counts": split_counts,
        "encoded": encode_stats,
        "out": str(out),
    }, indent=2, ensure_ascii=False))


# ═══ task: forced-recon ══════════════════════════════════════════


def _recon_special(t: int) -> torch.Tensor:
    x = torch.zeros((N_FIELDS,), dtype=torch.int32)
    x[F_TYPE] = int(t)
    return x


def as_long(obj: Dict[str, torch.Tensor], key: str, fallback: torch.Tensor | None = None) -> torch.Tensor:
    if key in obj:
        return obj[key].to(torch.long)
    if fallback is not None:
        return fallback.clone().to(torch.long)
    raise KeyError(key)


def seconds_to_bins(seconds: float, time_quant: float) -> int:
    return max(0, int(round(float(seconds) / float(time_quant))))


def cap_positions_by_time(
    positions: Sequence[int],
    abs_time: torch.Tensor,
    center_bin: int,
    max_n: int,
    always_keep: Sequence[int] = (),
) -> List[int]:
    """Keep closest positions to center_bin, preserving original order in output."""
    pos_set = set(int(p) for p in positions)
    keep = set(int(p) for p in always_keep if int(p) in pos_set)
    if max_n <= 0 or len(pos_set) <= max_n:
        return sorted(pos_set)

    remaining = [p for p in pos_set if p not in keep]
    remaining.sort(key=lambda p: (abs(int(abs_time[p].item()) - int(center_bin)), p))
    budget = max(0, int(max_n) - len(keep))
    keep.update(remaining[:budget])
    return sorted(keep)


def make_pad_arrays(max_seq_len: int, max_target_len: int) -> Dict[str, torch.Tensor]:
    return {
        "tokens": torch.zeros((max_seq_len, N_FIELDS), dtype=torch.int32),
        "loss_mask": torch.zeros((max_seq_len,), dtype=torch.bool),
        "chunk_ids": torch.zeros((max_seq_len,), dtype=torch.int16),
        "is_summary": torch.zeros((max_seq_len,), dtype=torch.bool),
        "abs_time_bins": torch.zeros((max_seq_len,), dtype=torch.int32),
        "metric_bar_ids": torch.zeros((max_seq_len,), dtype=torch.int32),
        "metric_pos_ids": torch.zeros((max_seq_len,), dtype=torch.int16),
        "pitch_proxy_ids": torch.zeros((max_seq_len,), dtype=torch.int16),
        "pitch_class_ids": torch.zeros((max_seq_len,), dtype=torch.int16),
        "octave_ids": torch.zeros((max_seq_len,), dtype=torch.int16),
        "has_pitch_ids": torch.zeros((max_seq_len,), dtype=torch.bool),
        "target_tokens": torch.zeros((max_target_len, N_FIELDS), dtype=torch.int32),
        "target_mask": torch.zeros((max_target_len,), dtype=torch.bool),
    }


def assign_from_source(dst: Dict[str, torch.Tensor], out_i: int, src: Dict[str, torch.Tensor], src_i: int, loss: bool | None = None) -> None:
    dst["tokens"][out_i] = src["tokens"][src_i].to(torch.int32)
    if loss is not None:
        dst["loss_mask"][out_i] = bool(loss)
    else:
        dst["loss_mask"][out_i] = bool(src["loss_mask"][src_i].item()) if "loss_mask" in src else False
    for k, dtype in [
        ("chunk_ids", torch.int16),
        ("is_summary", torch.bool),
        ("abs_time_bins", torch.int32),
        ("metric_bar_ids", torch.int32),
        ("metric_pos_ids", torch.int16),
        ("pitch_proxy_ids", torch.int16),
        ("pitch_class_ids", torch.int16),
        ("octave_ids", torch.int16),
        ("has_pitch_ids", torch.bool),
    ]:
        dst[k][out_i] = src[k][src_i].to(dtype)


def assign_special(
    dst: Dict[str, torch.Tensor],
    out_i: int,
    typ: int,
    chunk_id: int = 0,
    abs_time_bin: int = 0,
    metric_bar: int = 0,
    metric_pos: int = 0,
    loss: bool = False,
) -> None:
    dst["tokens"][out_i] = _recon_special(typ)
    dst["loss_mask"][out_i] = bool(loss)
    dst["chunk_ids"][out_i] = int(chunk_id)
    dst["is_summary"][out_i] = False
    dst["abs_time_bins"][out_i] = int(abs_time_bin)
    dst["metric_bar_ids"][out_i] = int(metric_bar)
    dst["metric_pos_ids"][out_i] = int(metric_pos)


def make_control_example(
    src: Dict[str, torch.Tensor],
    src_index: int,
    forced_pos: int,
    window_radius_bins: int,
    context_radius_bins: int,
    max_seq_len: int,
    max_target_len: int,
    max_target_exprs: int,
    allow_empty_target: bool,
) -> Dict[str, torch.Tensor] | None:
    tokens = src["tokens"]
    typ = tokens[:, F_TYPE]
    abs_time = src["abs_time_bins"]
    forced_t = int(abs_time[forced_pos].item())
    lo_w = max(0, forced_t - int(window_radius_bins))
    hi_w = forced_t + int(window_radius_bins)
    lo_ctx = max(0, forced_t - int(context_radius_bins))
    hi_ctx = forced_t + int(context_radius_bins)

    valid = typ.ne(TYPE_PAD)
    note_or_summary = typ.eq(TYPE_NOTE) | typ.eq(TYPE_SUMMARY)
    in_context = valid & note_or_summary & abs_time.ge(lo_ctx) & abs_time.le(hi_ctx)
    context_pos = torch.nonzero(in_context, as_tuple=False).flatten().tolist()
    context_pos.append(int(forced_pos))
    context_pos = sorted(set(context_pos))

    expr_in_window = valid & typ.eq(TYPE_EXPR) & abs_time.ge(lo_w) & abs_time.le(hi_w)
    target_all_pos = torch.nonzero(expr_in_window, as_tuple=False).flatten().tolist()
    if int(forced_pos) not in target_all_pos:
        target_all_pos.append(int(forced_pos))
    target_all_pos = sorted(set(target_all_pos))
    target_ar_pos = [p for p in target_all_pos if int(p) != int(forced_pos)]

    if max_target_exprs > 0:
        target_ar_pos = cap_positions_by_time(target_ar_pos, abs_time, forced_t, max_target_exprs)

    if (not target_ar_pos) and (not allow_empty_target):
        return None

    # Context length budget after BOS + SEP + target_ar + EOS.
    max_context = int(max_seq_len) - 3 - len(target_ar_pos)
    if max_context <= 0:
        return None
    if len(context_pos) > max_context:
        context_pos = cap_positions_by_time(context_pos, abs_time, forced_t, max_context, always_keep=[forced_pos])
    if int(forced_pos) not in context_pos:
        return None

    ex = make_pad_arrays(max_seq_len=max_seq_len, max_target_len=max_target_len)
    forced_chunk = int(src["chunk_ids"][forced_pos].item())
    forced_bar = int(src["metric_bar_ids"][forced_pos].item())
    forced_mpos = int(src["metric_pos_ids"][forced_pos].item())

    out_i = 0
    assign_special(ex, out_i, TYPE_BOS, chunk_id=0, abs_time_bin=0, loss=False)
    out_i += 1

    for p in context_pos:
        assign_from_source(ex, out_i, src, p, loss=False)
        out_i += 1

    # Answer separator. Reuse TYPE_SEP so no vocabulary expansion is needed.
    assign_special(
        ex, out_i, TYPE_SEP,
        chunk_id=forced_chunk,
        abs_time_bin=forced_t,
        metric_bar=forced_bar,
        metric_pos=forced_mpos,
        loss=False,
    )
    out_i += 1

    for p in target_ar_pos:
        assign_from_source(ex, out_i, src, p, loss=True)
        out_i += 1

    assign_special(ex, out_i, TYPE_EOS, chunk_id=forced_chunk, abs_time_bin=forced_t, loss=True)

    # Target encoder sees the complete GT expression plan inside the window,
    # including the forced expression. Cap by proximity if needed.
    target_enc_pos = cap_positions_by_time(target_all_pos, abs_time, forced_t, max_target_len, always_keep=[forced_pos])
    for ti, p in enumerate(target_enc_pos[:max_target_len]):
        ex["target_tokens"][ti] = src["tokens"][p].to(torch.int32)
        ex["target_mask"][ti] = True

    ex["forced_token"] = src["tokens"][forced_pos].to(torch.int32).clone()
    ex["forced_time_bins"] = torch.tensor(forced_t, dtype=torch.int32)
    ex["window_lo_bins"] = torch.tensor(lo_w, dtype=torch.int32)
    ex["window_hi_bins"] = torch.tensor(hi_w, dtype=torch.int32)
    ex["source_indices"] = torch.tensor(int(src_index), dtype=torch.int64)
    return ex


def load_split(path: Path) -> Dict[str, torch.Tensor]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    tokens = obj["tokens"].to(torch.long)
    fallback_zeros = torch.zeros(tokens.shape[:2], dtype=torch.long)
    fallback_bool = torch.zeros(tokens.shape[:2], dtype=torch.bool)
    out = {
        "tokens": tokens,
        "loss_mask": obj.get("loss_mask", fallback_bool).to(torch.bool),
        "chunk_ids": obj.get("chunk_ids", fallback_zeros).to(torch.long),
        "is_summary": obj.get("is_summary", fallback_bool).to(torch.bool),
        "abs_time_bins": obj.get("abs_time_bins", tokens[:, :, F_TIME]).to(torch.long),
        "metric_bar_ids": obj.get("metric_bar_ids", fallback_zeros).to(torch.long),
        "metric_pos_ids": obj.get("metric_pos_ids", fallback_zeros).to(torch.long),
        "pitch_proxy_ids": obj.get("pitch_proxy_ids", fallback_zeros).to(torch.long),
        "pitch_class_ids": obj.get("pitch_class_ids", fallback_zeros).to(torch.long),
        "octave_ids": obj.get("octave_ids", fallback_zeros).to(torch.long),
        "has_pitch_ids": obj.get("has_pitch_ids", fallback_bool).to(torch.bool),
    }
    return out


def encode_split(src_pt: Path, out_pt: Path, split_name: str, args: argparse.Namespace, time_quant: float) -> Dict[str, Any]:
    data = load_split(src_pt)
    n = int(data["tokens"].shape[0])
    if args.max_tracks_per_split > 0:
        n = min(n, int(args.max_tracks_per_split))

    window_bins = seconds_to_bins(args.window_radius, time_quant)
    context_bins = seconds_to_bins(args.context_radius, time_quant)
    rng = random.Random(int(args.seed) + {"train": 0, "val": 1, "test": 2}.get(split_name, 3))

    examples: Dict[str, List[torch.Tensor]] = {
        "tokens": [], "loss_mask": [], "chunk_ids": [], "is_summary": [], "abs_time_bins": [],
        "metric_bar_ids": [], "metric_pos_ids": [], "pitch_proxy_ids": [], "pitch_class_ids": [],
        "octave_ids": [], "has_pitch_ids": [], "target_tokens": [], "target_mask": [],
        "forced_token": [], "forced_time_bins": [], "window_lo_bins": [], "window_hi_bins": [], "source_indices": [],
    }

    total_candidates = 0
    skipped_empty = 0
    skipped_other = 0

    for i in tqdm(range(n), desc=f"encode {split_name}"):
        typ = data["tokens"][i, :, F_TYPE]
        valid_expr = torch.nonzero(typ.eq(TYPE_EXPR), as_tuple=False).flatten().tolist()
        total_candidates += len(valid_expr)
        if not valid_expr:
            continue
        rng.shuffle(valid_expr)
        if args.max_control_examples_per_track > 0:
            valid_expr = valid_expr[: int(args.max_control_examples_per_track)]
        valid_expr = sorted(valid_expr)

        # Per-track source view.
        src_i = {k: v[i] for k, v in data.items()}
        for p in valid_expr:
            ex = make_control_example(
                src=src_i,
                src_index=i,
                forced_pos=int(p),
                window_radius_bins=window_bins,
                context_radius_bins=context_bins,
                max_seq_len=args.max_seq_len,
                max_target_len=args.max_target_len,
                max_target_exprs=args.max_target_exprs,
                allow_empty_target=args.allow_empty_target,
            )
            if ex is None:
                # This is usually because the selected forced tag has no neighboring target
                # and --allow-empty-target was not set.
                skipped_empty += 1
                continue
            for k in examples.keys():
                examples[k].append(ex[k])

    if not examples["tokens"]:
        out = {
            "tokens": torch.empty((0, args.max_seq_len, N_FIELDS), dtype=torch.int32),
            "loss_mask": torch.empty((0, args.max_seq_len), dtype=torch.bool),
            "chunk_ids": torch.empty((0, args.max_seq_len), dtype=torch.int16),
            "is_summary": torch.empty((0, args.max_seq_len), dtype=torch.bool),
            "abs_time_bins": torch.empty((0, args.max_seq_len), dtype=torch.int32),
            "metric_bar_ids": torch.empty((0, args.max_seq_len), dtype=torch.int32),
            "metric_pos_ids": torch.empty((0, args.max_seq_len), dtype=torch.int16),
            "pitch_proxy_ids": torch.empty((0, args.max_seq_len), dtype=torch.int16),
            "pitch_class_ids": torch.empty((0, args.max_seq_len), dtype=torch.int16),
            "octave_ids": torch.empty((0, args.max_seq_len), dtype=torch.int16),
            "has_pitch_ids": torch.empty((0, args.max_seq_len), dtype=torch.bool),
            "target_tokens": torch.empty((0, args.max_target_len, N_FIELDS), dtype=torch.int32),
            "target_mask": torch.empty((0, args.max_target_len), dtype=torch.bool),
            "forced_token": torch.empty((0, N_FIELDS), dtype=torch.int32),
            "forced_time_bins": torch.empty((0,), dtype=torch.int32),
            "window_lo_bins": torch.empty((0,), dtype=torch.int32),
            "window_hi_bins": torch.empty((0,), dtype=torch.int32),
            "source_indices": torch.empty((0,), dtype=torch.int64),
        }
    else:
        out = {k: torch.stack(v, dim=0) for k, v in examples.items()}

    torch.save(out, out_pt)
    target_counts = out["loss_mask"].sum(dim=1).cpu() if len(out["tokens"]) else torch.tensor([])
    summary = {
        "split": split_name,
        "source_pt": str(src_pt),
        "out_pt": str(out_pt),
        "source_tracks": int(n),
        "expr_candidates_before_sampling": int(total_candidates),
        "examples": int(out["tokens"].shape[0]),
        "skipped": {"empty_or_invalid": int(skipped_empty), "other": int(skipped_other)},
        "max_seq_len": int(args.max_seq_len),
        "max_target_len": int(args.max_target_len),
        "window_radius": float(args.window_radius),
        "context_radius": float(args.context_radius),
        "window_radius_bins": int(window_bins),
        "context_radius_bins": int(context_bins),
        "allow_empty_target": bool(args.allow_empty_target),
        "mean_loss_tokens_per_example": float(target_counts.float().mean().item()) if len(target_counts) else 0.0,
    }
    return summary


def main_forced_recon() -> None:
    parser = argparse.ArgumentParser(description="Prepare forced-EXPR local reconstruction data from CirRel top-note dataset.")
    parser.add_argument("--src", type=Path, required=True, help="Source CirRel/FineCoarse dataset directory, e.g. *_cirrel_top_note")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window-radius", type=float, default=8.0, help="Seconds around forced EXPR to reconstruct.")
    parser.add_argument("--context-radius", type=float, default=12.0, help="Seconds of score context around forced EXPR.")
    parser.add_argument("--max-control-examples-per-track", type=int, default=4, help="0 = use all EXPR tags as forced controls.")
    parser.add_argument("--max-target-exprs", type=int, default=64, help="Cap AR target EXPRs in each local window. 0 = no cap before seq cap.")
    parser.add_argument("--max-target-len", type=int, default=64, help="Target encoder length for complete GT window plan.")
    parser.add_argument("--max-seq-len", type=int, default=512, help="Local reconstruction sequence length. 512 is usually enough.")
    parser.add_argument("--allow-empty-target", action="store_true", help="Keep examples where only the forced EXPR exists in the local window; target is EOS.")
    parser.add_argument("--max-tracks-per-split", type=int, default=0, help="Debugging cap. 0 = all tracks.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.out.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output exists: {args.out}. Use --overwrite to replace it.")
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    vocab_path = args.src / "vocab.json"
    if not vocab_path.exists():
        raise FileNotFoundError(vocab_path)
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    time_quant = float(vocab.get("time_quant", 0.1))

    # Keep original vocabulary exactly, but record task metadata.
    vocab["forced_expr_local_reconstruction"] = {
        "enabled": True,
        "source_dataset": str(args.src),
        "basis": "CirRel top-note pitch proxy / FineCoarse causal_all compatible",
        "forced_expr_as_context": True,
        "answer_separator_type": TYPE_SEP,
        "answer_separator_name": "TYPE_SEP_AS_ANS",
        "target": "GT EXPR tokens inside local window, excluding forced EXPR; EOS terminates target",
        "target_encoder": "Complete GT expression plan inside local window, including forced EXPR",
        "window_radius_seconds": float(args.window_radius),
        "context_radius_seconds": float(args.context_radius),
        "max_control_examples_per_track": int(args.max_control_examples_per_track),
        "max_seq_len": int(args.max_seq_len),
        "max_target_len": int(args.max_target_len),
    }
    (args.out / "vocab.json").write_text(json.dumps(vocab, indent=2, ensure_ascii=False), encoding="utf-8")

    summaries = []
    for split in ["train", "val", "test"]:
        src_pt = args.src / f"{split}.pt"
        if not src_pt.exists():
            raise FileNotFoundError(src_pt)
        summary = encode_split(src_pt, args.out / f"{split}.pt", split, args, time_quant)
        summaries.append(summary)
        print(json.dumps(summary, indent=2, ensure_ascii=False))

    build_summary = {
        "task": "forced_expr_local_reconstruction",
        "source": str(args.src),
        "out": str(args.out),
        "time_quant": time_quant,
        "splits": summaries,
        "args": vars(args),
    }
    (args.out / "build_summary.json").write_text(json.dumps(build_summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"Saved build summary to {args.out / 'build_summary.json'}")


# ═══ dispatch ════════════════════════════════════════════════════

def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--task":
        task = sys.argv[2] if len(sys.argv) > 2 else ""
        del sys.argv[1:3]
        if task == "pdmx":
            return main_pdmx()
        if task in ("forced-recon", "forced_recon"):
            return main_forced_recon()
        raise SystemExit(f"unknown --task {task!r}; expected 'pdmx' or 'forced-recon'")
    raise SystemExit("usage: preprocess.py --task {pdmx,forced-recon} [options ...]")


if __name__ == "__main__":
    main()
