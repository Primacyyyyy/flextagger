from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn.functional as F

from utils.constants import (
    F_TYPE, F_TIME, F_VALUE, F_DURATION, F_VELOCITY, F_INSTRUMENT, N_FIELDS,
    TYPE_PAD, TYPE_BOS, TYPE_SEP, TYPE_EOS, TYPE_NOTE, TYPE_EXPR, TYPE_SUMMARY,
    TYPE_NAMES, VALUE_SPECIAL, VALUE_NOTE_OFFSET, VALUE_EXPR_OFFSET,
    CTRL_PRES_NONE, CTRL_PRES_IN_WINDOW, CTRL_PRES_CENTER,
    CTRL_WIN_NONE, CTRL_WIN_BEFORE, CTRL_WIN_CENTER, CTRL_WIN_AFTER,
)
from models.control_stream import build_model as build_control_model
from models.finecoarse import FineCoarseFieldTransformer
from utils.checkpoint import copy_matching_state
from utils.encoding import encode_example
from utils.misc import parse_offsets, write_json, write_jsonl
from utils.musicxml import annotate_musicxml, normalized_event
from utils.score_parse import (
    import_muspy, TimeConverter, MetricConverter, RawNote, RawExample,
    get_attr, safe_float, safe_int,
)
from utils.vocab import extract_value_id_to_category


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def seconds_to_token_bin(seconds: float, time_quant: float) -> int:
    # Training quantize_time(): round(seconds / quantum) + 1, because 0 is special.
    return max(1, int(round(max(0.0, float(seconds)) / float(time_quant))) + 1)


def token_bin_to_seconds(bin_id: int, time_quant: float) -> float:
    return max(0.0, float(int(bin_id) - 1) * float(time_quant))


def _as_id_to_token_list(v: Any) -> Optional[List[str]]:
    if isinstance(v, list):
        return [str(x) for x in v]
    if isinstance(v, dict):
        # id -> token
        if all(str(k).isdigit() for k in v.keys()):
            items = sorted(((int(k), str(val)) for k, val in v.items()), key=lambda x: x[0])
            n = max([i for i, _ in items], default=-1) + 1
            out = [f"<unk_{i}>" for i in range(n)]
            for i, tok in items:
                if 0 <= i < n:
                    out[i] = tok
            return out
        # token -> id
        if all(str(val).lstrip("-").isdigit() for val in v.values()):
            n = max(int(x) for x in v.values()) + 1
            out = [f"<unk_{i}>" for i in range(n)]
            for tok, idx in v.items():
                i = int(idx)
                if 0 <= i < n:
                    out[i] = str(tok)
            return out
    return None


def get_value_names(vocab: Dict[str, Any]) -> List[str]:
    # The actual preprocessing writes expr_to_id/id_to_expr with full field-value ids.
    for key in ["value_vocab", "value_id_to_token", "id_to_value", "idx_to_value", "id_to_expr", "expr_to_id"]:
        if key in vocab:
            vals = _as_id_to_token_list(vocab[key])
            if vals:
                size = int(vocab.get("field_vocab_sizes", {}).get("value", len(vals)))
                if len(vals) < size:
                    vals = vals + [f"<unk_{i}>" for i in range(len(vals), size)]
                return vals
    fv = vocab.get("field_vocabs")
    if isinstance(fv, dict) and "value" in fv:
        vals = _as_id_to_token_list(fv["value"])
        if vals:
            return vals
    size = int(vocab.get("field_vocab_sizes", {}).get("value", 1))
    return [str(i) for i in range(size)]


def get_expr_to_id(vocab: Dict[str, Any]) -> Dict[str, int]:
    if isinstance(vocab.get("expr_to_id"), dict):
        return {str(k): int(v) for k, v in vocab["expr_to_id"].items()}
    if isinstance(vocab.get("id_to_expr"), dict):
        return {str(v): int(k) for k, v in vocab["id_to_expr"].items()}
    raise ValueError("vocab.json must contain expr_to_id or id_to_expr.")


def is_visual_expr_name(name: str, keep_text: bool = False) -> bool:
    norm, reason = normalized_event({"value_name": str(name)}, keep_text=keep_text)
    return norm is not None


def get_visual_expr_value_ids(vocab: Dict[str, Any], keep_text: bool = False) -> Tuple[List[int], List[str]]:
    names = get_value_names(vocab)
    offset = int(vocab.get("constants", {}).get("VALUE_EXPR_OFFSET", VALUE_EXPR_OFFSET))
    ids: List[int] = []
    for i in range(offset, len(names)):
        n = names[i]
        if n in {"<EXPR_OOV>", "<PAD>", "<NONE>"} or n.startswith("<unk_"):
            continue
        if is_visual_expr_name(n, keep_text=keep_text):
            ids.append(i)
    # Fallback: if clean filtering returns very few ids, at least use all expression ids.
    if len(ids) < 3:
        ids = [i for i in range(offset, len(names)) if not str(names[i]).startswith("<unk_")]
    return ids, names


def resolve_control_value_id(vocab: Dict[str, Any], control_type: str, control_value: Optional[str], control_value_id: int) -> int:
    if control_value_id is not None and int(control_value_id) >= 0:
        return int(control_value_id)
    if control_value is None:
        raise ValueError("Conditional candidate scoring needs --control-value or --control-value-id.")
    names = get_value_names(vocab)
    raw_val = str(control_value).strip()
    raw_type = str(control_type or "").strip()
    candidates = [raw_val]
    if raw_type:
        candidates += [
            f"{raw_type}:{raw_val}",
            f"{raw_type}/{raw_val}",
            f"{raw_type}_{raw_val}",
            f"{raw_type.lower()}:{raw_val.lower()}",
        ]
    lookup = {str(n).lower(): i for i, n in enumerate(names)}
    for c in candidates:
        if c.lower() in lookup:
            return int(lookup[c.lower()])
    # Suffix fallback, e.g. Dynamic:f or Dynamics:f.
    suffixes = [f":{raw_val}".lower(), f"/{raw_val}".lower(), f"_{raw_val}".lower()]
    type_l = raw_type.lower()
    for i, n in enumerate(names):
        s = str(n).lower()
        if type_l and type_l not in s:
            continue
        if any(s.endswith(suf) for suf in suffixes):
            return i
    for i, n in enumerate(names):
        s = str(n).lower()
        if any(s.endswith(suf) for suf in suffixes):
            return i
    raise ValueError(f"Could not resolve control value '{control_value}' in vocab. Use --control-value-id.")


def parse_score_notes_only(args: argparse.Namespace, metric_pos_bins: int) -> Dict[str, Any]:
    """Parse notes from --musicxml-in and ignore original expression annotations.

    This is intentionally different from retagging: it works for scores with or
    without existing tags, because candidate insertion does not depend on GT EXPR
    positions.
    """
    muspy = import_muspy()
    music = muspy.read_musicxml(args.musicxml_in)
    converter = TimeConverter(music)
    metric = MetricConverter(music, resolution=converter.resolution, metric_pos_bins=metric_pos_bins)
    tracks = list(get_attr(music, ["tracks"], []) or [])
    if not tracks:
        raise ValueError("No tracks found in MusicXML.")

    preferred = int(args.track_index if args.track_index >= 0 else args.part_index)
    order = list(range(len(tracks)))
    if 0 <= preferred < len(tracks):
        order.remove(preferred)
        order.insert(0, preferred)

    chosen: Optional[Dict[str, Any]] = None
    stats = {"tracks_seen": len(tracks), "selected_track_index": None, "notes_by_track": []}
    for ti in order:
        track = tracks[ti]
        program = safe_int(get_attr(track, ["program"], 0), 0)
        is_drum = bool(get_attr(track, ["is_drum"], False))
        instrument = 128 if is_drum else max(0, min(127, program))
        track_name = str(get_attr(track, ["name"], "") or "")
        notes: List[RawNote] = []
        for note in list(get_attr(track, ["notes"], []) or []):
            pitch = safe_int(get_attr(note, ["pitch"], -1), -1)
            if pitch < 0 or pitch > 127:
                continue
            t_raw = safe_float(get_attr(note, ["time", "onset", "start"], 0.0), 0.0)
            d_raw = safe_float(get_attr(note, ["duration", "length"], 0.0), 0.0)
            t_sec = converter.to_seconds(t_raw)
            if t_sec < 0 or t_sec > float(args.max_seconds):
                continue
            d_sec = converter.duration_to_seconds(t_raw, d_raw)
            d_sec = max(0.0, min(d_sec, float(args.max_seconds) - t_sec))
            vel = max(0, min(127, safe_int(get_attr(note, ["velocity"], 64), 64)))
            metric_tick = converter.raw_time_to_metric_tick(t_raw)
            bar_id, pos_id = metric.tick_to_bar_pos(metric_tick)
            notes.append(RawNote(t_sec, pitch, d_sec, vel, instrument, metric_tick, bar_id, pos_id))
        notes.sort(key=lambda x: (x.time, x.pitch, x.duration))
        stats["notes_by_track"].append({"track_index": ti, "track_name": track_name, "notes": len(notes)})
        if len(notes) >= int(args.min_notes):
            raw = RawExample(
                source=str(args.musicxml_in),
                csv_index=0,
                track_index=ti,
                track_name=track_name,
                program=program,
                is_drum=is_drum,
                n_track_annotations_before_truncation=0,
                n_score_annotations_before_truncation=0,
                notes=notes,
                exprs=[],
            )
            chosen = asdict(raw)
            stats["selected_track_index"] = ti
            break
    if chosen is None:
        raise ValueError(f"No track with at least {args.min_notes} notes found. Stats: {stats}")
    return {"raw_example": chosen, "parse_stats": stats}


def build_score_only_example(args: argparse.Namespace, vocab: Dict[str, Any], metric_pos_bins: int, device: torch.device) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    parsed = parse_score_notes_only(args, metric_pos_bins)
    raw_ex = parsed["raw_example"]
    expr_to_id = get_expr_to_id(vocab)
    enc = encode_example(
        raw_ex,
        expr_to_id=expr_to_id,
        time_quant=float(args.time_quant),
        duration_quant=float(args.duration_quant),
        max_seconds=float(args.max_seconds),
        max_seq_len=int(args.max_seq_len),
        max_notes=int(args.max_notes),
        allow_empty_exprs=True,
        anticipation_delta=float(args.anticipation_delta),
        interleave_mode=str(args.interleave_mode),
        chunk_seconds=float(args.chunk_seconds),
        add_summary_tokens=not bool(args.no_summary_tokens),
        expr_pitch_proxy_mode=str(args.expr_pitch_proxy),
        expr_pitch_onset_window=float(args.expr_pitch_onset_window),
        expr_pitch_fallback_window=float(args.expr_pitch_fallback_window),
    )
    if enc is None:
        raise ValueError("Failed to encode score-only MusicXML example.")
    keys = [
        "tokens", "loss_mask", "chunk_ids", "is_summary", "abs_time_bins",
        "metric_bar_ids", "metric_pos_ids", "pitch_proxy_ids", "pitch_class_ids", "octave_ids", "has_pitch_ids",
    ]
    ex: Dict[str, torch.Tensor] = {}
    for k, v in zip(keys, enc):
        # Embedding indices must be long.
        if k in {"tokens", "chunk_ids", "abs_time_bins", "metric_bar_ids", "metric_pos_ids", "pitch_proxy_ids", "pitch_class_ids", "octave_ids"}:
            ex[k] = v.unsqueeze(0).to(device=device, dtype=torch.long)
        else:
            ex[k] = v.unsqueeze(0).to(device)
    meta = {
        "musicxml_input": str(args.musicxml_in),
        "track_index": raw_ex.get("track_index"),
        "track_name": raw_ex.get("track_name"),
        "num_notes_raw": len(raw_ex.get("notes", [])),
        "num_exprs_used_as_input": 0,
        "parse_stats": parsed["parse_stats"],
    }
    return ex, meta


def build_unconditional_model(args: argparse.Namespace, vocab_sizes: Dict[str, int], metric_pos_bins: int, device: torch.device):
    model = FineCoarseFieldTransformer(
        vocab_sizes=vocab_sizes,
        max_seq_len=args.max_seq_len,
        max_chunks=args.max_chunks,
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
        dropout=args.dropout,
        fine_offsets=parse_offsets(args.fine_offsets),
        summary_mode=args.summary_mode,
        attention_mode=args.attention_mode,
        use_chunk_embedding=not args.no_chunk_embedding,
        use_cyclic_time_bias=not args.no_cyclic_time_bias,
        use_cyclic_pitch_bias=not args.no_cyclic_pitch_bias,
        metric_pos_bins=metric_pos_bins,
        max_rel_bars=args.max_rel_bars,
        max_rel_octaves=args.max_rel_octaves,
    ).to(device)
    report = copy_matching_state(model, args.unconditional_ckpt, device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, report


def build_conditional_model(args: argparse.Namespace, vocab_sizes: Dict[str, int], metric_pos_bins: int, control_categories: int, device: torch.device):
    model = build_control_model(args, vocab_sizes, metric_pos_bins, control_categories).to(device)
    ckpt = torch.load(args.control_ckpt, map_location=device, weights_only=False)
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, {"ckpt": str(args.control_ckpt), "step": ckpt.get("step", None) if isinstance(ckpt, dict) else None}


def build_user_control_for_x(
    x: torch.Tensor,
    abs_time_bins: torch.Tensor,
    control_time_bin: int,
    control_value_id: int,
    control_duration_id: int,
    value_to_category: torch.Tensor,
    window_radius_bins: int,
    max_distance_bins: int,
) -> Dict[str, torch.Tensor]:
    B, L, _ = x.shape
    device = x.device
    presence = torch.zeros((B, L), dtype=torch.long, device=device)
    category = torch.zeros((B, L), dtype=torch.long, device=device)
    value = torch.zeros((B, L), dtype=torch.long, device=device)
    duration = torch.zeros((B, L), dtype=torch.long, device=device)
    distance = torch.zeros((B, L), dtype=torch.long, device=device)
    window = torch.zeros((B, L), dtype=torch.long, device=device)
    mask = torch.zeros((B, L), dtype=torch.long, device=device)

    cat = 0
    if 0 <= int(control_value_id) < int(value_to_category.numel()):
        cat = int(value_to_category[int(control_value_id)].item())
    dt = abs_time_bins - int(control_time_bin)
    valid = x[:, :, F_TYPE].ne(TYPE_PAD)
    in_w = dt.abs().le(int(window_radius_bins)) & valid
    if not bool(in_w.any().item()):
        # Ensure at least nearest valid position gets control.
        valid_pos = torch.nonzero(valid[0], as_tuple=False).flatten()
        if valid_pos.numel() > 0:
            nearest = valid_pos[(abs_time_bins[0, valid_pos] - int(control_time_bin)).abs().argmin()]
            in_w[0, nearest] = True
    presence[in_w] = CTRL_PRES_IN_WINDOW
    category[in_w] = cat
    value[in_w] = int(control_value_id)
    duration[in_w] = int(control_duration_id)
    mask[in_w] = 1
    dt_clip = dt.clamp(min=-int(max_distance_bins), max=int(max_distance_bins)).to(torch.long)
    distance[in_w] = dt_clip[in_w] + int(max_distance_bins) + 1
    window[in_w & (dt < 0)] = CTRL_WIN_BEFORE
    window[in_w & (dt == 0)] = CTRL_WIN_CENTER
    window[in_w & (dt > 0)] = CTRL_WIN_AFTER
    center = dt.abs().eq(dt.abs().masked_fill(~valid, 10**9).min(dim=1, keepdim=True).values) & valid
    presence[center] = CTRL_PRES_CENTER
    window[center] = CTRL_WIN_CENTER
    return {"presence": presence, "category": category, "value": value, "duration": duration, "distance": distance, "window": window, "mask": mask}


def make_candidate_positions(tokens: torch.Tensor, abs_time: torch.Tensor, metric_bar: torch.Tensor, candidate_step: int = 1, candidate_mode: str = "notes") -> List[int]:
    typ = tokens[0, :, F_TYPE]
    valid_note = torch.nonzero(typ.eq(TYPE_NOTE), as_tuple=False).flatten().tolist()
    if candidate_mode == "bar_starts":
        first_by_bar: Dict[int, int] = {}
        for p in valid_note:
            b = int(metric_bar[0, p].item())
            if b > 0 and b not in first_by_bar:
                first_by_bar[b] = int(p)
        positions = sorted(first_by_bar.values())
    elif candidate_mode == "beat_notes":
        # Keep notes whose metric_pos is close to the first bin of a beat-like region.
        positions = []
        for p in valid_note:
            mpos = int(metric_bar[0, p].item())
            positions.append(int(p))
    else:
        positions = [int(p) for p in valid_note]
    step = max(1, int(candidate_step))
    if step > 1:
        positions = positions[::step]
    # Output logits at position p predict the next event. p must be inside x=tokens[:-1].
    L = int(tokens.shape[1])
    return [p for p in positions if p < L - 1]


def score_candidates(
    model: torch.nn.Module,
    example: Dict[str, torch.Tensor],
    value_ids: Sequence[int],
    value_names: Sequence[str],
    time_quant: float,
    model_name: str,
    control: Optional[Dict[str, torch.Tensor]] = None,
    conditional_window_center_bin: Optional[int] = None,
    conditional_window_radius_bins: int = 0,
    conditional_window_boost: float = 1.0,
    candidate_step: int = 1,
    candidate_mode: str = "notes",
    value_temperature: float = 1.0,
    renorm_visual: bool = False,
    value_debias: float = 0.0,
) -> List[Dict[str, Any]]:
    """Score every candidate position for an inserted visual-expression token.

    Quality knobs (all default to the original behavior):
      * value_temperature > 1 flattens the value distribution so rarer-but-musical
        expressions (sf, hairpins, ornaments) can surface instead of collapsing to
        the single highest-base-rate label.
      * renorm_visual renormalizes the value distribution *within* the visual subset,
        so the score is not dominated by how much mass sits on note/other tokens.
      * value_debias in (0, 1] subtracts value_debias * log(empirical marginal) from
        each value's log-score (PMI-style), counteracting base-rate dominance of the
        most common dynamics. 0 disables it (exact original ranking).
    """
    tokens = example["tokens"].to(torch.long)
    x = tokens[:, :-1, :]
    out = model(
        x,
        example["chunk_ids"][:, :-1].to(torch.long),
        example["is_summary"][:, :-1],
        example["metric_bar_ids"][:, :-1].to(torch.long),
        example["metric_pos_ids"][:, :-1].to(torch.long),
        example["pitch_class_ids"][:, :-1].to(torch.long),
        example["octave_ids"][:, :-1].to(torch.long),
        example["has_pitch_ids"][:, :-1],
        **({"control": control} if control is not None else {}),
    )
    type_prob = F.softmax(out["type"][0], dim=-1)
    value_logits = out["value"][0]
    duration_prob = F.softmax(out["duration"][0], dim=-1)
    ids = torch.tensor(list(value_ids), dtype=torch.long, device=x.device)
    temp = max(1e-3, float(value_temperature))

    cand_pos = make_candidate_positions(tokens, example["abs_time_bins"], example["metric_bar_ids"], candidate_step, candidate_mode)

    # Per-position probability over the visual subset (temperature-scaled). When
    # renorm_visual is off this matches the original: softmax over the full value
    # head, then restricted to visual ids.
    subs: List[torch.Tensor] = []
    for p in cand_pos:
        logits_p = value_logits[p] / temp
        if renorm_visual:
            sub = F.softmax(logits_p.index_select(0, ids), dim=-1)
        else:
            sub = F.softmax(logits_p, dim=-1).index_select(0, ids)
        subs.append(sub)

    # Empirical marginal across candidate positions, used only for debiasing.
    if subs:
        marginal = torch.stack(subs, dim=0).mean(dim=0).clamp_min(1e-12)
    else:
        marginal = torch.ones(len(ids), device=x.device)
    debias = max(0.0, float(value_debias))

    rows: List[Dict[str, Any]] = []
    for j, p in enumerate(cand_pos):
        p_expr = float(type_prob[p, TYPE_EXPR].detach().cpu())
        sub = subs[j]
        # Ranking vector: debiased when value_debias > 0, otherwise the raw prob.
        sel_vec = sub if debias <= 0.0 else sub / marginal.pow(debias)
        best_local = int(sel_vec.argmax().item())
        value_id = int(ids[best_local].item())
        p_value = float(sub[best_local].detach().cpu())          # true prob (reported)
        value_score = float(sel_vec[best_local].detach().cpu())  # debiased (ranked)
        duration_id = int(duration_prob[p].argmax().item())
        abs_bin = int(example["abs_time_bins"][0, p].item())
        score = p_expr * max(1e-12, value_score)
        if conditional_window_center_bin is not None and conditional_window_radius_bins > 0:
            if abs(abs_bin - int(conditional_window_center_bin)) <= int(conditional_window_radius_bins):
                score *= float(conditional_window_boost)
        name = str(value_names[value_id]) if 0 <= value_id < len(value_names) else str(value_id)
        rows.append({
            "model": model_name,
            "source_position": int(p),
            "candidate_token_type": "NOTE",
            "abs_time_bin": abs_bin,
            "abs_time_sec": token_bin_to_seconds(abs_bin, time_quant),
            "metric_bar_id": int(example["metric_bar_ids"][0, p].item()),
            "metric_pos_id": int(example["metric_pos_ids"][0, p].item()),
            "value_id": value_id,
            "value_name": name,
            "duration_id": duration_id,
            "duration_sec": token_bin_to_seconds(duration_id, time_quant),
            "expr_prob": p_expr,
            "value_prob": p_value,
            "value_score": value_score,
            "score": float(score),
        })
    return rows


def _event_kind(value_name: str, keep_text: bool = False) -> str:
    """Coarse expression kind (dynamic/wedge/articulation/ornament/...) for a value name.

    Used to make the spacing constraints per-kind: a single note may legitimately
    carry a dynamic AND an articulation AND sit under a hairpin, so suppressing
    across kinds (the original global behavior) makes the output artificially sparse.
    """
    try:
        norm, _ = normalized_event({"value_name": str(value_name)}, keep_text=keep_text)
        if norm is not None:
            return str(norm.get("kind", "other"))
    except Exception:
        pass
    return "other"


def select_events(
    rows: Sequence[Dict[str, Any]],
    top_k: int,
    min_score: float,
    min_expr_prob: float,
    max_events_per_measure: int,
    min_gap_bins: int,
    gap_scope: str = "global",
    cap_scope: str = "global",
    rank_key: str = "score",
    keep_text: bool = False,
) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []
    per_measure: Dict[Any, int] = {}
    used_gap: List[Tuple[int, str]] = []   # (abs_time_bin, kind)
    used_keys: set = set()                 # (abs_time_bin, value_name) exact duplicates
    gap_per_kind = str(gap_scope) == "kind"
    cap_per_kind = str(cap_scope) == "kind"
    for r in sorted(rows, key=lambda x: float(x.get(rank_key, x.get("score", 0.0))), reverse=True):
        if float(r.get("score", 0.0)) < float(min_score):
            continue
        if float(r.get("expr_prob", 0.0)) < float(min_expr_prob):
            continue
        kind = _event_kind(r.get("value_name", ""), keep_text=keep_text)
        b = int(r.get("metric_bar_id", 0))
        cap_key = (b, kind) if cap_per_kind else b
        if max_events_per_measure > 0 and per_measure.get(cap_key, 0) >= max_events_per_measure:
            continue
        t = int(r.get("abs_time_bin", 0))
        # Avoid clustering labels at nearly the same time. Per-kind scope still
        # blocks two dynamics 0.1s apart but allows a dynamic + an articulation there.
        if min_gap_bins > 0 and any(
            abs(t - old_t) <= min_gap_bins and (not gap_per_kind or old_k == kind)
            for old_t, old_k in used_gap
        ):
            continue
        key = (t, str(r.get("value_name", "")))
        if key in used_keys:
            continue
        rr = dict(r)
        rr["rank"] = len(selected) + 1
        rr["event_kind"] = kind
        selected.append(rr)
        per_measure[cap_key] = per_measure.get(cap_key, 0) + 1
        used_gap.append((t, kind))
        used_keys.add(key)
        if top_k > 0 and len(selected) >= top_k:
            break
    return selected


def add_forced_event(
    events: List[Dict[str, Any]],
    args: argparse.Namespace,
    vocab: Dict[str, Any],
    value_names: Sequence[str],
    control_value_id: int,
    example: Optional[Dict[str, torch.Tensor]] = None,
) -> List[Dict[str, Any]]:
    if args.control_time is None or args.no_hard_insert_forced:
        return list(events)
    value_name = str(value_names[control_value_id]) if 0 <= control_value_id < len(value_names) else str(args.control_value or control_value_id)
    # Prefer a clean visible Dynamic:f label in JSON even if the vocab name is variant.
    if args.control_type and args.control_value:
        value_name = f"{args.control_type}:{args.control_value}"
    tbin = seconds_to_token_bin(float(args.control_time), float(args.time_quant))
    bar_id: Any = ""
    pos_id: Any = ""
    # Snap the forced marker onto the nearest real note onset so the writer places
    # it on an actual beat instead of falling back to pure time-based placement.
    if getattr(args, "snap_forced", False) and example is not None:
        typ = example["tokens"][0, :, F_TYPE]
        note_pos = torch.nonzero(typ.eq(TYPE_NOTE), as_tuple=False).flatten()
        if note_pos.numel() > 0:
            abs_bins = example["abs_time_bins"][0, note_pos]
            nearest = note_pos[(abs_bins - int(tbin)).abs().argmin()]
            bar_id = int(example["metric_bar_ids"][0, nearest].item())
            pos_id = int(example["metric_pos_ids"][0, nearest].item())
    forced = {
        "model": "hard_forced_control",
        "source_position": -1,
        "candidate_token_type": "USER_CONTROL",
        "abs_time_bin": tbin,
        "abs_time_sec": float(args.control_time),
        "metric_bar_id": bar_id,
        "metric_pos_id": pos_id,
        "value_id": int(control_value_id),
        "value_name": value_name,
        "duration_id": int(args.control_duration_id),
        "duration_sec": 0.0,
        "expr_prob": 1.0,
        "value_prob": 1.0,
        "score": 1.0e9,
        "rank": 0,
        "forced": True,
    }
    out = [forced] + list(events)
    return out


def load_config(args: argparse.Namespace) -> Tuple[Dict[str, Any], Dict[str, int], int, torch.Tensor, Dict[str, int], List[str]]:
    vocab = json.loads((args.data / "vocab.json").read_text(encoding="utf-8"))
    vocab_sizes = {k: int(v) for k, v in vocab["field_vocab_sizes"].items()}
    if vocab_sizes.get("type", 0) <= TYPE_SUMMARY:
        vocab_sizes["type"] = TYPE_SUMMARY + 1
    metric_pos_bins = int(args.metric_pos_bins or vocab.get("metric_pos_bins", 0) or vocab.get("build", {}).get("metric_pos_bins", 0) or 48)
    value_to_category, cat_to_id = extract_value_id_to_category(vocab)
    control_categories = max(64, len(cat_to_id))
    value_to_category = value_to_category.clamp(min=0, max=control_categories - 1)
    value_names = get_value_names(vocab)
    return vocab, vocab_sizes, metric_pos_bins, value_to_category, cat_to_id, value_names


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description="Candidate-scoring expression insertion to MusicXML.")
    p.add_argument("--data", type=Path, required=True, help="Training dataset directory containing vocab.json.")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--musicxml-in", type=Path, required=True)
    p.add_argument("--unconditional-ckpt", type=Path, required=True)
    p.add_argument("--control-ckpt", type=Path, required=True)
    p.add_argument("--part-index", type=int, default=0)
    p.add_argument("--track-index", type=int, default=-1)

    # Candidate selection / visualization controls.
    p.add_argument("--candidate-mode", choices=["notes", "bar_starts"], default="notes")
    p.add_argument("--candidate-step", type=int, default=1, help="Use every Nth note as a candidate. Increase to reduce density.")
    p.add_argument("--num-unconditional-events", type=int, default=24)
    p.add_argument("--num-conditional-events", type=int, default=24)
    p.add_argument("--min-candidate-score", type=float, default=0.0)
    p.add_argument("--min-expr-prob", type=float, default=0.0)
    p.add_argument("--max-events-per-measure", type=int, default=2)
    p.add_argument("--same-position-tolerance-divs", type=int, default=2, help="MusicXML division tolerance when replacing an original label of the same kind at the same position.")
    p.add_argument("--min-gap-bins", type=int, default=3)
    p.add_argument("--conditional-window-boost", type=float, default=3.0)
    p.add_argument("--keep-text", action="store_true")
    p.add_argument("--max-musicxml-events", type=int, default=0)

    # ---- Generation-quality knobs (all defaults reproduce the original behavior) ----
    # Value-distribution shaping in score_candidates.
    p.add_argument("--value-temperature", type=float, default=1.0,
                   help="Softmax temperature on the value head. >1 surfaces rarer expressions "
                        "instead of collapsing to the most common dynamic. 1.0 = original.")
    p.add_argument("--renorm-visual", action="store_true",
                   help="Renormalize the value distribution within the visual-expression subset "
                        "so the score is not dominated by mass on note/other tokens.")
    p.add_argument("--value-debias", type=float, default=0.0,
                   help="PMI-style debias weight in [0,1]: subtract w*log(empirical marginal) per "
                        "value to counter base-rate dominance of common dynamics. 0 = original.")
    # Conditional-panel selection: 'delta' shows what the control actually changed.
    p.add_argument("--conditional-select", choices=["absolute", "delta"], default="absolute",
                   help="absolute = original top-k by score; delta = rank conditional candidates by "
                        "(conditional - unconditional) score so the panel reflects the control's effect.")
    p.add_argument("--delta-min", type=float, default=0.0,
                   help="In --conditional-select delta, drop candidates whose score gain over the "
                        "unconditional baseline is below this (0 keeps all, ranked by gain).")
    # Spacing-constraint scope: per-kind lets a note carry e.g. a dynamic + an articulation.
    p.add_argument("--gap-scope", choices=["global", "kind"], default="global",
                   help="kind = min-gap applies only between same-kind labels (allows co-located "
                        "different kinds). global = original (suppress any nearby label).")
    p.add_argument("--cap-scope", choices=["global", "kind"], default="global",
                   help="kind = max-events-per-measure counted per kind. global = original.")
    # Density that scales with piece length instead of a fixed event count.
    p.add_argument("--events-per-bar", type=float, default=0.0,
                   help="If >0, derive the number of selected events from the bar count "
                        "(round(events_per_bar * bars)) instead of the fixed --num-*-events.")
    # Snap the forced control marker onto the nearest note onset.
    p.add_argument("--snap-forced", action="store_true",
                   help="Place the hard-inserted control marker on the nearest real note's "
                        "bar/position instead of pure time-based placement.")

    # User control.
    p.add_argument("--control-time", type=float, required=True)
    p.add_argument("--control-type", type=str, default="Dynamic")
    p.add_argument("--control-value", type=str, default="f")
    p.add_argument("--control-value-id", type=int, default=-1)
    p.add_argument("--control-duration-id", type=int, default=0)
    p.add_argument("--window-radius", type=float, default=15.0)
    p.add_argument("--time-quant", type=float, default=0.1)
    p.add_argument("--duration-quant", type=float, default=0.1)
    p.add_argument("--max-control-distance-bins", type=int, default=256)
    p.add_argument("--control-bottleneck", type=int, default=128)
    p.add_argument("--control-dropout", type=float, default=0.1)
    p.add_argument("--control-input-only", action="store_true")
    p.add_argument("--control-ratio", type=float, default=1.0)
    p.add_argument("--window-loss-weight", type=float, default=2.0)
    p.add_argument("--no-hard-insert-forced", action="store_true")

    # Preprocessing aligned with training.
    p.add_argument("--max-seconds", type=float, default=60.0)
    p.add_argument("--min-notes", type=int, default=1)
    p.add_argument("--max-notes", type=int, default=768)
    p.add_argument("--interleave-mode", choices=["anticipatory", "chronological"], default="anticipatory")
    p.add_argument("--anticipation-delta", type=float, default=4.0)
    p.add_argument("--chunk-seconds", type=float, default=4.0)
    p.add_argument("--no-summary-tokens", action="store_true")
    p.add_argument("--expr-pitch-proxy", choices=["none", "top_note", "melody_score"], default="top_note")
    p.add_argument("--expr-pitch-onset-window", type=float, default=0.25)
    p.add_argument("--expr-pitch-fallback-window", type=float, default=2.0)

    # Model config.
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--max-chunks", type=int, default=64)
    p.add_argument("--fine-offsets", type=str, default="0,1,2,4,8")
    p.add_argument("--attention-mode", choices=["full", "fine_only", "finecoarse"], default="finecoarse")
    p.add_argument("--summary-mode", choices=["note_only", "causal_all"], default="causal_all")
    p.add_argument("--no-chunk-embedding", action="store_true")
    p.add_argument("--no-cyclic-time-bias", action="store_true")
    p.add_argument("--no-cyclic-pitch-bias", action="store_true")
    p.add_argument("--metric-pos-bins", type=int, default=0)
    p.add_argument("--max-rel-bars", type=int, default=32)
    p.add_argument("--max-rel-octaves", type=int, default=10)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if args.window_radius <= 0:
        raise ValueError("--window-radius must be positive")
    window_radius_bins = int(round(float(args.window_radius) / float(args.time_quant)))

    vocab, vocab_sizes, metric_pos_bins, value_to_category, cat_to_id, value_names = load_config(args)
    visual_ids, _ = get_visual_expr_value_ids(vocab, keep_text=bool(args.keep_text))
    if not visual_ids:
        raise ValueError("No visual expression value ids found in vocab.json")
    control_categories = max(64, len(cat_to_id))
    value_to_category = value_to_category.to(device=device, dtype=torch.long)
    control_value_id = resolve_control_value_id(vocab, args.control_type, args.control_value, args.control_value_id)
    control_time_bin = seconds_to_token_bin(float(args.control_time), float(args.time_quant))

    example, input_meta = build_score_only_example(args, vocab, metric_pos_bins, device)
    uncond_model, uncond_load = build_unconditional_model(args, vocab_sizes, metric_pos_bins, device)
    cond_model, cond_load = build_conditional_model(args, vocab_sizes, metric_pos_bins, control_categories, device)

    # Density that scales with the clip length, if requested.
    num_bars = int(example["metric_bar_ids"].max().item()) if example["metric_bar_ids"].numel() else 0
    if float(args.events_per_bar) > 0.0:
        auto_k = max(1, int(round(float(args.events_per_bar) * max(1, num_bars))))
        k_uncond = auto_k
        k_cond = auto_k
    else:
        k_uncond = int(args.num_unconditional_events)
        k_cond = int(args.num_conditional_events)

    # Score candidates with unconditional model.
    uncond_all = score_candidates(
        uncond_model,
        example,
        visual_ids,
        value_names,
        time_quant=float(args.time_quant),
        model_name="unconditional",
        control=None,
        candidate_step=int(args.candidate_step),
        candidate_mode=str(args.candidate_mode),
        value_temperature=float(args.value_temperature),
        renorm_visual=bool(args.renorm_visual),
        value_debias=float(args.value_debias),
    )
    uncond_sel = select_events(
        uncond_all,
        top_k=k_uncond,
        min_score=float(args.min_candidate_score),
        min_expr_prob=float(args.min_expr_prob),
        max_events_per_measure=int(args.max_events_per_measure),
        min_gap_bins=int(args.min_gap_bins),
        gap_scope=str(args.gap_scope),
        cap_scope=str(args.cap_scope),
        rank_key="score",
        keep_text=bool(args.keep_text),
    )

    # Conditional model with user control stream.
    x = example["tokens"][:, :-1, :].to(torch.long)
    control = build_user_control_for_x(
        x=x,
        abs_time_bins=example["abs_time_bins"][:, :-1].to(torch.long),
        control_time_bin=control_time_bin,
        control_value_id=control_value_id,
        control_duration_id=int(args.control_duration_id),
        value_to_category=value_to_category,
        window_radius_bins=window_radius_bins,
        max_distance_bins=int(args.max_control_distance_bins),
    )
    # In delta mode the panel is ranked by (conditional - unconditional), so the crude
    # post-hoc window boost is disabled to keep the delta a pure model signal.
    delta_mode = str(args.conditional_select) == "delta"
    cond_boost = 1.0 if delta_mode else float(args.conditional_window_boost)
    cond_all = score_candidates(
        cond_model,
        example,
        visual_ids,
        value_names,
        time_quant=float(args.time_quant),
        model_name="conditional",
        control=control,
        conditional_window_center_bin=control_time_bin,
        conditional_window_radius_bins=window_radius_bins,
        conditional_window_boost=cond_boost,
        candidate_step=int(args.candidate_step),
        candidate_mode=str(args.candidate_mode),
        value_temperature=float(args.value_temperature),
        renorm_visual=bool(args.renorm_visual),
        value_debias=float(args.value_debias),
    )

    # Per-position gain of the control over the unconditional baseline.
    uncond_pos_score = {int(r["source_position"]): float(r.get("score", 0.0)) for r in uncond_all}
    for r in cond_all:
        base = uncond_pos_score.get(int(r.get("source_position", -1)), 0.0)
        d = float(r.get("score", 0.0)) - base
        r["delta_vs_uncond"] = d
        r["select_score"] = d

    if delta_mode:
        cond_pool = [r for r in cond_all if float(r.get("delta_vs_uncond", 0.0)) >= float(args.delta_min)]
        cond_rank_key = "select_score"
    else:
        cond_pool = cond_all
        cond_rank_key = "score"
    cond_sel = select_events(
        cond_pool,
        top_k=k_cond,
        min_score=float(args.min_candidate_score),
        min_expr_prob=float(args.min_expr_prob),
        max_events_per_measure=int(args.max_events_per_measure),
        min_gap_bins=int(args.min_gap_bins),
        gap_scope=str(args.gap_scope),
        cap_scope=str(args.cap_scope),
        rank_key=cond_rank_key,
        keep_text=bool(args.keep_text),
    )
    cond_final = add_forced_event(cond_sel, args, vocab, value_names, control_value_id, example=example)

    # Write intermediate event files.
    write_jsonl(args.out / "unconditional_candidates_all.jsonl", uncond_all)
    write_csv(args.out / "unconditional_candidates_all.csv", uncond_all)
    write_jsonl(args.out / "unconditional_selected_events.jsonl", uncond_sel)
    write_csv(args.out / "unconditional_selected_events.csv", uncond_sel)

    write_jsonl(args.out / "conditional_candidates_all.jsonl", cond_all)
    write_csv(args.out / "conditional_candidates_all.csv", cond_all)
    write_jsonl(args.out / "conditional_selected_events.jsonl", cond_sel)
    write_csv(args.out / "conditional_selected_events.csv", cond_sel)
    write_jsonl(args.out / "conditional_final_events.jsonl", cond_final)
    write_csv(args.out / "conditional_final_events.csv", cond_final)

    # MusicXML overlay-replacement: keep original annotations; replace only same-kind predictions at the same position.
    uncond_xml = args.out / "unconditional_candidate_insert.musicxml"
    cond_xml = args.out / "conditional_candidate_insert.musicxml"
    uncond_summary = annotate_musicxml(
        source_musicxml=args.musicxml_in,
        events_path=args.out / "unconditional_selected_events.jsonl",
        out_musicxml=uncond_xml,
        part_index=int(args.part_index),
        metric_pos_bins=int(metric_pos_bins),
        remove_existing=False,
        replace_same_kind_at_same_position=True,
        same_position_tolerance_divs=int(args.same_position_tolerance_divs),
        keep_text=bool(args.keep_text),
        min_expr_prob=0.0,
        max_events=int(args.max_musicxml_events),
        max_events_per_measure=int(args.max_events_per_measure),
    )
    cond_summary = annotate_musicxml(
        source_musicxml=args.musicxml_in,
        events_path=args.out / "conditional_final_events.jsonl",
        out_musicxml=cond_xml,
        part_index=int(args.part_index),
        metric_pos_bins=int(metric_pos_bins),
        remove_existing=False,
        replace_same_kind_at_same_position=True,
        same_position_tolerance_divs=int(args.same_position_tolerance_divs),
        keep_text=bool(args.keep_text),
        min_expr_prob=0.0,
        max_events=int(args.max_musicxml_events),
        max_events_per_measure=int(args.max_events_per_measure),
    )

    summary = {
        "route": "candidate_scoring_insertion",
        "input_meta": input_meta,
        "visual_expr_value_ids": len(visual_ids),
        "control": {
            "time_sec": args.control_time,
            "time_bin": control_time_bin,
            "type": args.control_type,
            "value": args.control_value,
            "value_id": control_value_id,
            "value_name": value_names[control_value_id] if 0 <= control_value_id < len(value_names) else str(control_value_id),
            "window_radius_bins": window_radius_bins,
        },
        "candidate_counts": {
            "unconditional_all": len(uncond_all),
            "unconditional_selected": len(uncond_sel),
            "conditional_all": len(cond_all),
            "conditional_selected": len(cond_sel),
            "conditional_final": len(cond_final),
        },
        "selection": {
            "num_bars": num_bars,
            "effective_top_k_unconditional": k_uncond,
            "effective_top_k_conditional": k_cond,
            "conditional_select": str(args.conditional_select),
            "value_temperature": float(args.value_temperature),
            "renorm_visual": bool(args.renorm_visual),
            "value_debias": float(args.value_debias),
            "gap_scope": str(args.gap_scope),
            "cap_scope": str(args.cap_scope),
            "conditional_window_boost_used": cond_boost,
            "max_delta_vs_uncond": max((float(r.get("delta_vs_uncond", 0.0)) for r in cond_all), default=0.0),
            "positive_delta_candidates": sum(1 for r in cond_all if float(r.get("delta_vs_uncond", 0.0)) > 0.0),
        },
        "outputs": {
            "unconditional_musicxml": str(uncond_xml),
            "conditional_musicxml": str(cond_xml),
            "unconditional_events": str(args.out / "unconditional_selected_events.jsonl"),
            "conditional_events": str(args.out / "conditional_final_events.jsonl"),
        },
        "unconditional_export_summary": uncond_summary,
        "conditional_export_summary": cond_summary,
        "unconditional_load": uncond_load,
        "conditional_load": cond_load,
        "args": vars(args),
    }
    write_json(args.out / "candidate_scoring_summary.json", summary)
    print(json.dumps(summary["candidate_counts"], ensure_ascii=False, indent=2))
    print("UNCONDITIONAL:", uncond_xml)
    print("CONDITIONAL:  ", cond_xml)
    print("SUMMARY:      ", args.out / "candidate_scoring_summary.json")


if __name__ == "__main__":
    main()
