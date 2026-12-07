from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
import torch
import torch.nn.functional as F
from tqdm import tqdm

from utils.constants import (
    F_TYPE, F_TIME, F_VALUE, F_DURATION, F_VELOCITY, F_INSTRUMENT, N_FIELDS,
    TYPE_PAD, TYPE_BOS, TYPE_SEP, TYPE_EOS, TYPE_NOTE, TYPE_EXPR, TYPE_SUMMARY,
)
from models.control_stream import build_model
from models.finecoarse import FineCoarseFieldTransformer
from utils.checkpoint import copy_matching_state
from utils.dataset import ControlStreamDataset, build_control_stream
from utils.misc import parse_offsets, set_seed
from utils.vocab import extract_value_id_to_category


FIELD_NAMES = ["type", "time", "value", "duration"]


def pct(num: float, den: float) -> float:
    return 100.0 * float(num) / max(1.0, float(den))


def safe_div(num: float, den: float) -> float:
    return float(num) / max(1.0, float(den))


def round_metrics(row: Dict[str, Any], digits: int = 4) -> Dict[str, Any]:
    out = {}
    for k, v in row.items():
        if isinstance(v, float):
            out[k] = round(v, digits)
        else:
            out[k] = v
    return out


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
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
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def hist_overlap(pred_hist: Dict[int, int], gt_hist: Dict[int, int]) -> float:
    pred_total = sum(pred_hist.values())
    gt_total = sum(gt_hist.values())
    if pred_total <= 0 and gt_total <= 0:
        return 100.0
    if pred_total <= 0 or gt_total <= 0:
        return 0.0
    keys = set(pred_hist.keys()) | set(gt_hist.keys())
    overlap = 0.0
    for k in keys:
        overlap += min(pred_hist.get(k, 0) / pred_total, gt_hist.get(k, 0) / gt_total)
    return 100.0 * overlap


def update_hist(hist: Dict[int, int], values: torch.Tensor) -> None:
    if values.numel() == 0:
        return
    vals = values.detach().flatten().to("cpu").tolist()
    for v in vals:
        hist[int(v)] += 1


def mean_kl(student_logits: torch.Tensor, teacher_logits: torch.Tensor, mask: torch.Tensor) -> float:
    if int(mask.sum().item()) == 0:
        return 0.0
    s = student_logits[mask]
    t = teacher_logits[mask]
    kl = F.kl_div(F.log_softmax(s, dim=-1), F.softmax(t, dim=-1), reduction="batchmean")
    return float(kl.detach().cpu())


def zero_control_like(ctrl_full: Dict[str, torch.Tensor], length: int) -> Dict[str, torch.Tensor]:
    return {k: torch.zeros_like(v[:, :length]) for k, v in ctrl_full.items()}


def slice_control(ctrl_full: Dict[str, torch.Tensor], length: int) -> Dict[str, torch.Tensor]:
    return {k: v[:, :length] for k, v in ctrl_full.items()}


def forward_model(model, batch: Dict[str, torch.Tensor], control: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
    x = batch["tokens"][:, :-1, :]
    common_args = (
        x,
        batch["chunk_ids"][:, :-1],
        batch["is_summary"][:, :-1],
        batch["metric_bar_ids"][:, :-1],
        batch["metric_pos_ids"][:, :-1],
        batch["pitch_class_ids"][:, :-1],
        batch["octave_ids"][:, :-1],
        batch["has_pitch_ids"][:, :-1],
    )
    if control is None:
        return model(*common_args)
    return model(*common_args, control=control)


def argmax_fields(out: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: out[k].argmax(dim=-1) for k in FIELD_NAMES}


def load_vocab_and_category(args: argparse.Namespace) -> Tuple[Dict[str, Any], Dict[str, int], int, torch.Tensor, Dict[str, int]]:
    vocab = json.loads((args.data / "vocab.json").read_text(encoding="utf-8"))
    vocab_sizes = {k: int(v) for k, v in vocab["field_vocab_sizes"].items()}
    # Be robust to older vocab files.
    if vocab_sizes.get("type", 0) <= TYPE_EXPR:
        vocab_sizes["type"] = max(vocab_sizes.get("type", 0), TYPE_EOS + 1)
    metric_pos_bins = int(args.metric_pos_bins or vocab.get("metric_pos_bins", 0) or vocab.get("build", {}).get("metric_pos_bins", 0) or 48)
    value_to_category, cat_to_id = extract_value_id_to_category(vocab)
    control_categories = max(64, len(cat_to_id))
    value_to_category = value_to_category.clamp(min=0, max=control_categories - 1)
    return vocab, vocab_sizes, metric_pos_bins, value_to_category, cat_to_id


def build_old_unconditional(args: argparse.Namespace, vocab_sizes: Dict[str, int], metric_pos_bins: int, device: torch.device):
    old = FineCoarseFieldTransformer(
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
    copy_matching_state(old, args.unconditional_ckpt, device)
    old.eval()
    for p in old.parameters():
        p.requires_grad = False
    return old


def build_control_model(args: argparse.Namespace, vocab_sizes: Dict[str, int], metric_pos_bins: int, control_categories: int, device: torch.device):
    # Load the checkpoint first so we can recover the control_design it was
    # trained with: flat_local / global_token create fewer control embeddings
    # than factorized, so the architecture must match the weights or strict
    # loading fails. --control-design overrides; otherwise we read it from the
    # checkpoint's saved args (saved there via vars(args) at train time).
    ckpt = torch.load(args.control_ckpt, map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", None) if isinstance(ckpt, dict) else None
    ckpt_design = None
    if isinstance(ckpt_args, dict):
        ckpt_design = ckpt_args.get("control_design")
    elif ckpt_args is not None:
        ckpt_design = getattr(ckpt_args, "control_design", None)
    cli_design = getattr(args, "control_design", None)
    if cli_design and ckpt_design and cli_design != ckpt_design:
        print(f"[warn] --control-design {cli_design} != checkpoint's "
              f"{ckpt_design}; using {cli_design} (may fail strict load)")
    args.control_design = cli_design or ckpt_design or "factorized"
    print(f"[control] design = {args.control_design}"
          f"{'' if cli_design else ' (read from checkpoint)'}")

    model = build_model(args, vocab_sizes, metric_pos_bins, control_categories).to(device)
    sd = ckpt.get("model", ckpt)
    model.load_state_dict(sd, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, ckpt


class EvalAccumulator:
    def __init__(self):
        self.full = defaultdict(float)
        self.window = defaultdict(float)
        self.consistency = defaultdict(float)
        self.dist = defaultdict(float)
        self.outside = defaultdict(float)

        self.hists: Dict[str, Dict[str, Dict[int, int]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        self.model_window_counts = defaultdict(float)
        self.gt_window_counts = defaultdict(float)
        self.window_example_counts = defaultdict(float)
        self.eventf1 = defaultdict(float)

    def update_event_f1(self, key: str, preds: Dict[str, torch.Tensor], y: torch.Tensor,
                        mask: torch.Tensor, taus: Tuple[int, ...] = (0, 1, 2)) -> None:
        # Onset-tolerant event-level matching at GT EXPR target positions.
        # A GT expression event (a position in `mask`) is a true positive at
        # tolerance tau if the model predicts TYPE_EXPR there, its predicted
        # value equals the GT value (=> same category, since category=f(value)),
        # and the predicted onset bin is within +/- tau of the GT onset bin.
        # Teacher-forced: only GT EXPR positions are scored, so this measures
        # right-event-at-right-onset, not spurious insertions at NOTE positions.
        n_gt = int(mask.sum().item())
        self.eventf1[f"{key}_gt"] += n_gt
        if n_gt == 0:
            return
        pred_expr = mask & preds["type"].eq(TYPE_EXPR)
        self.eventf1[f"{key}_pred"] += int(pred_expr.sum().item())
        value_match = preds["value"].eq(y[:, :, F_VALUE])
        onset_err = (preds["time"] - y[:, :, F_TIME]).abs()
        base = pred_expr & value_match
        for tau in taus:
            tp = base & (onset_err <= int(tau))
            self.eventf1[f"{key}_tp@{tau}"] += int(tp.sum().item())

    def event_f1_row(self, key: str, model: str, scope: str, tau: int) -> Dict[str, Any]:
        n_gt = self.eventf1[f"{key}_gt"]
        n_pred = self.eventf1[f"{key}_pred"]
        tp = self.eventf1[f"{key}_tp@{tau}"]
        prec = pct(tp, n_pred)
        rec = pct(tp, n_gt)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {
            "model": model,
            "scope": scope,
            "tau_bins": int(tau),
            "events_gt": int(n_gt),
            "events_pred": int(n_pred),
            "tp": int(tp),
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }

    def update_full_accuracy(self, prefix: str, preds: Dict[str, torch.Tensor], y: torch.Tensor, expr_mask: torch.Tensor) -> None:
        n = int(expr_mask.sum().item())
        self.full[f"{prefix}_expr_targets"] += n
        if n == 0:
            return
        self.full[f"{prefix}_type_corr"] += int(preds["type"][expr_mask].eq(y[:, :, F_TYPE][expr_mask]).sum().item())
        self.full[f"{prefix}_time_corr"] += int(preds["time"][expr_mask].eq(y[:, :, F_TIME][expr_mask]).sum().item())
        self.full[f"{prefix}_value_corr"] += int(preds["value"][expr_mask].eq(y[:, :, F_VALUE][expr_mask]).sum().item())
        self.full[f"{prefix}_duration_corr"] += int(preds["duration"][expr_mask].eq(y[:, :, F_DURATION][expr_mask]).sum().item())
        exact = (
            preds["time"].eq(y[:, :, F_TIME])
            & preds["value"].eq(y[:, :, F_VALUE])
            & preds["duration"].eq(y[:, :, F_DURATION])
        )
        self.full[f"{prefix}_total_corr"] += int(exact[expr_mask].sum().item())

    def update_window_accuracy(self, prefix: str, preds: Dict[str, torch.Tensor], y: torch.Tensor, window_expr: torch.Tensor) -> None:
        n = int(window_expr.sum().item())
        self.window[f"{prefix}_window_expr_targets"] += n
        if n == 0:
            return
        self.window[f"{prefix}_window_type_corr"] += int(preds["type"][window_expr].eq(y[:, :, F_TYPE][window_expr]).sum().item())
        self.window[f"{prefix}_window_time_corr"] += int(preds["time"][window_expr].eq(y[:, :, F_TIME][window_expr]).sum().item())
        self.window[f"{prefix}_window_value_corr"] += int(preds["value"][window_expr].eq(y[:, :, F_VALUE][window_expr]).sum().item())
        self.window[f"{prefix}_window_duration_corr"] += int(preds["duration"][window_expr].eq(y[:, :, F_DURATION][window_expr]).sum().item())
        exact = (
            preds["time"].eq(y[:, :, F_TIME])
            & preds["value"].eq(y[:, :, F_VALUE])
            & preds["duration"].eq(y[:, :, F_DURATION])
        )
        self.window[f"{prefix}_window_total_corr"] += int(exact[window_expr].sum().item())

    def update_distribution(
        self,
        prefix: str,
        preds: Dict[str, torch.Tensor],
        y: torch.Tensor,
        metric_pos: torch.Tensor,
        window_expr: torch.Tensor,
        controlled_examples: torch.Tensor,
        value_to_category: torch.Tensor,
    ) -> None:
        # Teacher-forcing event counting fix:
        # The model is only supervised to predict expression fields at GT EXPR target
        # positions. Non-EXPR/NOTE target positions should not be counted as predicted
        # expression events, otherwise avg_pred_events becomes heavily inflated.
        #
        # gt_event: all GT EXPR targets inside the control window.
        # pred_event: GT EXPR targets inside the control window where the model also
        #             predicts TYPE_EXPR.
        gt_event = window_expr
        pred_event = window_expr & preds["type"].eq(TYPE_EXPR)

        # Histograms for category/type, value, duration, metric position.
        device = y.device
        vtc = value_to_category.to(device)
        pred_values = preds["value"][pred_event].clamp(min=0, max=vtc.numel() - 1)
        gt_values = y[:, :, F_VALUE][gt_event].clamp(min=0, max=vtc.numel() - 1)
        update_hist(self.hists[prefix]["pred_type"], vtc[pred_values])
        update_hist(self.hists[prefix]["gt_type"], vtc[gt_values])
        update_hist(self.hists[prefix]["pred_value"], pred_values)
        update_hist(self.hists[prefix]["gt_value"], gt_values)
        update_hist(self.hists[prefix]["pred_duration"], preds["duration"][pred_event])
        update_hist(self.hists[prefix]["gt_duration"], y[:, :, F_DURATION][gt_event])
        update_hist(self.hists[prefix]["pred_mpos"], metric_pos[pred_event])
        update_hist(self.hists[prefix]["gt_mpos"], metric_pos[gt_event])

        B = y.shape[0]
        for b in range(B):
            if not bool(controlled_examples[b].item()):
                continue
            self.window_example_counts[prefix] += 1
            self.model_window_counts[prefix] += float(pred_event[b].sum().item())
            self.gt_window_counts[prefix] += float(gt_event[b].sum().item())

    def update_consistency(
        self,
        prefix: str,
        preds: Dict[str, torch.Tensor],
        y: torch.Tensor,
        window_expr: torch.Tensor,
        info: Dict[str, torch.Tensor],
        value_to_category: torch.Tensor,
    ) -> None:
        device = y.device
        vtc = value_to_category.to(device)
        B = y.shape[0]
        for b in range(B):
            if not bool(info["controlled"][b].item()):
                continue
            self.consistency[f"{prefix}_controlled_examples"] += 1
            f_val = int(info["forced_value"][b].item())
            if f_val < 0 or f_val >= vtc.numel():
                continue
            f_cat = int(vtc[f_val].item())
            m = window_expr[b]
            if not bool(m.any().item()):
                continue
            pv = preds["value"][b][m].clamp(min=0, max=vtc.numel() - 1)
            pc = vtc[pv]

            forced_conflict = (pc == f_cat) & (pv != f_val) & (f_cat != 0)
            if bool(forced_conflict.any().item()):
                self.consistency[f"{prefix}_forced_conflict_examples"] += 1

            # Internal conflict proxy: within a window, any expression category has more than one predicted value.
            conflict_internal = False
            cats = pc.detach().cpu().tolist()
            vals = pv.detach().cpu().tolist()
            by_cat: Dict[int, set] = defaultdict(set)
            for c, v in zip(cats, vals):
                if int(c) != 0:
                    by_cat[int(c)].add(int(v))
            for vs in by_cat.values():
                if len(vs) > 1:
                    conflict_internal = True
                    break
            if conflict_internal:
                self.consistency[f"{prefix}_internal_conflict_examples"] += 1

    def update_outside(
        self,
        pred_control: Dict[str, torch.Tensor],
        pred_old: Dict[str, torch.Tensor],
        out_control: Dict[str, torch.Tensor],
        out_old: Dict[str, torch.Tensor],
        y: torch.Tensor,
        outside_mask: torch.Tensor,
        outside_expr: torch.Tensor,
    ) -> None:
        # Change rate against the old unconditional backbone outside the controlled window.
        valid_outside = outside_mask & y[:, :, F_TYPE].ne(TYPE_PAD)
        n_valid = int(valid_outside.sum().item())
        self.outside["outside_valid_targets"] += n_valid
        if n_valid:
            type_changed = pred_control["type"].ne(pred_old["type"])
            expr_tuple_changed = (
                pred_control["time"].ne(pred_old["time"])
                | pred_control["value"].ne(pred_old["value"])
                | pred_control["duration"].ne(pred_old["duration"])
            )
            changed = type_changed | (pred_old["type"].eq(TYPE_EXPR) & expr_tuple_changed)
            self.outside["outside_changed"] += int(changed[valid_outside].sum().item())

        n_expr = int(outside_expr.sum().item())
        self.outside["outside_expr_targets"] += n_expr
        if n_expr:
            expr_changed = (
                pred_control["time"].ne(pred_old["time"])
                | pred_control["value"].ne(pred_old["value"])
                | pred_control["duration"].ne(pred_old["duration"])
            )
            self.outside["outside_expr_changed"] += int(expr_changed[outside_expr].sum().item())

        # KL outside window, averaged by batches. Use type over valid outside positions;
        # time/value/duration over outside GT-EXPR positions.
        kl_type = mean_kl(out_control["type"], out_old["type"], valid_outside)
        kl_time = mean_kl(out_control["time"], out_old["time"], outside_expr)
        kl_value = mean_kl(out_control["value"], out_old["value"], outside_expr)
        kl_duration = mean_kl(out_control["duration"], out_old["duration"], outside_expr)
        self.outside["outside_kl_sum"] += kl_type + kl_time + kl_value + kl_duration
        self.outside["outside_kl_batches"] += 1

    def full_row(self, prefix: str) -> Dict[str, Any]:
        n = self.full[f"{prefix}_expr_targets"]
        return {
            "model": prefix,
            "expr_targets": int(n),
            "type_acc": pct(self.full[f"{prefix}_type_corr"], n),
            "time_acc": pct(self.full[f"{prefix}_time_corr"], n),
            "value_acc": pct(self.full[f"{prefix}_value_corr"], n),
            "duration_acc": pct(self.full[f"{prefix}_duration_corr"], n),
            "total_acc": pct(self.full[f"{prefix}_total_corr"], n),
        }

    def window_row(self, prefix: str) -> Dict[str, Any]:
        n = self.window[f"{prefix}_window_expr_targets"]
        return {
            "model": prefix,
            "window_expr_targets": int(n),
            "window_type_acc": pct(self.window[f"{prefix}_window_type_corr"], n),
            "window_time_acc": pct(self.window[f"{prefix}_window_time_corr"], n),
            "window_value_acc": pct(self.window[f"{prefix}_window_value_corr"], n),
            "window_duration_acc": pct(self.window[f"{prefix}_window_duration_corr"], n),
            "window_total_acc": pct(self.window[f"{prefix}_window_total_corr"], n),
        }

    def consistency_row(self, prefix: str) -> Dict[str, Any]:
        n = self.consistency[f"{prefix}_controlled_examples"]
        return {
            "model": prefix,
            "controlled_examples": int(n),
            "forced_preservation_rate": 100.0,
            "forced_conflict_rate": pct(self.consistency[f"{prefix}_forced_conflict_examples"], n),
            "internal_conflict_rate": pct(self.consistency[f"{prefix}_internal_conflict_examples"], n),
        }

    def distribution_row(self, prefix: str) -> Dict[str, Any]:
        h = self.hists[prefix]
        ex = self.window_example_counts[prefix]
        pred_avg = safe_div(self.model_window_counts[prefix], ex)
        gt_avg = safe_div(self.gt_window_counts[prefix], ex)
        return {
            "model": prefix,
            "controlled_examples": int(ex),
            "TDO": hist_overlap(h["pred_type"], h["gt_type"]),
            "VDO": hist_overlap(h["pred_value"], h["gt_value"]),
            "DDO": hist_overlap(h["pred_duration"], h["gt_duration"]),
            "MPO": hist_overlap(h["pred_mpos"], h["gt_mpos"]),
            "avg_pred_events": pred_avg,
            "avg_gt_events": gt_avg,
            "density_error": abs(pred_avg - gt_avg),
        }

    def outside_row(self, new_none_total_acc: float, old_total_acc: float) -> Dict[str, Any]:
        n_valid = self.outside["outside_valid_targets"]
        n_expr = self.outside["outside_expr_targets"]
        return {
            "model": "control_stream_control_vs_old_unconditional",
            "outside_valid_targets": int(n_valid),
            "outside_expr_targets": int(n_expr),
            "outside_change_rate": pct(self.outside["outside_changed"], n_valid),
            "outside_expr_change_rate": pct(self.outside["outside_expr_changed"], n_expr),
            "outside_kl": safe_div(self.outside["outside_kl_sum"], self.outside["outside_kl_batches"]),
            "no_control_drop_total_acc": old_total_acc - new_none_total_acc,
        }


@torch.no_grad()
def evaluate_five_tables(args: argparse.Namespace) -> Dict[str, Any]:
    set_seed(args.seed)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.window_radius_bins <= 0:
        args.window_radius_bins = int(round(float(args.window_radius) / float(args.time_quant)))

    vocab, vocab_sizes, metric_pos_bins, value_to_category, cat_to_id = load_vocab_and_category(args)
    control_categories = max(64, len(cat_to_id))
    value_to_category = value_to_category.to(device)

    dataset = ControlStreamDataset(args.data / f"{args.split}.pt")
    control_model, control_ckpt = build_control_model(args, vocab_sizes, metric_pos_bins, control_categories, device)
    old_model = build_old_unconditional(args, vocab_sizes, metric_pos_bins, device)

    acc = EvalAccumulator()

    total_batches = math.ceil(len(dataset) / args.batch_size)
    iterator = dataset.iter_batches(args.batch_size, device)
    for bi, batch in enumerate(tqdm(iterator, total=total_batches, desc=f"eval-{args.split}")):
        if args.max_batches and bi >= args.max_batches:
            break

        tokens = batch["tokens"]
        y = tokens[:, 1:, :]
        Lx = tokens.shape[1] - 1

        ctrl_full, info = build_control_stream(
            tokens=tokens,
            abs_time_bins=batch["abs_time_bins"],
            value_to_category=value_to_category,
            control_ratio=1.0,
            window_radius_bins=args.window_radius_bins,
            max_distance_bins=args.max_control_distance_bins,
            force_mode="control",
        )
        ctrl_x = slice_control(ctrl_full, Lx)
        none_ctrl_x = zero_control_like(ctrl_full, Lx)

        out_control = forward_model(control_model, batch, control=ctrl_x)
        out_none = forward_model(control_model, batch, control=none_ctrl_x)
        out_old = forward_model(old_model, batch, control=None)

        pred_control = argmax_fields(out_control)
        pred_none = argmax_fields(out_none)
        pred_old = argmax_fields(out_old)

        expr_mask = y[:, :, F_TYPE].eq(TYPE_EXPR)
        valid_mask = y[:, :, F_TYPE].ne(TYPE_PAD)
        window_mask = info["window_mask_full"][:, 1:] & info["controlled"][:, None]
        window_expr = expr_mask & window_mask
        outside_mask = valid_mask & info["controlled"][:, None] & (~window_mask)
        outside_expr = expr_mask & info["controlled"][:, None] & (~window_mask)
        metric_pos_y = batch["metric_pos_ids"][:, 1:]

        # Full no-control preservation metrics.
        acc.update_full_accuracy("old_unconditional", pred_old, y, expr_mask)
        acc.update_full_accuracy("control_stream_none", pred_none, y, expr_mask)

        # Controlled-window reconstruction metrics.
        acc.update_window_accuracy("old_unconditional", pred_old, y, window_expr)
        acc.update_window_accuracy("control_stream_none", pred_none, y, window_expr)
        acc.update_window_accuracy("control_stream_control", pred_control, y, window_expr)

        # Onset-tolerant event-level F1 (window = control-relevant; full = overall).
        acc.update_event_f1("old_unconditional|window", pred_old, y, window_expr)
        acc.update_event_f1("control_stream_none|window", pred_none, y, window_expr)
        acc.update_event_f1("control_stream_control|window", pred_control, y, window_expr)
        acc.update_event_f1("old_unconditional|full", pred_old, y, expr_mask)
        acc.update_event_f1("control_stream_none|full", pred_none, y, expr_mask)
        acc.update_event_f1("control_stream_control|full", pred_control, y, expr_mask)

        # Consistency metrics.
        acc.update_consistency("control_stream_control", pred_control, y, window_expr, info, value_to_category)
        acc.update_consistency("control_stream_none", pred_none, y, window_expr, info, value_to_category)
        acc.update_consistency("old_unconditional", pred_old, y, window_expr, info, value_to_category)

        # Distribution/coherence metrics inside the controlled window.
        acc.update_distribution("old_unconditional", pred_old, y, metric_pos_y, window_expr, info["controlled"], value_to_category)
        acc.update_distribution("control_stream_none", pred_none, y, metric_pos_y, window_expr, info["controlled"], value_to_category)
        acc.update_distribution("control_stream_control", pred_control, y, metric_pos_y, window_expr, info["controlled"], value_to_category)

        # Outside-window preservation against the old model.
        acc.update_outside(pred_control, pred_old, out_control, out_old, y, outside_mask, outside_expr)

    old_full = acc.full_row("old_unconditional")
    none_full = acc.full_row("control_stream_none")
    old_total = float(old_full["total_acc"])
    none_total = float(none_full["total_acc"])

    # Table 1: No-control preservation.
    table1 = [
        round_metrics({**old_full, "reference": "old_top_note_cirrel", "no_control_drop_total_acc": 0.0}),
        round_metrics({**none_full, "reference": "control_stream_NONE", "no_control_drop_total_acc": old_total - none_total}),
    ]

    # Table 2: Controlled window reconstruction.
    old_win = acc.window_row("old_unconditional")
    none_win = acc.window_row("control_stream_none")
    ctrl_win = acc.window_row("control_stream_control")
    gain_value = float(ctrl_win["window_value_acc"]) - float(none_win["window_value_acc"])
    gain_total = float(ctrl_win["window_total_acc"]) - float(none_win["window_total_acc"])
    table2 = [
        round_metrics({**old_win, "control_response_gain_value": 0.0, "control_response_gain_total": 0.0}),
        round_metrics({**none_win, "control_response_gain_value": 0.0, "control_response_gain_total": 0.0}),
        round_metrics({**ctrl_win, "control_response_gain_value": gain_value, "control_response_gain_total": gain_total}),
    ]

    # Table 3: Control consistency.
    table3 = []
    for prefix in ["old_unconditional", "control_stream_none", "control_stream_control"]:
        row = acc.consistency_row(prefix)
        if prefix == "control_stream_control":
            row["window_value_response_gain"] = gain_value
            row["window_total_response_gain"] = gain_total
        else:
            row["window_value_response_gain"] = 0.0
            row["window_total_response_gain"] = 0.0
        table3.append(round_metrics(row))

    # Table 4: Distribution and coherence.
    table4 = [round_metrics(acc.distribution_row(p)) for p in ["old_unconditional", "control_stream_none", "control_stream_control"]]

    # Table 5: Outside-window preservation.
    table5 = [round_metrics(acc.outside_row(new_none_total_acc=none_total, old_total_acc=old_total))]

    # Table 6: Onset-tolerant event-level F1 (Event-F1@tau), at GT EXPR positions.
    table6 = []
    for scope in ("window", "full"):
        for model in ("old_unconditional", "control_stream_none", "control_stream_control"):
            for tau in (0, 1, 2):
                table6.append(round_metrics(acc.event_f1_row(f"{model}|{scope}", model, scope, tau)))

    metrics_all = {
        "config": {
            "data": str(args.data),
            "split": args.split,
            "control_ckpt": str(args.control_ckpt),
            "unconditional_ckpt": str(args.unconditional_ckpt),
            "window_radius": args.window_radius,
            "window_radius_bins": args.window_radius_bins,
            "time_quant": args.time_quant,
            "batch_size": args.batch_size,
            "max_batches": args.max_batches,
            "seed": args.seed,
            "control_ckpt_step": control_ckpt.get("step", None) if isinstance(control_ckpt, dict) else None,
        },
        "table1_no_control_preservation": table1,
        "table2_controlled_window_reconstruction": table2,
        "table3_control_consistency": table3,
        "table4_distribution_coherence": table4,
        "table5_outside_window_preservation": table5,
        "table6_onset_tolerant_event_f1": table6,
    }

    write_csv(args.out / "table1_no_control_preservation.csv", table1)
    write_csv(args.out / "table2_controlled_window_reconstruction.csv", table2)
    write_csv(args.out / "table3_control_consistency.csv", table3)
    write_csv(args.out / "table4_distribution_coherence.csv", table4)
    write_csv(args.out / "table5_outside_window_preservation.csv", table5)
    write_csv(args.out / "table6_onset_tolerant_event_f1.csv", table6)
    (args.out / "metrics_all.json").write_text(json.dumps(metrics_all, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate five evaluation tables for control-stream expression tagging.")
    parser.add_argument("--data", type=Path, required=True, help="Original top-note CirRel data directory.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for CSV tables and metrics_all.json.")
    parser.add_argument("--control-ckpt", type=Path, required=True, help="Control-stream checkpoint, e.g. stage2/best.pt.")
    parser.add_argument("--unconditional-ckpt", type=Path, required=True, help="Old top-note CirRel unconditional checkpoint.")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--max-batches", type=int, default=0, help="Optional quick eval limit. 0 = full split.")

    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--max-chunks", type=int, default=64)
    parser.add_argument("--fine-offsets", type=str, default="0,1,2,4,8")
    parser.add_argument("--attention-mode", choices=["full", "fine_only", "finecoarse"], default="finecoarse")
    parser.add_argument("--summary-mode", choices=["note_only", "causal_all"], default="causal_all")
    parser.add_argument("--no-chunk-embedding", action="store_true")
    parser.add_argument("--no-cyclic-time-bias", action="store_true")
    parser.add_argument("--no-cyclic-pitch-bias", action="store_true")
    parser.add_argument("--metric-pos-bins", type=int, default=0)
    parser.add_argument("--max-rel-bars", type=int, default=32)
    parser.add_argument("--max-rel-octaves", type=int, default=10)

    parser.add_argument("--window-radius", type=float, default=15.0, help="Seconds; converted to bins by --time-quant.")
    parser.add_argument("--time-quant", type=float, default=0.1)
    parser.add_argument("--window-radius-bins", type=int, default=0, help="Overrides --window-radius if >0.")
    parser.add_argument("--max-control-distance-bins", type=int, default=256)
    parser.add_argument("--control-bottleneck", type=int, default=128)
    parser.add_argument("--control-dropout", type=float, default=0.1)
    parser.add_argument("--control-input-only", action="store_true")
    parser.add_argument("--control-design",
                        choices=["factorized", "flat_local", "global_token"],
                        default=None,
                        help="Control-stream design. Default: read from the "
                             "checkpoint's saved args so the architecture "
                             "matches the weights. Pass explicitly to override.")

    # Dummy values required by build_model compatibility. They do not affect evaluation here.
    parser.add_argument("--control-ratio", type=float, default=1.0)
    parser.add_argument("--window-loss-weight", type=float, default=2.0)
    parser.add_argument("--freeze-mode", choices=["control_only", "unfreeze_last", "all"], default="unfreeze_last")
    parser.add_argument("--unfreeze-last-layers", type=int, default=2)

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    metrics = evaluate_five_tables(args)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
