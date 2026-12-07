from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from typing import Any, Dict, List, Optional, Tuple

from utils.constants import (
    F_TYPE, F_TIME, F_VALUE, F_DURATION, F_VELOCITY, F_INSTRUMENT, N_FIELDS,
    TYPE_PAD, TYPE_BOS, TYPE_SEP, TYPE_EOS, TYPE_NOTE, TYPE_EXPR, TYPE_SUMMARY,
    TYPE_NAMES, VALUE_SPECIAL, VALUE_NOTE_OFFSET, VALUE_EXPR_OFFSET,
    CTRL_PRES_NONE, CTRL_PRES_IN_WINDOW, CTRL_PRES_CENTER,
    CTRL_WIN_NONE, CTRL_WIN_BEFORE, CTRL_WIN_CENTER, CTRL_WIN_AFTER,
)
from models.control_stream import ControlStreamFineCoarseTransformer, build_model
from models.finecoarse import FineCoarseFieldTransformer
from models.layers import build_finecoarse_allow_mask
from utils.checkpoint import (
    copy_matching_state, load_full_checkpoint, load_checkpoint,
    load_pretrained_backbone, save_backbone_checkpoint, save_control_checkpoint,
)
from utils.dataset import FineCoarseDataset, ControlStreamDataset, build_control_stream
from utils.losses import (
    masked_ce, compute_loss, masked_ce_weighted, kl_logits, forward_batch,
    compute_control_loss,
)
from utils.misc import parse_offsets, set_seed
from utils.vocab import extract_value_id_to_category


# ═══ stage: backbone ═════════════════════════════════════════════


@torch.no_grad()
def evaluate_backbone(
    model: nn.Module,
    dataset: FineCoarseDataset,
    batch_size: int,
    device: torch.device,
    max_batches: int = 0,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    total_expr = 0

    correct_type = 0
    correct_time = 0
    correct_value = 0
    correct_duration = 0
    correct_total = 0

    iterator = dataset.iter_batches(batch_size, device)
    total = math.ceil(len(dataset) / batch_size)

    for bi, (tokens, _, chunk_ids, is_summary, metric_bar_ids, metric_pos_ids, pitch_class_ids, octave_ids, has_pitch_ids) in enumerate(tqdm(iterator, total=total, desc="eval")):
        if max_batches and bi >= max_batches:
            break

        loss, _ = compute_loss(model, tokens, chunk_ids, is_summary, metric_bar_ids, metric_pos_ids, pitch_class_ids, octave_ids, has_pitch_ids)
        total_loss += float(loss.detach().cpu())
        total_batches += 1

        x = tokens[:, :-1, :]
        y = tokens[:, 1:, :]
        out = model(
            x, chunk_ids[:, :-1], is_summary[:, :-1],
            metric_bar_ids[:, :-1], metric_pos_ids[:, :-1],
            pitch_class_ids[:, :-1], octave_ids[:, :-1], has_pitch_ids[:, :-1],
        )

        expr_mask = y[:, :, F_TYPE].eq(TYPE_EXPR)
        n_expr = int(expr_mask.sum().detach().cpu())
        if n_expr == 0:
            continue
        total_expr += n_expr

        pred_type = out["type"].argmax(dim=-1)
        pred_time = out["time"].argmax(dim=-1)
        pred_value = out["value"].argmax(dim=-1)
        pred_duration = out["duration"].argmax(dim=-1)

        correct_type += int(pred_type[expr_mask].eq(y[:, :, F_TYPE][expr_mask]).sum().detach().cpu())
        correct_time += int(pred_time[expr_mask].eq(y[:, :, F_TIME][expr_mask]).sum().detach().cpu())
        correct_value += int(pred_value[expr_mask].eq(y[:, :, F_VALUE][expr_mask]).sum().detach().cpu())
        correct_duration += int(pred_duration[expr_mask].eq(y[:, :, F_DURATION][expr_mask]).sum().detach().cpu())

        exact = (
            pred_time.eq(y[:, :, F_TIME])
            & pred_value.eq(y[:, :, F_VALUE])
            & pred_duration.eq(y[:, :, F_DURATION])
        )
        correct_total += int(exact[expr_mask].sum().detach().cpu())

    denom = max(1, total_expr)
    return {
        "loss": total_loss / max(1, total_batches),
        "expr_targets": float(total_expr),
        "type_acc": 100.0 * correct_type / denom,
        "time_acc": 100.0 * correct_time / denom,
        "value_acc": 100.0 * correct_value / denom,
        "duration_acc": 100.0 * correct_duration / denom,
        "total_acc": 100.0 * correct_total / denom,
    }


def main_backbone() -> None:
    parser = argparse.ArgumentParser(description="Train/evaluate Fine-Coarse Anticipatory Expression Tagging model.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=120000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--max-chunks", type=int, default=64)
    parser.add_argument("--fine-offsets", type=str, default="0,1,2,4,8")
    parser.add_argument("--attention-mode", choices=["full", "fine_only", "finecoarse"], default="finecoarse")
    parser.add_argument("--summary-mode", choices=["note_only", "causal_all"], default="note_only")
    parser.add_argument("--no-chunk-embedding", action="store_true")
    parser.add_argument("--no-cyclic-time-bias", action="store_true", help="Disable cyclic relative bar/bar-position attention bias.")
    parser.add_argument("--no-cyclic-pitch-bias", action="store_true", help="Disable cyclic octave/semitone pitch attention bias.")
    parser.add_argument("--metric-pos-bins", type=int, default=0, help="Within-bar cyclic bins. 0 = read from vocab/build_summary or default to 48.")
    parser.add_argument("--max-rel-bars", type=int, default=32, help="Clip relative bar distance to [-max_rel_bars, max_rel_bars].")
    parser.add_argument("--max-rel-octaves", type=int, default=10, help="Clip relative octave distance to [-max_rel_octaves, max_rel_octaves].")
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--eval-batches", type=int, default=0, help="0 = full eval split")
    parser.add_argument("--eval-split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--pretrained-backbone", type=Path, default=None, help="MTR pretraining checkpoint to partially load before fine-coarse fine-tuning.")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    vocab = json.loads((args.data / "vocab.json").read_text(encoding="utf-8"))
    vocab_sizes = {k: int(v) for k, v in vocab["field_vocab_sizes"].items()}
    if vocab_sizes.get("type", 0) <= TYPE_SUMMARY:
        vocab_sizes["type"] = TYPE_SUMMARY + 1

    metric_pos_bins = int(args.metric_pos_bins or vocab.get("metric_pos_bins", 0) or vocab.get("build", {}).get("metric_pos_bins", 0) or 48)

    train_data = None
    if (not args.eval_only) or args.eval_split == "train":
        train_data = FineCoarseDataset(args.data / "train.pt")
    val_data = FineCoarseDataset(args.data / "val.pt")
    test_data = FineCoarseDataset(args.data / "test.pt") if args.eval_split == "test" else None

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

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    start_step = 0
    best_total = -1.0

    if args.ckpt is not None:
        ckpt = load_checkpoint(args.ckpt, model, optimizer if args.resume and not args.eval_only else None, device)
        start_step = int(ckpt.get("step", 0)) if args.resume else 0
        best_total = float(ckpt.get("metrics", {}).get("total_acc", -1.0))
        print(f"Loaded checkpoint {args.ckpt} at step {ckpt.get('step', '?')}")
        if args.resume and not args.eval_only:
            for pg in optimizer.param_groups:
                pg["lr"] = args.lr
            print(f"Optimizer lr set to {args.lr}")
    elif args.pretrained_backbone is not None:
        report = load_pretrained_backbone(model, args.pretrained_backbone, device)
        report_path = args.out / "pretrained_load_report.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print("Loaded MTR pretrained backbone into FineCoarse model:")
        print(json.dumps({k: report[k] for k in ["pretrained_path", "loaded_count", "skipped_count", "pretrained_step", "pretrained_task"]}, indent=2, ensure_ascii=False))
        print(f"Full load report saved to {report_path}")

    if args.eval_only:
        eval_data = {"train": train_data, "val": val_data, "test": test_data}[args.eval_split]
        if eval_data is None:
            raise ValueError(f"Failed to load eval split: {args.eval_split}")
        metrics = evaluate_backbone(model, eval_data, args.batch_size, device, max_batches=args.eval_batches)
        metrics["split"] = args.eval_split
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
        return

    if train_data is None:
        raise ValueError("train_data is None")

    print(f"Train examples: {len(train_data):,}")
    print(f"Val examples:   {len(val_data):,}")
    print(f"Parameters:     {sum(p.numel() for p in model.parameters()):,}")
    print(f"Attention mode: {args.attention_mode}")
    print(f"Summary mode:   {args.summary_mode}")
    print(f"Fine offsets:   {parse_offsets(args.fine_offsets)}")
    print(f"Cyclic time:    {not args.no_cyclic_time_bias}")
    print(f"Cyclic pitch:   {not args.no_cyclic_pitch_bias}")
    print(f"Metric pos bins:{metric_pos_bins}")
    print(f"Max rel bars:   {args.max_rel_bars}")
    print(f"Max rel octaves:{args.max_rel_octaves}")

    log_path = args.out / "train_log.jsonl"
    t0 = time.time()

    for step in range(start_step + 1, args.steps + 1):
        model.train()
        tokens, _, chunk_ids, is_summary, metric_bar_ids, metric_pos_ids, pitch_class_ids, octave_ids, has_pitch_ids = train_data.sample_batch(args.batch_size, device)
        optimizer.zero_grad(set_to_none=True)

        loss, stats = compute_loss(model, tokens, chunk_ids, is_summary, metric_bar_ids, metric_pos_ids, pitch_class_ids, octave_ids, has_pitch_ids)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 50 == 0 or step == 1:
            msg = {"step": step, "time_sec": time.time() - t0, **stats}
            print(json.dumps(msg, ensure_ascii=False))
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(msg, ensure_ascii=False) + "\n")

        if step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate_backbone(model, val_data, args.batch_size, device, max_batches=args.eval_batches)
            metrics["step"] = step
            print("VAL", json.dumps(metrics, indent=2, ensure_ascii=False))
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"val": metrics}, ensure_ascii=False) + "\n")

            if metrics["total_acc"] > best_total:
                best_total = metrics["total_acc"]
                save_backbone_checkpoint(args.out / "best.pt", model, optimizer, step, metrics, args, vocab)

        if step % args.save_every == 0 or step == args.steps:
            save_backbone_checkpoint(args.out / f"step_{step}.pt", model, optimizer, step, {}, args, vocab)
            save_backbone_checkpoint(args.out / "last.pt", model, optimizer, step, {}, args, vocab)


# ═══ stage: control ══════════════════════════════════════════════


@torch.no_grad()
def evaluate_control(
    model: nn.Module,
    dataset: ControlStreamDataset,
    batch_size: int,
    device: torch.device,
    value_to_category: torch.Tensor,
    args: argparse.Namespace,
    force_mode: str = "control",
    max_batches: int = 0,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    total_expr = 0
    total_window_expr = 0
    total_controlled = 0

    corr_type = corr_time = corr_value = corr_duration = corr_total = 0
    wcorr_type = wcorr_time = wcorr_value = wcorr_duration = wcorr_total = 0
    forced_conflicts = 0
    controlled_examples = 0

    iterator = dataset.iter_batches(batch_size, device)
    total = math.ceil(len(dataset) / batch_size)
    for bi, batch in enumerate(tqdm(iterator, total=total, desc=f"eval-{force_mode}")):
        if max_batches and bi >= max_batches:
            break

        loss, _ = compute_control_loss(model, batch, value_to_category, args, old_model=None, force_mode=force_mode)
        total_loss += float(loss.detach().cpu())
        total_batches += 1

        out, ctrl_full, info_full, _ = forward_batch(model, batch, value_to_category, args, force_mode=force_mode)
        y = batch["tokens"][:, 1:, :]
        y_window = info_full["window_mask_full"][:, 1:]
        ctrl_ex = info_full["controlled"][:, None].expand_as(y_window)

        expr_mask = y[:, :, F_TYPE].eq(TYPE_EXPR)
        window_expr = expr_mask & y_window & ctrl_ex
        n_expr = int(expr_mask.sum().detach().cpu())
        n_wexpr = int(window_expr.sum().detach().cpu())
        total_expr += n_expr
        total_window_expr += n_wexpr
        total_controlled += int(info_full["controlled"].sum().detach().cpu())

        pred_type = out["type"].argmax(dim=-1)
        pred_time = out["time"].argmax(dim=-1)
        pred_value = out["value"].argmax(dim=-1)
        pred_duration = out["duration"].argmax(dim=-1)

        if n_expr:
            corr_type += int(pred_type[expr_mask].eq(y[:, :, F_TYPE][expr_mask]).sum().detach().cpu())
            corr_time += int(pred_time[expr_mask].eq(y[:, :, F_TIME][expr_mask]).sum().detach().cpu())
            corr_value += int(pred_value[expr_mask].eq(y[:, :, F_VALUE][expr_mask]).sum().detach().cpu())
            corr_duration += int(pred_duration[expr_mask].eq(y[:, :, F_DURATION][expr_mask]).sum().detach().cpu())
            exact = pred_time.eq(y[:, :, F_TIME]) & pred_value.eq(y[:, :, F_VALUE]) & pred_duration.eq(y[:, :, F_DURATION])
            corr_total += int(exact[expr_mask].sum().detach().cpu())

        if n_wexpr:
            wcorr_type += int(pred_type[window_expr].eq(y[:, :, F_TYPE][window_expr]).sum().detach().cpu())
            wcorr_time += int(pred_time[window_expr].eq(y[:, :, F_TIME][window_expr]).sum().detach().cpu())
            wcorr_value += int(pred_value[window_expr].eq(y[:, :, F_VALUE][window_expr]).sum().detach().cpu())
            wcorr_duration += int(pred_duration[window_expr].eq(y[:, :, F_DURATION][window_expr]).sum().detach().cpu())
            wexact = pred_time.eq(y[:, :, F_TIME]) & pred_value.eq(y[:, :, F_VALUE]) & pred_duration.eq(y[:, :, F_DURATION])
            wcorr_total += int(wexact[window_expr].sum().detach().cpu())

        # Teacher-forcing conflict proxy: predicted different value with same category near the forced expression.
        B = y.shape[0]
        for b in range(B):
            if not bool(info_full["controlled"][b].item()):
                continue
            controlled_examples += 1
            f_val = int(info_full["forced_value"][b].item())
            f_cat = int(value_to_category[f_val].item()) if 0 <= f_val < value_to_category.numel() else 0
            if f_cat == 0:
                continue
            m = window_expr[b]
            if not bool(m.any().item()):
                continue
            pv = pred_value[b][m]
            cats = value_to_category.to(pv.device)[pv.clamp(min=0, max=value_to_category.numel() - 1)]
            conflict = (cats == f_cat) & (pv != f_val)
            if bool(conflict.any().item()):
                forced_conflicts += 1

    def pct(num: int, den: int) -> float:
        return 100.0 * float(num) / max(1, int(den))

    return {
        "loss": total_loss / max(1, total_batches),
        "expr_targets": float(total_expr),
        "window_expr_targets": float(total_window_expr),
        "controlled_examples": float(total_controlled),
        "type_acc": pct(corr_type, total_expr),
        "time_acc": pct(corr_time, total_expr),
        "value_acc": pct(corr_value, total_expr),
        "duration_acc": pct(corr_duration, total_expr),
        "total_acc": pct(corr_total, total_expr),
        "window_type_acc": pct(wcorr_type, total_window_expr),
        "window_time_acc": pct(wcorr_time, total_window_expr),
        "window_value_acc": pct(wcorr_value, total_window_expr),
        "window_duration_acc": pct(wcorr_duration, total_window_expr),
        "window_total_acc": pct(wcorr_total, total_window_expr),
        "forced_conflict_rate": pct(forced_conflicts, max(1, controlled_examples)),
        "forced_preservation_rate": 100.0,
    }


def configure_trainable(model: ControlStreamFineCoarseTransformer, freeze_mode: str, unfreeze_last_layers: int = 2) -> Dict[str, int]:
    for _, p in model.named_parameters():
        p.requires_grad = False

    def enable_if(prefix_or_substr: str):
        for n, p in model.named_parameters():
            if n.startswith(prefix_or_substr) or prefix_or_substr in n:
                p.requires_grad = True

    # Always train control branch.
    for n, p in model.named_parameters():
        if n.startswith("control_") or "control_layer_adapters" in n or "control_input_adapter" in n:
            p.requires_grad = True

    if freeze_mode == "control_only":
        pass
    elif freeze_mode == "unfreeze_last":
        n_layers = len(model.blocks)
        start = max(0, n_layers - int(unfreeze_last_layers))
        for li in range(start, n_layers):
            for n, p in model.named_parameters():
                if n.startswith(f"blocks.{li}."):
                    p.requires_grad = True
        for n, p in model.named_parameters():
            if n.startswith("norm.") or n.startswith("heads."):
                p.requires_grad = True
    elif freeze_mode == "all":
        for _, p in model.named_parameters():
            p.requires_grad = True
    else:
        raise ValueError(f"Unsupported freeze_mode: {freeze_mode}")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable": trainable, "total": total}


def build_optimizer(model: ControlStreamFineCoarseTransformer, args: argparse.Namespace) -> torch.optim.Optimizer:
    control_params = []
    backbone_params = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("control_") or "control_layer_adapters" in n or "control_input_adapter" in n:
            control_params.append(p)
        else:
            backbone_params.append(p)
    groups = []
    if control_params:
        groups.append({"params": control_params, "lr": args.lr})
    if backbone_params:
        groups.append({"params": backbone_params, "lr": args.backbone_lr})
    if not groups:
        raise ValueError("No trainable parameters")
    return torch.optim.AdamW(groups, weight_decay=args.weight_decay)


def main_control() -> None:
    parser = argparse.ArgumentParser(description="Train/evaluate Time-Aligned Factorized Control Stream on top-note CirRel model.")
    parser.add_argument("--data", type=Path, required=True, help="Original top-note CirRel data directory.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--unconditional-ckpt", type=Path, default=None, help="top-note CirRel unconditional best.pt / last.pt for initialization.")
    parser.add_argument("--ckpt", type=Path, default=None, help="Control-stream checkpoint to load.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--eval-split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--eval-batches", type=int, default=0)
    parser.add_argument("--eval-force-mode", choices=["none", "control", "mixed"], default="control")

    parser.add_argument("--steps", type=int, default=60000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4, help="LR for control branch.")
    parser.add_argument("--backbone-lr", type=float, default=2e-5, help="LR for unfrozen backbone params.")
    parser.add_argument("--weight-decay", type=float, default=0.01)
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

    parser.add_argument("--freeze-mode", choices=["control_only", "unfreeze_last", "all"], default="control_only")
    parser.add_argument("--unfreeze-last-layers", type=int, default=2)
    parser.add_argument("--control-ratio", type=float, default=0.5)
    parser.add_argument("--window-radius", type=float, default=15.0, help="Seconds; converted to bins by --time-quant.")
    parser.add_argument("--time-quant", type=float, default=0.1)
    parser.add_argument("--window-radius-bins", type=int, default=0, help="Overrides --window-radius if >0.")
    parser.add_argument("--max-control-distance-bins", type=int, default=256)
    parser.add_argument("--control-bottleneck", type=int, default=128)
    parser.add_argument("--control-dropout", type=float, default=0.1)
    parser.add_argument("--control-input-only", action="store_true", help="Inject control only at input instead of every layer.")
    parser.add_argument("--control-design", choices=["factorized", "flat_local", "global_token"], default="factorized",
                        help="Control-signal design for ablation. factorized=proposed full stream; "
                             "flat_local=single value(+presence) embedding over the same window (no factors); "
                             "global_token=single value embedding broadcast to all positions (no locality).")
    parser.add_argument("--window-loss-weight", type=float, default=2.0)
    parser.add_argument("--window-loss-decay", choices=["hard", "exp"], default="hard",
                        help="hard: original uniform window weighting; exp: distance-decayed window weighting.")
    parser.add_argument("--window-decay-sigma", type=float, default=0.0,
                        help="Seconds for exponential distance-decay window loss. If <=0, uses half of --window-radius.")
    parser.add_argument("--window-decay-sigma-bins", type=int, default=0,
                        help="Overrides --window-decay-sigma if >0.")
    parser.add_argument("--distill-none-lambda", type=float, default=0.0)
    parser.add_argument("--distill-outside-lambda", type=float, default=0.0)
    parser.add_argument("--distill-temperature", type=float, default=1.0)

    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.window_radius_bins <= 0:
        args.window_radius_bins = int(round(float(args.window_radius) / float(args.time_quant)))
    if args.window_decay_sigma_bins <= 0:
        if float(args.window_decay_sigma) > 0:
            args.window_decay_sigma_bins = int(round(float(args.window_decay_sigma) / float(args.time_quant)))
        else:
            args.window_decay_sigma_bins = max(1, int(round(float(args.window_radius_bins) / 2.0)))

    vocab = json.loads((args.data / "vocab.json").read_text(encoding="utf-8"))
    vocab_sizes = {k: int(v) for k, v in vocab["field_vocab_sizes"].items()}
    if vocab_sizes.get("type", 0) <= TYPE_SUMMARY:
        vocab_sizes["type"] = TYPE_SUMMARY + 1
    metric_pos_bins = int(args.metric_pos_bins or vocab.get("metric_pos_bins", 0) or vocab.get("build", {}).get("metric_pos_bins", 0) or 48)
    value_to_category, cat_to_id = extract_value_id_to_category(vocab)
    control_categories = max(64, len(cat_to_id))
    value_to_category = value_to_category.clamp(min=0, max=control_categories - 1)

    train_data = None
    if (not args.eval_only) or args.eval_split == "train":
        train_data = ControlStreamDataset(args.data / "train.pt")
    val_data = ControlStreamDataset(args.data / "val.pt")
    test_data = ControlStreamDataset(args.data / "test.pt") if args.eval_split == "test" else None

    model = build_model(args, vocab_sizes, metric_pos_bins, control_categories).to(device)

    if args.ckpt is not None:
        # Optimizer is built after freezing mode is configured. Load model first only.
        ckpt_raw = torch.load(args.ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt_raw["model"], strict=True)
        print(f"Loaded control-stream checkpoint model: {args.ckpt} step={ckpt_raw.get('step', '?')}")
    elif args.unconditional_ckpt is not None:
        report = copy_matching_state(model, args.unconditional_ckpt, device)
        (args.out / "unconditional_load_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print("Loaded unconditional backbone:")
        print(json.dumps({k: report[k] for k in ["ckpt_path", "loaded_count", "skipped_count", "source_step"]}, indent=2, ensure_ascii=False))
    else:
        print("WARNING: no --unconditional-ckpt or --ckpt provided; training from scratch is not recommended.")

    trainable_info = configure_trainable(model, args.freeze_mode, args.unfreeze_last_layers)
    optimizer = build_optimizer(model, args)

    start_step = 0
    best_window_total = -1.0
    if args.ckpt is not None and args.resume and not args.eval_only:
        ckpt = load_full_checkpoint(args.ckpt, model, optimizer, device)
        start_step = int(ckpt.get("step", 0))
        best_window_total = float(ckpt.get("metrics", {}).get("window_total_acc", -1.0))
        # Reset LR according to current args.
        for group in optimizer.param_groups:
            if len(group.get("params", [])):
                # Do not try to infer group type; build_optimizer already put control first.
                pass
        print(f"Resumed optimizer from {args.ckpt} at step {start_step}")

    old_model = None
    if (args.distill_none_lambda > 0 or args.distill_outside_lambda > 0):
        if args.unconditional_ckpt is None:
            raise ValueError("Distillation requires --unconditional-ckpt")
        old_model = FineCoarseFieldTransformer(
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
        copy_matching_state(old_model, args.unconditional_ckpt, device)
        old_model.eval()
        for p in old_model.parameters():
            p.requires_grad = False
        print("Loaded frozen old unconditional model for distillation.")

    print(json.dumps({
        "train_examples": len(train_data) if train_data is not None else None,
        "val_examples": len(val_data),
        "parameters_total": trainable_info["total"],
        "parameters_trainable": trainable_info["trainable"],
        "freeze_mode": args.freeze_mode,
        "control_ratio": args.control_ratio,
        "window_radius_bins": args.window_radius_bins,
        "window_loss_weight": args.window_loss_weight,
        "window_loss_decay": args.window_loss_decay,
        "window_decay_sigma_bins": args.window_decay_sigma_bins,
        "metric_pos_bins": metric_pos_bins,
        "control_categories": control_categories,
    }, indent=2, ensure_ascii=False))

    if args.eval_only:
        eval_data = {"train": train_data, "val": val_data, "test": test_data}[args.eval_split]
        if eval_data is None:
            raise ValueError(f"Failed to load eval split {args.eval_split}")
        metrics = evaluate_control(model, eval_data, args.batch_size, device, value_to_category, args, force_mode=args.eval_force_mode, max_batches=args.eval_batches)
        metrics["split"] = args.eval_split
        metrics["force_mode"] = args.eval_force_mode
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
        return

    if train_data is None:
        raise ValueError("train_data is None")

    log_path = args.out / "train_log.jsonl"
    t0 = time.time()
    for step in range(start_step + 1, args.steps + 1):
        model.train()
        batch = train_data.sample_batch(args.batch_size, device)
        optimizer.zero_grad(set_to_none=True)
        loss, stats = compute_control_loss(model, batch, value_to_category, args, old_model=old_model, force_mode="mixed")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()

        if step % 50 == 0 or step == 1:
            msg = {"step": step, "time_sec": time.time() - t0, **stats}
            print(json.dumps(msg, ensure_ascii=False))
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(msg, ensure_ascii=False) + "\n")

        if step % args.eval_every == 0 or step == args.steps:
            metrics_ctrl = evaluate_control(model, val_data, args.batch_size, device, value_to_category, args, force_mode="control", max_batches=args.eval_batches)
            metrics_none = evaluate_control(model, val_data, args.batch_size, device, value_to_category, args, force_mode="none", max_batches=args.eval_batches)
            metrics = {"step": step, "control": metrics_ctrl, "none": metrics_none}
            print("VAL", json.dumps(metrics, indent=2, ensure_ascii=False))
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"val": metrics}, ensure_ascii=False) + "\n")

            score = float(metrics_ctrl.get("window_total_acc", -1.0))
            if score > best_window_total:
                best_window_total = score
                save_control_checkpoint(args.out / "best.pt", model, optimizer, step, metrics_ctrl, args, vocab, cat_to_id)

        if step % args.save_every == 0 or step == args.steps:
            save_control_checkpoint(args.out / f"step_{step}.pt", model, optimizer, step, {}, args, vocab, cat_to_id)
            save_control_checkpoint(args.out / "last.pt", model, optimizer, step, {}, args, vocab, cat_to_id)


# ═══ dispatch ════════════════════════════════════════════════════

def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--stage":
        stage = sys.argv[2] if len(sys.argv) > 2 else ""
        del sys.argv[1:3]
        if stage == "backbone":
            return main_backbone()
        if stage == "control":
            return main_control()
        if stage in ("control_decay", "control-decay"):
            if not any(a.startswith("--window-loss-decay") for a in sys.argv):
                sys.argv += ["--window-loss-decay", "exp"]
            return main_control()
        raise SystemExit(f"unknown --stage {stage!r}; expected 'backbone' or 'control'")
    raise SystemExit("usage: train.py --stage {backbone,control} [options ...]")


if __name__ == "__main__":
    main()
