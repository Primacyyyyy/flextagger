from __future__ import annotations

import argparse
import json
import math
import random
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
from utils.dataset import build_control_stream


def masked_ce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask.sum().item() == 0:
        return logits.sum() * 0.0
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        target.reshape(-1),
        reduction="none",
    ).reshape_as(target)
    return loss[mask].mean()


def compute_loss(
    model: nn.Module,
    tokens: torch.Tensor,
    chunk_ids: torch.Tensor,
    is_summary: torch.Tensor,
    metric_bar_ids: torch.Tensor | None = None,
    metric_pos_ids: torch.Tensor | None = None,
    pitch_class_ids: torch.Tensor | None = None,
    octave_ids: torch.Tensor | None = None,
    has_pitch_ids: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    x = tokens[:, :-1, :]
    y = tokens[:, 1:, :]
    x_chunk = chunk_ids[:, :-1]
    x_summary = is_summary[:, :-1]
    x_bar = metric_bar_ids[:, :-1] if metric_bar_ids is not None else None
    x_pos = metric_pos_ids[:, :-1] if metric_pos_ids is not None else None
    x_pc = pitch_class_ids[:, :-1] if pitch_class_ids is not None else None
    x_oct = octave_ids[:, :-1] if octave_ids is not None else None
    x_has = has_pitch_ids[:, :-1] if has_pitch_ids is not None else None

    out = model(x, x_chunk, x_summary, x_bar, x_pos, x_pc, x_oct, x_has)

    expr_mask = y[:, :, F_TYPE].eq(TYPE_EXPR)
    eos_mask = y[:, :, F_TYPE].eq(TYPE_EOS)
    type_mask = expr_mask | eos_mask

    type_loss = masked_ce(out["type"], y[:, :, F_TYPE], type_mask)
    time_loss = masked_ce(out["time"], y[:, :, F_TIME], expr_mask)
    value_loss = masked_ce(out["value"], y[:, :, F_VALUE], expr_mask)
    duration_loss = masked_ce(out["duration"], y[:, :, F_DURATION], expr_mask)

    loss = type_loss + time_loss + value_loss + duration_loss
    stats = {
        "loss": float(loss.detach().cpu()),
        "type_loss": float(type_loss.detach().cpu()),
        "time_loss": float(time_loss.detach().cpu()),
        "value_loss": float(value_loss.detach().cpu()),
        "duration_loss": float(duration_loss.detach().cpu()),
        "expr_targets": int(expr_mask.sum().detach().cpu()),
    }
    return loss, stats


def masked_ce_weighted(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    if mask.sum().item() == 0:
        return logits.sum() * 0.0
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        target.reshape(-1),
        reduction="none",
    ).reshape_as(target)
    if weight is not None:
        w = weight.to(dtype=loss.dtype)
        loss = loss * w
        denom = w[mask].sum().clamp_min(1.0)
        return loss[mask].sum() / denom
    return loss[mask].mean()


def kl_logits(student: torch.Tensor, teacher: torch.Tensor, mask: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    if mask.sum().item() == 0:
        return student.sum() * 0.0
    s = student[mask] / temperature
    t = teacher[mask] / temperature
    loss = F.kl_div(F.log_softmax(s, dim=-1), F.softmax(t, dim=-1), reduction="batchmean")
    return loss * (temperature ** 2)


def forward_batch(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    value_to_category: torch.Tensor,
    args: argparse.Namespace,
    force_mode: str = "mixed",
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    tokens = batch["tokens"]
    ctrl_full, info_full = build_control_stream(
        tokens=tokens,
        abs_time_bins=batch["abs_time_bins"],
        value_to_category=value_to_category,
        control_ratio=args.control_ratio,
        window_radius_bins=args.window_radius_bins,
        max_distance_bins=args.max_control_distance_bins,
        force_mode=force_mode,
    )

    x = tokens[:, :-1, :]
    control_x = {k: v[:, :-1] for k, v in ctrl_full.items()}
    out = model(
        x,
        batch["chunk_ids"][:, :-1],
        batch["is_summary"][:, :-1],
        batch["metric_bar_ids"][:, :-1],
        batch["metric_pos_ids"][:, :-1],
        batch["pitch_class_ids"][:, :-1],
        batch["octave_ids"][:, :-1],
        batch["has_pitch_ids"][:, :-1],
        control=control_x,
    )
    return out, ctrl_full, info_full, control_x


def compute_control_loss(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    value_to_category: torch.Tensor,
    args: argparse.Namespace,
    old_model: Optional[nn.Module] = None,
    force_mode: str = "mixed",
) -> Tuple[torch.Tensor, Dict[str, float]]:
    tokens = batch["tokens"]
    out, ctrl_full, info_full, _ = forward_batch(model, batch, value_to_category, args, force_mode=force_mode)

    y = tokens[:, 1:, :]
    y_window = info_full["window_mask_full"][:, 1:]
    y_controlled = info_full["controlled"][:, None].expand_as(y_window)

    expr_mask = y[:, :, F_TYPE].eq(TYPE_EXPR)
    eos_mask = y[:, :, F_TYPE].eq(TYPE_EOS)
    type_mask = expr_mask | eos_mask
    window_expr = expr_mask & y_window & y_controlled

    # Equivalent to L_full + gamma * L_window, implemented as a weighted CE.
    # By default this uses the original hard-window weighting. When
    # --window-loss-decay exp is enabled, the extra window weight decays with
    # distance to the forced control center:
    #   w_i = 1 + gamma * exp(-|tau_i - tau_c| / sigma) * 1[i in W_c].
    if getattr(args, "window_loss_decay", "hard") == "exp":
        # y is shifted by one position relative to the full token stream, so use
        # abs_time_bins[:, 1:] to compute target-side distances.
        forced_time = info_full["forced_time"][:, None].to(batch["abs_time_bins"].device)
        target_time = batch["abs_time_bins"][:, 1:]
        sigma_bins = float(getattr(args, "window_decay_sigma_bins", 0) or max(1, int(args.window_radius_bins) // 2))
        distance_boost = torch.exp(-(target_time - forced_time).abs().to(torch.float32) / max(1e-6, sigma_bins))
        window_boost = distance_boost * window_expr.to(torch.float32)
    else:
        window_boost = window_expr.to(torch.float32)

    expr_weight = torch.ones_like(y[:, :, F_TYPE], dtype=torch.float32)
    expr_weight = expr_weight + float(args.window_loss_weight) * window_boost
    type_weight = torch.ones_like(expr_weight)
    type_weight = type_weight + float(args.window_loss_weight) * window_boost

    type_loss = masked_ce_weighted(out["type"], y[:, :, F_TYPE], type_mask, type_weight)
    time_loss = masked_ce_weighted(out["time"], y[:, :, F_TIME], expr_mask, expr_weight)
    value_loss = masked_ce_weighted(out["value"], y[:, :, F_VALUE], expr_mask, expr_weight)
    duration_loss = masked_ce_weighted(out["duration"], y[:, :, F_DURATION], expr_mask, expr_weight)
    loss = type_loss + time_loss + value_loss + duration_loss

    none_distill = torch.zeros((), device=tokens.device)
    outside_distill = torch.zeros((), device=tokens.device)
    if old_model is not None and (args.distill_none_lambda > 0 or args.distill_outside_lambda > 0):
        with torch.no_grad():
            zeros = torch.zeros_like(ctrl_full["presence"][:, :-1])
            none_control = {
                "presence": zeros,
                "category": zeros,
                "value": zeros,
                "duration": zeros,
                "distance": zeros,
                "window": zeros,
                "mask": zeros,
            }
            teacher = old_model(
                tokens[:, :-1, :],
                batch["chunk_ids"][:, :-1],
                batch["is_summary"][:, :-1],
                batch["metric_bar_ids"][:, :-1],
                batch["metric_pos_ids"][:, :-1],
                batch["pitch_class_ids"][:, :-1],
                batch["octave_ids"][:, :-1],
                batch["has_pitch_ids"][:, :-1],
            )

        if args.distill_none_lambda > 0:
            no_ctrl_ex = ~info_full["controlled"]
            m = type_mask & no_ctrl_ex[:, None]
            none_distill = (
                kl_logits(out["type"], teacher["type"], m, args.distill_temperature)
                + kl_logits(out["time"], teacher["time"], expr_mask & no_ctrl_ex[:, None], args.distill_temperature)
                + kl_logits(out["value"], teacher["value"], expr_mask & no_ctrl_ex[:, None], args.distill_temperature)
                + kl_logits(out["duration"], teacher["duration"], expr_mask & no_ctrl_ex[:, None], args.distill_temperature)
            )
            loss = loss + float(args.distill_none_lambda) * none_distill

        if args.distill_outside_lambda > 0:
            outside = type_mask & info_full["controlled"][:, None] & (~y_window)
            outside_expr = expr_mask & info_full["controlled"][:, None] & (~y_window)
            outside_distill = (
                kl_logits(out["type"], teacher["type"], outside, args.distill_temperature)
                + kl_logits(out["time"], teacher["time"], outside_expr, args.distill_temperature)
                + kl_logits(out["value"], teacher["value"], outside_expr, args.distill_temperature)
                + kl_logits(out["duration"], teacher["duration"], outside_expr, args.distill_temperature)
            )
            loss = loss + float(args.distill_outside_lambda) * outside_distill

    stats = {
        "loss": float(loss.detach().cpu()),
        "type_loss": float(type_loss.detach().cpu()),
        "time_loss": float(time_loss.detach().cpu()),
        "value_loss": float(value_loss.detach().cpu()),
        "duration_loss": float(duration_loss.detach().cpu()),
        "none_distill": float(none_distill.detach().cpu()),
        "outside_distill": float(outside_distill.detach().cpu()),
        "window_boost_mean": float(window_boost[window_expr].mean().detach().cpu()) if bool(window_expr.any().item()) else 0.0,
        "window_boost_max": float(window_boost[window_expr].max().detach().cpu()) if bool(window_expr.any().item()) else 0.0,
        "expr_targets": int(expr_mask.sum().detach().cpu()),
        "window_expr_targets": int(window_expr.sum().detach().cpu()),
        "controlled_examples": int(info_full["controlled"].sum().detach().cpu()),
    }
    return loss, stats
