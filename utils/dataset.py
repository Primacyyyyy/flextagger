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


class FineCoarseDataset:
    def __init__(self, path: Path):
        obj = torch.load(path, map_location="cpu", weights_only=False)
        self.tokens = obj["tokens"].to(torch.long)
        self.loss_mask = obj["loss_mask"].to(torch.bool)
        self.chunk_ids = obj["chunk_ids"].to(torch.long)
        self.is_summary = obj["is_summary"].to(torch.bool)
        self.abs_time_bins = obj.get("abs_time_bins", torch.zeros_like(self.chunk_ids)).to(torch.long)

        # Metric-cycle metadata for cyclic time bias.
        # 0 is reserved for PAD / special tokens / unavailable metric position.
        self.metric_bar_ids = obj.get("metric_bar_ids", torch.zeros_like(self.chunk_ids)).to(torch.long)
        self.metric_pos_ids = obj.get("metric_pos_ids", torch.zeros_like(self.chunk_ids)).to(torch.long)

        # Pitch metadata for full CirRel time+pitch bias.
        # 0 = unavailable/special/pad. has_pitch_ids gates pitch bias.
        self.pitch_proxy_ids = obj.get("pitch_proxy_ids", torch.zeros_like(self.chunk_ids)).to(torch.long)
        self.pitch_class_ids = obj.get("pitch_class_ids", torch.zeros_like(self.chunk_ids)).to(torch.long)
        self.octave_ids = obj.get("octave_ids", torch.zeros_like(self.chunk_ids)).to(torch.long)
        self.has_pitch_ids = obj.get("has_pitch_ids", torch.zeros_like(self.chunk_ids, dtype=torch.bool)).to(torch.bool)

        if self.tokens.ndim != 3 or self.tokens.shape[-1] != N_FIELDS:
            raise ValueError(f"Bad token shape in {path}: {tuple(self.tokens.shape)}")
        for name, x in [
            ("loss_mask", self.loss_mask),
            ("chunk_ids", self.chunk_ids),
            ("is_summary", self.is_summary),
            ("abs_time_bins", self.abs_time_bins),
            ("metric_bar_ids", self.metric_bar_ids),
            ("metric_pos_ids", self.metric_pos_ids),
            ("pitch_proxy_ids", self.pitch_proxy_ids),
            ("pitch_class_ids", self.pitch_class_ids),
            ("octave_ids", self.octave_ids),
            ("has_pitch_ids", self.has_pitch_ids),
        ]:
            if x.shape[:2] != self.tokens.shape[:2]:
                raise ValueError(f"{name} shape mismatch in {path}: {tuple(x.shape)} vs {tuple(self.tokens.shape)}")

    def __len__(self) -> int:
        return int(self.tokens.shape[0])

    def sample_batch(self, batch_size: int, device: torch.device):
        if len(self) == 0:
            raise ValueError("Empty dataset")
        idx = torch.randint(0, len(self), (batch_size,))
        return (
            self.tokens[idx].to(device),
            self.loss_mask[idx].to(device),
            self.chunk_ids[idx].to(device),
            self.is_summary[idx].to(device),
            self.metric_bar_ids[idx].to(device),
            self.metric_pos_ids[idx].to(device),
            self.pitch_class_ids[idx].to(device),
            self.octave_ids[idx].to(device),
            self.has_pitch_ids[idx].to(device),
        )

    def iter_batches(self, batch_size: int, device: torch.device):
        n = len(self)
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            yield (
                self.tokens[start:end].to(device),
                self.loss_mask[start:end].to(device),
                self.chunk_ids[start:end].to(device),
                self.is_summary[start:end].to(device),
                self.metric_bar_ids[start:end].to(device),
                self.metric_pos_ids[start:end].to(device),
                self.pitch_class_ids[start:end].to(device),
                self.octave_ids[start:end].to(device),
                self.has_pitch_ids[start:end].to(device),
            )


class ControlStreamDataset:
    def __init__(self, path: Path):
        obj = torch.load(path, map_location="cpu", weights_only=False)
        self.tokens = obj["tokens"].to(torch.long)
        self.loss_mask = obj.get("loss_mask", torch.ones(self.tokens.shape[:2], dtype=torch.bool)).to(torch.bool)
        self.chunk_ids = obj["chunk_ids"].to(torch.long)
        self.is_summary = obj["is_summary"].to(torch.bool)
        self.abs_time_bins = obj.get("abs_time_bins", self.tokens[:, :, F_TIME]).to(torch.long)

        self.metric_bar_ids = obj.get("metric_bar_ids", torch.zeros_like(self.chunk_ids)).to(torch.long)
        self.metric_pos_ids = obj.get("metric_pos_ids", torch.zeros_like(self.chunk_ids)).to(torch.long)
        self.pitch_proxy_ids = obj.get("pitch_proxy_ids", torch.zeros_like(self.chunk_ids)).to(torch.long)
        self.pitch_class_ids = obj.get("pitch_class_ids", torch.zeros_like(self.chunk_ids)).to(torch.long)
        self.octave_ids = obj.get("octave_ids", torch.zeros_like(self.chunk_ids)).to(torch.long)
        self.has_pitch_ids = obj.get("has_pitch_ids", torch.zeros_like(self.chunk_ids, dtype=torch.bool)).to(torch.bool)

        if self.tokens.ndim != 3 or self.tokens.shape[-1] != N_FIELDS:
            raise ValueError(f"Bad token shape in {path}: {tuple(self.tokens.shape)}")

    def __len__(self) -> int:
        return int(self.tokens.shape[0])

    def sample_batch(self, batch_size: int, device: torch.device):
        if len(self) == 0:
            raise ValueError("Empty dataset")
        idx = torch.randint(0, len(self), (batch_size,))
        return self._slice(idx, device)

    def iter_batches(self, batch_size: int, device: torch.device):
        n = len(self)
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            idx = slice(start, end)
            yield self._slice(idx, device)

    def _slice(self, idx, device: torch.device):
        return {
            "tokens": self.tokens[idx].to(device),
            "loss_mask": self.loss_mask[idx].to(device),
            "chunk_ids": self.chunk_ids[idx].to(device),
            "is_summary": self.is_summary[idx].to(device),
            "abs_time_bins": self.abs_time_bins[idx].to(device),
            "metric_bar_ids": self.metric_bar_ids[idx].to(device),
            "metric_pos_ids": self.metric_pos_ids[idx].to(device),
            "pitch_class_ids": self.pitch_class_ids[idx].to(device),
            "octave_ids": self.octave_ids[idx].to(device),
            "has_pitch_ids": self.has_pitch_ids[idx].to(device),
        }


def build_control_stream(
    tokens: torch.Tensor,
    abs_time_bins: torch.Tensor,
    value_to_category: torch.Tensor,
    control_ratio: float,
    window_radius_bins: int,
    max_distance_bins: int,
    force_mode: str = "mixed",
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """
    Construct factorized control fields aligned with the main sequence.

    force_mode:
      - mixed: each example uses control with probability control_ratio
      - control: all examples use a sampled forced EXPR if possible
      - none: all control fields are NONE
    """
    B, L, _ = tokens.shape
    device = tokens.device
    value_to_category = value_to_category.to(device)

    presence = torch.zeros((B, L), dtype=torch.long, device=device)
    category = torch.zeros((B, L), dtype=torch.long, device=device)
    value = torch.zeros((B, L), dtype=torch.long, device=device)
    duration = torch.zeros((B, L), dtype=torch.long, device=device)
    distance = torch.zeros((B, L), dtype=torch.long, device=device)
    window = torch.zeros((B, L), dtype=torch.long, device=device)
    mask = torch.zeros((B, L), dtype=torch.long, device=device)

    controlled = torch.zeros((B,), dtype=torch.bool, device=device)
    forced_index = torch.full((B,), -1, dtype=torch.long, device=device)
    forced_time = torch.zeros((B,), dtype=torch.long, device=device)
    forced_value = torch.zeros((B,), dtype=torch.long, device=device)
    forced_duration = torch.zeros((B,), dtype=torch.long, device=device)
    y_window_mask_full = torch.zeros((B, L), dtype=torch.bool, device=device)

    for b in range(B):
        expr_pos = torch.nonzero(tokens[b, :, F_TYPE].eq(TYPE_EXPR), as_tuple=False).flatten()
        if expr_pos.numel() == 0:
            continue

        if force_mode == "none":
            use_ctrl = False
        elif force_mode == "control":
            use_ctrl = True
        else:
            use_ctrl = (random.random() < float(control_ratio))
        if not use_ctrl:
            continue

        j = expr_pos[torch.randint(0, expr_pos.numel(), (1,), device=device)].item()
        t_c = int(abs_time_bins[b, j].item())
        v_c = int(tokens[b, j, F_VALUE].item())
        d_c = int(tokens[b, j, F_DURATION].item())
        cat_c = int(value_to_category[v_c].item()) if 0 <= v_c < value_to_category.numel() else 0

        dt = abs_time_bins[b] - t_c
        in_w = dt.abs().le(int(window_radius_bins)) & tokens[b, :, F_TYPE].ne(TYPE_PAD)
        if not bool(in_w.any().item()):
            in_w[j] = True

        controlled[b] = True
        forced_index[b] = j
        forced_time[b] = t_c
        forced_value[b] = v_c
        forced_duration[b] = d_c
        y_window_mask_full[b] = in_w

        presence[b, in_w] = CTRL_PRES_IN_WINDOW
        presence[b, j] = CTRL_PRES_CENTER
        category[b, in_w] = cat_c
        value[b, in_w] = v_c
        duration[b, in_w] = d_c
        mask[b, in_w] = 1

        dt_clip = dt.clamp(min=-int(max_distance_bins), max=int(max_distance_bins))
        distance[b, in_w] = dt_clip[in_w] + int(max_distance_bins) + 1
        window[b, in_w & (dt < 0)] = CTRL_WIN_BEFORE
        window[b, in_w & (dt == 0)] = CTRL_WIN_CENTER
        window[b, in_w & (dt > 0)] = CTRL_WIN_AFTER
        window[b, j] = CTRL_WIN_CENTER

    ctrl = {
        "presence": presence,
        "category": category,
        "value": value,
        "duration": duration,
        "distance": distance,
        "window": window,
        "mask": mask,
    }
    info = {
        "controlled": controlled,
        "forced_index": forced_index,
        "forced_time": forced_time,
        "forced_value": forced_value,
        "forced_duration": forced_duration,
        "window_mask_full": y_window_mask_full,
    }
    return ctrl, info
