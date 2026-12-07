from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from utils.constants import (
    F_TYPE, F_TIME, F_VALUE, F_DURATION, F_VELOCITY, F_INSTRUMENT, N_FIELDS,
    TYPE_PAD, TYPE_BOS, TYPE_SEP, TYPE_EOS, TYPE_NOTE, TYPE_EXPR, TYPE_SUMMARY,
    TYPE_NAMES, VALUE_SPECIAL, VALUE_NOTE_OFFSET, VALUE_EXPR_OFFSET,
    CTRL_PRES_NONE, CTRL_PRES_IN_WINDOW, CTRL_PRES_CENTER,
    CTRL_WIN_NONE, CTRL_WIN_BEFORE, CTRL_WIN_CENTER, CTRL_WIN_AFTER,
)
from models.finecoarse import FineCoarseFieldTransformer
from models.layers import GatedControlAdapter
from utils.misc import parse_offsets


class ControlStreamFineCoarseTransformer(FineCoarseFieldTransformer):
    def __init__(
        self,
        *args,
        control_categories: int = 64,
        max_control_distance_bins: int = 256,
        control_bottleneck: int = 128,
        control_dropout: float = 0.1,
        control_in_each_layer: bool = True,
        control_design: str = "factorized",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        d_model = self.type_emb.embedding_dim
        self.control_categories = int(control_categories)
        self.max_control_distance_bins = int(max_control_distance_bins)
        self.control_in_each_layer = bool(control_in_each_layer)
        # Control-signal design (ablation):
        #   "factorized"  : full presence+category+value+duration+distance+window+mask sum (proposed)
        #   "flat_local"  : single value(+presence) embedding, SAME local window, no factors
        #   "global_token": single value(+presence) embedding broadcast to ALL positions (no locality)
        self.control_design = str(control_design)

        self.control_presence_emb = nn.Embedding(3, d_model)
        self.control_value_emb = nn.Embedding(self.vocab_sizes["value"], d_model)
        if self.control_design == "factorized":
            self.control_category_emb = nn.Embedding(self.control_categories, d_model)
            self.control_duration_emb = nn.Embedding(self.vocab_sizes["duration"], d_model)
            self.control_distance_emb = nn.Embedding(2 * self.max_control_distance_bins + 2, d_model)
            self.control_window_emb = nn.Embedding(4, d_model)
            self.control_mask_emb = nn.Embedding(2, d_model)
        self.control_drop = nn.Dropout(control_dropout)

        self.control_input_adapter = GatedControlAdapter(d_model, control_bottleneck, control_dropout, zero_init=True)
        self.control_layer_adapters = nn.ModuleList([
            GatedControlAdapter(d_model, control_bottleneck, control_dropout, zero_init=True)
            for _ in range(len(self.blocks))
        ])

    def encode_control(self, control: Optional[Dict[str, torch.Tensor]], B: int, L: int, device: torch.device) -> torch.Tensor:
        if control is None:
            zeros = torch.zeros((B, L), dtype=torch.long, device=device)
            control = {
                "presence": zeros,
                "category": zeros,
                "value": zeros,
                "duration": zeros,
                "distance": zeros,
                "window": zeros,
                "mask": zeros,
            }
        presence = control["presence"].clamp(min=0, max=2)
        value = control["value"].clamp(min=0, max=self.vocab_sizes["value"] - 1)

        if self.control_design == "flat_local":
            # Non-factorized local hint: one value embedding over the SAME control
            # window (presence/value are zero outside it), with NO category /
            # graded-distance / duration / window / mask factors. Isolates the
            # contribution of factorizing the control signal.
            e = self.control_value_emb(value) + self.control_presence_emb(presence)
            return self.control_drop(e)

        if self.control_design == "global_token":
            # Single global control embedding (no locality): broadcast the forced
            # value to ALL positions, equivalent in spirit to one prepended control
            # token. Isolates the contribution of locality.
            val_g = value.max(dim=1, keepdim=True).values            # [B,1] forced value
            pres_g = presence.max(dim=1, keepdim=True).values        # [B,1]
            e = self.control_value_emb(val_g) + self.control_presence_emb(pres_g)  # [B,1,d]
            e = e.expand(B, L, e.shape[-1])
            return self.control_drop(e)

        # factorized (proposed, default)
        category = control["category"].clamp(min=0, max=self.control_categories - 1)
        duration = control["duration"].clamp(min=0, max=self.vocab_sizes["duration"] - 1)
        distance = control["distance"].clamp(min=0, max=2 * self.max_control_distance_bins + 1)
        window = control["window"].clamp(min=0, max=3)
        mask = control["mask"].clamp(min=0, max=1)

        e = (
            self.control_presence_emb(presence)
            + self.control_category_emb(category)
            + self.control_value_emb(value)
            + self.control_duration_emb(duration)
            + self.control_distance_emb(distance)
            + self.control_window_emb(window)
            + self.control_mask_emb(mask)
        )
        return self.control_drop(e)

    def forward(
        self,
        x: torch.Tensor,
        chunk_ids: torch.Tensor,
        is_summary: torch.Tensor,
        metric_bar_ids: torch.Tensor | None = None,
        metric_pos_ids: torch.Tensor | None = None,
        pitch_class_ids: torch.Tensor | None = None,
        octave_ids: torch.Tensor | None = None,
        has_pitch_ids: torch.Tensor | None = None,
        control: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        B, L, _ = x.shape
        if L > self.max_seq_len:
            raise ValueError(f"seq_len {L} > max_seq_len {self.max_seq_len}")

        chunk_ids = chunk_ids.clamp(min=0, max=self.max_chunks - 1)
        pos = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)

        h = (
            self.type_emb(x[:, :, F_TYPE])
            + self.time_emb(x[:, :, F_TIME])
            + self.value_emb(x[:, :, F_VALUE])
            + self.duration_emb(x[:, :, F_DURATION])
            + self.velocity_emb(x[:, :, F_VELOCITY])
            + self.instrument_emb(x[:, :, F_INSTRUMENT])
            + self.pos_emb(pos)
        )
        if self.chunk_emb is not None:
            h = h + self.chunk_emb(chunk_ids)

        e_ctrl = self.encode_control(control, B, L, x.device)
        h = self.control_input_adapter(h, e_ctrl)
        h = self.drop(h)

        attn_bias = self.build_attn_bias(
            x, chunk_ids, is_summary, metric_bar_ids, metric_pos_ids,
            pitch_class_ids, octave_ids, has_pitch_ids,
        )
        for i, block in enumerate(self.blocks):
            h = block(h, attn_bias)
            if self.control_in_each_layer:
                h = self.control_layer_adapters[i](h, e_ctrl)

        h = self.norm(h)
        return {name.removeprefix("field_"): head(h) for name, head in self.heads.items()}


def build_model(args: argparse.Namespace, vocab_sizes: Dict[str, int], metric_pos_bins: int, control_categories: int) -> ControlStreamFineCoarseTransformer:
    return ControlStreamFineCoarseTransformer(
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
        control_categories=control_categories,
        max_control_distance_bins=args.max_control_distance_bins,
        control_bottleneck=args.control_bottleneck,
        control_dropout=args.control_dropout,
        control_in_each_layer=not args.control_input_only,
        control_design=args.control_design,
    )
