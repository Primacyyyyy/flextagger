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

from utils.constants import (
    F_TYPE, F_TIME, F_VALUE, F_DURATION, F_VELOCITY, F_INSTRUMENT, N_FIELDS,
    TYPE_PAD, TYPE_BOS, TYPE_SEP, TYPE_EOS, TYPE_NOTE, TYPE_EXPR, TYPE_SUMMARY,
)
from models.layers import (
    build_finecoarse_allow_mask, CyclicTimeRelativeBias,
    FineCoarseSelfAttention, FineCoarseBlock,
)


class FineCoarseFieldTransformer(nn.Module):
    def __init__(
        self,
        vocab_sizes: Dict[str, int],
        max_seq_len: int,
        max_chunks: int,
        d_model: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        dropout: float = 0.1,
        fine_offsets: Tuple[int, ...] = (0, 1, 2, 4, 8),
        summary_mode: str = "note_only",
        attention_mode: str = "finecoarse",
        use_chunk_embedding: bool = True,
        use_cyclic_time_bias: bool = True,
        use_cyclic_pitch_bias: bool = True,
        metric_pos_bins: int = 48,
        max_rel_bars: int = 32,
        max_rel_octaves: int = 10,
    ):
        super().__init__()
        self.vocab_sizes = vocab_sizes
        self.max_seq_len = max_seq_len
        self.max_chunks = max_chunks
        self.fine_offsets = fine_offsets
        self.summary_mode = summary_mode
        self.attention_mode = attention_mode
        self.use_chunk_embedding = use_chunk_embedding
        self.use_cyclic_time_bias = bool(use_cyclic_time_bias)
        self.use_cyclic_pitch_bias = bool(use_cyclic_pitch_bias)
        self.metric_pos_bins = int(metric_pos_bins)
        self.max_rel_bars = int(max_rel_bars)
        self.max_rel_octaves = int(max_rel_octaves)

        self.type_emb = nn.Embedding(vocab_sizes["type"], d_model)
        self.time_emb = nn.Embedding(vocab_sizes["time"], d_model)
        self.value_emb = nn.Embedding(vocab_sizes["value"], d_model)
        self.duration_emb = nn.Embedding(vocab_sizes["duration"], d_model)
        self.velocity_emb = nn.Embedding(vocab_sizes["velocity"], d_model)
        self.instrument_emb = nn.Embedding(vocab_sizes["instrument"], d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.chunk_emb = nn.Embedding(max_chunks, d_model) if use_chunk_embedding else None
        self.cyclic_time_bias = (
            CyclicTimeRelativeBias(
                n_heads=n_heads,
                metric_pos_bins=self.metric_pos_bins,
                max_rel_bars=self.max_rel_bars,
                use_pitch_bias=self.use_cyclic_pitch_bias,
                max_rel_octaves=self.max_rel_octaves,
            )
            if self.use_cyclic_time_bias else None
        )

        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            FineCoarseBlock(d_model=d_model, n_heads=n_heads, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

        # Avoid ModuleDict key "type" conflict with nn.Module.type().
        self.heads = nn.ModuleDict({
            "field_type": nn.Linear(d_model, vocab_sizes["type"]),
            "field_time": nn.Linear(d_model, vocab_sizes["time"]),
            "field_value": nn.Linear(d_model, vocab_sizes["value"]),
            "field_duration": nn.Linear(d_model, vocab_sizes["duration"]),
            "field_velocity": nn.Linear(d_model, vocab_sizes["velocity"]),
            "field_instrument": nn.Linear(d_model, vocab_sizes["instrument"]),
        })

    def build_attn_bias(
        self,
        tokens: torch.Tensor,
        chunk_ids: torch.Tensor,
        is_summary: torch.Tensor,
        metric_bar_ids: torch.Tensor | None = None,
        metric_pos_ids: torch.Tensor | None = None,
        pitch_class_ids: torch.Tensor | None = None,
        octave_ids: torch.Tensor | None = None,
        has_pitch_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        allow = build_finecoarse_allow_mask(
            tokens=tokens,
            chunk_ids=chunk_ids,
            is_summary=is_summary,
            fine_offsets=self.fine_offsets,
            summary_mode=self.summary_mode,
            attention_mode=self.attention_mode,
        )
        # SDPA float mask: 0 for allowed, large negative for blocked.
        base_bias = torch.zeros_like(allow, dtype=torch.float32)
        base_bias.masked_fill_(~allow, -1.0e9)
        base_bias = base_bias[:, None, :, :]  # [B, 1, L, L]

        if self.cyclic_time_bias is None:
            return base_bias
        if metric_bar_ids is None or metric_pos_ids is None:
            return base_bias

        cyclic = self.cyclic_time_bias(
            metric_bar_ids, metric_pos_ids, pitch_class_ids, octave_ids, has_pitch_ids
        )  # [B, H, L, L]
        return base_bias + cyclic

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

        h = self.drop(h)

        attn_bias = self.build_attn_bias(
            x, chunk_ids, is_summary, metric_bar_ids, metric_pos_ids,
            pitch_class_ids, octave_ids, has_pitch_ids,
        )
        for block in self.blocks:
            h = block(h, attn_bias)

        h = self.norm(h)
        return {name.removeprefix("field_"): head(h) for name, head in self.heads.items()}
