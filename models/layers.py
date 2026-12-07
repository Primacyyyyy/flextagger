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
)


def build_finecoarse_allow_mask(
    tokens: torch.Tensor,
    chunk_ids: torch.Tensor,
    is_summary: torch.Tensor,
    fine_offsets: Tuple[int, ...],
    summary_mode: str = "note_only",
    attention_mode: str = "finecoarse",
) -> torch.Tensor:
    """
    Return allow mask [B, L, L], where True means query i can attend key j.

    attention_mode:
      - full: normal full causal attention over all previous non-PAD keys
      - fine_only: regular-to-regular fine chunks only; no coarse summaries
      - finecoarse: fine regular + coarse summary attention
    """
    B, L = chunk_ids.shape
    device = chunk_ids.device

    pos = torch.arange(L, device=device)
    q_pos = pos[None, :, None]
    k_pos = pos[None, None, :]
    causal = k_pos <= q_pos

    q_chunk = chunk_ids[:, :, None]
    k_chunk = chunk_ids[:, None, :]
    q_sum = is_summary[:, :, None]
    k_sum = is_summary[:, None, :]

    k_type = tokens[:, None, :, F_TYPE]
    key_is_pad = k_type.eq(TYPE_PAD)
    key_is_note = k_type.eq(TYPE_NOTE)

    if attention_mode == "full":
        allow = causal & (~key_is_pad)
        return allow

    fine = torch.zeros((B, L, L), dtype=torch.bool, device=device)
    for off in fine_offsets:
        fine |= k_chunk.eq(q_chunk - int(off))

    q_reg = ~q_sum
    k_reg = ~k_sum

    # rr: regular query attends regular keys in selected fine chunks.
    rr = q_reg & k_reg & causal & fine

    if attention_mode == "fine_only":
        allow = rr
    elif attention_mode == "finecoarse":
        # rs: regular query attends summary keys from previous non-fine chunks.
        rs = q_reg & k_sum & causal & (k_chunk < q_chunk) & (~fine)

        # sr: summary query summarizes its own chunk.
        if summary_mode == "note_only":
            sr = q_sum & k_reg & causal & k_chunk.eq(q_chunk) & key_is_note
        elif summary_mode == "causal_all":
            sr = q_sum & k_reg & causal & k_chunk.eq(q_chunk)
        else:
            raise ValueError(f"Unsupported summary_mode: {summary_mode}")

        # ss: summary query attends previous summaries for accumulated coarse note context.
        ss = q_sum & k_sum & causal & (k_chunk <= q_chunk)

        allow = rr | rs | sr | ss
    else:
        raise ValueError(f"Unsupported attention_mode: {attention_mode}")

    allow = allow & (~key_is_pad)

    # Safety: every non-PAD query can attend at least itself if it is not PAD.
    eye = torch.eye(L, dtype=torch.bool, device=device)[None, :, :]
    q_not_pad = tokens[:, :, F_TYPE].ne(TYPE_PAD)[:, :, None]
    allow = allow | (eye & q_not_pad & (~key_is_pad))

    return allow


class CyclicTimeRelativeBias(nn.Module):
    """
    Per-head full CirRel time+pitch relative bias.

    Time part:
      B_bar[clip(bar_i - bar_j)] + B_pos[(pos_i - pos_j) mod metric_pos_bins]

    Pitch part, gated by has_pitch_ids:
      B_oct[clip(oct_i - oct_j)] + B_semi[(pc_i - pc_j) mod 12]

    All parameters are zero-initialized, so the model starts exactly from the
    non-CirRel baseline and learns the biases during fine-tuning.
    """
    def __init__(
        self,
        n_heads: int,
        metric_pos_bins: int = 48,
        max_rel_bars: int = 32,
        use_pitch_bias: bool = True,
        max_rel_octaves: int = 10,
    ):
        super().__init__()
        self.n_heads = int(n_heads)
        self.metric_pos_bins = int(metric_pos_bins)
        self.max_rel_bars = int(max_rel_bars)
        self.use_pitch_bias = bool(use_pitch_bias)
        self.max_rel_octaves = int(max_rel_octaves)
        if self.metric_pos_bins <= 0:
            raise ValueError("metric_pos_bins must be positive")
        if self.max_rel_bars <= 0:
            raise ValueError("max_rel_bars must be positive")
        if self.max_rel_octaves <= 0:
            raise ValueError("max_rel_octaves must be positive")

        self.rel_bar_bias = nn.Embedding(2 * self.max_rel_bars + 1, self.n_heads)
        self.rel_pos_bias = nn.Embedding(self.metric_pos_bins, self.n_heads)
        nn.init.zeros_(self.rel_bar_bias.weight)
        nn.init.zeros_(self.rel_pos_bias.weight)

        if self.use_pitch_bias:
            self.rel_octave_bias = nn.Embedding(2 * self.max_rel_octaves + 1, self.n_heads)
            self.rel_semitone_bias = nn.Embedding(12, self.n_heads)
            nn.init.zeros_(self.rel_octave_bias.weight)
            nn.init.zeros_(self.rel_semitone_bias.weight)
        else:
            self.rel_octave_bias = None
            self.rel_semitone_bias = None

    def forward(
        self,
        metric_bar_ids: torch.Tensor,
        metric_pos_ids: torch.Tensor,
        pitch_class_ids: torch.Tensor | None = None,
        octave_ids: torch.Tensor | None = None,
        has_pitch_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return bias [B, H, L, L]."""
        B, L = metric_bar_ids.shape

        q_bar = metric_bar_ids[:, :, None]
        k_bar = metric_bar_ids[:, None, :]
        q_pos = metric_pos_ids[:, :, None]
        k_pos = metric_pos_ids[:, None, :]

        valid_time = (q_bar > 0) & (k_bar > 0) & (q_pos > 0) & (k_pos > 0)

        rel_bar = (q_bar - k_bar).clamp(min=-self.max_rel_bars, max=self.max_rel_bars)
        rel_bar_idx = rel_bar + self.max_rel_bars
        rel_pos_idx = ((q_pos - k_pos) % self.metric_pos_bins).to(torch.long)

        bar_bias = self.rel_bar_bias(rel_bar_idx.to(torch.long))
        pos_bias = self.rel_pos_bias(rel_pos_idx)
        bias = (bar_bias + pos_bias) * valid_time[..., None].to(dtype=bar_bias.dtype)

        if (
            self.use_pitch_bias
            and self.rel_octave_bias is not None
            and self.rel_semitone_bias is not None
            and pitch_class_ids is not None
            and octave_ids is not None
            and has_pitch_ids is not None
        ):
            q_pc = pitch_class_ids[:, :, None]
            k_pc = pitch_class_ids[:, None, :]
            q_oct = octave_ids[:, :, None]
            k_oct = octave_ids[:, None, :]
            q_has = has_pitch_ids[:, :, None]
            k_has = has_pitch_ids[:, None, :]
            valid_pitch = q_has & k_has & (q_pc > 0) & (k_pc > 0) & (q_oct > 0) & (k_oct > 0)

            rel_oct = (q_oct - k_oct).clamp(min=-self.max_rel_octaves, max=self.max_rel_octaves)
            rel_oct_idx = rel_oct + self.max_rel_octaves
            rel_semi_idx = ((q_pc - k_pc) % 12).to(torch.long)

            oct_bias = self.rel_octave_bias(rel_oct_idx.to(torch.long))
            semi_bias = self.rel_semitone_bias(rel_semi_idx)
            pitch_bias = (oct_bias + semi_bias) * valid_pitch[..., None].to(dtype=oct_bias.dtype)
            bias = bias + pitch_bias

        return bias.permute(0, 3, 1, 2).contiguous()


class FineCoarseSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        def shape(t: torch.Tensor) -> torch.Tensor:
            return t.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        q = shape(q)
        k = shape(k)
        v = shape(v)

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        y = y.transpose(1, 2).contiguous().view(B, L, D)
        return self.out(y)


class FineCoarseBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = FineCoarseSelfAttention(d_model, n_heads, dropout)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        x = x + self.drop1(self.attn(self.norm1(x), attn_bias))
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x


class GatedControlAdapter(nn.Module):
    def __init__(self, d_model: int, bottleneck: int = 128, dropout: float = 0.1, zero_init: bool = True):
        super().__init__()
        self.gate = nn.Linear(2 * d_model, d_model)
        self.adapter = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, bottleneck),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck, d_model),
        )
        if zero_init:
            last = self.adapter[-1]
            assert isinstance(last, nn.Linear)
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, h: torch.Tensor, ctrl: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.gate(torch.cat([h, ctrl], dim=-1)))
        return h + g * self.adapter(ctrl)
