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

from utils.constants import (
    F_TYPE, F_TIME, F_VALUE, F_DURATION, F_VELOCITY, F_INSTRUMENT, N_FIELDS,
    TYPE_PAD, TYPE_BOS, TYPE_SEP, TYPE_EOS, TYPE_NOTE, TYPE_EXPR, TYPE_SUMMARY,
    TYPE_NAMES, VALUE_SPECIAL, VALUE_NOTE_OFFSET, VALUE_EXPR_OFFSET,
    CTRL_PRES_NONE, CTRL_PRES_IN_WINDOW, CTRL_PRES_CENTER,
    CTRL_WIN_NONE, CTRL_WIN_BEFORE, CTRL_WIN_CENTER, CTRL_WIN_AFTER,
)
from utils.score_parse import RawNote, RawExpr, RawExample, MetricConverter, eprint


def load_expr_vocab(raw_paths: Sequence[Path], min_freq: int) -> Tuple[Dict[str, int], Dict[str, int]]:
    counts: Dict[str, int] = {}
    for raw_path in raw_paths:
        with raw_path.open("r", encoding="utf-8") as f:
            for line in f:
                ex = json.loads(line)
                for e in ex.get("exprs", []):
                    val = str(e["value"])
                    counts[val] = counts.get(val, 0) + 1
    values = sorted([v for v, c in counts.items() if c >= min_freq])
    expr_to_id = {"<EXPR_OOV>": VALUE_EXPR_OFFSET}
    for i, v in enumerate(values, start=VALUE_EXPR_OFFSET + 1):
        expr_to_id[v] = i
    return expr_to_id, counts


def quantize_time(x: float, quantum: float, max_bin: int) -> int:
    if not math.isfinite(float(x)):
        x = 0.0
    b = int(round(max(0.0, float(x)) / quantum))
    return min(max_bin, b) + 1  # 0 reserved for special/pad


def chunk_from_sort_key(sort_key: float, chunk_seconds: float, max_seconds: float) -> int:
    sort_key = max(0.0, min(float(max_seconds), float(sort_key)))
    return int(math.floor(sort_key / max(1e-8, float(chunk_seconds))))


def special(t: int) -> List[int]:
    return [t, 0, 0, 0, 0, 0]


def get_metric_ids(obj: Dict[str, Any]) -> Tuple[int, int]:
    bar = max(0, int(obj.get("metric_bar_id", 0) or 0))
    pos = max(0, int(obj.get("metric_pos_id", 0) or 0))
    return bar, pos


def pitch_to_proxy_fields(pitch: Optional[int]) -> Tuple[int, int, int, int]:
    """Return (pitch_proxy_id, pitch_class_id, octave_id, has_pitch).

    0 means unavailable/special/pad. Valid pitch ids are MIDI pitch + 1.
    pitch_class_ids are 1..12. octave_ids are pitch//12 + 1.
    """
    if pitch is None:
        return 0, 0, 0, 0
    try:
        p = int(round(float(pitch)))
    except Exception:
        return 0, 0, 0, 0
    if p < 0 or p > 127:
        return 0, 0, 0, 0
    return p + 1, (p % 12) + 1, (p // 12) + 1, 1


def _onset_group_top_pitch(notes: List[Dict[str, Any]], onset: float, eps: float = 0.03) -> Optional[int]:
    group = [n for n in notes if abs(float(n.get("time", 0.0)) - onset) <= eps]
    if not group:
        return None
    return max(int(n.get("pitch", 0)) for n in group)


def _is_chord_top(note: Dict[str, Any], notes: List[Dict[str, Any]], eps: float = 0.03) -> bool:
    t = float(note.get("time", 0.0))
    p = int(note.get("pitch", 0))
    top = _onset_group_top_pitch(notes, t, eps=eps)
    return top is not None and p >= top


def choose_expr_pitch_proxy_top_note(
    expr_time: float,
    notes: List[Dict[str, Any]],
    onset_window: float = 0.25,
    fallback_window: float = 2.0,
) -> Optional[int]:
    """B2 proxy: onset-aligned top note.

    Priority:
      1. nearest onset within onset_window, choose highest pitch at that onset
      2. active notes covering expr_time, choose highest pitch
      3. nearest onset within fallback_window, choose highest pitch at that onset
      4. unavailable
    """
    if not notes:
        return None
    t = float(expr_time)
    onset_dist = [(abs(float(n.get("time", 0.0)) - t), float(n.get("time", 0.0))) for n in notes]
    onset_dist.sort(key=lambda x: x[0])
    if onset_dist and onset_dist[0][0] <= onset_window:
        return _onset_group_top_pitch(notes, onset_dist[0][1])

    active = [n for n in notes if float(n.get("time", 0.0)) <= t <= float(n.get("time", 0.0)) + max(0.0, float(n.get("duration", 0.0)))]
    if active:
        return max(int(n.get("pitch", 0)) for n in active)

    if onset_dist and onset_dist[0][0] <= fallback_window:
        return _onset_group_top_pitch(notes, onset_dist[0][1])
    return None


def choose_expr_pitch_proxy_melody_score(
    expr_time: float,
    notes: List[Dict[str, Any]],
    onset_window: float = 0.25,
    fallback_window: float = 2.0,
) -> Optional[int]:
    """B4 proxy: density-weighted melody-salience score.

    This is a heuristic for selecting a representative local pitch when an EXPR
    direction is time-aligned rather than note-attached. In sparse texture,
    temporal proximity dominates. In denser texture, pitch height, duration,
    top-voice status, and active-note status receive more weight.
    """
    if not notes:
        return None
    t = float(expr_time)
    # Candidate notes near the expression time or currently sounding.
    candidates = []
    for n in notes:
        nt = float(n.get("time", 0.0))
        nd = max(0.0, float(n.get("duration", 0.0)))
        active = nt <= t <= nt + nd
        near = abs(nt - t) <= fallback_window
        if active or near:
            candidates.append(n)
    if not candidates:
        # Fallback to the nearest onset and take its top note.
        return choose_expr_pitch_proxy_top_note(t, notes, onset_window=onset_window, fallback_window=10.0)

    local_density = sum(1 for n in notes if abs(float(n.get("time", 0.0)) - t) <= 0.5)
    density_factor = min(float(local_density) / 4.0, 1.0)
    pitches = [int(n.get("pitch", 0)) for n in notes]
    p_min, p_max = min(pitches), max(pitches)
    p_span = max(1, p_max - p_min)
    max_log_dur = max(1e-6, max(math.log1p(max(0.0, float(n.get("duration", 0.0)))) for n in notes))
    tau = 0.5

    best_note = None
    best_score = -1e30
    for n in candidates:
        nt = float(n.get("time", 0.0))
        nd = max(0.0, float(n.get("duration", 0.0)))
        p = int(n.get("pitch", 0))
        temporal_score = math.exp(-abs(nt - t) / tau)
        pitch_salience = (p - p_min) / p_span
        duration_salience = math.log1p(nd) / max_log_dur
        top_voice = 1.0 if _is_chord_top(n, notes) else 0.0
        active = 1.0 if nt <= t <= nt + nd else 0.0
        score = (
            1.5 * temporal_score
            + density_factor * (1.0 * pitch_salience + 0.7 * duration_salience + 1.0 * top_voice)
            + 0.5 * active
        )
        if score > best_score:
            best_score = score
            best_note = n
    return None if best_note is None else int(best_note.get("pitch", 0))


def choose_expr_pitch_proxy(
    expr_time: float,
    notes: List[Dict[str, Any]],
    mode: str,
    onset_window: float,
    fallback_window: float,
) -> Optional[int]:
    if mode == "none":
        return None
    if mode == "top_note":
        return choose_expr_pitch_proxy_top_note(expr_time, notes, onset_window=onset_window, fallback_window=fallback_window)
    if mode == "melody_score":
        return choose_expr_pitch_proxy_melody_score(expr_time, notes, onset_window=onset_window, fallback_window=fallback_window)
    raise ValueError(f"Unsupported expr pitch proxy mode: {mode}")


def encode_event_note(n: Dict[str, Any], time_quant: float, duration_quant: float, max_time_bin: int, max_dur_bin: int) -> List[int]:
    return [
        TYPE_NOTE,
        quantize_time(float(n.get("time", 0.0)), time_quant, max_time_bin),
        VALUE_NOTE_OFFSET + max(0, min(127, int(n.get("pitch", 0)))),
        quantize_time(float(n.get("duration", 0.0)), duration_quant, max_dur_bin),
        1 + max(0, min(127, int(n.get("velocity", 64)))),
        1 + max(0, min(128, int(n.get("instrument", 0)))),
    ]


def encode_event_expr(e: Dict[str, Any], expr_to_id: Dict[str, int], time_quant: float, duration_quant: float, max_time_bin: int, max_dur_bin: int) -> List[int]:
    oov_id = expr_to_id["<EXPR_OOV>"]
    return [
        TYPE_EXPR,
        quantize_time(float(e.get("time", 0.0)), time_quant, max_time_bin),
        int(expr_to_id.get(str(e.get("value", "")), oov_id)),
        quantize_time(float(e.get("duration", 0.0)), duration_quant, max_dur_bin),
        0,
        0,
    ]


def encode_summary(chunk_id: int, chunk_seconds: float, time_quant: float, max_time_bin: int) -> List[int]:
    t = float(chunk_id) * float(chunk_seconds)
    return [
        TYPE_SUMMARY,
        quantize_time(t, time_quant, max_time_bin),
        0,
        0,
        0,
        0,
    ]


def encode_example(
    ex: Dict[str, Any],
    expr_to_id: Dict[str, int],
    time_quant: float,
    duration_quant: float,
    max_seconds: float,
    max_seq_len: int,
    max_notes: int,
    allow_empty_exprs: bool,
    anticipation_delta: float,
    interleave_mode: str,
    chunk_seconds: float,
    add_summary_tokens: bool,
    expr_pitch_proxy_mode: str,
    expr_pitch_onset_window: float,
    expr_pitch_fallback_window: float,
) -> Optional[Tuple[torch.Tensor, ...]]:
    max_time_bin = int(math.ceil(max_seconds / time_quant))
    max_dur_bin = int(math.ceil(max_seconds / duration_quant))

    notes = list(ex.get("notes", []))[:max_notes]
    exprs = list(ex.get("exprs", []))
    if not notes:
        return None
    if not exprs and not allow_empty_exprs:
        return None

    # event tuple:
    #   (sort_key, priority, stable_index, token, loss, sort_chunk, abs_time_bin, is_summary,
    #    metric_bar, metric_pos, pitch_proxy_id, pitch_class_id, octave_id, has_pitch)
    events: List[Tuple[Any, ...]] = []
    stable = 0

    for n in notes:
        true_t = float(n.get("time", 0.0))
        if interleave_mode == "anticipatory":
            sort_key = max(0.0, true_t - max(0.0, float(anticipation_delta)))
        elif interleave_mode == "chronological":
            sort_key = true_t
        else:
            raise ValueError(f"Unsupported interleave_mode: {interleave_mode}")
        sort_chunk = chunk_from_sort_key(sort_key, chunk_seconds, max_seconds)
        metric_bar, metric_pos = get_metric_ids(n)
        pitch_proxy_id, pitch_class_id, octave_id, has_pitch = pitch_to_proxy_fields(int(n.get("pitch", 0)))
        events.append((
            sort_key,
            0,
            stable,
            encode_event_note(n, time_quant, duration_quant, max_time_bin, max_dur_bin),
            0,
            sort_chunk,
            quantize_time(true_t, time_quant, max_time_bin),
            0,
            metric_bar,
            metric_pos,
            pitch_proxy_id,
            pitch_class_id,
            octave_id,
            has_pitch,
        ))
        stable += 1

    for e in exprs:
        true_t = float(e.get("time", 0.0))
        sort_key = true_t
        sort_chunk = chunk_from_sort_key(sort_key, chunk_seconds, max_seconds)
        metric_bar, metric_pos = get_metric_ids(e)
        expr_pitch = choose_expr_pitch_proxy(
            true_t,
            notes,
            mode=expr_pitch_proxy_mode,
            onset_window=expr_pitch_onset_window,
            fallback_window=expr_pitch_fallback_window,
        )
        pitch_proxy_id, pitch_class_id, octave_id, has_pitch = pitch_to_proxy_fields(expr_pitch)
        events.append((
            sort_key,
            1,
            stable,
            encode_event_expr(e, expr_to_id, time_quant, duration_quant, max_time_bin, max_dur_bin),
            1,
            sort_chunk,
            quantize_time(true_t, time_quant, max_time_bin),
            0,
            metric_bar,
            metric_pos,
            pitch_proxy_id,
            pitch_class_id,
            octave_id,
            has_pitch,
        ))
        stable += 1

    events.sort(key=lambda x: (x[0], x[1], x[2]))

    # First observed metric in each real-time chunk; used for SUMMARY metric ids.
    chunk_metric_first: Dict[int, Tuple[int, int]] = {}
    for ev in events:
        ch = ev[5]
        if ch not in chunk_metric_first and ev[8] > 0 and ev[9] > 0:
            chunk_metric_first[ch] = (ev[8], ev[9])

    out_events: List[Tuple[Any, ...]] = []
    # (token, loss, chunk_id, abs_time_bin, is_summary, metric_bar_id, metric_pos_id,
    #  pitch_proxy_id, pitch_class_id, octave_id, has_pitch)
    out_events.append((special(TYPE_BOS), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0))

    if add_summary_tokens and events:
        current_chunk = events[0][5]
        for ev in events:
            _, _, _, tok, loss, ch, abs_bin, is_sum, metric_bar, metric_pos, pitch_proxy_id, pitch_class_id, octave_id, has_pitch = ev
            while ch > current_chunk:
                sbar, spos = chunk_metric_first.get(current_chunk, (0, 0))
                out_events.append((
                    encode_summary(current_chunk, chunk_seconds, time_quant, max_time_bin),
                    0,
                    current_chunk,
                    quantize_time(current_chunk * chunk_seconds, time_quant, max_time_bin),
                    1,
                    sbar,
                    spos,
                    0, 0, 0, 0,
                ))
                current_chunk += 1
            out_events.append((tok, loss, ch, abs_bin, is_sum, metric_bar, metric_pos, pitch_proxy_id, pitch_class_id, octave_id, has_pitch))

        sbar, spos = chunk_metric_first.get(current_chunk, (0, 0))
        out_events.append((
            encode_summary(current_chunk, chunk_seconds, time_quant, max_time_bin),
            0,
            current_chunk,
            quantize_time(current_chunk * chunk_seconds, time_quant, max_time_bin),
            1,
            sbar,
            spos,
            0, 0, 0, 0,
        ))
        last_chunk = current_chunk
    else:
        for ev in events:
            _, _, _, tok, loss, ch, abs_bin, is_sum, metric_bar, metric_pos, pitch_proxy_id, pitch_class_id, octave_id, has_pitch = ev
            out_events.append((tok, loss, ch, abs_bin, is_sum, metric_bar, metric_pos, pitch_proxy_id, pitch_class_id, octave_id, has_pitch))
        last_chunk = events[-1][5] if events else 0

    if len(out_events) > max_seq_len - 1:
        out_events = out_events[: max_seq_len - 1]

    out_events.append((special(TYPE_EOS), 1, last_chunk, 0, 0, 0, 0, 0, 0, 0, 0))

    if len(out_events) > max_seq_len:
        out_events = out_events[:max_seq_len]
        out_events[-1] = (special(TYPE_EOS), 1, last_chunk, 0, 0, 0, 0, 0, 0, 0, 0)

    while len(out_events) < max_seq_len:
        out_events.append((special(TYPE_PAD), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0))

    tokens = torch.tensor([x[0] for x in out_events], dtype=torch.int32)
    loss_mask = torch.tensor([bool(x[1]) for x in out_events], dtype=torch.bool)
    chunk_ids = torch.tensor([int(x[2]) for x in out_events], dtype=torch.int16)
    abs_time_bins = torch.tensor([int(x[3]) for x in out_events], dtype=torch.int32)
    is_summary = torch.tensor([bool(x[4]) for x in out_events], dtype=torch.bool)
    metric_bar_ids = torch.tensor([int(x[5]) for x in out_events], dtype=torch.int32)
    metric_pos_ids = torch.tensor([int(x[6]) for x in out_events], dtype=torch.int16)
    pitch_proxy_ids = torch.tensor([int(x[7]) for x in out_events], dtype=torch.int16)
    pitch_class_ids = torch.tensor([int(x[8]) for x in out_events], dtype=torch.int16)
    octave_ids = torch.tensor([int(x[9]) for x in out_events], dtype=torch.int16)
    has_pitch_ids = torch.tensor([bool(x[10]) for x in out_events], dtype=torch.bool)

    has_expr_target = bool((tokens[:, F_TYPE] == TYPE_EXPR).any().item())
    if (not has_expr_target) and (not allow_empty_exprs):
        return None

    return tokens, loss_mask, chunk_ids, is_summary, abs_time_bins, metric_bar_ids, metric_pos_ids, pitch_proxy_ids, pitch_class_ids, octave_ids, has_pitch_ids
