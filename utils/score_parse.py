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


TRUE_STRINGS = {"true", "1", "yes", "y", "t"}


FALSE_STRINGS = {"false", "0", "no", "n", "f", "", "nan", "none", "null"}


class ParseTimeoutError(TimeoutError):
    pass


def _timeout_handler(signum, frame):
    raise ParseTimeoutError("MusPyExpress parsing timed out")


def eprint(*args: Any) -> None:
    print(*args, file=sys.stderr)


def import_muspy():
    try:
        import muspy  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "Cannot import muspy. Install the MusPyExpress branch first, e.g.\n"
            "  pip uninstall -y muspy\n"
            "  pip install 'git+https://github.com/salu133445/muspy.git@expressive'\n"
        ) from exc
    return muspy


def parse_bool_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False)
    if pd.api.types.is_numeric_dtype(s):
        return s.fillna(0).astype(float).ne(0)

    def to_bool(x: Any) -> bool:
        v = str(x).strip().lower()
        if v in TRUE_STRINGS:
            return True
        if v in FALSE_STRINGS:
            return False
        return bool(v)

    return s.map(to_bool).fillna(False)


def require_column(df: pd.DataFrame, candidates: Iterable[str], purpose: str) -> str:
    cols = list(df.columns)
    exact = {c: c for c in cols}
    lower = {c.lower(): c for c in cols}
    for name in candidates:
        if name in exact:
            return exact[name]
        if name.lower() in lower:
            return lower[name.lower()]
    raise KeyError(
        f"Cannot find column for {purpose}. Tried {list(candidates)}. "
        f"Available columns include: {cols[:100]}"
    )


def optional_column(df: pd.DataFrame, candidates: Iterable[str]) -> Optional[str]:
    try:
        return require_column(df, candidates, "optional column")
    except KeyError:
        return None


def clean_rel_path(path_value: Any) -> str:
    p = str(path_value).strip().strip('"').strip("'")
    while p.startswith("./"):
        p = p[2:]
    return p.replace("\\", "/")


def relative_under_mxl(path_value: Any) -> Path:
    p = clean_rel_path(path_value)
    parts = p.split("/")
    if parts and parts[0] == "mxl":
        parts = parts[1:]
    return Path(*parts)


def resolve_mxl_path(mxl_value: Any, mxl_root: Path, dataset_root: Optional[Path] = None) -> Tuple[Optional[Path], Path]:
    mxl_root = mxl_root.resolve()
    rel = relative_under_mxl(mxl_value)
    raw = Path(clean_rel_path(mxl_value))

    candidates: List[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    candidates.append(mxl_root / rel)               # --mxl-root is .../pdmx/mxl
    candidates.append(mxl_root / raw)               # --mxl-root is .../pdmx
    candidates.append(mxl_root.parent / raw)        # parent is .../pdmx
    candidates.append(mxl_root.parent / "mxl" / rel)
    if dataset_root is not None:
        root = dataset_root.resolve()
        candidates.append(root / raw)
        candidates.append(root / "mxl" / rel)

    seen = set()
    for c in candidates:
        try:
            key = c.resolve()
        except FileNotFoundError:
            key = c.absolute()
        if key in seen:
            continue
        seen.add(key)
        if c.is_file():
            return c, rel
    return None, rel


def get_attr(obj: Any, names: Sequence[str], default: Any = None) -> Any:
    for name in names:
        if hasattr(obj, name):
            v = getattr(obj, name)
            if v is not None:
                return v
    return default


def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        return float(x)
    except Exception:
        return default


def safe_int(x: Any, default: int = 0) -> int:
    try:
        if x is None:
            return default
        return int(round(float(x)))
    except Exception:
        return default


@dataclass
class RawNote:
    time: float                  # real-time seconds
    pitch: int
    duration: float              # real-time seconds
    velocity: int
    instrument: int
    metric_tick: float           # metrical tick, approximate if source is real_time
    metric_bar_id: int           # 1-based, 0 reserved for special/pad
    metric_pos_id: int           # 1..metric_pos_bins, 0 reserved for special/pad


@dataclass
class RawExpr:
    time: float                  # real-time seconds
    value: str
    duration: float              # real-time seconds
    metric_tick: float
    metric_bar_id: int
    metric_pos_id: int


@dataclass
class RawExample:
    source: str
    csv_index: int
    track_index: int
    track_name: str
    program: int
    is_drum: bool
    n_track_annotations_before_truncation: int
    n_score_annotations_before_truncation: int
    notes: List[RawNote]
    exprs: List[RawExpr]


class TimeConverter:
    """Convert MusPy metrical time steps to seconds using tempo changes.

    For MusicXML parsed by MusPy, music.real_time is usually False and note.time
    is a metrical tick. If real_time is True, seconds_to_ticks is only an
    approximation for metric-feature fallback.
    """

    def __init__(self, music: Any, default_qpm: float = 120.0):
        self.real_time = bool(get_attr(music, ["real_time"], False))
        self.resolution = max(1, safe_int(get_attr(music, ["resolution"], 24), 24))
        tempos = list(get_attr(music, ["tempos"], []) or [])

        pairs: List[Tuple[float, float]] = []
        for tempo in tempos:
            t = safe_float(get_attr(tempo, ["time", "onset", "start"], 0.0), 0.0)
            qpm = safe_float(get_attr(tempo, ["qpm", "tempo", "bpm"], default_qpm), default_qpm)
            if qpm > 0:
                pairs.append((t, qpm))
        if not pairs:
            pairs = [(0.0, default_qpm)]
        pairs.sort(key=lambda x: x[0])
        if pairs[0][0] > 0:
            pairs.insert(0, (0.0, pairs[0][1]))

        self.tempo_times = [p[0] for p in pairs]
        self.tempo_qpms = [p[1] for p in pairs]
        self.prefix_seconds = [0.0]
        total = 0.0
        for i in range(1, len(pairs)):
            prev_t, prev_qpm = pairs[i - 1]
            cur_t, _ = pairs[i]
            if self.real_time:
                # If times are already seconds, prefix seconds is just elapsed seconds.
                total += max(0.0, cur_t - prev_t)
            else:
                total += max(0.0, cur_t - prev_t) / self.resolution * 60.0 / prev_qpm
            self.prefix_seconds.append(total)

    def to_seconds(self, t: float) -> float:
        if self.real_time:
            return max(0.0, float(t))
        i = bisect_right(self.tempo_times, t) - 1
        i = max(0, min(i, len(self.tempo_times) - 1))
        base_t = self.tempo_times[i]
        base_sec = self.prefix_seconds[i]
        qpm = self.tempo_qpms[i]
        return base_sec + max(0.0, t - base_t) / self.resolution * 60.0 / qpm

    def duration_to_seconds(self, t: float, duration: float) -> float:
        if self.real_time:
            return max(0.0, float(duration))
        return max(0.0, self.to_seconds(t + duration) - self.to_seconds(t))

    def raw_time_to_metric_tick(self, t: float) -> float:
        if not self.real_time:
            return max(0.0, float(t))
        return self.seconds_to_ticks(float(t))

    def seconds_to_ticks(self, sec: float) -> float:
        """Approximate inverse of to_seconds for summary/fallback use."""
        sec = max(0.0, float(sec))
        i = bisect_right(self.prefix_seconds, sec) - 1
        i = max(0, min(i, len(self.prefix_seconds) - 1))
        base_sec = self.prefix_seconds[i]
        base_t = self.tempo_times[i]
        qpm = self.tempo_qpms[i]
        if self.real_time:
            return base_t + max(0.0, sec - base_sec)
        return base_t + max(0.0, sec - base_sec) * qpm / 60.0 * self.resolution


class MetricConverter:
    """Map metrical ticks to 1-based bar ids and within-bar position bins.

    This uses time signatures from MusPy if available. It does not rely on
    MusicXML section/phrase/chord labels. Pickup measures and irregular measures
    are approximated by the time-signature grid.
    """

    def __init__(self, music: Any, resolution: int, metric_pos_bins: int):
        self.resolution = max(1, int(resolution))
        self.metric_pos_bins = max(1, int(metric_pos_bins))
        time_sigs = list(get_attr(music, ["time_signatures", "time_signs"], []) or [])

        triples: List[Tuple[float, int, int]] = []
        for ts in time_sigs:
            t = safe_float(get_attr(ts, ["time", "onset", "start"], 0.0), 0.0)
            num = safe_int(get_attr(ts, ["numerator"], 4), 4)
            den = safe_int(get_attr(ts, ["denominator"], 4), 4)
            if num <= 0:
                num = 4
            if den <= 0:
                den = 4
            triples.append((t, num, den))
        if not triples:
            triples = [(0.0, 4, 4)]
        triples.sort(key=lambda x: x[0])
        if triples[0][0] > 0:
            triples.insert(0, (0.0, triples[0][1], triples[0][2]))

        # Deduplicate same-time signatures by keeping the last one at each time.
        dedup: List[Tuple[float, int, int]] = []
        for tri in triples:
            if dedup and abs(dedup[-1][0] - tri[0]) < 1e-9:
                dedup[-1] = tri
            else:
                dedup.append(tri)
        self.ts_times = [x[0] for x in dedup]
        self.numerators = [x[1] for x in dedup]
        self.denominators = [x[2] for x in dedup]
        self.bar_lengths = [self._bar_len(num, den) for _, num, den in dedup]

        self.prefix_bars: List[int] = [0]
        total_bars = 0
        for i in range(1, len(dedup)):
            prev_start = self.ts_times[i - 1]
            cur_start = self.ts_times[i]
            prev_len = self.bar_lengths[i - 1]
            if prev_len <= 0:
                n_bars = 0
            else:
                n_bars = int(math.floor(max(0.0, cur_start - prev_start) / prev_len + 1e-6))
            total_bars += max(0, n_bars)
            self.prefix_bars.append(total_bars)

    def _bar_len(self, numerator: int, denominator: int) -> float:
        # resolution is ticks per quarter note. A denominator-4 note is one quarter.
        return float(self.resolution) * 4.0 * float(numerator) / float(denominator)

    def tick_to_bar_pos(self, tick: float) -> Tuple[int, int]:
        tick = max(0.0, float(tick))
        i = bisect_right(self.ts_times, tick) - 1
        i = max(0, min(i, len(self.ts_times) - 1))
        start = self.ts_times[i]
        bar_len = max(1e-8, self.bar_lengths[i])
        local = max(0.0, tick - start)
        local_bar = int(math.floor(local / bar_len + 1e-9))
        pos_tick = local - local_bar * bar_len
        pos_frac = max(0.0, min(1.0 - 1e-9, pos_tick / bar_len))
        pos_id = int(math.floor(pos_frac * self.metric_pos_bins)) + 1
        pos_id = max(1, min(self.metric_pos_bins, pos_id))
        bar_id = int(self.prefix_bars[i] + local_bar) + 1  # 1-based; 0 reserved
        return bar_id, pos_id


def stringify_expr_annotation(ann: Any) -> str:
    """Stable-ish label for MusPyExpress Annotation objects."""
    inner = get_attr(ann, ["annotation", "value", "text", "object"], None)
    obj = inner if inner is not None else ann
    cls_name = obj.__class__.__name__

    if isinstance(obj, (str, int, float, bool)):
        return f"Text:{str(obj)}"

    parts: List[str] = []
    for key in [
        "text", "content", "value", "type", "subtype", "mark", "symbol", "name",
        "number", "tempo", "qpm", "bpm", "dynamic", "label", "kind",
    ]:
        if hasattr(obj, key):
            v = getattr(obj, key)
            if v is not None and not callable(v):
                s = str(v).strip()
                if s and s not in parts:
                    parts.append(s)

    if not parts:
        d = getattr(obj, "__dict__", {})
        for k, v in sorted(d.items()):
            if k.startswith("_") or k in {"time", "duration", "xml_position"}:
                continue
            if v is not None and not callable(v):
                s = str(v).strip()
                if s and s not in parts:
                    parts.append(s)
            if len(parts) >= 3:
                break

    return f"{cls_name}:{'|'.join(parts)}" if parts else cls_name


def annotation_time_duration(ann: Any) -> Tuple[float, float]:
    inner = get_attr(ann, ["annotation", "value", "object"], None)
    t = get_attr(ann, ["time", "onset", "start"], None)
    d = get_attr(ann, ["duration", "length"], None)
    if d is None and inner is not None:
        d = get_attr(inner, ["duration", "length"], None)
    return safe_float(t, 0.0), max(0.0, safe_float(d, 0.0))


def annotations_to_exprs(
    annotations: List[Any],
    converter: TimeConverter,
    metric: MetricConverter,
    max_seconds: float,
) -> List[RawExpr]:
    exprs: List[RawExpr] = []
    for ann in annotations:
        t_raw, d_raw = annotation_time_duration(ann)
        t_sec = converter.to_seconds(t_raw)
        if t_sec < 0 or t_sec > max_seconds:
            continue
        d_sec = converter.duration_to_seconds(t_raw, d_raw)
        d_sec = max(0.0, min(d_sec, max_seconds - t_sec))
        metric_tick = converter.raw_time_to_metric_tick(t_raw)
        bar_id, pos_id = metric.tick_to_bar_pos(metric_tick)
        exprs.append(RawExpr(t_sec, stringify_expr_annotation(ann), d_sec, metric_tick, bar_id, pos_id))
    exprs.sort(key=lambda x: (x.time, x.value, x.duration))
    return exprs


def parse_one_file_tracklevel(
    muspy: Any,
    path: Path,
    csv_index: int,
    annotation_source: str,
    max_seconds: float,
    min_notes: int,
    keep_empty_after_truncation: bool,
    metric_pos_bins: int,
) -> Tuple[List[RawExample], Dict[str, int]]:
    """Parse one MXL/XML file and return track-level examples."""
    music = muspy.read_musicxml(path)
    converter = TimeConverter(music)
    metric = MetricConverter(music, resolution=converter.resolution, metric_pos_bins=metric_pos_bins)

    tracks = list(get_attr(music, ["tracks"], []) or [])
    score_annotations = list(get_attr(music, ["annotations"], []) or [])
    score_exprs = annotations_to_exprs(score_annotations, converter, metric, max_seconds)

    stats = {
        "tracks_seen": len(tracks),
        "eligible_annotation_tracks_before_truncation": 0,
        "written_examples": 0,
        "tracks_without_notes_after_truncation": 0,
        "tracks_without_expr_after_truncation": 0,
    }
    examples: List[RawExample] = []

    for track_index, track in enumerate(tracks):
        track_annotations = list(get_attr(track, ["annotations"], []) or [])

        if annotation_source == "track_only":
            eligible = len(track_annotations) > 0
            target_annotations = track_annotations
            target_score_count = 0
        elif annotation_source == "track_plus_score":
            eligible = len(track_annotations) > 0
            target_annotations = track_annotations
            target_score_count = len(score_annotations)
        elif annotation_source == "track_or_score":
            eligible = (len(track_annotations) + len(score_annotations)) > 0
            target_annotations = track_annotations
            target_score_count = len(score_annotations)
        else:
            raise ValueError(f"Bad annotation source: {annotation_source}")

        if not eligible:
            continue
        stats["eligible_annotation_tracks_before_truncation"] += 1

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
            if t_sec < 0 or t_sec > max_seconds:
                continue
            d_sec = converter.duration_to_seconds(t_raw, d_raw)
            d_sec = max(0.0, min(d_sec, max_seconds - t_sec))
            vel = max(0, min(127, safe_int(get_attr(note, ["velocity"], 64), 64)))
            metric_tick = converter.raw_time_to_metric_tick(t_raw)
            bar_id, pos_id = metric.tick_to_bar_pos(metric_tick)
            notes.append(RawNote(t_sec, pitch, d_sec, vel, instrument, metric_tick, bar_id, pos_id))

        if len(notes) < min_notes:
            stats["tracks_without_notes_after_truncation"] += 1
            continue
        notes.sort(key=lambda x: (x.time, x.pitch, x.duration))

        exprs = annotations_to_exprs(target_annotations, converter, metric, max_seconds)
        if annotation_source in {"track_plus_score", "track_or_score"}:
            exprs.extend(score_exprs)
            exprs.sort(key=lambda x: (x.time, x.value, x.duration))

        if not exprs:
            stats["tracks_without_expr_after_truncation"] += 1
            if not keep_empty_after_truncation:
                continue

        examples.append(
            RawExample(
                source=str(path),
                csv_index=csv_index,
                track_index=track_index,
                track_name=track_name,
                program=program,
                is_drum=is_drum,
                n_track_annotations_before_truncation=len(track_annotations),
                n_score_annotations_before_truncation=target_score_count,
                notes=notes,
                exprs=exprs,
            )
        )
        stats["written_examples"] += 1

    return examples, stats


def parse_one_file_with_timeout(
    muspy: Any,
    path: Path,
    csv_index: int,
    annotation_source: str,
    max_seconds: float,
    min_notes: int,
    keep_empty_after_truncation: bool,
    timeout_seconds: int,
    metric_pos_bins: int,
) -> Tuple[List[RawExample], Dict[str, int]]:
    """Run parse_one_file_tracklevel with a Unix alarm timeout."""
    if timeout_seconds and timeout_seconds > 0:
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(timeout_seconds)
        try:
            return parse_one_file_tracklevel(
                muspy=muspy,
                path=path,
                csv_index=csv_index,
                annotation_source=annotation_source,
                max_seconds=max_seconds,
                min_notes=min_notes,
                keep_empty_after_truncation=keep_empty_after_truncation,
                metric_pos_bins=metric_pos_bins,
            )
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)

    return parse_one_file_tracklevel(
        muspy=muspy,
        path=path,
        csv_index=csv_index,
        annotation_source=annotation_source,
        max_seconds=max_seconds,
        min_notes=min_notes,
        keep_empty_after_truncation=keep_empty_after_truncation,
        metric_pos_bins=metric_pos_bins,
    )


def raw_example_to_dict(ex: RawExample) -> Dict[str, Any]:
    return {
        "source": ex.source,
        "csv_index": ex.csv_index,
        "track_index": ex.track_index,
        "track_name": ex.track_name,
        "program": ex.program,
        "is_drum": ex.is_drum,
        "n_track_annotations_before_truncation": ex.n_track_annotations_before_truncation,
        "n_score_annotations_before_truncation": ex.n_score_annotations_before_truncation,
        "notes": [asdict(n) for n in ex.notes],
        "exprs": [asdict(e) for e in ex.exprs],
    }
