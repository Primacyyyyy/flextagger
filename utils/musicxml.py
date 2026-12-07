from __future__ import annotations

import argparse
import csv
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from lxml import etree


DYNAMIC_TAGS = {
    "p", "pp", "ppp", "pppp", "ppppp", "pppppp",
    "f", "ff", "fff", "ffff", "fffff", "ffffff",
    "mp", "mf", "sf", "sfp", "sfpp", "fp", "rf", "rfz", "sfz", "sffz", "fz",
}


ARTICULATION_MAP = {
    "accent": "accent",
    "staccato": "staccato",
    "staccatissimo": "staccatissimo",
    "tenuto": "tenuto",
    "detached-legato": "detached-legato",
    "strong-accent": "strong-accent",
    "marcato": "strong-accent",
    "spiccato": "spiccato",
}


ORNAMENT_MAP = {
    "trill": "trill-mark",
    "trill-mark": "trill-mark",
    "turn": "turn",
    "inverted-turn": "inverted-turn",
    "mordent": "mordent",
    "inverted-mordent": "inverted-mordent",
}


TEMPO_TEXT_WHITELIST = {
    "rit", "rit.", "ritard", "ritard.", "ritardando", "rall", "rall.", "rallentando",
    "accel", "accel.", "accelerando", "a tempo", "tempo primo", "tempo i",
    "rubato", "meno mosso", "piu mosso", "più mosso", "stringendo",
    "largo", "lento", "adagio", "andante", "moderato", "allegro", "presto", "vivace",
}


TEMPO_WORD_BPM = {
    "larghissimo": 24, "grave": 35, "largo": 50, "lento": 52, "larghetto": 63,
    "adagio": 66, "adagietto": 72, "andante": 92, "andantino": 94,
    "andante moderato": 100, "moderato": 112, "allegretto": 116,
    "allegro moderato": 116, "allegro": 138, "allegro assai": 144,
    "molto allegro": 152, "vivo": 160, "vivace": 166, "allegro vivace": 172,
    "allegrissimo": 172, "presto": 184, "prestissimo": 200,
}


TECHNIQUE_TEXT_WHITELIST = {
    "pizz", "pizz.", "arco", "legato", "dolce", "espressivo", "expressivo", "cantabile",
    "sostenuto", "sempre", "simile", "con sord", "con sord.", "senza sord", "senza sord.",
    "solo", "tutti",
}


BAD_TEXT_PATTERNS = [
    re.compile(r"^['\"]?.*oboe.*['\"]?$", re.I),
    re.compile(r"^['\"]?.*trumpet.*['\"]?$", re.I),
    re.compile(r"^['\"]?.*clarinet.*['\"]?$", re.I),
    re.compile(r"^['\"]?.*flute.*['\"]?$", re.I),
    re.compile(r"^['\"]?.*violin.*['\"]?$", re.I),
    re.compile(r"^['\"]?.*cello.*['\"]?$", re.I),
    re.compile(r"^['\"]?.*piano.*['\"]?$", re.I),
    re.compile(r".*\b(18|19|20)\d{2}\b.*"),
    re.compile(r".*\barranged\b.*", re.I),
    re.compile(r".*\bby\b.*", re.I),
    re.compile(r".*\bpraise\b.*", re.I),
    re.compile(r".*\blord\b.*", re.I),
    re.compile(r".*\btheme\b.*", re.I),
]


CHORD_KIND_MAP = {
    "": "major", "maj": "major", "ma": "major", "M": "major",
    "m": "minor", "min": "minor", "mi": "minor", "-": "minor",
    "7": "dominant", "dom": "dominant", "dom7": "dominant",
    "maj7": "major-seventh", "M7": "major-seventh", "ma7": "major-seventh",
    "m7": "minor-seventh", "min7": "minor-seventh", "mi7": "minor-seventh",
    "dim": "diminished", "o": "diminished",
    "dim7": "diminished-seventh", "o7": "diminished-seventh",
    "m7b5": "half-diminished", "0": "half-diminished",
    "aug": "augmented", "+": "augmented",
    "6": "major-sixth", "m6": "minor-sixth", "min6": "minor-sixth",
    "9": "dominant-ninth", "maj9": "major-ninth", "m9": "minor-ninth",
    "11": "dominant-11th", "13": "dominant-13th",
    "5": "power",
    "sus": "suspended-fourth", "sus4": "suspended-fourth", "sus2": "suspended-second",
    "add9": "major", "2": "suspended-second",
}


def tempo_word_to_bpm(text: str) -> Optional[float]:
    t = clean_string(text).lower().strip()
    if not t:
        return None
    if t in TEMPO_WORD_BPM:
        return float(TEMPO_WORD_BPM[t])
    # Longest known phrase that appears in the text wins (e.g. "allegro moderato").
    for word in sorted(TEMPO_WORD_BPM, key=len, reverse=True):
        if word in t:
            return float(TEMPO_WORD_BPM[word])
    return None


def read_text_from_musicxml(path: Path) -> Tuple[bytes, str]:
    path = Path(path)
    if path.suffix.lower() == ".mxl":
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            candidates = [n for n in names if n.lower().endswith((".xml", ".musicxml")) and not n.startswith("META-INF/")]
            if not candidates:
                try:
                    container = etree.fromstring(zf.read("META-INF/container.xml"))
                    rootfile = container.xpath("//*[local-name()='rootfile']/@full-path")
                    candidates = [str(rootfile[0])] if rootfile else []
                except Exception:
                    candidates = []
            if not candidates:
                raise ValueError(f"No MusicXML score found inside compressed MXL: {path}")
            name = candidates[0]
            return zf.read(name), f"{path}!{name}"
    return path.read_bytes(), str(path)


def write_musicxml(path: Path, tree: etree._ElementTree) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(str(path), encoding="UTF-8", xml_declaration=True, pretty_print=True)


def ns_tag(root: etree._Element, local: str) -> str:
    if root.tag.startswith("{"):
        ns = root.tag.split("}", 1)[0][1:]
        return f"{{{ns}}}{local}"
    return local


def local_name(el: etree._Element) -> str:
    return etree.QName(el).localname


def find_children(el: etree._Element, local: str) -> List[etree._Element]:
    return [c for c in el if local_name(c) == local]


def find_first(el: etree._Element, local: str) -> Optional[etree._Element]:
    for c in el.iter():
        if local_name(c) == local:
            return c
    return None


def parse_int_text(el: Optional[etree._Element], default: int) -> int:
    if el is None or el.text is None:
        return default
    try:
        return int(float(str(el.text).strip()))
    except Exception:
        return default


def parse_float_text(el: Optional[etree._Element], default: float) -> float:
    if el is None or el.text is None:
        return default
    try:
        return float(str(el.text).strip())
    except Exception:
        return default


def get_parts(root: etree._Element) -> List[etree._Element]:
    return [el for el in root.iter() if local_name(el) == "part"]


def get_measure_meta(part: etree._Element) -> List[Dict[str, Any]]:
    measures = find_children(part, "measure")
    divisions = 1
    beats = 4
    beat_type = 4
    tempo = 120.0
    start_div = 0.0
    start_sec = 0.0
    out: List[Dict[str, Any]] = []

    for idx, m in enumerate(measures):
        for attr in find_children(m, "attributes"):
            div_el = find_first(attr, "divisions")
            if div_el is not None:
                divisions = max(1, parse_int_text(div_el, divisions))
            time_el = find_first(attr, "time")
            if time_el is not None:
                beats = max(1, parse_int_text(find_first(time_el, "beats"), beats))
                beat_type = max(1, parse_int_text(find_first(time_el, "beat-type"), beat_type))

        for sound in [el for el in m.iter() if local_name(el) == "sound"]:
            if "tempo" in sound.attrib:
                try:
                    tempo = max(1e-3, float(sound.attrib["tempo"]))
                except Exception:
                    pass
        per_min = find_first(m, "per-minute")
        if per_min is not None:
            tempo = max(1e-3, parse_float_text(per_min, tempo))

        meas_quarters = float(beats) * 4.0 / float(beat_type)
        dur_div = max(1.0, meas_quarters * float(divisions))
        dur_sec = meas_quarters * 60.0 / float(tempo)
        out.append({
            "index": idx,
            "measure": m,
            "number": m.attrib.get("number", str(idx + 1)),
            "divisions": divisions,
            "beats": beats,
            "beat_type": beat_type,
            "tempo": tempo,
            "duration_divs": dur_div,
            "start_divs": start_div,
            "end_divs": start_div + dur_div,
            "start_sec": start_sec,
            "end_sec": start_sec + dur_sec,
        })
        start_div += dur_div
        start_sec += dur_sec
    return out


def remove_existing_expression_directions(part: etree._Element) -> int:
    removed = 0
    for m in find_children(part, "measure"):
        for child in list(m):
            lname = local_name(child)
            # Only in-measure expression carriers. Do not touch credit/title metadata.
            if lname in {"direction", "harmony"}:
                m.remove(child)
                removed += 1
            elif lname == "note":
                # Remove note-level expressive notations that we may regenerate.
                for notations in find_children(child, "notations"):
                    for sub in list(notations):
                        if local_name(sub) in {"articulations", "ornaments", "fermata"}:
                            notations.remove(sub)
                            removed += 1
    return removed


def remove_existing_expression_directions_in_time_window(
    part: etree._Element,
    measures: Sequence[Dict[str, Any]],
    center_sec: float,
    radius_sec: float,
) -> int:
    """Remove existing in-measure expression carriers only in measures overlapping a time window.

    This helper can remove existing annotations locally:
    it preserves the original score markings outside the user-controlled region,
    while allowing the controlled model to rewrite the local area.
    """
    lo = float(center_sec) - float(radius_sec)
    hi = float(center_sec) + float(radius_sec)
    removed = 0
    for meta in measures:
        # Remove by measure overlap. MusicXML directions do not always have
        # reliable absolute offsets, so measure-level removal is safer.
        if float(meta.get("end_sec", 0.0)) < lo or float(meta.get("start_sec", 0.0)) > hi:
            continue
        m = meta["measure"]
        for child in list(m):
            lname = local_name(child)
            if lname in {"direction", "harmony"}:
                m.remove(child)
                removed += 1
            elif lname == "note":
                for notations in find_children(child, "notations"):
                    for sub in list(notations):
                        if local_name(sub) in {"articulations", "ornaments", "fermata"}:
                            notations.remove(sub)
                            removed += 1
    return removed


def _direction_offset_divs(direction: etree._Element) -> int:
    """Best-effort MusicXML direction offset in divisions within the measure."""
    for child in direction:
        if local_name(child) == "offset":
            return parse_int_text(child, 0)
    return 0


def _norm_text_kind(text: str) -> str:
    """Map existing <words> text to the same coarse kind used for predicted events."""
    val = (text or "").strip().strip('"').strip("'")
    low = val.lower()
    if low in TEMPO_TEXT_WHITELIST:
        return "tempo"
    if low in TECHNIQUE_TEXT_WHITELIST:
        return "text"
    # If it looks like an MM marking, treat it as tempo.
    if re.search(r"\b\d{2,3}\b", low) and len(low) <= 16:
        return "tempo"
    return "text"


def _direction_type_kinds(dtype: etree._Element) -> List[str]:
    """Return coarse expression kinds contained in one <direction-type>."""
    kinds: List[str] = []
    for el in dtype.iter():
        lname = local_name(el)
        if lname == "dynamics":
            kinds.append("dynamic")
        elif lname == "wedge":
            kinds.append("wedge")
        elif lname == "pedal":
            kinds.append("pedal")
        elif lname == "metronome":
            kinds.append("tempo")
        elif lname == "words":
            kinds.append(_norm_text_kind(el.text or ""))
        elif lname == "fermata":
            kinds.append("fermata")
    return list(dict.fromkeys(kinds))


def _drop_empty_notations(note: etree._Element) -> None:
    for notations in list(find_children(note, "notations")):
        if len(notations) == 0:
            parent = notations.getparent()
            if parent is not None:
                parent.remove(notations)


def remove_same_kind_at_position(
    root: etree._Element,
    measures: Sequence[Dict[str, Any]],
    measure_index: int,
    offset_divs: int,
    kind: str,
    tolerance_divs: int = 2,
) -> int:
    """Remove only original expression annotations with the same coarse kind at the same position.

    This implements the desired overlay semantics:
      keep original score expressions by default;
      if a prediction is placed at the same measure/offset and has the same kind
      (dynamic, wedge, articulation, ornament, tempo/text, pedal, fermata),
      remove that original marking first so the prediction replaces it.
    """
    if measure_index < 0 or measure_index >= len(measures):
        return 0
    kind = str(kind or "").lower()
    tol = max(0, int(tolerance_divs))
    measure = measures[measure_index]["measure"]
    removed = 0

    # Direction-level expressions.
    for child in list(measure):
        if local_name(child) != "direction":
            continue
        off = _direction_offset_divs(child)
        if abs(int(off) - int(offset_divs)) > tol:
            continue
        for dtype in list(find_children(child, "direction-type")):
            kinds = _direction_type_kinds(dtype)
            if kind in kinds:
                child.remove(dtype)
                removed += 1
        # If the direction has no direction-type left, remove the carrier.
        if not find_children(child, "direction-type"):
            parent = child.getparent()
            if parent is not None:
                parent.remove(child)

    # Note-level expressions: attach_notation writes to the nearest note, so
    # replacement should also target the nearest note at this position.
    if kind in {"articulation", "ornament", "fermata"}:
        notes = get_note_positions(measure)
        if notes:
            note_off, note = min(notes, key=lambda p: abs(p[0] - int(offset_divs)))
            if abs(int(note_off) - int(offset_divs)) <= max(tol, 1):
                for notations in list(find_children(note, "notations")):
                    if kind == "articulation":
                        for cont in list(find_children(notations, "articulations")):
                            for sub in list(cont):
                                cont.remove(sub)
                                removed += 1
                            if len(cont) == 0:
                                notations.remove(cont)
                    elif kind == "ornament":
                        for cont in list(find_children(notations, "ornaments")):
                            for sub in list(cont):
                                cont.remove(sub)
                                removed += 1
                            if len(cont) == 0:
                                notations.remove(cont)
                    elif kind == "fermata":
                        for sub in list(notations):
                            if local_name(sub) == "fermata":
                                notations.remove(sub)
                                removed += 1
                _drop_empty_notations(note)
    return removed


def read_events(path: Path) -> List[Dict[str, Any]]:
    path = Path(path)
    rows: List[Dict[str, Any]] = []
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            rows.extend(dict(r) for r in csv.DictReader(f))
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict) and isinstance(obj.get("events"), list):
                ex_id = obj.get("example_id", "")
                for i, ev in enumerate(obj["events"]):
                    r = dict(ev)
                    r.setdefault("example_id", ex_id)
                    r.setdefault("rank", i)
                    rows.append(r)
            elif isinstance(obj, dict):
                rows.append(obj)
    return rows


def maybe_float(row: Dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        v = row.get(key, default)
        if v is None or v == "":
            return default
        return float(v)
    except Exception:
        return default


def maybe_int(row: Dict[str, Any], key: str, default: int = 0) -> int:
    try:
        v = row.get(key, default)
        if v is None or v == "":
            return default
        return int(float(v))
    except Exception:
        return default


def clean_string(s: str) -> str:
    s = str(s or "").strip()
    s = re.sub(r"^[<\[]|[>\]]$", "", s)
    s = s.strip()
    if (len(s) >= 2) and ((s[0] == s[-1] == '"') or (s[0] == s[-1] == "'")):
        s = s[1:-1].strip()
    return s


def split_value_name(value_name: str, category_hint: str = "") -> Tuple[str, str]:
    s = clean_string(value_name)
    # Common debug string forms: Text:"Oboes", Dynamic:f, Articulation:accent
    if ":" in s:
        a, b = s.split(":", 1)
        return clean_string(a), clean_string(b)
    if "/" in s:
        a, b = s.split("/", 1)
        return clean_string(a), clean_string(b)
    if "_" in s:
        a, b = s.split("_", 1)
        if a.lower() in {"dynamic", "dynamics", "tempo", "pedal", "wedge", "hairpin", "text", "ornament", "articulation", "fermata"}:
            return clean_string(a), clean_string(b)
    return clean_string(category_hint or ""), s


def sanitize_dynamic(value: str) -> Optional[str]:
    v = clean_string(value).lower()
    v = v.replace("dynamic", "").replace(":", "").strip()
    v = re.sub(r"[^a-z]", "", v)
    return v if v in DYNAMIC_TAGS else None


def normalized_event(row: Dict[str, Any], keep_text: bool = False) -> Tuple[Optional[Dict[str, str]], Optional[str]]:
    """Return normalized event {kind,value,label} or a skip reason."""
    value_name = str(row.get("value_name", "") or row.get("value", "") or row.get("control_value_name", "") or "")
    category_hint = str(row.get("control_type", "") or row.get("category", "") or row.get("category_name", "") or "")
    cat, val = split_value_name(value_name, category_hint)
    if (not val or val == "0") and row.get("control_value"):
        val = clean_string(str(row["control_value"]))
    cat_l = clean_string(cat).lower()
    val = clean_string(val)
    val_l = val.lower()

    # --- Extended categories present in this vocab that have a concrete MusicXML
    # representation. Gated strictly on the category name and evaluated BEFORE the
    # dynamic sanitizer, otherwise e.g. the "F" major chord would be read as forte
    # and the arpeggio value "0" would be dropped by the empty-value guard below.
    if cat_l == "chordsymbol":
        if not val:
            return None, "empty_chord"
        return {"kind": "harmony", "value": val, "label": val}, None
    if cat_l == "slurspanner" or cat_l in {"slur", "slurs"}:
        return {"kind": "slur", "value": "slur", "label": "slur"}, None
    if cat_l == "tremolo":
        tv = val_l if val_l in {"single", "start", "stop"} else "single"
        return {"kind": "tremolo", "value": tv, "label": "tremolo-" + tv}, None
    if cat_l == "arpeggio":
        return {"kind": "arpeggio", "value": (val or "0"), "label": "arpeggio"}, None

    if not val or val_l in {"0", "pad", "none", "null", "nan", "<pad>", "<none>"}:
        return None, "empty_value"

    dyn = sanitize_dynamic(val)
    if dyn is not None or cat_l in {"dynamic", "dynamics", "dynamicmark", "dynamicsmark"}:
        dyn = dyn or sanitize_dynamic(value_name) or "mf"
        return {"kind": "dynamic", "value": dyn, "label": dyn}, None

    if cat_l in {"wedge", "hairpin", "hairpins", "crescendo", "diminuendo", "wedgeannotation"} or any(k in val_l for k in ["crescendo", "cresc", "diminuendo", "dim.", "decresc"]):
        if "cres" in val_l:
            v = "crescendo"
        elif "dim" in val_l or "decresc" in val_l:
            v = "diminuendo"
        else:
            v = "stop"
        return {"kind": "wedge", "value": v, "label": v}, None

    if cat_l in {"pedal", "pedalmark", "pedaling"} or "pedal" in val_l or val_l in {"ped", "ped.", "*"}:
        v = "stop" if any(k in val_l for k in ["stop", "off", "release", "up", "*"]) else "start"
        return {"kind": "pedal", "value": v, "label": f"pedal-{v}"}, None

    if cat_l == "fermata" or "fermata" in val_l:
        return {"kind": "fermata", "value": "normal", "label": "fermata"}, None

    if cat_l in {"articulation", "articulations", "articulationmark"} or val_l in ARTICULATION_MAP:
        key = val_l.replace("_", "-")
        # MusPyExpress-like names may contain hyphenated suffixes.
        for k, mapped in ARTICULATION_MAP.items():
            if k in key:
                return {"kind": "articulation", "value": mapped, "label": mapped}, None
        return None, "unsupported_articulation"

    if cat_l in {"ornament", "ornaments", "ornamentmark"} or any(k in val_l for k in ORNAMENT_MAP):
        key = val_l.replace("_", "-")
        for k, mapped in ORNAMENT_MAP.items():
            if k in key:
                return {"kind": "ornament", "value": mapped, "label": mapped}, None
        return None, "unsupported_ornament"

    # Tempo can be text-like but should remain a clean direction.
    if cat_l in {"tempo", "metronome", "metronomemark", "tempochange"} or val_l in TEMPO_TEXT_WHITELIST or re.search(r"(?:q|quarter|♩)\s*=\s*\d+", val_l):
        return {"kind": "tempo", "value": val, "label": val}, None

    # Free text is dangerous: in real PDMX/MusicXML it often includes lyrics,
    # instrument labels, credits, and unrelated metadata. Keep only whitelisted
    # expression/technique text unless the user explicitly enables --keep-text.
    if cat_l in {"text", "words", "direction", "textexpression", "text-expression", "expressiontext", ""}:
        if any(p.search(val) for p in BAD_TEXT_PATTERNS):
            return None, "metadata_or_lyric_text"
        if val_l in TEMPO_TEXT_WHITELIST:
            return {"kind": "tempo", "value": val, "label": val}, None
        if val_l in TECHNIQUE_TEXT_WHITELIST:
            return {"kind": "text", "value": val, "label": val}, None
        if keep_text:
            # Keep only short strings to avoid the diagonal wall of text.
            if len(val) <= 18 and len(val.split()) <= 3:
                return {"kind": "text", "value": val, "label": val}, None
            return None, "long_text"
        return None, "free_text_filtered"

    return None, f"unsupported_category:{cat or 'unknown'}"


def choose_measure_and_offset(row: Dict[str, Any], measures: Sequence[Dict[str, Any]], metric_pos_bins: int) -> Tuple[int, int]:
    if not measures:
        raise ValueError("Selected MusicXML part has no measures")
    has_bar = any(k in row and str(row.get(k, "")).strip() not in {"", "None", "nan"} for k in ["metric_bar_id", "bar_id"])
    has_pos = any(k in row and str(row.get(k, "")).strip() not in {"", "None", "nan"} for k in ["metric_pos_id", "pos_id"])
    if has_bar:
        # metric_bar_id and metric_pos_id come from the training preprocessing.
        # They are 1-based (0 is special/pad), so convert them back to MusicXML
        # measure index and within-measure fraction here.
        bar_id = maybe_int(row, "metric_bar_id", maybe_int(row, "bar_id", 0))
        idx = max(0, min(len(measures) - 1, bar_id - 1))
        pos_id = maybe_int(row, "metric_pos_id", maybe_int(row, "pos_id", 0)) if has_pos else 0
        frac = max(0.0, min(1.0, float(max(0, pos_id - 1)) / float(max(1, metric_pos_bins))))
        offset = int(round(frac * float(measures[idx]["duration_divs"])))
        return idx, max(0, offset)

    sec: Optional[float] = None
    if row.get("abs_time_sec", "") != "":
        sec = maybe_float(row, "abs_time_sec", 0.0)
    if sec is None:
        sec = maybe_float(row, "abs_time_bin", 0.0) * maybe_float(row, "time_quant", 0.1)
    for i, m in enumerate(measures):
        if sec <= float(m["end_sec"]):
            span = max(1e-9, float(m["end_sec"]) - float(m["start_sec"]))
            frac = max(0.0, min(1.0, (sec - float(m["start_sec"])) / span))
            offset = int(round(frac * float(m["duration_divs"])))
            return i, max(0, offset)
    return len(measures) - 1, int(round(float(measures[-1]["duration_divs"])))


def insert_direction(measure: etree._Element, direction: etree._Element) -> None:
    insert_at = 0
    for i, child in enumerate(list(measure)):
        lname = local_name(child)
        if lname in {"attributes", "direction", "print", "barline"}:
            insert_at = i + 1
        else:
            break
    measure.insert(insert_at, direction)


def make_words_direction(root: etree._Element, text: str, offset_divs: int, placement: str = "above") -> etree._Element:
    direction = etree.Element(ns_tag(root, "direction"), placement=placement)
    dtype = etree.SubElement(direction, ns_tag(root, "direction-type"))
    words = etree.SubElement(dtype, ns_tag(root, "words"))
    words.text = text
    off = etree.SubElement(direction, ns_tag(root, "offset"))
    off.text = str(max(0, int(offset_divs)))
    return direction


def make_direction(root: etree._Element, norm: Dict[str, str], offset_divs: int, placement: str = "above") -> etree._Element:
    kind = norm["kind"]
    val = norm["value"]
    direction = etree.Element(ns_tag(root, "direction"), placement=placement)
    dtype = etree.SubElement(direction, ns_tag(root, "direction-type"))

    if kind == "dynamic":
        dynamics = etree.SubElement(dtype, ns_tag(root, "dynamics"))
        etree.SubElement(dynamics, ns_tag(root, val))
    elif kind == "wedge":
        wedge = etree.SubElement(dtype, ns_tag(root, "wedge"))
        wedge.attrib["type"] = val
    elif kind == "pedal":
        pedal = etree.SubElement(dtype, ns_tag(root, "pedal"))
        pedal.attrib["type"] = val
    elif kind == "fermata":
        ferm = etree.SubElement(dtype, ns_tag(root, "fermata"))
        ferm.text = "normal"
    elif kind == "tempo":
        # "q=150" -> metronome + sound. An Italian term (Adagio/Allegro/...) is shown
        # as words AND given a <sound tempo> so the marking actually changes playback
        # tempo instead of being inert display text.
        m = re.search(r"(?:q|quarter|♩)\s*=\s*(\d+(?:\.\d+)?)", val.lower())
        if m:
            met = etree.SubElement(dtype, ns_tag(root, "metronome"))
            bu = etree.SubElement(met, ns_tag(root, "beat-unit"))
            bu.text = "quarter"
            pm = etree.SubElement(met, ns_tag(root, "per-minute"))
            pm.text = str(int(float(m.group(1))))
            sound = etree.SubElement(direction, ns_tag(root, "sound"))
            sound.attrib["tempo"] = str(float(m.group(1)))
        else:
            words = etree.SubElement(dtype, ns_tag(root, "words"))
            words.text = val
            bpm = tempo_word_to_bpm(val)
            if bpm is not None:
                sound = etree.SubElement(direction, ns_tag(root, "sound"))
                sound.attrib["tempo"] = str(int(bpm))
    else:  # whitelisted technique text
        words = etree.SubElement(dtype, ns_tag(root, "words"))
        words.text = val

    off = etree.SubElement(direction, ns_tag(root, "offset"))
    off.text = str(max(0, int(offset_divs)))
    return direction


def note_has_rest(note: etree._Element) -> bool:
    return any(local_name(c) == "rest" for c in note)


def note_duration(note: etree._Element) -> int:
    return parse_int_text(find_first(note, "duration"), 0)


def note_is_chord(note: etree._Element) -> bool:
    return any(local_name(c) == "chord" for c in note)


def get_note_positions(measure: etree._Element) -> List[Tuple[int, etree._Element]]:
    pos = 0
    out: List[Tuple[int, etree._Element]] = []
    for child in measure:
        lname = local_name(child)
        if lname == "backup":
            pos -= parse_int_text(find_first(child, "duration"), 0)
        elif lname == "forward":
            pos += parse_int_text(find_first(child, "duration"), 0)
        elif lname == "note":
            if not note_has_rest(child):
                out.append((max(0, pos), child))
            if not note_is_chord(child):
                pos += note_duration(child)
    return out


def attach_notation(root: etree._Element, measure: etree._Element, offset: int, kind: str, value: str) -> bool:
    notes = get_note_positions(measure)
    if not notes:
        return False
    _, note = min(notes, key=lambda p: abs(p[0] - offset))
    notations = find_first(note, "notations")
    if notations is None or local_name(notations) != "notations":
        notations = etree.SubElement(note, ns_tag(root, "notations"))
    if kind == "articulation":
        container = find_first(notations, "articulations")
        if container is None or local_name(container) != "articulations":
            container = etree.SubElement(notations, ns_tag(root, "articulations"))
        # Avoid duplicates on same note.
        if not any(local_name(c) == value for c in container):
            etree.SubElement(container, ns_tag(root, value))
        return True
    if kind == "ornament":
        container = find_first(notations, "ornaments")
        if container is None or local_name(container) != "ornaments":
            container = etree.SubElement(notations, ns_tag(root, "ornaments"))
        if not any(local_name(c) == value for c in container):
            etree.SubElement(container, ns_tag(root, value))
        return True
    if kind == "tremolo":
        container = find_first(notations, "ornaments")
        if container is None or local_name(container) != "ornaments":
            container = etree.SubElement(notations, ns_tag(root, "ornaments"))
        if not any(local_name(c) == "tremolo" for c in container):
            trem = etree.SubElement(container, ns_tag(root, "tremolo"))
            trem.attrib["type"] = value if value in {"single", "start", "stop"} else "single"
            trem.text = "3"  # number of tremolo beams
        return True
    if kind == "arpeggio":
        if not any(local_name(c) == "arpeggiate" for c in notations):
            etree.SubElement(notations, ns_tag(root, "arpeggiate"))
        return True
    if kind == "fermata":
        # A fermata is a note-level notation, NOT a <direction-type> child
        # (the latter is invalid MusicXML and renderers may drop it).
        if not any(local_name(c) == "fermata" for c in notations):
            ferm = etree.SubElement(notations, ns_tag(root, "fermata"))
            ferm.text = value if value else "normal"
        return True
    return False


def parse_chord_spec(spec: str) -> Optional[Dict[str, Any]]:
    """Parse a vocab chord token (e.g. "A", "Bm|m", "E7|7", "A#5|5") into root + kind."""
    s = clean_string(spec)
    label, _, code = s.partition("|")
    label = label.strip()
    code = code.strip()
    if not label:
        return None
    step = label[0].upper()
    if step not in {"A", "B", "C", "D", "E", "F", "G"}:
        return None
    i = 1
    alter = 0
    if i < len(label) and label[i] in "#b\u266f\u266d":
        alter = 1 if label[i] in "#\u266f" else -1
        i += 1
    suffix = label[i:].strip()  # quality shown to the player, e.g. "m", "7", "m7"
    kind_value = CHORD_KIND_MAP.get(code)
    if kind_value is None:
        kind_value = CHORD_KIND_MAP.get(suffix.lower(), "other")
    return {"step": step, "alter": alter, "kind_value": kind_value, "kind_text": suffix}


def make_harmony(root: etree._Element, spec: str, offset_divs: int) -> Optional[etree._Element]:
    parsed = parse_chord_spec(spec)
    if parsed is None:
        return None
    h = etree.Element(ns_tag(root, "harmony"))
    rootel = etree.SubElement(h, ns_tag(root, "root"))
    rs = etree.SubElement(rootel, ns_tag(root, "root-step"))
    rs.text = parsed["step"]
    if parsed["alter"]:
        ra = etree.SubElement(rootel, ns_tag(root, "root-alter"))
        ra.text = str(parsed["alter"])
    kindel = etree.SubElement(h, ns_tag(root, "kind"))
    if parsed["kind_text"]:
        # Preserve the displayed quality (e.g. "m7") even when the enum is coarse.
        kindel.attrib["text"] = parsed["kind_text"]
    kindel.text = parsed["kind_value"]
    off = etree.SubElement(h, ns_tag(root, "offset"))
    off.text = str(max(0, int(offset_divs)))
    return h


def insert_harmony(root: etree._Element, measure: etree._Element, offset: int, harmony: etree._Element) -> None:
    # A <harmony> is a measure-level sibling placed immediately before the note it
    # aligns with, so the chord symbol prints above that note.
    notes = get_note_positions(measure)
    if notes:
        _, note = min(notes, key=lambda p: abs(p[0] - int(offset)))
        note.addprevious(harmony)
        return
    insert_direction(measure, harmony)


def _add_slur(root: etree._Element, note: etree._Element, slur_type: str, number: int = 1) -> None:
    notations = find_first(note, "notations")
    if notations is None or local_name(notations) != "notations":
        notations = etree.SubElement(note, ns_tag(root, "notations"))
    if not any(local_name(c) == "slur" and c.get("type") == slur_type for c in notations):
        sl = etree.SubElement(notations, ns_tag(root, "slur"))
        sl.attrib["type"] = slur_type
        sl.attrib["number"] = str(number)


def attach_slur(root: etree._Element, measure: etree._Element, offset: int) -> bool:
    # A slur is a spanner: start on the nearest note, stop on the following note.
    # Point-based insertion approximates it as a short two-note slur.
    notes = get_note_positions(measure)
    if not notes:
        return False
    idx = min(range(len(notes)), key=lambda i: abs(notes[i][0] - int(offset)))
    _add_slur(root, notes[idx][1], "start", 1)
    if idx + 1 < len(notes):
        _add_slur(root, notes[idx + 1][1], "stop", 1)
    return True


def filter_and_normalize_events(
    rows: Sequence[Dict[str, Any]],
    keep_text: bool,
    min_expr_prob: float,
    max_events_per_measure: int,
    measures: Sequence[Dict[str, Any]],
    metric_pos_bins: int,
) -> Tuple[List[Tuple[Dict[str, Any], Dict[str, str], int, int]], Counter]:
    skipped: Counter = Counter()
    normalized: List[Tuple[Dict[str, Any], Dict[str, str], int, int]] = []
    per_measure_count: Counter = Counter()
    seen = set()

    # Prefer high-confidence and hard-forced rows when limiting clutter.
    def sort_key(r: Dict[str, Any]):
        hard = 0 if str(r.get("final_role", r.get("source", ""))).lower() == "hard_forced_expr" else 1
        return (maybe_float(r, "abs_time_sec", maybe_int(r, "abs_time_bin", 0)), hard, -maybe_float(r, "expr_prob", 0.0))

    for r in sorted(rows, key=sort_key):
        if min_expr_prob > 0 and r.get("final_role", "") != "hard_forced_expr":
            if "expr_prob" in r and maybe_float(r, "expr_prob", 1.0) < min_expr_prob:
                skipped["low_expr_prob"] += 1
                continue
        norm, reason = normalized_event(r, keep_text=keep_text)
        if norm is None:
            skipped[str(reason or "filtered")] += 1
            continue
        try:
            mi, off = choose_measure_and_offset(r, measures, metric_pos_bins=metric_pos_bins)
        except Exception:
            skipped["bad_position"] += 1
            continue
        key = (mi, int(off), norm["kind"], norm["value"])
        if key in seen:
            skipped["duplicate"] += 1
            continue
        seen.add(key)
        if max_events_per_measure > 0 and per_measure_count[mi] >= max_events_per_measure:
            skipped["max_events_per_measure"] += 1
            continue
        per_measure_count[mi] += 1
        normalized.append((dict(r), norm, mi, off))
    return normalized, skipped


def annotate_musicxml(
    source_musicxml: Path,
    events_path: Path,
    out_musicxml: Path,
    part_index: int = 0,
    metric_pos_bins: int = 48,
    placement: str = "above",
    remove_existing: bool = False,
    remove_existing_in_window: bool = False,
    remove_window_center_sec: float = 0.0,
    remove_window_radius_sec: float = 0.0,
    keep_text: bool = False,
    min_expr_prob: float = 0.0,
    max_events: int = 0,
    max_events_per_measure: int = 3,
    replace_same_kind_at_same_position: bool = False,
    same_position_tolerance_divs: int = 2,
) -> Dict[str, Any]:
    xml_bytes, source_name = read_text_from_musicxml(source_musicxml)
    parser = etree.XMLParser(remove_blank_text=False, recover=True)
    root = etree.fromstring(xml_bytes, parser=parser)
    tree = etree.ElementTree(root)
    parts = get_parts(root)
    if not parts:
        raise ValueError(f"No <part> elements found in {source_name}")
    if part_index < 0 or part_index >= len(parts):
        raise IndexError(f"part_index {part_index} out of range for {len(parts)} parts")
    part = parts[part_index]
    measures = get_measure_meta(part)
    if remove_existing:
        removed = remove_existing_expression_directions(part)
        removal_mode = "all"
    elif remove_existing_in_window:
        removed = remove_existing_expression_directions_in_time_window(
            part,
            measures,
            center_sec=float(remove_window_center_sec),
            radius_sec=float(remove_window_radius_sec),
        )
        removal_mode = "control_window"
    else:
        removed = 0
        removal_mode = "none"
    rows = read_events(events_path)

    normalized, skipped = filter_and_normalize_events(
        rows,
        keep_text=keep_text,
        min_expr_prob=min_expr_prob,
        max_events_per_measure=max_events_per_measure,
        measures=measures,
        metric_pos_bins=metric_pos_bins,
    )
    if max_events and max_events > 0:
        normalized = normalized[:max_events]

    inserted = 0
    attached = 0
    replaced_existing = 0
    kind_counter: Counter = Counter()
    for row, norm, mi, off in normalized:
        try:
            if replace_same_kind_at_same_position:
                replaced_existing += remove_same_kind_at_position(
                    root, measures, mi, off, norm["kind"],
                    tolerance_divs=int(same_position_tolerance_divs),
                )
            measure = measures[mi]["measure"]
            k = norm["kind"]
            if k in {"articulation", "ornament", "tremolo", "arpeggio", "fermata"}:
                if attach_notation(root, measure, off, k, norm["value"]):
                    attached += 1
                    kind_counter[k] += 1
                else:
                    skipped["attach_failed"] += 1
                continue
            if k == "slur":
                if attach_slur(root, measure, off):
                    attached += 1
                    kind_counter[k] += 1
                else:
                    skipped["attach_failed"] += 1
                continue
            if k == "harmony":
                harmony = make_harmony(root, norm["value"], off)
                if harmony is not None:
                    insert_harmony(root, measure, off, harmony)
                    inserted += 1
                    kind_counter[k] += 1
                else:
                    skipped["bad_chord"] += 1
                continue
            direction = make_direction(root, norm, off, placement=placement)
            insert_direction(measure, direction)
            inserted += 1
            kind_counter[norm["kind"]] += 1
        except Exception as exc:
            skipped[f"insert_error:{type(exc).__name__}"] += 1

    write_musicxml(out_musicxml, tree)
    summary = {
        "source_musicxml": str(source_musicxml),
        "source_inside_mxl": source_name,
        "events_path": str(events_path),
        "out_musicxml": str(out_musicxml),
        "part_index": part_index,
        "num_parts": len(parts),
        "num_events_read": len(rows),
        "num_events_normalized": len(normalized),
        "num_direction_inserted": inserted,
        "num_note_attached": attached,
        "removed_existing_directions_or_notations": removed,
        "replaced_existing_same_kind_at_same_position": replaced_existing,
        "replace_same_kind_at_same_position": bool(replace_same_kind_at_same_position),
        "same_position_tolerance_divs": int(same_position_tolerance_divs),
        "existing_expression_removal_mode": removal_mode,
        "remove_window_center_sec": float(remove_window_center_sec),
        "remove_window_radius_sec": float(remove_window_radius_sec),
        "inserted_by_kind": dict(kind_counter),
        "skipped_by_reason": dict(skipped),
        "keep_text": keep_text,
        "min_expr_prob": min_expr_prob,
        "max_events_per_measure": max_events_per_measure,
    }
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Replace original MusicXML expression annotations with predicted expression tags.")
    p.add_argument("--musicxml-in", type=Path, required=True)
    p.add_argument("--events", type=Path, required=True)
    p.add_argument("--musicxml-out", type=Path, required=True)
    p.add_argument("--part-index", type=int, default=0)
    p.add_argument("--metric-pos-bins", type=int, default=48)
    p.add_argument("--placement", choices=["above", "below"], default="above")
    p.add_argument("--keep-original-expressions", action="store_true", help="Do NOT remove existing score-level expression directions/notations. By default they are removed before inserting predictions.")
    p.add_argument("--remove-existing-in-window", action="store_true", help="Remove existing expression directions/notations only in a local time window; preserves original markings elsewhere.")
    p.add_argument("--remove-window-center-sec", type=float, default=0.0)
    p.add_argument("--remove-window-radius-sec", type=float, default=0.0)
    p.add_argument("--keep-text", action="store_true", help="Keep short free-text expressions. Default filters arbitrary Text:* items.")
    p.add_argument("--min-expr-prob", type=float, default=0.0)
    p.add_argument("--max-events", type=int, default=0)
    p.add_argument("--max-events-per-measure", type=int, default=3)
    p.add_argument("--replace-same-kind-at-same-position", action="store_true", help="Keep original expressions, but replace original markings that have the same coarse kind at the same measure/offset as a prediction.")
    p.add_argument("--same-position-tolerance-divs", type=int, default=2, help="Offset tolerance in MusicXML divisions for same-position replacement.")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    summary = annotate_musicxml(
        source_musicxml=args.musicxml_in,
        events_path=args.events,
        out_musicxml=args.musicxml_out,
        part_index=args.part_index,
        metric_pos_bins=args.metric_pos_bins,
        placement=args.placement,
        remove_existing=not bool(args.keep_original_expressions),
        remove_existing_in_window=args.remove_existing_in_window,
        remove_window_center_sec=args.remove_window_center_sec,
        remove_window_radius_sec=args.remove_window_radius_sec,
        keep_text=args.keep_text,
        min_expr_prob=args.min_expr_prob,
        max_events=args.max_events,
        max_events_per_measure=args.max_events_per_measure,
        replace_same_kind_at_same_position=args.replace_same_kind_at_same_position,
        same_position_tolerance_divs=args.same_position_tolerance_divs,
    )
    summary_path = args.musicxml_out.with_suffix(args.musicxml_out.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved:")
    print(f"  {args.musicxml_out}")
    print(f"  {summary_path}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
