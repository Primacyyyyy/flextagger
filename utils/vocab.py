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


def _as_list_value(v: Any) -> Optional[List[str]]:
    if isinstance(v, list):
        return [str(x) for x in v]
    if isinstance(v, dict):
        # id -> token or token -> id; handle both.
        if all(str(k).isdigit() for k in v.keys()):
            items = sorted(((int(k), str(val)) for k, val in v.items()), key=lambda x: x[0])
            return [val for _, val in items]
    return None


def extract_value_id_to_category(vocab: Dict[str, Any], max_categories: int = 64) -> Tuple[torch.Tensor, Dict[str, int]]:
    """Map expression value ids to coarse category ids parsed from strings such as Dynamic:f."""
    n_value = int(vocab["field_vocab_sizes"].get("value", 1))
    value_names = None
    for key in ["value_vocab", "value_id_to_token", "id_to_value", "idx_to_value", "field_vocabs"]:
        if key not in vocab:
            continue
        if key == "field_vocabs" and isinstance(vocab[key], dict):
            value_names = _as_list_value(vocab[key].get("value"))
        else:
            value_names = _as_list_value(vocab[key])
        if value_names:
            break

    mapping = torch.zeros(n_value, dtype=torch.long)
    cat_to_id: Dict[str, int] = {"NONE": 0}
    if not value_names:
        return mapping, cat_to_id

    for i, name in enumerate(value_names[:n_value]):
        s = str(name)
        if ":" in s:
            cat = s.split(":", 1)[0]
        elif "/" in s:
            cat = s.split("/", 1)[0]
        elif "_" in s:
            cat = s.split("_", 1)[0]
        else:
            cat = "OTHER"
        if cat not in cat_to_id and len(cat_to_id) < max_categories:
            cat_to_id[cat] = len(cat_to_id)
        mapping[i] = cat_to_id.get(cat, 0)
    return mapping, cat_to_id
