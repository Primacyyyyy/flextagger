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


def copy_matching_state(model: nn.Module, ckpt_path: Path, device: torch.device) -> Dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    src_sd = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    dst_sd = model.state_dict()
    loaded = []
    skipped = []
    for k, dst in dst_sd.items():
        if k in src_sd and torch.is_tensor(src_sd[k]) and tuple(src_sd[k].shape) == tuple(dst.shape):
            dst_sd[k] = src_sd[k].detach().to(device=dst.device, dtype=dst.dtype)
            loaded.append(k)
        else:
            skipped.append(k)
    model.load_state_dict(dst_sd, strict=True)
    return {
        "ckpt_path": str(ckpt_path),
        "loaded_count": len(loaded),
        "skipped_count": len(skipped),
        "skipped_control_or_new": [k for k in skipped if k.startswith("control")][:100],
        "source_step": ckpt.get("step", None) if isinstance(ckpt, dict) else None,
        "source_metrics": ckpt.get("metrics", None) if isinstance(ckpt, dict) else None,
    }


def load_full_checkpoint(path: Path, model: nn.Module, optimizer: Optional[torch.optim.Optimizer], device: torch.device) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt


def _copy_tensor_partial(dst: torch.Tensor, src: torch.Tensor) -> Tuple[torch.Tensor, str]:
    """Copy src into dst. If shapes differ, copy the overlapping prefix slices."""
    if dst.shape == src.shape:
        return src.detach().to(device=dst.device, dtype=dst.dtype), "full"
    if dst.ndim != src.ndim:
        return dst, "skip_ndim"
    slices = tuple(slice(0, min(int(d), int(s))) for d, s in zip(dst.shape, src.shape))
    if any(sl.stop == 0 for sl in slices):
        return dst, "skip_empty"
    new = dst.clone()
    new[slices] = src.detach().to(device=dst.device, dtype=dst.dtype)[slices]
    return new, "partial"


def _mtr_to_finecoarse_candidates(k: str) -> Tuple[str, ...]:
    """
    Candidate source parameter names for loading a checkpoint trained by train_mtr_multiscale.py
    into the FineCoarseFieldTransformer.

    MTR pretraining uses CausalFieldTransformer with nn.TransformerEncoderLayer:
      transformer.layers.{i}.self_attn.in_proj_weight/bias
      transformer.layers.{i}.self_attn.out_proj.*
      transformer.layers.{i}.linear1/linear2.*
      transformer.layers.{i}.norm1/norm2.*

    FineCoarseFieldTransformer uses custom blocks:
      blocks.{i}.attn.qkv.*
      blocks.{i}.attn.out.*
      blocks.{i}.ffn.0 / ffn.3
      blocks.{i}.norm1 / norm2
    """
    keys = [k]

    # Head naming compatibility.
    if ".field_" in k:
        keys.append(k.replace(".field_", "."))
    elif k.startswith("heads."):
        parts = k.split(".")
        if len(parts) >= 3 and not parts[1].startswith("field_"):
            keys.append("heads.field_" + ".".join(parts[1:]))

    # FineCoarse block -> MTR TransformerEncoderLayer mapping.
    if k.startswith("blocks."):
        parts = k.split(".")
        # blocks.{layer}.xxx
        if len(parts) >= 4 and parts[1].isdigit():
            layer = parts[1]
            rest = ".".join(parts[2:])
            prefix = f"transformer.layers.{layer}."
            mapping = {
                "attn.qkv.weight": "self_attn.in_proj_weight",
                "attn.qkv.bias": "self_attn.in_proj_bias",
                "attn.out.weight": "self_attn.out_proj.weight",
                "attn.out.bias": "self_attn.out_proj.bias",
                "ffn.0.weight": "linear1.weight",
                "ffn.0.bias": "linear1.bias",
                "ffn.3.weight": "linear2.weight",
                "ffn.3.bias": "linear2.bias",
                "norm1.weight": "norm1.weight",
                "norm1.bias": "norm1.bias",
                "norm2.weight": "norm2.weight",
                "norm2.bias": "norm2.bias",
            }
            if rest in mapping:
                keys.append(prefix + mapping[rest])

    return tuple(dict.fromkeys(keys))


def load_pretrained_backbone(model: nn.Module, pretrained_path: Path, device: torch.device) -> Dict[str, Any]:
    """
    Partially load MTR pretraining checkpoint into FineCoarseFieldTransformer.

    This is the correct loader for:
      MTR-multiscale pretraining checkpoint
        -> tracklevel_anticipatory_delta4_finecoarse_causal_all fine-tuning

    It maps the MTR causal Transformer's qkv/ffn/norm parameters into the custom
    fine-coarse Transformer blocks, and partially copies embeddings/heads when
    vocabulary sizes differ.
    """
    ckpt = torch.load(pretrained_path, map_location=device, weights_only=False)
    src_sd = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    dst_sd = model.state_dict()

    loaded: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []

    for k, dst in dst_sd.items():
        src_key = None
        for cand in _mtr_to_finecoarse_candidates(k):
            if cand in src_sd:
                src_key = cand
                break
        if src_key is None:
            skipped.append({"name": k, "reason": "missing"})
            continue
        src = src_sd[src_key]
        if not torch.is_tensor(src):
            skipped.append({"name": k, "source": src_key, "reason": "not_tensor"})
            continue
        copied, mode = _copy_tensor_partial(dst, src)
        if mode.startswith("skip"):
            skipped.append({"name": k, "source": src_key, "reason": mode, "src_shape": list(src.shape), "dst_shape": list(dst.shape)})
            continue
        dst_sd[k] = copied
        loaded.append({"name": k, "source": src_key, "mode": mode, "src_shape": list(src.shape), "dst_shape": list(dst.shape)})

    model.load_state_dict(dst_sd, strict=True)
    report = {
        "pretrained_path": str(pretrained_path),
        "loaded_count": len(loaded),
        "skipped_count": len(skipped),
        "loaded": loaded,
        "skipped": skipped[:200],
        "pretrained_step": ckpt.get("step", None) if isinstance(ckpt, dict) else None,
        "pretrained_task": ckpt.get("task", None) if isinstance(ckpt, dict) else None,
        "note": "Loaded into FineCoarseFieldTransformer. MTR transformer.layers.* are mapped to blocks.*.",
    }
    return report


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt


def save_backbone_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    metrics: Dict[str, float],
    args: argparse.Namespace,
    vocab: Dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "metrics": metrics,
        "args": vars(args),
        "vocab": vocab,
    }, path)


def save_control_checkpoint(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer, step: int, metrics: Dict[str, float], args: argparse.Namespace, vocab: Dict[str, Any], cat_to_id: Dict[str, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "metrics": metrics,
        "args": vars(args),
        "vocab": vocab,
        "control_category_to_id": cat_to_id,
    }, path)
