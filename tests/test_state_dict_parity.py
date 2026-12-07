from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

# The architecture actually used for the reported runs.
# NOTE metric_pos_bins=48, NOT the argparse default of 0.
BASE = dict(
    max_seq_len=1024, max_chunks=64, d_model=512, layers=6, heads=8, dropout=0.1,
    fine_offsets="0,1,2,4,8", summary_mode="causal_all", attention_mode="finecoarse",
    no_chunk_embedding=False, no_cyclic_time_bias=False, no_cyclic_pitch_bias=False,
    max_rel_bars=32, max_rel_octaves=10,
    max_control_distance_bins=256, control_bottleneck=128, control_dropout=0.1,
    control_input_only=False,
)
VOCAB = {"type": 7, "time": 512, "value": 300, "duration": 128,
         "velocity": 32, "instrument": 130}
METRIC_POS_BINS = 48
CONTROL_CATEGORIES = 6


def load_original(orig: Path, stem: str):
    sys.path.insert(0, str(orig))
    spec = importlib.util.spec_from_file_location(stem, orig / f"{stem}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[stem] = mod
    spec.loader.exec_module(mod)
    return mod


def sd(model) -> dict:
    return {k: tuple(v.shape) for k, v in model.state_dict().items()}


def report(label: str, a: dict, b: dict) -> int:
    ok = a == b
    print(f"{'PASS' if ok else 'FAIL'}  {label:<46} orig {len(a):3d} keys | new {len(b):3d} keys")
    if not ok:
        for k in sorted(set(a) ^ set(b)):
            print(f"        only in {'orig' if k in a else 'new':4s}: {k}")
        for k in sorted(set(a) & set(b)):
            if a[k] != b[k]:
                print(f"        shape differs: {k}  orig{a[k]} new{b[k]}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", default="/mnt/user-data/uploads",
                    help="directory holding the eight original scripts")
    args = ap.parse_args()
    orig = Path(args.orig)
    if not (orig / "train_control_stream_cirrel.py").exists():
        print(f"original scripts not found under {orig}; pass --orig")
        return 2

    o_ctrl = load_original(orig, "train_control_stream_cirrel")
    o_decay = load_original(orig, "train_control_stream_cirrel_decay")
    o_bb = load_original(orig, "train_finecoarse_cirrel_time_pitch_with_pretrained")

    from models.control_stream import build_model as new_build
    from models.finecoarse import FineCoarseFieldTransformer as NewBackbone

    fails = 0

    # 1. control model, every --control-design
    for design in ("factorized", "flat_local", "global_token"):
        ns = argparse.Namespace(**BASE, control_design=design)
        torch.manual_seed(0)
        a = sd(o_ctrl.build_model(ns, VOCAB, METRIC_POS_BINS, CONTROL_CATEGORIES))
        torch.manual_seed(0)
        b = sd(new_build(ns, VOCAB, METRIC_POS_BINS, CONTROL_CATEGORIES))
        fails += report(f"control_design={design}", a, b)

    # 2. the _decay fork's checkpoints must load into the merged class
    ns_d = argparse.Namespace(**BASE)          # decay's build_model takes no design
    torch.manual_seed(0)
    a = sd(o_decay.build_model(ns_d, VOCAB, METRIC_POS_BINS, CONTROL_CATEGORIES))
    torch.manual_seed(0)
    b = sd(new_build(argparse.Namespace(**BASE, control_design="factorized"),
                     VOCAB, METRIC_POS_BINS, CONTROL_CATEGORIES))
    fails += report("_decay fork ckpt -> merged class", a, b)

    # 3. a real strict load across the boundary, not just a key comparison
    torch.manual_seed(0)
    src = o_decay.build_model(ns_d, VOCAB, METRIC_POS_BINS, CONTROL_CATEGORIES)
    dst = new_build(argparse.Namespace(**BASE, control_design="factorized"),
                    VOCAB, METRIC_POS_BINS, CONTROL_CATEGORIES)
    try:
        dst.load_state_dict(src.state_dict(), strict=True)
        print("PASS  load_state_dict(strict=True): original weights -> refactored model")
    except Exception as exc:
        fails += 1
        print(f"FAIL  load_state_dict(strict=True): {exc}")

    # 4. the unconditional backbone
    bb = dict(vocab_sizes=VOCAB, max_seq_len=1024, max_chunks=64, d_model=512, n_layers=6,
              n_heads=8, dropout=0.1, fine_offsets=(0, 1, 2, 4, 8), summary_mode="causal_all",
              attention_mode="finecoarse", use_chunk_embedding=True, use_cyclic_time_bias=True,
              use_cyclic_pitch_bias=True, metric_pos_bins=METRIC_POS_BINS, max_rel_bars=32,
              max_rel_octaves=10)
    torch.manual_seed(0)
    a = sd(o_bb.FineCoarseFieldTransformer(**bb))
    torch.manual_seed(0)
    b = sd(NewBackbone(**bb))
    fails += report("backbone FineCoarseFieldTransformer", a, b)

    print()
    if fails:
        print(f"{fails} FAILURE(S). The refactor is NOT checkpoint-safe. Do not use it.")
        return 1
    print("All checks passed. Existing checkpoints load into the refactored package unchanged.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
