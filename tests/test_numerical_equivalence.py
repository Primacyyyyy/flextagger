from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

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
MPB, NCAT = 48, 6
B, L = 2, 64


def load_original(orig: Path, stem: str):
    sys.path.insert(0, str(orig))
    spec = importlib.util.spec_from_file_location(stem, orig / f"{stem}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[stem] = mod
    spec.loader.exec_module(mod)
    return mod


def make_batch(g: torch.Generator):
    sizes = [VOCAB["type"], VOCAB["time"], VOCAB["value"], VOCAB["duration"],
             VOCAB["velocity"], VOCAB["instrument"]]
    x = torch.stack([torch.randint(0, s, (B, L), generator=g) for s in sizes], dim=-1)
    return dict(
        x=x,
        chunk_ids=torch.randint(0, 8, (B, L), generator=g),
        is_summary=(torch.rand(B, L, generator=g) < 0.1),
        metric_bar_ids=torch.randint(0, 16, (B, L), generator=g),
        metric_pos_ids=torch.randint(0, MPB, (B, L), generator=g),
        pitch_class_ids=torch.randint(0, 12, (B, L), generator=g),
        octave_ids=torch.randint(0, 9, (B, L), generator=g),
        has_pitch_ids=torch.randint(0, 2, (B, L), generator=g),
    )


def make_control(g: torch.Generator):
    return dict(
        presence=torch.randint(0, 3, (B, L), generator=g),
        category=torch.randint(0, NCAT, (B, L), generator=g),
        value=torch.randint(0, VOCAB["value"], (B, L), generator=g),
        duration=torch.randint(0, VOCAB["duration"], (B, L), generator=g),
        distance=torch.randint(0, 2 * 256 + 2, (B, L), generator=g),
        window=torch.randint(0, 4, (B, L), generator=g),
        mask=torch.randint(0, 2, (B, L), generator=g),
    )


def compare(label: str, out_a: dict, out_b: dict) -> int:
    keys = sorted(set(out_a) | set(out_b))
    bad = []
    for k in keys:
        if k not in out_a or k not in out_b:
            bad.append(f"head {k!r} present in only one model")
            continue
        a, b = out_a[k], out_b[k]
        if a.shape != b.shape:
            bad.append(f"{k}: shape {tuple(a.shape)} vs {tuple(b.shape)}")
        elif not torch.equal(a, b):
            d = (a - b).abs().max().item()
            bad.append(f"{k}: max|diff| = {d:.3e}")
    if bad:
        print(f"FAIL  {label}")
        for m in bad:
            print(f"        {m}")
        return 1
    print(f"PASS  {label:<44} {len(keys)} heads, bitwise identical")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", default="/mnt/user-data/uploads")
    args = ap.parse_args()
    orig = Path(args.orig)
    if not (orig / "train_control_stream_cirrel.py").exists():
        print(f"original scripts not found under {orig}; pass --orig")
        return 2

    o_ctrl = load_original(orig, "train_control_stream_cirrel")
    o_decay = load_original(orig, "train_control_stream_cirrel_decay")
    from models.control_stream import build_model as new_build

    fails = 0

    for design in ("factorized", "flat_local", "global_token"):
        ns = argparse.Namespace(**BASE, control_design=design)
        old = o_ctrl.build_model(ns, VOCAB, MPB, NCAT).eval()
        new = new_build(ns, VOCAB, MPB, NCAT).eval()
        new.load_state_dict(old.state_dict(), strict=True)   # identical weights

        g = torch.Generator().manual_seed(1234)
        batch, ctrl = make_batch(g), make_control(g)
        with torch.no_grad():
            a = old(**batch, control=ctrl)
            b = new(**batch, control=ctrl)
        fails += compare(f"forward, control_design={design}", a, b)

        # and with no control at all (the unconditional path through the same net)
        with torch.no_grad():
            a0 = old(**batch, control=None)
            b0 = new(**batch, control=None)
        fails += compare(f"forward, control=None, design={design}", a0, b0)

    # the _decay fork's model must compute the same thing as the merged factorized one
    old_d = o_decay.build_model(argparse.Namespace(**BASE), VOCAB, MPB, NCAT).eval()
    new_f = new_build(argparse.Namespace(**BASE, control_design="factorized"),
                      VOCAB, MPB, NCAT).eval()
    new_f.load_state_dict(old_d.state_dict(), strict=True)
    g = torch.Generator().manual_seed(999)
    batch, ctrl = make_batch(g), make_control(g)
    with torch.no_grad():
        fails += compare("forward, _decay fork -> merged factorized",
                         old_d(**batch, control=ctrl), new_f(**batch, control=ctrl))

    print()
    if fails:
        print(f"{fails} FAILURE(S). The refactor changed the computation. Do not use it.")
        return 1
    print("Bitwise identical on every head. The refactor is numerically a no-op.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
