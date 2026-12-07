# CHANGES

Every deviation from the eight original scripts, exhaustively. If it is not listed
here, the code is byte-identical: symbol bodies were lifted by exact source line
range (`ast` `lineno..end_lineno`), never retyped or paraphrased.

Two tests enforce this and both pass:

| Test | What it proves |
| --- | --- |
| `tests/test_state_dict_parity.py` | The model's `state_dict` key/shape map is identical to the originals', for every `--control-design`, plus a real `load_state_dict(strict=True)` across the boundary. **Your existing checkpoints load unchanged.** |
| `tests/test_numerical_equivalence.py` | Same weights, same inputs → **bitwise identical** output on all 6 heads (`torch.equal`, not `allclose`). The refactor is numerically a no-op. |

Run both against the originals:

```bash
python tests/test_state_dict_parity.py      --orig /path/to/original/scripts
python tests/test_numerical_equivalence.py  --orig /path/to/original/scripts
```

---

## 1. Behaviour changes — there is exactly one

**`preprocess.py`, `--csv` and `--mxl-root` defaults.**

```python
# was
parser.add_argument("--csv",      type=Path, default=Path("/mnt/tmp_ftpdata/datasets/PDMX.csv"))
parser.add_argument("--mxl-root", type=Path, default=Path("/mnt/tmp_ftpdata/datasets/pdmx/mxl"))

# now
_root = Path(os.environ.get("FLEXTAGGER_DATA", "data/raw/pdmx"))
parser.add_argument("--csv",      type=Path, default=_root / "PDMX.csv")
parser.add_argument("--mxl-root", type=Path, default=_root / "mxl")
```

Why: an absolute server path in an argparse default is non-portable, and under
AAAI double-blind review it is an institutional fingerprint. Passing `--csv` and
`--mxl-root` explicitly, as every real invocation does, is unaffected.

Nothing else changes what the code computes.

---

## 2. The two control-stream scripts were merged

`train_control_stream_cirrel.py` and `train_control_stream_cirrel_decay.py` were a
copy-paste fork: the same 3 classes and 15 functions, 1054 vs 1052 lines, differing
by 78 lines. The two forks carried **orthogonal** ablation axes, and each had
deleted the other's:

| | main script | `_decay` fork |
| --- | --- | --- |
| `--control-design` (factorized / flat_local / global_token) | ✅ | ❌ deleted, always factorized |
| `--window-loss-decay` (hard / exp) | ❌ absent, always hard | ✅ |

They are now one model class (`models/control_stream.py`, carrying the
control-design axis) and one loss (`utils/losses.py`, carrying the window-loss
axis), reachable from one entry point:

```bash
python train.py --stage control --control-design flat_local      # was: main script
python train.py --stage control --window-loss-decay exp          # was: _decay fork
python train.py --stage control --control-design flat_local --window-loss-decay exp
#                                                                 ^ was impossible before
```

The merge is a strict superset. `--window-loss-decay hard` (the default) reproduces
the main script exactly; `compute_control_loss` was taken from the `_decay` fork
because its `hard` branch is the main script's code verbatim.

**Checkpoint safety.** The two forks declared the *same* parameter names and shapes
— only the construction order of `control_category_emb` and `control_value_emb`
differed, which does not affect `state_dict` keys. Checkpoints from either fork load
into the merged class under `strict=True`. Verified in both tests above.

`--stage control_decay` is accepted as an alias for
`--stage control --window-loss-decay exp`, so existing shell scripts keep working.

---

## 3. Renames — forced by name collisions, no behaviour change

Splitting into modules surfaced symbols that existed under one name with two
different bodies. Merging them silently would have been a bug, so both are kept:

| Original | Now | Why |
| --- | --- | --- |
| `save_checkpoint` (backbone) | `utils.checkpoint.save_backbone_checkpoint` | different signature: the control version also stores `control_category_to_id` |
| `save_checkpoint` (control) | `utils.checkpoint.save_control_checkpoint` | ″ |
| `evaluate` (backbone) | `train.evaluate_backbone` | different bodies |
| `evaluate` (control) | `train.evaluate_control` | ″ |
| `special` (prepare_pdmx) | `utils.encoding.special` | different bodies |
| `special` (prepare_forced_recon) | `preprocess._recon_special` | ″ — call sites repointed within that task only |
| `main` × 8 | `main_backbone`, `main_control`, `main_pdmx`, `main_forced_recon`, + dispatchers | one entry point per stage |

Renames are function names only. **No `nn.Module` attribute or submodule was
renamed** — that is what would have broken your checkpoints.

---

## 4. Deduplication

The constants were defined three times over, verbatim:

- `F_TYPE … N_FIELDS`, `TYPE_PAD … TYPE_SUMMARY` — in the backbone and both `prepare_*` scripts
- `CTRL_PRES_*`, `CTRL_WIN_*` — in both control scripts and in `infer`
- `VALUE_EXPR_OFFSET` — in `prepare_pdmx` and `infer`

All now live once, in `utils/constants.py`.

---

## 5. Structure

The originals imported each other by bare module name and required sibling
placement (`eval`'s docstring: *"Place this script in the same directory as…"*).
Those imports are now package imports. Two modules exist that the layout sketch did
not name, because the dependency graph forces them:

- **`utils/losses.py`** — `compute_control_loss` is ~90 lines of loss maths shared by
  both control-training modes. Inlining it into `train.py` alongside two training
  loops and two argparse blocks would push `train.py` past 900 lines and defeat the
  split.
- **`utils/score_parse.py` + `utils/encoding.py`** — `infer.py` imports `TimeConverter`,
  `MetricConverter`, `RawNote`, `RawExample`, `encode_example` and friends *from*
  `prepare_pdmx`. That file is a library as well as a preprocessing script, so its
  parsing and encoding halves had to become importable modules; only its CLI driver
  went into `preprocess.py`.

`import sys` was added to `train.py`, which the `--stage` dispatcher needs.

---

## 6. What was NOT touched

- Every `nn.Module`: identical attribute names, submodule names, shapes, init order.
- Every loss, forward pass, mask construction, and relative-bias computation.
- Every hyperparameter default, except the two data paths in §1.
- The tokenizer and the MusicXML writer: verbatim.
