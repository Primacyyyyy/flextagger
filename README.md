# FLEX-Tagger

FLEX-Tagger predicts editable expressive markings for symbolic scores. It supports unconditional tagging and local reconstruction conditioned on a user-specified marking. It writes the predictions back to MusicXML while preserving the notes.

**[View the FLEX-Tagger demo](https://moersxm.github.io/FLEX-Tagger_Demo/)**

## Installation

Use Python 3.11 with Conda. The examples below use Bash on Linux or WSL. For GPU training, use a CUDA-enabled PyTorch build compatible with your system.

```bash
git clone https://github.com/Primacyyyyy/flextagger.git
cd flextagger
conda env create -f environment.yml
conda activate flextagger
```

PDMX preprocessing requires the `expressive` branch of MusPy to read notation-level markings. Install it in place of the default MusPy package. MusicXML export uses `lxml`.

```bash
python -m pip uninstall -y muspy
python -m pip install 'git+https://github.com/salu133445/muspy.git@expressive' lxml
```

Run the remaining commands from the repository root. [The path configuration](configs/paths.env) defines the default locations for processed data, checkpoints and outputs. Override them with `FLEXTAGGER_DATA`, `FLEXTAGGER_CKPT` and `FLEXTAGGER_OUT` before sourcing the file.

## Annotate a MusicXML score

Inference requires a `vocab.json` from the training data and the two corresponding checkpoints. The default checkpoint paths are `checkpoints/backbone/best.pt` and `checkpoints/control_stream/best.pt`. To generate these files locally, follow the training steps below.

```bash
source configs/paths.env
python infer.py \
  --data "$DATA_DIR" --out "$OUT_DIR/infer" \
  --musicxml-in /path/to/input.musicxml \
  --unconditional-ckpt "$UNCOND_CKPT" --control-ckpt "$CONTROL_CKPT" \
  $ARCH $CONTROL_ARCH \
  --control-time 8.0 --control-type Dynamic --control-value f
```

This example requests a forte (`f`) marking at 8 seconds from the start of the score. Choose a time within the input excerpt and a category and value supported by your vocabulary. Use an unannotated input score to view the predicted markings on their own.

One run writes both `unconditional_candidate_insert.musicxml` and `conditional_candidate_insert.musicxml` to `outputs/infer/` by default, along with event-level JSONL files. Open the MusicXML outputs in a score editor. When using your own checkpoints, match the architecture settings in `configs/paths.env` to the settings used for training.

## Prepare data and train

Download `PDMX.csv` and `mxl.tar.gz` from the [PDMX dataset release](https://zenodo.org/records/15571083). Extract the archive and point `--mxl-root` to the resulting `mxl` directory. Preprocessing builds the vocabulary and the train, validation and test splits.

```bash
bash script/00_prepare_data.sh --csv /path/to/PDMX.csv --mxl-root /path/to/mxl
bash script/02_train_backbone.sh
```

For a small preprocessing run, pass `--limit-scores N --allow-count-mismatch`. If you have a compatible score-pretraining checkpoint, pass `--pretrained-backbone /path/to/checkpoint.pt` to the backbone training script.

Train the factorized control stream using the unconditional checkpoint.

```bash
source configs/paths.env
python train.py --stage control \
  --data "$DATA_DIR" --out "$CKPT_DIR/control_stream" \
  --unconditional-ckpt "$UNCOND_CKPT" \
  $ARCH $CONTROL_ARCH \
  --control-design factorized --window-loss-decay hard \
  --control-ratio 1.0 --window-loss-weight 2.0 \
  --freeze-mode unfreeze_last --unfreeze-last-layers 2 --seed 0
```

## Evaluate

Run the evaluation script with the processed test split and both trained checkpoints. The CSV tables and `metrics_all.json` are written to `outputs/eval_five_tables/` by default.

```bash
bash script/04_eval.sh
```

## License

[MIT](LICENSE).
