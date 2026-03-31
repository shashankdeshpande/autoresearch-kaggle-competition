# autoresearch-kaggle-competition

Autonomous ML research agent for the **BirdCLEF+ 2026** Kaggle competition.

## Competition

- **Task:** Acoustic species identification — multi-label classification of bird/animal sounds from 5-second OGG audio clips.
- **Data:** ~46,000 OGG audio files, 234 species classes, Pantanal biome.
- **Metric:** **macro-average ROC-AUC** (higher is better).
- **URL:** https://www.kaggle.com/competitions/birdclef-2026

## Setup

To set up a new experiment run, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar31`). The branch `autoresearch/<tag>` must not already exist.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current main.
3. **Read the in-scope files** for full context:
   - `program.md` — this file.
   - `prepare.py` — fixed harness: data prep, data loading, evaluation. **Do not modify.**
   - `train.py` — the file you modify. Model, loss, optimizer, training loop.
4. **Verify data exists**: Check the project's `data/` directory contains:
   - `data/train.csv`, `data/train_audio/` (audio files)
   - `data/shards/train.pt`, `data/shards/val.pt` (pre-computed mel-spectrograms)
   - `data/mlb.pkl` (MultiLabelBinarizer label encoder)
   If not, tell the human to run `python prepare.py` (or `python prepare.py --limited` for a CPU-friendly subset).
5. **Initialize results.tsv**: Create `results.tsv` with just the header row.
6. **Confirm and go**.

## Experimentation

Each experiment runs for a **fixed 5-minute training budget** (wall-clock, excluding startup).

**What you CAN do** (edit `train.py` only):
- Model architecture: backbone (EfficientNet, ConvNeXt, ViT, …), head design, attention pooling, feature pyramid, mixup/cutmix in training, etc.
- Loss function: focal loss parameters, label smoothing, mix loss, class weights.
- Optimizer: AdamW, SGD, SAM, learning rate, weight decay, scheduler.
- Batch size, dropout, data augmentation (time/freq masking, mixup, etc.).
- Any PyTorch trick: gradient clipping, EMA, mixed precision, etc.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only.
- Modify `evaluate_roc_auc()` — this is the ground-truth metric.
- Install new packages. Use what's already importable.

**Goal: maximize `val_roc_auc`** (macro-average ROC-AUC). Higher is better.

**Simplicity criterion**: All else equal, simpler is better. A 0.001 improvement that adds 20 lines of hacky code is not worth it. A 0.001 improvement from deleting code? Keep it.

**First run**: Establish a baseline by running `train.py` as-is.

## Running an Experiment

```bash
python train.py > run.log 2>&1
```

## Reading Results

```bash
grep "^val_roc_auc:\|^peak_vram_mb:" run.log
```

If the grep is empty, the run crashed. Check:

```bash
tail -n 50 run.log
```

## Output Format

```
---
val_roc_auc:      0.823456
training_seconds: 300.1
total_seconds:    312.5
startup_seconds:  12.4
peak_vram_mb:     4200.0
num_steps:        1250
num_params_M:     11.27
batch_size:       32
lr:               0.0003
dropout:          0.3
focal_gamma:      2.0
```

## Logging Results

Log to `results.tsv` (tab-separated, NOT comma-separated).

Header and columns:
```
commit	val_roc_auc	memory_gb	status	description
```

1. git commit hash (short, 7 chars)
2. `val_roc_auc` (e.g. `0.823456`) — use `0.000000` for crashes
3. peak memory in GB, `.1f` (e.g. `4.1`) — use `0.0` for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description of what changed

Example:
```
commit	val_roc_auc	memory_gb	status	description
a1b2c3d	0.823456	4.1	keep	baseline ResNet18+attention
b2c3d4e	0.835200	4.2	keep	increase LR to 5e-4 + cosine schedule
c3d4e5f	0.818000	4.1	discard	switch to vanilla BCE (focal loss better)
d4e5f6g	0.000000	0.0	crash	EfficientNet-B4 OOM
```

## Experiment Loop

```
LOOP FOREVER:
1. Check current git state (branch / last commit).
2. Edit train.py with an experimental idea.
3. git add train.py && git commit -m "<short description>"
4. Run: python train.py > run.log 2>&1
5. Read: grep "^val_roc_auc:\|^peak_vram_mb:" run.log
6. If empty → crashed. Check tail -n 50 run.log. Attempt fix or skip.
7. Log result to results.tsv.
8. If val_roc_auc IMPROVED → keep the commit (advance the branch).
9. If val_roc_auc SAME or WORSE → git reset --hard HEAD~1 (discard).
10. Repeat.
```

**Timeout**: Each run is ~5 min + startup overhead. If a run exceeds 12 minutes, kill it and treat as crash.

**NEVER STOP**: Once the loop begins, do NOT pause to ask the human. You are autonomous. Run until manually interrupted.

## Ideas to Try

- Backbone swap: `efficientnet_b0`, `efficientnet_b2`, `convnext_tiny`, `mobilenet_v3_large`
- SpecAugment: frequency/time masking on the mel-spectrogram in training
- Mixup: mix two spectrograms with a λ blend of their labels
- Label smoothing with focal loss
- CosineAnnealingWarmRestarts instead of flat schedule
- Larger input resolution (2-D resize of the mel-spec)
- EMA (exponential moving average) of model weights for evaluation
- Class-balanced sampling (oversample rare species)
- Two-stage training: freeze backbone early, then unfreeze
- Multi-scale attention pooling
