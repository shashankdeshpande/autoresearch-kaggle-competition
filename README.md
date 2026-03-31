# autoresearch-kaggle-competition

An autonomous research agent for the **BirdCLEF+ 2026** Kaggle competition.

> **Competition:** Acoustic Species Identification in the Pantanal, South America  
> **Organiser:** Cornell Lab of Ornithology  
> **Prize:** $50,000 USD  
> **Deadline:** June 3, 2026  
> **Metric:** macro-average **ROC-AUC** (higher is better)

Mirroring the `autoresearch-macos` design: give the agent a real ML training setup and let it experiment autonomously. It modifies **only `train.py`**, trains for a fixed 5-minute time budget, checks if ROC-AUC improved, and repeats.

## Files

```
prepare.py   — fixed: Kaggle download, audio→mel-spec shards, label encoder, evaluator
train.py     — agent edits: model arch, loss, optimizer, LR schedule, batch size, …
program.md   — agent instructions
results.tsv  — experiment log
```

## Quick Start

```bash
# 1. Install dependencies
pip install torch torchaudio torchvision scikit-learn pandas numpy soundfile

# 2. Set up Kaggle API credentials (~/.kaggle/kaggle.json)
#    and accept the competition rules at:
#    https://www.kaggle.com/competitions/birdclef-2026/rules

# 3. Download & preprocess data (one-time, ~30 min for full dataset)
python prepare.py

# 4. Run a training experiment (5 min)
python train.py > run.log 2>&1

# 5. Check the result
grep "^val_roc_auc:" run.log
```

## Design

- **`prepare.py` is read-only.** It contains the fixed evaluation harness (`evaluate_roc_auc`) and data pipeline.
- **`train.py` is what the agent edits.** Model architecture, loss function, optimizer, hyperparameters — everything is fair game.
- **Fixed 5-minute time budget.** Makes experiments directly comparable regardless of what changes.
- **Metric: `val_roc_auc`** — macro-average ROC-AUC, matching the official Kaggle leaderboard metric. **Higher is better** (opposite to the LM research project).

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

Extract the key metric: `grep "^val_roc_auc:" run.log`
