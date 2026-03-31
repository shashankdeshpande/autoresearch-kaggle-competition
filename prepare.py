"""
One-time data preparation for BirdCLEF 2026 autoresearch experiments.

Preprocesses downloaded OGG audio files into pre-computed mel-spectrogram
tensors (.pt shards) and serializes the label encoder (MultiLabelBinarizer).

Assumes competition data is already in ./data/
  ./data/train.csv
  ./data/train_audio/

Usage:
    python prepare.py                  # full prep
    python prepare.py --workers 8      # set parallel workers

Competition: BirdCLEF+ 2026
URL: https://www.kaggle.com/competitions/birdclef-2026
Metric: ROC-AUC (higher is better)
"""

import os
import sys
import time
import math
import pickle
import argparse
import warnings
import ast
from pathlib import Path
from multiprocessing import Pool, cpu_count

import numpy as np
import pandas as pd
import torch
import torchaudio
import torchaudio.transforms as T
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Constants (fixed — do not modify)
# ---------------------------------------------------------------------------

SAMPLE_RATE      = 32000    # target sample rate (Hz)
SAMPLE_DURATION  = 5        # seconds per audio slice
N_SAMPLES        = SAMPLE_RATE * SAMPLE_DURATION   # 160000 samples

# Mel-spectrogram parameters
N_MELS    = 128
N_FFT     = 1024
HOP_LENGTH= 320
F_MIN     = 20
F_MAX     = 16000

# Fixed constants (agent cannot change these)
TIME_BUDGET  = 300            # wall-clock training budget (seconds)
N_SPLITS     = 5              # cross-validation folds
VAL_FOLD     = 0              # which fold to use as validation

IMAGENET_MEAN = 0.449
IMAGENET_STD  = 0.226

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_PROJECT_DIR       = Path(__file__).resolve().parent
DATA_DIR           = _PROJECT_DIR / "data"          # train.csv and train_audio/ live here
SHARD_DIR          = _PROJECT_DIR / "data" / "shards"
LABEL_ENCODER_PATH = _PROJECT_DIR / "data" / "mlb.pkl"
META_PATH          = _PROJECT_DIR / "data" / "meta.csv"

# --limited mode: small subset for local CPU runs (no GPU needed)
LIMITED_SPECIES      = 30    # number of species to include
LIMITED_PER_SPECIES  = 8     # max recordings per species



# ---------------------------------------------------------------------------
# Metadata / label encoding
# ---------------------------------------------------------------------------

def build_meta(limited: bool = False) -> pd.DataFrame:
    """
    Read train.csv, build audio-slice records.
    If limited=True, select a small subset (LIMITED_SPECIES species,
    LIMITED_PER_SPECIES recordings each) for fast local CPU runs.
    Returns a DataFrame with columns:
        full_path, start_sec, stop_sec, row_id, all_labels, primary_label, filename
    """
    train_csv = DATA_DIR / "train.csv"
    assert train_csv.exists(), f"train.csv not found at {train_csv}"

    trainval = pd.read_csv(train_csv, low_memory=False)
    trainval["all_labels"] = trainval.apply(
        lambda r: ";".join([r["primary_label"]] + ast.literal_eval(r.get("secondary_labels", "[]"))),
        axis=1
    )
    trainval["full_path"] = str(DATA_DIR / "train_audio") + "/" + trainval["filename"]

    if limited:
        # Pick the N most common species, then cap recordings per species
        top_species = (
            trainval["primary_label"].value_counts()
            .head(LIMITED_SPECIES).index.tolist()
        )
        trainval = (
            trainval[trainval["primary_label"].isin(top_species)]
            .groupby("primary_label")
            .head(LIMITED_PER_SPECIES)
            .reset_index(drop=True)
        )
        print(f"Meta: LIMITED mode — {len(top_species)} species × up to {LIMITED_PER_SPECIES} recordings = {len(trainval)} recordings")
    else:
        print(f"Meta: processing {len(trainval):,} recordings …")

    # Build 5-sec slices
    import soundfile as sf
    slices = []
    for _, row in trainval.iterrows():
        path = row["full_path"]
        if not os.path.exists(path):
            continue
        try:
            info = sf.info(path)
            total = min(info.frames, SAMPLE_RATE * 10)  # cap at 10 s
        except Exception:
            continue
        stem = Path(path).stem
        end_sec = SAMPLE_DURATION
        start = 0
        while start + N_SAMPLES <= total:
            slices.append({
                "full_path":     path,
                "start_sec":     int(start / SAMPLE_RATE),
                "stop_sec":      end_sec,
                "row_id":        f"{stem}_{end_sec}",
                "all_labels":    row["all_labels"],
                "primary_label": row["primary_label"],
                "filename":      row["filename"],
            })
            start += N_SAMPLES
            end_sec += SAMPLE_DURATION

    df = pd.DataFrame(slices)
    print(f"Meta: {len(df):,} audio slices from {len(trainval):,} recordings.")
    return df


def fit_label_encoder(df: pd.DataFrame) -> MultiLabelBinarizer:
    all_unique = df["all_labels"].str.split(";").explode().unique()
    mlb = MultiLabelBinarizer()
    mlb.fit([all_unique])
    print(f"Labels: {len(mlb.classes_)} unique classes.")
    return mlb


def stratified_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    for fold, (train_idx, val_idx) in enumerate(
        splitter.split(df, df["primary_label"], df["filename"])
    ):
        if fold == VAL_FOLD:
            return df.iloc[train_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(drop=True)
    raise RuntimeError("Fold not found")


# ---------------------------------------------------------------------------
# Audio → Mel-spectrogram tensor
# ---------------------------------------------------------------------------

_mel_trans = None
_db_trans  = None

def _get_transforms():
    global _mel_trans, _db_trans
    if _mel_trans is None:
        _mel_trans = T.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH,
            n_mels=N_MELS, f_min=F_MIN, f_max=F_MAX, power=2.0
        )
        _db_trans = T.AmplitudeToDB(top_db=80)
    return _mel_trans, _db_trans


def load_waveform(path: str, start_sec: int) -> torch.Tensor:
    """Load a 5-second mono waveform from an OGG file."""
    import soundfile as sf
    start_sample = start_sec * SAMPLE_RATE
    try:
        wav, sr = sf.read(path, start=start_sample,
                          stop=start_sample + N_SAMPLES,
                          dtype="float32", always_2d=True)
    except Exception:
        return torch.zeros(N_SAMPLES)
    wav = torch.from_numpy(wav.mean(axis=1))           # stereo → mono
    # Resample if needed
    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav.unsqueeze(0), sr, SAMPLE_RATE).squeeze(0)
    # Pad / truncate
    if wav.shape[0] < N_SAMPLES:
        wav = torch.nn.functional.pad(wav, (0, N_SAMPLES - wav.shape[0]))
    else:
        wav = wav[:N_SAMPLES]
    return wav


def wav_to_mel(wav: torch.Tensor) -> torch.Tensor:
    """Convert mono waveform (N_SAMPLES,) → mel-spectrogram (1, N_MELS, T)."""
    mel_t, db_t = _get_transforms()
    spec = db_t(mel_t(wav.unsqueeze(0)))               # (1, N_MELS, T)
    # Normalize to ImageNet-like range
    spec = (spec - spec.mean()) / (spec.std() + 1e-6)
    spec = spec * IMAGENET_STD + IMAGENET_MEAN
    return spec.clamp(0.0, 1.0)


def preprocess_row(args):
    idx, path, start_sec = args
    try:
        wav = load_waveform(path, start_sec)
        mel = wav_to_mel(wav)
        return idx, mel
    except Exception:
        return idx, None


# ---------------------------------------------------------------------------
# Shard building
# ---------------------------------------------------------------------------

def build_shards(df: pd.DataFrame, split: str, workers: int = 4, overwrite: bool = False):
    """Pre-compute mel-spectrograms and save as .pt shards (one per split)."""
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    shard_path = SHARD_DIR / f"{split}.pt"
    if shard_path.exists() and not overwrite:
        print(f"Shards: {split} shard already exists at {shard_path}")
        return

    n = len(df)
    print(f"Shards: pre-computing {n} mel-spectrograms for '{split}' split …")
    t0 = time.time()

    args = [(i, df.iloc[i]["full_path"], df.iloc[i]["start_sec"]) for i in range(n)]

    spectrograms = [None] * n
    with Pool(processes=min(workers, n)) as pool:
        for idx, mel in pool.imap_unordered(preprocess_row, args, chunksize=32):
            spectrograms[idx] = mel
            if (idx + 1) % 500 == 0:
                elapsed = time.time() - t0
                pct = 100 * (idx + 1) / n
                print(f"  {idx+1}/{n} ({pct:.1f}%) — {elapsed:.0f}s elapsed", end="\r", flush=True)

    # Replace None with zeros
    dummy = torch.zeros(1, N_MELS, math.ceil(N_SAMPLES / HOP_LENGTH) + 1)
    spectrograms = [s if s is not None else dummy for s in spectrograms]

    data = {
        "spectrograms": torch.stack(spectrograms),  # (N, 1, N_MELS, T)
        "meta": df.reset_index(drop=True),
    }
    torch.save(data, shard_path)
    print(f"\nShards: saved '{split}' shard ({n} items) to {shard_path}  [{time.time()-t0:.0f}s]")


# ---------------------------------------------------------------------------
# Artifact loaders (imported by train.py)
# ---------------------------------------------------------------------------

def load_label_encoder() -> MultiLabelBinarizer:
    with open(LABEL_ENCODER_PATH, "rb") as f:
        return pickle.load(f)


def get_num_classes() -> int:
    mlb = load_label_encoder()
    return len(mlb.classes_)


# ---------------------------------------------------------------------------
# Data loading (imported by train.py — DO NOT MODIFY)
# ---------------------------------------------------------------------------

class BirdDataset(torch.utils.data.Dataset):
    """Loads pre-computed mel-spectrogram shards. Returns (spectrogram, one_hot_labels)."""

    def __init__(self, split: str, augment: bool = False):
        shard_path = SHARD_DIR / f"{split}.pt"
        assert shard_path.exists(), (
            f"Shard not found: {shard_path}\n"
            f"Run: python prepare.py"
        )
        data = torch.load(shard_path, map_location="cpu", weights_only=False)
        self.specs   = data["spectrograms"]   # (N, 1, N_MELS, T)
        self.meta    = data["meta"]
        self.mlb     = load_label_encoder()
        self.augment = augment

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, idx):
        spec    = self.specs[idx].clone()
        labels  = self.meta.iloc[idx]["all_labels"].split(";")
        one_hot = torch.tensor(
            self.mlb.transform([labels]).squeeze(0), dtype=torch.float32
        )
        if self.augment:
            spec = self._augment(spec)
        return spec, one_hot

    @staticmethod
    def _augment(spec: torch.Tensor) -> torch.Tensor:
        """Basic time-shift augmentation (train.py may override via subclass)."""
        if torch.rand(1).item() > 0.5:
            shift = torch.randint(0, spec.shape[2] // 4, (1,)).item()
            spec  = torch.roll(spec, shift, dims=2)
        return spec


def make_dataloader(split: str, batch_size: int, augment: bool = False,
                    num_workers: int = 2) -> torch.utils.data.DataLoader:
    dataset = BirdDataset(split, augment=augment)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == "train"),
        persistent_workers=(num_workers > 0),
    )


# ---------------------------------------------------------------------------
# Evaluation harness (DO NOT MODIFY — this is the ground-truth metric)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_roc_auc(model, val_loader, device: str) -> float:
    """
    Official competition metric: macro-average ROC-AUC.
    Fixed. The agent must NOT modify this function.
    """
    from sklearn.metrics import roc_auc_score

    model.eval()
    all_preds, all_labels = [], []

    for specs, labels in val_loader:
        logits = model(specs.to(device))
        all_preds.append(torch.sigmoid(logits).cpu().numpy())
        all_labels.append(labels.numpy())

    preds  = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)

    try:
        # Compute per-class AUC; sklearn returns nan for classes with no positives
        per_class = roc_auc_score(labels, preds, average=None)
        valid = per_class[~np.isnan(per_class)]
        return float(np.mean(valid)) if len(valid) > 0 else 0.0
    except ValueError:
        # Fallback: compute per-class manually, skip degenerate classes
        aucs = []
        for c in range(labels.shape[1]):
            if 0 < labels[:, c].sum() < len(labels):
                try:
                    aucs.append(roc_auc_score(labels[:, c], preds[:, c]))
                except Exception:
                    pass
        return float(np.mean(aucs)) if aucs else 0.0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare BirdCLEF 2026 data")
    parser.add_argument("--workers", type=int, default=min(4, cpu_count()),
                        help="Number of parallel workers for mel-spec computation")
    parser.add_argument("--limited", action="store_true",
                        help=(
                            f"Use a small subset for local CPU runs "
                            f"({LIMITED_SPECIES} species × {LIMITED_PER_SPECIES} recordings). "
                            "Overwrites existing train.pt / val.pt with the limited version."
                        ))
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite already created data (meta.csv, mlb.pkl, shards)")
    args = parser.parse_args()

    print(f"Data directory : {DATA_DIR}")
    print(f"Mode           : {'LIMITED (CPU-friendly subset)' if args.limited else 'FULL'}")
    assert DATA_DIR.exists(), f"ERROR: data directory not found: {DATA_DIR}"
    assert (DATA_DIR / "train.csv").exists(), f"ERROR: train.csv not found in {DATA_DIR}"

    # Step 1: Build metadata (same output file regardless of mode)
    if META_PATH.exists() and not args.overwrite:
        print(f"Meta: loading existing metadata from {META_PATH}")
        meta_df = pd.read_csv(META_PATH)
    else:
        meta_df = build_meta(limited=args.limited)
        meta_df.to_csv(META_PATH, index=False)
        print(f"Meta: saved to {META_PATH}")

    # Step 2: Fit label encoder
    if LABEL_ENCODER_PATH.exists() and not args.overwrite:
        print(f"Labels: encoder already at {LABEL_ENCODER_PATH}")
    else:
        mlb = fit_label_encoder(meta_df)
        with open(LABEL_ENCODER_PATH, "wb") as f:
            pickle.dump(mlb, f)
        print(f"Labels: saved to {LABEL_ENCODER_PATH}")

    # Step 3: Train/val split
    train_df, val_df = stratified_split(meta_df)
    print(f"Split: {len(train_df):,} train / {len(val_df):,} val")

    # Step 4: Pre-compute mel-spectrogram shards (always named train.pt / val.pt)
    build_shards(train_df, "train", workers=args.workers, overwrite=args.overwrite)
    build_shards(val_df,   "val",   workers=args.workers, overwrite=args.overwrite)

    print()
    print("Done! Ready to train. Run: uv run python train.py")


