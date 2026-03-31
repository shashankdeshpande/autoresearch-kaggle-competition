"""
Inference script for BirdCLEF 2026.
Predicts on test soundscapes and generates submission.csv.

Usage:
    python inference.py               # full run (Kaggle environment)
    python inference.py --smoke-test  # local sanity check using train_audio files
"""

import os
import glob
import argparse
import soundfile as sf
from pathlib import Path

import pandas as pd
import torch
import numpy as np

# Re-use preprocessing steps and model definition
from prepare import (
    N_SAMPLES,
    load_waveform,
    wav_to_mel,
    load_label_encoder,
)
from train import BirdClassifier


def iter_audio_chunks(ogg_path: str, device, model, class_names, expected_classes):
    """Yield result rows for every 5-second chunk of an audio file."""
    file_stem = Path(ogg_path).stem
    try:
        info = sf.info(ogg_path)
        duration = info.duration
    except Exception as e:
        print(f"  Failed to read {ogg_path}: {e}")
        return

    rows = []
    for end_sec in range(5, int(duration) + 5, 5):
        start_sec = end_sec - 5
        wav = load_waveform(ogg_path, start_sec)
        mel = wav_to_mel(wav).unsqueeze(0).to(device)  # (1, 1, N_MELS, T)

        logits = model(mel)
        probs = torch.sigmoid(logits).cpu().numpy()[0]

        pred_dict = {c: float(p) for c, p in zip(class_names, probs)}
        row = {"row_id": f"{file_stem}_{end_sec}"}
        for c in expected_classes:
            row[c] = pred_dict.get(c, 0.0)
        rows.append(row)

    return rows


def main():
    parser = argparse.ArgumentParser(description="BirdCLEF 2026 Inference")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help=(
            "Run a quick local sanity check: uses up to 3 files from "
            "data/train_audio/ instead of test_soundscapes/. "
            "Saves smoke_test_output.csv instead of submission.csv."
        ),
    )
    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print(f"Using device: {device}")

    # Load label encoder
    mlb = load_label_encoder()
    class_names = list(mlb.classes_)
    num_classes = len(class_names)

    # Resolve data dir
    DATA_DIR = Path("data")
    if not DATA_DIR.exists():
        DATA_DIR = Path("/kaggle/input/birdclef-2026")

    # Determine expected output column order from sample_submission if available
    sample_sub_path = DATA_DIR / "sample_submission.csv"
    if sample_sub_path.exists():
        sample_df = pd.read_csv(sample_sub_path)
        expected_classes = list(sample_df.columns[1:])
        print(f"Loaded sample_submission.csv with {len(expected_classes)} classes.")
    else:
        sample_df = None
        expected_classes = class_names

    # Load model
    model = BirdClassifier(num_classes, dropout=0.0).to(device)
    model.eval()

    model_path = "model.pt"
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded model weights from {model_path}")
    else:
        print(f"WARNING: {model_path} not found. Using randomly initialized weights.")

    # -----------------------------------------------------------------------
    # Resolve audio files to process
    # -----------------------------------------------------------------------

    if args.smoke_test:
        # Pick a few training files for a local end-to-end check
        train_audio_dir = DATA_DIR / "train_audio"
        ogg_files = sorted(glob.glob(str(train_audio_dir / "**" / "*.ogg"), recursive=True))[:3]
        if not ogg_files:
            # Fallback: look one level flat
            ogg_files = sorted(glob.glob(str(train_audio_dir / "*.ogg")))[:3]
        if not ogg_files:
            print(
                "ERROR: --smoke-test requested but no .ogg files found under "
                f"{train_audio_dir}. Make sure data/ is populated."
            )
            return
        output_csv = "smoke_test_output.csv"
        print(f"[smoke-test] Running on {len(ogg_files)} train_audio file(s):")
        for f in ogg_files:
            print(f"  {f}")
    else:
        test_audio_dir = DATA_DIR / "test_soundscapes"
        ogg_files = glob.glob(str(test_audio_dir / "*.ogg"))
        output_csv = "submission.csv"

        if not ogg_files:
            print(
                "No test soundscapes found.\n"
                "  • On Kaggle this means the test_soundscapes/ dir is missing — check your dataset attachment.\n"
                "  • Locally, run with --smoke-test to verify end-to-end inference on train_audio files.\n"
                "Outputting empty/sample submission.csv."
            )
            if sample_df is not None:
                sample_df.to_csv(output_csv, index=False)
            else:
                pd.DataFrame(columns=["row_id"] + expected_classes).to_csv(output_csv, index=False)
            return

    print(f"Processing {len(ogg_files)} file(s) …")

    # -----------------------------------------------------------------------
    # Run inference
    # -----------------------------------------------------------------------

    all_rows = []
    with torch.no_grad():
        for i, ogg_path in enumerate(ogg_files, 1):
            print(f"  [{i}/{len(ogg_files)}] {Path(ogg_path).name}")
            rows = iter_audio_chunks(ogg_path, device, model, class_names, expected_classes)
            if rows:
                all_rows.extend(rows)

    if not all_rows:
        print("No predictions generated.")
        return

    sub_df = pd.DataFrame(all_rows)[["row_id"] + expected_classes]
    sub_df.to_csv(output_csv, index=False)
    print(f"\nSaved {len(sub_df)} rows → {output_csv}")

    if args.smoke_test:
        # Print a quick preview of top predictions per chunk
        print("\nTop-3 predicted classes per chunk (smoke-test preview):")
        for _, row in sub_df.iterrows():
            scores = {c: row[c] for c in expected_classes}
            top3 = sorted(scores, key=scores.get, reverse=True)[:3]
            top3_str = ", ".join(f"{c}={scores[c]:.3f}" for c in top3)
            print(f"  {row['row_id']:30s} → {top3_str}")


if __name__ == "__main__":
    main()
