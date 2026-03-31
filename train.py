"""
BirdCLEF 2026 autoresearch training script. Single-GPU / MPS / CPU.

Usage: python train.py

Competition: BirdCLEF+ 2026
URL: https://www.kaggle.com/competitions/birdclef-2026
Metric: macro ROC-AUC (HIGHER is better)

The agent edits ONLY this file. prepare.py is read-only.
"""

import os
import gc
import sys
import time
import math
from dataclasses import dataclass, asdict, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

from prepare import (
    TIME_BUDGET,
    N_MELS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    get_num_classes,
    make_dataloader,
    evaluate_roc_auc,
)

# ---------------------------------------------------------------------------
# Hyperparameters (edit these directly — no CLI flags needed)
# ---------------------------------------------------------------------------

BATCH_SIZE       = 32      # per-device batch size (reduce if OOM)
LR               = 3e-4    # initial learning rate (AdamW)
WEIGHT_DECAY     = 1e-4    # AdamW weight decay
WARMUP_RATIO     = 0.05    # fraction of time budget for LR warm-up
WARMDOWN_RATIO   = 0.3     # fraction of time budget for cosine warm-down
NUM_WORKERS      = 0       # DataLoader workers (0 = main process; safe on macOS + shards are in RAM)
DROPOUT          = 0.3     # dropout rate in classifier head
FOCAL_ALPHA      = 0.25    # focal loss alpha
FOCAL_GAMMA      = 2.0     # focal loss gamma (0 = BCE)
AUGMENT_TRAIN    = True    # enable training augmentation

# ---------------------------------------------------------------------------
# Device setup
# ---------------------------------------------------------------------------

torch.manual_seed(42)

device_type = (
    "cuda" if torch.cuda.is_available() else
    "mps"  if torch.backends.mps.is_available() else
    "cpu"
)
device = torch.device(device_type)

if device_type == "cuda":
    torch.cuda.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    scaler = torch.amp.GradScaler()
else:
    import contextlib
    autocast_ctx = contextlib.nullcontext()
    scaler = None

print(f"Device: {device_type}")

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class AttentionPool(nn.Module):
    """Soft attention pooling over the time dimension."""

    def __init__(self, in_features: int):
        super().__init__()
        self.attn = nn.Linear(in_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        weights = torch.softmax(self.attn(x), dim=1)   # (B, T, 1)
        return (weights * x).sum(dim=1)                  # (B, C)


class BirdClassifier(nn.Module):
    """
    ResNet-18 backbone with attention pooling and multi-label classification head.

    Input: (B, 1, N_MELS, T)  — single-channel mel-spectrogram
    Output: (B, num_classes)  — raw logits (use sigmoid for probabilities)
    """

    def __init__(self, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.num_classes = num_classes

        # Backbone: ResNet-18 pretrained on ImageNet
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        # Adapt first conv to accept 1-channel spectrogram
        original_conv = backbone.conv1
        backbone.conv1 = nn.Conv2d(
            1, original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=False,
        )
        # Initialize from grayscale mean of original weights
        with torch.no_grad():
            backbone.conv1.weight.copy_(original_conv.weight.mean(dim=1, keepdim=True))

        # Remove the FC head + global avg pool; keep features
        self.features = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
            backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4,
        )

        # Determine actual flattened feature dim via a dummy forward pass
        with torch.no_grad():
            dummy = torch.zeros(1, 1, N_MELS, 500)  # (B, C, H, W) representative input
            dummy_feats = self.features(dummy)        # (1, 512, h, w)
            _, C, H, W = dummy_feats.shape
            actual_dim = C * H

        feat_dim = 512

        # Project flattened spatial features down to feat_dim
        self._proj = nn.Linear(actual_dim, feat_dim) if actual_dim != feat_dim else nn.Identity()

        # Attention pooling over the time axis
        self.attn_pool = AttentionPool(feat_dim)

        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, N_MELS, T)
        feats = self.features(x)          # (B, 512, h, w)
        B, C, H, W = feats.shape
        # Reshape time dim: treat W as time steps
        feats = feats.permute(0, 3, 1, 2)          # (B, W, C, H)
        feats = feats.reshape(B, W, C * H)          # (B, W, C*H)

        feats = self._proj(feats)                   # (B, W, feat_dim)

        pooled = self.attn_pool(feats)              # (B, feat_dim)
        return self.classifier(pooled)              # (B, num_classes)


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def focal_loss(logits: torch.Tensor, targets: torch.Tensor,
               alpha: float = 0.25, gamma: float = 2.0) -> torch.Tensor:
    """Focal loss for multi-label classification (elementwise average)."""
    prob = torch.sigmoid(logits)
    bce  = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt   = targets * prob + (1 - targets) * (1 - prob)
    focal_weight = alpha * (1 - pt) ** gamma
    return (focal_weight * bce).mean()


# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------

def get_lr_multiplier(progress: float) -> float:
    """Warmup → flat → cosine warmdown schedule."""
    if progress < WARMUP_RATIO:
        return progress / WARMUP_RATIO if WARMUP_RATIO > 0 else 1.0
    if progress < 1.0 - WARMDOWN_RATIO:
        return 1.0
    tail = (1.0 - progress) / WARMDOWN_RATIO
    return 0.5 * (1 + math.cos(math.pi * (1 - tail)))


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def main():
    t_start = time.time()

    num_classes = get_num_classes()
    print(f"Num classes: {num_classes}")

    model = BirdClassifier(num_classes, dropout=DROPOUT).to(device)

    # torch.compile is stable for CUDA; skip for MPS/CPU
    if device_type == "cuda":
        model = torch.compile(model, dynamic=False)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, eps=1e-8
    )
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]

    train_loader = make_dataloader("train", BATCH_SIZE, augment=AUGMENT_TRAIN, num_workers=NUM_WORKERS)
    val_loader   = make_dataloader("val",   BATCH_SIZE, augment=False,          num_workers=NUM_WORKERS)

    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")
    print(f"Time budget: {TIME_BUDGET}s")

    # ---------------------------------------------------------------------------
    # Training loop
    # ---------------------------------------------------------------------------

    def sync_device():
        if device_type == "cuda":
            torch.cuda.synchronize()
        elif device_type == "mps":
            torch.mps.synchronize()

    t_start_training = time.time()
    total_training_time = 0.0
    step = 0
    smooth_loss = 0.0
    train_iter = iter(train_loader)

    while True:
        # —— fetch batch ——
        try:
            specs, labels = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            specs, labels = next(train_iter)

        specs  = specs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # —— forward + backward ——
        sync_device()
        t0 = time.time()

        model.train()
        optimizer.zero_grad(set_to_none=True)

        with autocast_ctx:
            logits = model(specs)
            loss   = focal_loss(logits, labels, alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA)

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        # —— LR schedule ——
        progress = min(total_training_time / TIME_BUDGET, 1.0)
        lrm = get_lr_multiplier(progress)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lrm

        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        sync_device()
        dt = time.time() - t0

        if step > 5:               # skip warm-up steps from timing
            total_training_time += dt

        # —— logging ——
        loss_f = loss.item()
        if loss_f > 100:
            print("FAIL — loss exploded")
            sys.exit(1)

        ema = 0.98
        smooth_loss = ema * smooth_loss + (1 - ema) * loss_f
        debiased    = smooth_loss / (1 - ema ** (step + 1))
        pct         = 100 * progress
        remaining   = max(0, TIME_BUDGET - total_training_time)

        print(
            f"\rstep {step:05d} ({pct:.1f}%) | loss: {debiased:.4f} | "
            f"lrm: {lrm:.3f} | dt: {dt*1000:.0f}ms | remaining: {remaining:.0f}s    ",
            end="", flush=True,
        )

        # GC freeze after first step
        if step == 0:
            gc.collect()
            gc.freeze()
            gc.disable()

        step += 1

        if step > 5 and total_training_time >= TIME_BUDGET:
            break

    print()  # newline after \r

    # ---------------------------------------------------------------------------
    # Final evaluation
    # ---------------------------------------------------------------------------

    model.eval()
    val_roc_auc = evaluate_roc_auc(model, val_loader, device_type)

    # ---------------------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------------------

    t_end = time.time()
    startup_time = t_start_training - t_start

    if device_type == "cuda":
        peak_vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
    elif device_type == "mps":
        peak_vram_mb = torch.mps.current_allocated_memory() / 1024 / 1024
    else:
        peak_vram_mb = 0.0

    num_params = sum(p.numel() for p in model.parameters())

    print("---")
    print(f"val_roc_auc:      {val_roc_auc:.6f}")
    print(f"training_seconds: {total_training_time:.1f}")
    print(f"total_seconds:    {t_end - t_start:.1f}")
    print(f"startup_seconds:  {startup_time:.1f}")
    print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
    print(f"num_steps:        {step}")
    print(f"num_params_M:     {num_params / 1e6:.2f}")
    print(f"batch_size:       {BATCH_SIZE}")
    print(f"lr:               {LR}")
    print(f"dropout:          {DROPOUT}")
    print(f"focal_gamma:      {FOCAL_GAMMA}")

    # Save the model for inference
    torch.save(model.state_dict(), "model.pt")
    print("Saved model to model.pt")

if __name__ == "__main__":
    main()
