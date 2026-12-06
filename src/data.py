"""CIFAR-10 loading, deterministic train/validation split and batch loaders.

Design notes
------------
* Data come exclusively from ``torchvision.datasets.CIFAR10``: the official
  50,000-image training partition and the 10,000-image test partition.
* A *stratified*, seeded split moves 500 images per class (5,000 total) from
  the training partition into a validation set. The resulting indices are
  saved to ``outputs/split_indices.json`` so every exercise uses the same
  45,000 / 5,000 split.
* Normalisation statistics are computed on the 45k training subset only, so
  neither the validation nor the test set leaks into preprocessing.
* The test partition is only ever passed to ``evaluate`` once, after model
  selection on validation data has finished.
* Because training runs on CPU, the whole dataset is kept as float tensors in
  memory and served by a light-weight loader. Data augmentation is applied
  to each mini-batch in a vectorised way (one affine warp per image), which is
  far faster than per-image PIL transforms while being mathematically the
  same family of transforms (horizontal flip, translation, small rotation).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from . import config


@dataclass
class CIFAR10Splits:
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor


def stratified_split(labels: np.ndarray, val_per_class: int, seed: int):
    """Return (train_idx, val_idx) with ``val_per_class`` images of each class in val."""
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        rng.shuffle(idx)
        val_idx.append(idx[:val_per_class])
        train_idx.append(idx[val_per_class:])
    return np.sort(np.concatenate(train_idx)), np.sort(np.concatenate(val_idx))


def load_cifar10(data_dir=config.DATA_DIR, val_size: int = config.VAL_SIZE,
                 seed: int = config.SEED, save_split: bool = True) -> CIFAR10Splits:
    train_set = torchvision.datasets.CIFAR10(str(data_dir), train=True, download=True)
    test_set = torchvision.datasets.CIFAR10(str(data_dir), train=False, download=True)
    assert len(train_set) == 50_000 and len(test_set) == 10_000

    x_all = torch.from_numpy(train_set.data).permute(0, 3, 1, 2).float().div_(255)
    y_all = np.asarray(train_set.targets)
    x_test = torch.from_numpy(test_set.data).permute(0, 3, 1, 2).float().div_(255)
    y_test = torch.as_tensor(test_set.targets)

    tr_idx, va_idx = stratified_split(y_all, val_size // 10, seed)
    if save_split:
        config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        with open(config.OUTPUT_DIR / "split_indices.json", "w") as f:
            json.dump({"seed": seed, "train_idx": tr_idx.tolist(),
                       "val_idx": va_idx.tolist()}, f)

    x_train, x_val = x_all[tr_idx], x_all[va_idx]
    del x_all, train_set, test_set          # free the un-split copy (~0.6 GB)
    y_train = torch.as_tensor(y_all[tr_idx])
    y_val = torch.as_tensor(y_all[va_idx])

    # Channel statistics from the training subset only (no leakage).
    mean = x_train.mean(dim=(0, 2, 3)).view(1, 3, 1, 1)
    std = x_train.std(dim=(0, 2, 3)).view(1, 3, 1, 1)
    for x in (x_train, x_val, x_test):      # normalise in place: no extra copies
        x.sub_(mean).div_(std)
    return CIFAR10Splits(x_train, y_train, x_val, y_val, x_test, y_test, mean, std)


class BatchAugment:
    """Vectorised CIFAR-10 augmentation for a normalised batch (N, 3, 32, 32).

    For each image independently:
      * horizontal flip with probability 0.5,
      * translation of up to ``max_shift`` pixels in x and y,
      * rotation of up to ``max_deg`` degrees.
    Pixels sampled outside the image are filled by reflection, which avoids
    introducing artificial black borders.
    """

    def __init__(self, max_shift: int = 4, max_deg: float = 10.0, p_flip: float = 0.5):
        self.max_shift, self.max_deg, self.p_flip = max_shift, max_deg, p_flip

    def __call__(self, x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        n, _, h, w = x.shape
        ang = (torch.rand(n, generator=gen) * 2 - 1) * math.radians(self.max_deg)
        flip = torch.where(torch.rand(n, generator=gen) < self.p_flip, -1.0, 1.0)
        # Affine grids use normalised coordinates in [-1, 1]: 1 px = 2 / size.
        tx = (torch.randint(-self.max_shift, self.max_shift + 1, (n,), generator=gen) * 2 / w).float()
        ty = (torch.randint(-self.max_shift, self.max_shift + 1, (n,), generator=gen) * 2 / h).float()
        cos, sin = torch.cos(ang), torch.sin(ang)
        theta = torch.stack([
            torch.stack([cos * flip, -sin, tx], dim=1),
            torch.stack([sin * flip, cos, ty], dim=1),
        ], dim=1)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection",
                             align_corners=False)


class TensorLoader:
    """Minimal, seeded DataLoader replacement for in-memory tensors."""

    def __init__(self, x, y, batch_size=config.BATCH_SIZE, shuffle=False,
                 augment: BatchAugment | None = None, seed: int = config.SEED):
        self.x, self.y = x, y
        self.batch_size, self.shuffle, self.augment = batch_size, shuffle, augment
        self.gen = torch.Generator().manual_seed(seed)

    def __len__(self):
        return math.ceil(len(self.x) / self.batch_size)

    def __iter__(self):
        n = len(self.x)
        order = torch.randperm(n, generator=self.gen) if self.shuffle else torch.arange(n)
        for i in range(0, n, self.batch_size):
            idx = order[i:i + self.batch_size]
            xb, yb = self.x[idx], self.y[idx]
            if self.augment is not None:
                xb = self.augment(xb, self.gen)
            yield xb, yb


def make_loaders(splits: CIFAR10Splits, augment: bool = False,
                 batch_size: int = config.BATCH_SIZE, seed: int = config.SEED):
    """Return (train, train_eval, val, test) loaders.

    ``train`` is shuffled (and optionally augmented); ``train_eval`` iterates
    the same 45k training images *without* augmentation so that reported
    training accuracy is measured on clean images, comparable to val/test.
    """
    aug = BatchAugment() if augment else None
    return (
        TensorLoader(splits.x_train, splits.y_train, batch_size, True, aug, seed),
        TensorLoader(splits.x_train, splits.y_train, 1024),
        TensorLoader(splits.x_val, splits.y_val, 1024),
        TensorLoader(splits.x_test, splits.y_test, 1024),
    )
