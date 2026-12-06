"""Model definitions for Exercises 1-4.

Trainable-layer counting convention: a *trainable layer* is a layer with
learnable weights (``nn.Linear`` or ``nn.Conv2d``). Activations, pooling,
flattening and dropout have no parameters and are therefore not counted.
"""
from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    """Exercise 1: three fully connected (trainable) layers.

    3x32x32 image -> flatten (3072) -> FC 512 -> ReLU -> FC 256 -> ReLU -> FC 10
    """

    def __init__(self, in_dim: int = 3 * 32 * 32, hidden=(512, 256), n_classes: int = 10):
        super().__init__()
        h1, h2 = hidden
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, h1), nn.ReLU(inplace=True),   # trainable layer 1
            nn.Linear(h1, h2), nn.ReLU(inplace=True),       # trainable layer 2
            nn.Linear(h2, n_classes),                       # trainable layer 3 (logits)
        )

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    """Configurable VGG-style CNN used by Exercises 2, 3 and 4.

    The network has two resolution *stages* (32x32 and 16x16). Each stage is
    ``convs_per_stage`` x [3x3 conv (padding 1) -> ReLU] followed by a single
    2x2 max-pool, so the feature map is pooled only twice (32 -> 16 -> 8).
    Pooling only after a full stage keeps fine spatial detail available to
    the first convolutions, which matters at CIFAR-10's 32x32 resolution.
    Stage 1 has ``width`` channels, stage 2 has ``2 * width``. A single linear
    classifier maps the 8x8x(2*width) feature map to 10 logits.

    * ``width=32, convs_per_stage=1`` is the Exercise 2 baseline: two conv
      layers + one linear layer = **3 trainable layers**.
    * ``dropout > 0`` inserts dropout on the flattened features right before
      the classifier, the most heavily parameterised layer (Exercise 3).
    * Exercise 4 varies ``width`` and ``convs_per_stage`` (depth).
    """

    def __init__(self, width: int = 32, convs_per_stage: int = 1,
                 dropout: float = 0.0, n_classes: int = 10):
        super().__init__()
        layers, in_ch = [], 3
        for stage_ch in (width, 2 * width):
            for _ in range(convs_per_stage):
                layers += [nn.Conv2d(in_ch, stage_ch, 3, padding=1), nn.ReLU(inplace=True)]
                in_ch = stage_ch
            layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers)
        head = [nn.Flatten()]
        if dropout > 0:
            head.append(nn.Dropout(dropout))
        head.append(nn.Linear(in_ch * 8 * 8, n_classes))
        self.classifier = nn.Sequential(*head)
        self.width, self.convs_per_stage = width, convs_per_stage

    @property
    def n_conv_layers(self) -> int:
        return 2 * self.convs_per_stage

    @property
    def n_trainable_layers(self) -> int:
        return self.n_conv_layers + 1

    def forward(self, x):
        return self.classifier(self.features(x))


def count_trainable_layers(model: nn.Module) -> int:
    return sum(isinstance(m, (nn.Linear, nn.Conv2d)) for m in model.modules())


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def parameter_table(model: nn.Module):
    """Per-layer parameter breakdown as a list of dicts (for reporting)."""
    rows = []
    for name, m in model.named_modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            n = sum(p.numel() for p in m.parameters() if p.requires_grad)
            shape = (f"{m.in_channels}->{m.out_channels}, k={m.kernel_size[0]}"
                     if isinstance(m, nn.Conv2d) else f"{m.in_features}->{m.out_features}")
            rows.append({"layer": name, "type": type(m).__name__, "shape": shape, "params": n})
    return rows
