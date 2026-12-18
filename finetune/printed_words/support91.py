"""Independent location of numeric words in a full band, without OCR inputs."""
import math

import torch
from torch import nn
from torch.nn import functional as F


SEEDS = (9101, 9102)
WEIGHTS = (6., 128., 128.)
STEPS = 5376
WARMUP = 336
BATCH = 64


class Residual(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(32, 32, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(4, 32), nn.SiLU(), nn.Conv1d(32, 32, 1))

    def forward(self, x):
        return x + self.block(x)


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        previous = 1
        for depth in (8, 16, 24, 32):
            k, stride = (5, (2, 2)) if previous == 1 else (3, (2, 1))
            layers.extend([nn.Conv2d(previous, depth, k, stride, padding=k//2),
                           nn.GroupNorm(4, depth), nn.SiLU()])
            previous = depth
        self.stem = nn.Sequential(*layers)
        self.head = nn.Sequential(*(Residual(d) for d in (1, 2, 4, 8, 16, 32)),
                                  nn.Conv1d(32, 3, 1))

    def forward(self, pixels):
        if pixels.ndim != 3 or pixels.shape[1:] != (64, 1024) or pixels.dtype != torch.uint8:
            raise ValueError("Expected uint8 full bands")
        x = pixels.unsqueeze(1).float().div_(255)
        return self.head(self.stem(x).mean(dim=2))


def initialize(seed):
    torch.manual_seed(seed)
    net = Detector()
    net.stem.to(memory_format=torch.channels_last)
    return net


def loss(logits, labels):
    if labels.dtype != torch.uint8 or labels.shape != logits.shape or logits.shape[1:] != (3, 512):
        raise ValueError("Expected three matching maps")
    return F.binary_cross_entropy_with_logits(
        logits, labels.float(), pos_weight=logits.new_tensor(WEIGHTS).view(1, 3, 1))


def probabilities(logits):
    return torch.sigmoid(logits - logits.new_tensor(WEIGHTS).view(1, 3, 1).log())


def rate(step):
    if not 1 <= step <= STEPS:
        raise ValueError("Invalid step")
    if step <= WARMUP:
        return .002 * step / WARMUP
    position = (step - WARMUP) / (STEPS - WARMUP)
    return .0001 + .00095 * (1 + math.cos(math.pi * position))


def update(net, optimizer, pixels, labels, step):
    for group in optimizer.param_groups:
        group["lr"] = rate(step)
    optimizer.zero_grad(set_to_none=True)
    objective = loss(net(pixels), labels)
    objective.backward()
    norm = nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
    optimizer.step()
    return objective.item(), norm.item()
