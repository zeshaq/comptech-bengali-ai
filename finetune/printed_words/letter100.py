"""Study 100, Local. One logit per four pixels, no spelling or field-level input."""
import math

import torch
from torch import nn
from torch.nn import functional as F


SEED, SHUFFLE_SEED = 10001, 100001
COUNT = {"train": 36864, "fit": 6144, "dev": 8064}
POSITIVES, FRAMES, BATCH, EPOCHS = 12288, 128, 64, 12
WARMUP = COUNT["train"] // BATCH
STEPS = EPOCHS * WARMUP


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Local(nn.Module):
    def __init__(self):
        super().__init__()
        stem = [nn.PixelUnshuffle(2)]
        channels = 4
        for width, stride in ((12, (2, 1)), (24, (2, 2)), (32, (2, 1)), (48, (1, 1))):
            stem.extend([nn.Conv2d(channels, width, 3, stride, padding=1, bias=False),
                         nn.BatchNorm2d(width), nn.SiLU()])
            channels = width
        stem.extend([nn.Conv2d(48, 64, (5, 1), bias=False), nn.BatchNorm2d(64), nn.SiLU()])
        self.stem = nn.Sequential(*stem)
        self.local = nn.Sequential(nn.Conv1d(64, 64, 3, padding=1, bias=False),
                                   nn.BatchNorm1d(64), nn.SiLU(), nn.Conv1d(64, 1, 1))

    def forward(self, bands):
        """Use the study 96 normalized bytes once, without inverting or rescaling the contrast again."""
        require(bands.ndim == 3 and bands.shape[1:] == (80, 512) and len(bands) > 0
                and bands.dtype == torch.uint8 and bands.device.type == "cpu", "Expected normalized fields")
        features = self.stem(bands[:, None].float().div_(255.))
        require(features.shape[1:] == (64, 1, FRAMES), "Wrong field geometry")
        logits = self.local(features.squeeze(2).contiguous()).squeeze(1)
        require(logits.shape == (len(bands), FRAMES) and logits.dtype == torch.float32, "Invalid frame logits")
        return logits


def initial():
    torch.random.default_generator.manual_seed(SEED)
    model = Local()
    model.stem.to(memory_format=torch.channels_last)
    return model


def rate(step):
    require(type(step) is int and 1 <= step <= STEPS, "Step outside the frozen schedule")
    if step <= WARMUP:
        return .002 * step / WARMUP
    return .0001 + .00095 * (1 + math.cos(math.pi * (step-WARMUP) / (STEPS-WARMUP)))


def targets(centers):
    """The -1 sentinel is all-negative, including at step zero."""
    require(centers.ndim == 1 and len(centers) > 0 and centers.dtype == torch.int16
            and centers.device.type == "cpu" and
            ((centers == -1) | ((centers >= 1) & (centers <= FRAMES-2))).all(), "Invalid letter centers")
    distances = (torch.arange(FRAMES, dtype=torch.int16) - centers[:, None]).abs()
    return ((centers[:, None] != -1) & (distances <= 1)).float()


def loss(logits, centers):
    require(logits.shape == (len(centers), FRAMES) and logits.device.type == "cpu"
            and logits.dtype == torch.float32, "Invalid training logits")
    bce = F.binary_cross_entropy_with_logits(logits, targets(centers), reduction="mean",
                                             pos_weight=logits.new_tensor(127.))
    require(torch.isfinite(bce), "Nonfinite letter loss")
    return bce


def maxima(model, bands):
    require(torch.is_inference_mode_enabled() and not any(m.training for m in model.modules())
            and not any(p.requires_grad for p in model.parameters()) and len(bands) == BATCH,
            "Expected frozen inference on a complete batch")
    logits = model(bands)
    require(torch.isfinite(logits).all(), "Nonfinite letter scores")
    return logits.amax(dim=1)
