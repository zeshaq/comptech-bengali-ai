"""Study 96. Recognize a complete number and judge the supplied field from its original pixels."""
import math

import torch
from torch import nn
from torch.nn import functional as F

SYMBOLS = "0123456789০১২৩৪৫৬৭৮৯.,৳"
SEEDS = (9601, 9602)
COUNT, BATCH, EPOCHS = 30720, 64, 20
WARMUP = COUNT//BATCH
STEPS = WARMUP*EPOCHS
FRAMES = 128


def check(ok, error):
    if not ok:
        raise ValueError(error)


class Residual(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.path = nn.Sequential(
            nn.Conv1d(64, 64, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(64), nn.SiLU(), nn.Conv1d(64, 64, 1, bias=False), nn.BatchNorm1d(64))

    def forward(self, x):
        return F.silu(x+self.path(x))


class Verifier(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [nn.PixelUnshuffle(2)]
        n = 4
        for size, stride in ((12, (2, 1)), (24, (2, 2)), (32, (2, 1)), (48, (1, 1))):
            layers.extend([nn.Conv2d(n, size, 3, stride, 1, bias=False), nn.BatchNorm2d(size), nn.SiLU()])
            n = size
        layers.extend([nn.Conv2d(48, 64, (5, 1), bias=False), nn.BatchNorm2d(64), nn.SiLU()])
        self.stem = nn.Sequential(*layers)
        self.layers = nn.Sequential(*(Residual(d) for d in (1, 2, 4, 8)))
        self.head = nn.Linear(64, len(SYMBOLS)+1)
        self.judge = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1))
        with torch.no_grad():
            self.head.bias[0] = 2.

    def forward(self, pixels):
        check(pixels.ndim == 3 and pixels.shape[1:] == (80, 512) and pixels.dtype == torch.uint8
              and len(pixels) > 0 and pixels.device.type == "cpu", "Expected normalized CPU fields")
        x = pixels[:, None].float().div_(255.)
        features = self.stem(x)
        check(features.shape[1:] == (64, 1, FRAMES), "Unexpected sampling geometry")
        features = self.layers(features.squeeze(2).contiguous())
        suitability = self.judge(torch.cat((features.mean(2), features.amax(2)), 1)).squeeze(1)
        return self.head(features.transpose(1, 2)), suitability


def initialize(seed):
    check(type(seed) is int and seed in SEEDS, "Unexpected model seed")
    torch.random.default_generator.manual_seed(seed)
    model = Verifier()
    model.stem.to(memory_format=torch.channels_last)
    return model


def loss(logits, suitability, targets, lengths):
    """Average over the supported rows for CTC, over all rows for the field decision."""
    n = len(logits)
    check(n and logits.shape == (n, FRAMES, len(SYMBOLS)+1) and suitability.shape == lengths.shape == (n,)
          and logits.dtype == suitability.dtype == torch.float32 and targets.shape == (n, 24)
          and targets.dtype == lengths.dtype == torch.long and targets.min() >= 0
          and targets.max() <= len(SYMBOLS) and lengths.min() >= 0 and lengths.max() <= targets.shape[1]
          and torch.equal(targets.ne(0), torch.arange(24) < lengths[:, None]), "Invalid field supervision")
    positive = lengths != 0
    decision = F.binary_cross_entropy_with_logits(suitability, positive.float())
    if positive.any():
        logp = logits[positive].log_softmax(-1).transpose(0, 1).contiguous()
        size = lengths[positive]
        alignment = F.ctc_loss(logp, targets[positive], torch.full_like(size, FRAMES),
                               size, reduction="mean", zero_infinity=False)
    else:
        alignment = logits.sum()*0
    total = alignment+.5*decision
    check(torch.isfinite(total), "Nonfinite loss")
    return total, alignment, decision


def rate(step):
    check(type(step) is int and 1 <= step <= STEPS, "Step outside fixed schedule")
    if step <= WARMUP:
        return .002*step/WARMUP
    return .0001+.00095*(1+math.cos(math.pi*(step-WARMUP)/(STEPS-WARMUP)))


def decode(logits):
    check(logits.dtype == torch.float32 and logits.ndim == 3
          and logits.shape[1:] == (FRAMES, len(SYMBOLS)+1)
          and torch.isfinite(logits).all(), "Invalid reading scores")
    return ["".join(SYMBOLS[c-1] for j, c in enumerate(row) if c and (j == 0 or row[j-1] != c))
            for row in logits.argmax(2).tolist()]


def offer(texts, logits):
    """Count strict eligibility and literal equality separately. Do not repair or parse the reading."""
    check(len(texts) == len(logits) == 2 and all(isinstance(t, str) and set(t) <= set(SYMBOLS)
          and len(t) <= FRAMES for t in texts) and all(type(v) is float and math.isfinite(v)
          for v in logits), "Expected a verified pair")
    if min(logits) <= 0:
        return None, "unsupported"
    if not all(texts):
        return None, "empty"
    if texts[0] != texts[1]:
        return None, "disagree"
    return texts[0], None
