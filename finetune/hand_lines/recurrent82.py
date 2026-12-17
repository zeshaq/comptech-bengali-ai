"""Causal prediction over integer character sequences. No text conversion or image access."""
from collections import defaultdict
from hashlib import sha256
import math

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .ctc_beam import CLASSES, check
else:
    from ctc_beam import CLASSES, check

EPOCHS, BATCH = 20, 128
SYMBOLS = CLASSES-1
PARAMETERS = 263140
SEEDS = (1217, 1218, 1219)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(CLASSES, 64, padding_idx=0)
        self.layers = nn.LSTM(64, 128, 2, batch_first=True, dropout=0.20)
        self.head = nn.Linear(128, SYMBOLS)

    def forward(self, targets):
        # A zero input starts a new history for every row. Never give the
        # model the character at the position it is being asked to predict.
        history = F.pad(targets[:, :-1], (1, 0))
        hidden, _ = self.layers(self.embedding(history))
        return self.head(hidden)


def matrix(rows):
    """Empty paths are valid at inference. Keep one masked step for an all-empty batch."""
    check(rows and all(type(r) is bytes and len(r) <= 384 and
                       (not r or 1 <= min(r) <= max(r) <= SYMBOLS) for r in rows),
          "Invalid unpadded paths")
    n = max(1, max(map(len, rows)))
    padded = bytearray().join(r.ljust(n, b"\0") for r in rows)
    return torch.frombuffer(padded, dtype=torch.uint8).view(len(rows), n).long()


def objective(logits, targets):
    """Loss per real token. IDs 1 through 164 map to columns 0 through 163."""
    check(logits.shape == (*targets.shape, SYMBOLS) and targets.dtype == torch.long,
          "Unaligned training data")
    return F.cross_entropy(logits.reshape(-1, SYMBOLS), targets.flatten()-1, ignore_index=-1)


def batches(rows, generator):
    bins = defaultdict(list)
    for i, row in enumerate(rows):
        check(0 < len(row) <= 128, "Empty or overlong training sequence")
        bins[(len(row)+15)//16].append(i)
    schedule = []
    for k in sorted(bins):
        ids = [bins[k][j] for j in torch.randperm(len(bins[k]), generator=generator).tolist()]
        schedule.extend(ids[i:i+BATCH] for i in range(0, len(ids), BATCH))
    check(sorted(i for ids in schedule for i in ids) == list(range(len(rows))), "Lost training row")
    return [schedule[i] for i in torch.randperm(len(schedule), generator=generator).tolist()]


def rate(epoch):
    check(type(epoch) is int and 1 <= epoch <= EPOCHS, "Unexpected epoch")
    return 0.0003 + 0.00135*(1+math.cos(math.pi*(epoch-1)/(EPOCHS-1)))


def state(model):
    """Fingerprint named CPU FP32 tensors in a stable order. Include the embedding's padding row."""
    check(sum(p.numel() for p in model.parameters()) == PARAMETERS and
          not torch.count_nonzero(model.embedding.weight[0]), "Changed architecture or padding")
    h = sha256()
    for name, tensor in sorted(model.state_dict().items()):
        check(tensor.device.type == "cpu" and tensor.dtype == torch.float32 and torch.isfinite(tensor).all(),
              "Unexpected weight or precision")
        h.update((name+str(tuple(tensor.shape))+"\n").encode("ascii"))
        h.update(tensor.numpy().astype("<f4", copy=False).tobytes())
    return h.hexdigest()


@torch.inference_mode()
def probe(model):
    """A fixed synthetic check covering one-character, repeated, padded and marker input."""
    check(not model.training, "Disable dropout for the probe")
    logits = model(matrix([b"", b"\1", bytes([7,7,1,6,1]), bytes([1,2,161,162,163,164])]))
    check(logits.dtype == torch.float32 and torch.isfinite(logits).all(), "Invalid probe")
    return sha256(logits.numpy().astype("<f4", copy=False).tobytes()).hexdigest()


@torch.inference_mode()
def log_probabilities(models, targets):
    """Sum the three conditional probabilities before taking the logarithm. Return zero at pads."""
    check(len(models) == len(SEEDS) and all(not m.training for m in models), "Use all three eval models")
    wanted = (targets-1).clamp_min(0).unsqueeze(-1)
    per_seed = []
    for model in models:
        logits = model(targets)
        check(logits.shape == (*targets.shape, SYMBOLS) and logits.dtype == torch.float32
              and torch.isfinite(logits).all(), "Unexpected next-character logits")
        logs = F.log_softmax(logits.double(), dim=-1)
        per_seed.append(logs.gather(2, wanted).squeeze(-1))
    result = torch.logsumexp(torch.stack(per_seed), dim=0)-math.log(len(models))
    return result.masked_fill(targets == 0, 0.)
