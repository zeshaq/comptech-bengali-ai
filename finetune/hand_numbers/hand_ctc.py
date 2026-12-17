"""Original Bengali digit recognizer for a field whose extent is already known."""
from hashlib import file_digest
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


VERSION = "hand-numbers-crnn-v1"
DIGITS = "০১২৩৪৫৬৭৮৯"
HEIGHT, WIDTH, STEPS = 48, 288, 72
SEEDS = (1217, 1218, 1219)
ARMS = ("plain", "varied")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    check(path.is_file() and not path.is_symlink(), "Expected local ordinary file")
    with path.open("rb") as src:
        return file_digest(src, "sha256").hexdigest()


def write_json(path, record):
    with path.open("x", encoding="utf8") as dst:
        json.dump(record, dst, allow_nan=False, sort_keys=True, ensure_ascii=False)
        dst.write("\n")


def layer(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
                         nn.BatchNorm2d(cout), nn.SiLU(inplace=True))


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.path = nn.Sequential(layer(channels, channels),
                                  nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(channels))

    def forward(self, x):
        return F.silu(x + self.path(x))


class FieldModel(nn.Module):
    """One frame per four input columns. The alphabet also contains a CTC blank."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            layer(1, 24), nn.MaxPool2d(2), Residual(24),
            layer(24, 48), nn.MaxPool2d(2), Residual(48),
            layer(48, 64, (2, 1)), Residual(64),
            layer(64, 96, (2, 1)), Residual(96),
            nn.Conv2d(96, 128, (3, 1), bias=False), nn.BatchNorm2d(128), nn.SiLU(inplace=True))
        self.sequence = nn.LSTM(128, 96, bidirectional=True, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 11))
        with torch.no_grad():
            self.head[-1].bias[0] = 1.5

    def forward(self, ink):
        check(ink.ndim == 4 and tuple(ink.shape[1:]) == (1, HEIGHT, WIDTH), "Unexpected field")
        features = self.encoder(ink).squeeze(2).transpose(1, 2).contiguous().float()
        with torch.autocast(device_type=ink.device.type, enabled=False):
            x, _ = self.sequence(features)
            return self.head(x)


def ink_tensor(images):
    """Use the full grayscale range, including the paper, without selecting a foreground."""
    return ((255. - images[:, None].float()) / 255.).contiguous(memory_format=torch.channels_last)


def losses(logits, labels, lengths):
    times = torch.full((len(logits),), logits.shape[1], dtype=torch.long, device="cpu")
    log_prob = F.log_softmax(logits.float(), -1).transpose(0, 1).contiguous()
    return F.ctc_loss(log_prob, labels, times, lengths, reduction="none", zero_infinity=False)


def collapse(row):
    return [n for i, n in enumerate(row) if n and (i == 0 or row[i-1] != n)]


def predictions(logits):
    """Score the whole greedy transcription by marginalizing all compatible paths."""
    check(logits.ndim == 3 and logits.shape[2] == 11 and len(logits), "Invalid batch")
    paths = [collapse(row) for row in logits.argmax(-1).tolist()]
    lengths = torch.tensor([len(p) for p in paths], dtype=torch.long)
    labels = torch.zeros((len(paths), logits.shape[1]), dtype=torch.long)
    for i, path in enumerate(paths):
        if path:
            labels[i, :len(path)] = torch.tensor(path)
    nll = losses(logits, labels.to(logits.device), lengths)
    check(torch.isfinite(nll).all().item() and nll.min().item() >= -0.0001, "Invalid CTC sum")
    probs = (-nll.double().clamp_min(0)).exp().tolist()
    return [("".join(DIGITS[n-1] for n in path), p) for path, p in zip(paths, probs, strict=True)]


def environment():
    d = torch.cuda.get_device_properties(0)
    return dict(device=d.name, uuid=str(d.uuid), memory=d.total_memory, torch=str(torch.__version__),
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                source=digest(Path(__file__)))
