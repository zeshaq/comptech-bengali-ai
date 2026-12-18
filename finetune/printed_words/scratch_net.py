"""Small printed-line recognizer. No pretrained assets, lexicon or post-hoc script changes."""
import torch
from torch import nn
from torch.nn import functional as F

from ink import require

ARCH = "printed-words-crnn-1"


def conv(ch_in, ch_out, stride=1):
    return nn.Sequential(nn.Conv2d(ch_in, ch_out, 3, stride=stride, padding=1, bias=False),
                         nn.BatchNorm2d(ch_out), nn.SiLU(inplace=True))


class Block(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.two = nn.Sequential(conv(channels, channels),
                                 nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(channels))

    def forward(self, x):
        return F.silu(self.two(x) + x)


class Cuts(nn.Module):
    """Classify actual gaps using local ink and width normalized by observed line height."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(conv(1, 16, 2), conv(16, 32, 2), conv(32, 48, 2),
                                      conv(48, 64, 2), nn.AdaptiveAvgPool2d((1, 2)), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(129, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, mask, ratio):
        f = self.features(mask)
        return self.head(torch.cat((f, ratio[:, None] * 4.), dim=1)).flatten()


class Recognizer(nn.Module):
    """Word crop of height 32. One CTC frame per four horizontal pixels."""

    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Sequential(conv(1, 32), nn.MaxPool2d(2), Block(32),
                                  conv(32, 64), nn.MaxPool2d(2), Block(64),
                                  conv(64, 96, (2, 1)), Block(96),
                                  conv(96, 160, (2, 1)), Block(160),
                                  conv(160, 192, (2, 1)), Block(192))
        self.sequence = nn.LSTM(192, 160, num_layers=2, bidirectional=True, dropout=.15, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(320), nn.Linear(320, classes))
        with torch.no_grad():
            self.head[1].bias[0] = 2.

    def forward(self, x):
        x = self.stem(x).squeeze(2).transpose(1, 2).contiguous().float()
        with torch.autocast(device_type=x.device.type, enabled=False):
            x, _ = self.sequence(x)
            return self.head(x)


class PrintedModel(nn.Module):
    def __init__(self, alphabet):
        super().__init__()
        require(len(alphabet) > 0 and len(set(alphabet)) == len(alphabet)
                and not any(c.isspace() for c in alphabet), "Expected distinct non-space symbols")
        self.alphabet = alphabet
        self.cuts = Cuts()
        self.reader = Recognizer(len(alphabet) + 1)


def collapse(indices):
    return [value for i, value in enumerate(indices) if value and (i == 0 or indices[i - 1] != value)]


def transcripts(logits, lengths, alphabet):
    """Return greedy CTC symbols for the nonpadded part of each prediction."""
    paths = logits.argmax(-1).tolist()
    out = []
    for row, n in zip(paths, lengths.tolist(), strict=True):
        require(0 < n <= len(row), "Invalid frame length")
        ids = collapse(row[:n])
        out.append(("".join(alphabet[i - 1] for i in ids), ids))
    return out


def readings(logits, lengths, alphabet):
    """Sum the probability of every CTC alignment for each greedy output, blanks included."""
    answers = transcripts(logits, lengths, alphabet)
    labels = torch.tensor([i for _, ids in answers for i in ids], dtype=torch.long, device=logits.device)
    sizes = torch.tensor([len(ids) for _, ids in answers], dtype=torch.long)
    lp = F.log_softmax(logits.float(), dim=-1).transpose(0, 1).contiguous()
    nll = F.ctc_loss(lp, labels, lengths.cpu(), sizes, reduction="none", zero_infinity=False)
    require(torch.isfinite(nll).all().item() and nll.min().item() >= -1e-4, "Invalid CTC likelihood")
    probabilities = (-nll.double().clamp_min(0)).exp().tolist()
    return [(word, p) for (word, _), p in zip(answers, probabilities, strict=True)]
