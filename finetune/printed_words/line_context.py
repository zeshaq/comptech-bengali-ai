"""Learn spacing from visible strokes, nearest gaps and summary statistics of one line."""
import torch
from torch import nn

from ink import require


ARCH = "line-context-1"
ARMS = ("local", "context")
HIDDEN = 64
FEATURES = 134


def encode(head, images, geometry):
    """A single shared frozen extractor, using the narrow head's normal eval precision."""
    require(not head.training and not torch.is_grad_enabled() and images.ndim == 4
            and tuple(images.shape[1:]) == (1, 32, 64) and geometry.shape == (len(images), 5),
            "Expect frozen head and aligned line views")
    visual = head.features(images)
    ratio = geometry[:, :1] * 4
    score = head.head(torch.cat((visual, ratio), dim=1))
    return torch.cat((visual, score / 5, ratio, geometry[:, 1:]), dim=1)


class Message(nn.Module):
    """Expose the nearest token on either side and a mean and maximum for this line only."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(HIDDEN)
        self.update = nn.Sequential(nn.Linear(5 * HIDDEN, HIDDEN * 2), nn.SiLU(),
                                    nn.Linear(HIDDEN * 2, HIDDEN))

    def forward(self, x, valid, contextual):
        z = self.norm(x)
        if contextual:
            clean = z.masked_fill(~valid, 0)
            pad = torch.zeros_like(z[:, :1])
            left = torch.cat((pad, clean[:, :-1]), dim=1)
            right = torch.cat((clean[:, 1:], pad), dim=1)
            mean = clean.sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)
            peak = z.masked_fill(~valid, -1e4).max(1, keepdim=True).values
            values = (z, left, right, mean.expand_as(z), peak.expand_as(z))
        else:
            # Each gap gets the same parameter budget, without a path from other gaps.
            values = (z,) * 5
        return x + self.update(torch.cat(values, dim=-1))


class Network(nn.Module):
    def __init__(self, arm):
        super().__init__()
        require(arm in ARMS, "Unknown comparison")
        self.contextual = arm == "context"
        self.stem = nn.Linear(FEATURES, HIDDEN)
        self.blocks = nn.ModuleList(Message() for _ in range(3))
        self.output = nn.Sequential(nn.LayerNorm(HIDDEN), nn.Linear(HIDDEN, 1))

    def forward(self, features, valid):
        require(features.ndim == 3 and features.shape[-1] == FEATURES and valid.shape == features.shape[:2]
                and valid.dtype == torch.bool and features.shape[1] > 0, "Invalid line batch")
        x = self.stem(features)
        for block in self.blocks:
            x = block(x, valid.unsqueeze(-1), self.contextual)
        return self.output(x).squeeze(-1).masked_fill(~valid, 0)
