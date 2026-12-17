"""Study 78. Explicit relative ink geometry and an optional within-line loss.

Pass the unchanged line_context.encode features and the complete line mask
to Network(arm). The four arms cross a zero-initialized 8-to-64 projection
with a smooth emphasis on the largest BCE terms. Inference always cuts at
a nonnegative logit. No role, word count, script or label enters the head.
"""
import torch
from torch import nn
from torch.nn import functional as F

import line_context as base
from ink import require


ARMS = ("varied", "relative", "focus", "both")
RELATIVE = ("relative", "both")
FOCUS = ("focus", "both")
ARCH = "line-relative-78-v1"
FEATURES = ("local_gap_mean", "local_gap_min", "local_gap_max",
            "local_pitch_mean", "local_pitch_max",
            "other_gap_mean", "other_gap_max", "other_gap_second")


def _aligned(features, valid):
    require(features.ndim == 3 and features.shape[-1] == base.FEATURES == 134
            and features.is_floating_point() and valid.shape == features.shape[:2]
            and valid.device == features.device and valid.dtype == torch.bool, "Expected aligned line features")


def _neighbors(x):
    """Up to three other slots on each side. The middle slot never competes with itself."""
    windows = F.pad(x, (3, 3)).unfold(1, 7, 1)
    return torch.cat((windows[..., :3], windows[..., 4:]), dim=-1)


@torch.no_grad()
def geometry(features, valid):
    """Return eight signed comparisons per valid gap in FEATURES order.

    The original geometry divides all widths by line ink height. Index 128
    is the narrow logit / 5. Index 129 is four times the gap. The next two
    entries are the neighboring ink run widths. Pitch measures the distance
    between their centers. Real gaps and runs are strictly positive, so
    zero can represent a missing peer. Padding may contain unrelated views.
    """
    _aligned(features, valid)
    if not features.shape[1]:
        return features.new_zeros((*valid.shape, len(FEATURES)))
    scaled, left, right = features[..., 129:132].masked_fill(~valid[..., None], 0).unbind(-1)
    g = scaled / 4
    p = g + (left + right) / 2
    local = _neighbors(valid)
    count = local.sum(-1).clamp_min(1)
    gaps, pitch = _neighbors(g), _neighbors(p)
    low = gaps.masked_fill(~local, torch.inf).amin(-1).masked_fill(~local.any(-1), 0)
    # The three largest values suffice to remove one occurrence of g,
    # including ties. Pad short lines, and never use arbitrary tied indices.
    a, b, c = F.pad(g, (0, 3)).topk(3, dim=1, sorted=True).values.split(1, dim=1)
    largest = torch.where(g >= a, b, a)
    second = torch.where(g >= b, c, b)
    # Preserve exact ties even for many copies of the same FP32 fraction.
    # Only accumulate peer means at higher precision. The head stays FP32.
    n = (valid.sum(1, keepdim=True) - 1).clamp_min(1)
    mean = ((g.sum(1, keepdim=True, dtype=torch.float64) - g) / n).to(g.dtype)
    local_gap = (gaps.sum(-1, dtype=torch.float64) / count).to(g.dtype)
    local_pitch = (pitch.sum(-1, dtype=torch.float64) / count).to(g.dtype)
    peers = torch.stack((local_gap, low, gaps.amax(-1), local_pitch, pitch.amax(-1),
                         mean, largest, second), dim=-1)
    here = torch.stack((g, g, g, p, p, g, g, g), dim=-1)
    use = valid[..., None] & (peers > 0)
    return (here - peers).masked_fill(~use, 0) / (here + peers).masked_fill(~use, 1)


class _Projection(nn.Module):
    """No bias and no random draws, including during construction."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(base.HIDDEN, len(FEATURES)))

    def forward(self, values):
        return F.linear(values, self.weight)


class Network(base.Network):
    """The old state keys stay intact. Only relative and both add relative.weight."""

    def __init__(self, arm):
        require(arm in ARMS, "Unknown spacing arm")
        super().__init__("context")
        self.arm = arm
        self.relative = _Projection() if arm in RELATIVE else None

    def forward(self, features, valid):
        _aligned(features, valid)
        if not features.shape[1]:
            return features[..., 0]
        # Mask before matrix products as well as after them. Even a zero
        # upstream derivative can multiply nonfinite padding during backward.
        clean = features.masked_fill(~valid[..., None], 0)
        if self.relative is None:
            return super().forward(clean, valid)
        x = self.stem(clean) + self.relative(geometry(clean, valid))
        for block in self.blocks:
            x = block(x, valid.unsqueeze(-1), self.contextual)
        return self.output(x).squeeze(-1).masked_fill(~valid, 0)


def focus_loss(losses, valid):
    """Return an objective SUM. Divide by the batch's valid count once.

    For each line with n valid gaps, average its total unreduced BCE and
    n times its log-mean-exp BCE. At equal losses each valid gap receives
    its old weight. Difficult gaps of either class can receive more weight.
    Empty lines contribute zero. No competing line changes these weights.
    """
    require(losses.ndim == 2 and losses.is_floating_point() and losses.shape == valid.shape
            and valid.device == losses.device and valid.dtype == torch.bool, "Expected a masked BCE matrix")
    if not losses.shape[1]:
        return losses.sum()
    n = valid.sum(1)
    safe = losses.masked_fill(~valid, 0)
    # Empty rows keep zeros to avoid undefined logsumexp gradients at all -inf.
    masked = safe.masked_fill(~valid & (n[:, None] > 0), -torch.inf)
    logmean = torch.logsumexp(masked, dim=1) - n.clamp_min(1).to(losses.dtype).log()
    return (safe.sum() + (n * logmean).sum()) / 2
