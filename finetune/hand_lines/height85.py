"""Zero-initialized, column-local height attention for the two matched study 85 conditions."""
from collections import OrderedDict

import torch
from torch import nn
import torch.nn.functional as F

import line_crnn as base

MODES = ("uniform","adaptive")
PARAMS = 6767749
GATE = "vision.height.weight"


class Height(nn.Module):
    """One distribution over six rows per feature group per column, never across time."""

    def __init__(self, mode):
        super().__init__()
        base.check(mode in MODES, "Unknown height condition")
        self.enabled = float(mode == "adaptive")
        # No additional random initialization. Both optimizers see this tensor.
        self.weight = nn.Parameter(torch.zeros(8,128,1,1))

    def gains(self, x):
        base.check(x.ndim == 4 and tuple(x.shape[1:3]) == (128,6), "Expected six-row features")
        scores = F.conv2d(x,self.weight)
        with torch.autocast(device_type=x.device.type,enabled=False):
            gains = (scores.float()*self.enabled).softmax(dim=2)*3. + .5
        return gains.to(dtype=x.dtype)

    def forward(self, x):
        weights = self.gains(x).permute(0,2,3,1)
        values = x.permute(0,2,3,1).unflatten(-1,(8,16))
        out = (values*weights.unsqueeze(-1)).flatten(-2)
        return out.permute(0,3,1,2).contiguous(memory_format=torch.channels_last)


def attach(model, mode):
    """Keep all existing parameter names. Insert immediately before the stride to three rows."""
    base.check(type(model) is base.LineReader and tuple(model.vision._modules) == tuple(map(str,range(15)))
               and model.vision[9][0].in_channels == 128 and model.vision[9][0].stride == (2,1),
               "Changed visual backbone")
    layers = OrderedDict()
    for k,v in model.vision.named_children():
        if k == "9":
            layers["height"] = Height(mode)
        layers[k] = v
    model.vision = nn.Sequential(layers)
    base.check(sum(p.numel() for p in model.parameters()) == PARAMS and
               model.state_dict()[GATE].shape == (8,128,1,1), "Unexpected height parameter count")
    return model
