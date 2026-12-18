"""Regress four position-preserving, bounded shifts from edge strips. No text inputs."""
import math
import torch
from torch import nn

from .margins79 import CAP, SHAPE, require

EPOCHS, BATCH = 24, 64
SEEDS = (1217,1218,1219)


def summarize(pixels):
    """Bound working size in the caller. Store direct local darkness, no per-page calibration."""
    require(pixels.dtype == torch.uint8 and pixels.ndim == 4 and tuple(pixels.shape[1:]) == SHAPE,
            "Expected integer edge strips")
    n = len(pixels)
    x = (255-pixels).reshape(n,4,48,8,16).float()/255
    groups = torch.cat((x.mean(-1),x.amax(-1)),dim=-1).transpose(-1,-2)
    axis = torch.linspace(-1,1,48).expand(n,4,1,48)
    identity = torch.eye(4).reshape(1,4,4,1).expand(n,4,4,48)
    return torch.cat((groups,axis,identity),dim=2).contiguous()


class Unit(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(32), nn.SiLU(),
            nn.Conv1d(32,32,5,padding=2*d,dilation=d,bias=False),
            nn.BatchNorm1d(32), nn.SiLU(), nn.Conv1d(32,32,1,bias=False))

    def forward(self,x):
        return x+self.block(x)


class Regressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv1d(21,32,5,padding=2,bias=False),
            Unit(1),Unit(2),Unit(4),nn.BatchNorm1d(32),nn.SiLU(),
            nn.AvgPool1d(4),nn.Flatten(),nn.Linear(32*12,1))
        nn.init.zeros_(self.trunk[-1].weight)
        nn.init.zeros_(self.trunk[-1].bias)
        self.register_buffer("sign",torch.tensor([x if i<2 else -x for i,x in enumerate(CAP)]))

    def forward(self,x):
        require(x.dtype == torch.float32 and x.shape[1:] == (4,21,48), "Different shape or precision")
        shifts = self.trunk(x.flatten(0,1)).reshape(len(x),4)
        return self.sign*torch.tanh(shifts)


def rate(epoch):
    require(type(epoch) is int and 1 <= epoch <= EPOCHS, "Bad epoch")
    return .0001 + .0019*.5*(1+math.cos(math.pi*(epoch-1)/(EPOCHS-1)))
