"""Study 89. Matched residual heads for unary cuts and complete printed partitions.

Index internal cuts from 1 through n. In the dense span matrix, entry
[i,j] represents the arc i -> j+1. The diagonal covers a single ink run.
The only inputs are the frozen line_context.encode tensors and a prefix mask.
"""
import torch
from torch import nn
from torch.nn import functional as F

import line_context as base
from ink import require


ARCH = "line-partition-89-v1"
ARMS = ("unary", "joint")
RANK = 16


def checked_mask(mask):
    """Check once at the data boundary, outside the per-step GPU loop."""
    require(mask.ndim == 2 and mask.dtype == torch.bool and not (mask[:,1:] & ~mask[:,:-1]).any(),
            "Expected consecutive gap positions")


@torch.no_grad()
def geometry(features, valid):
    """Derive all span widths from adjacent ink lengths without counting boundary whitespace."""
    g = valid.shape[1]
    scaled, left, right = features[...,129:132].masked_fill(~valid[...,None],0).unbind(-1)
    pos = torch.arange(g+1,device=valid.device)
    # CUDA floating-point cumsum is incompatible with strict deterministic execution.
    # Sum exact FP32 inputs in FP64, once per prefix. Geometry has no learned parameters.
    prefix = (left.double()+scaled.double()/4) @ (pos[:-1,None] < pos[None,:]).double()
    end = valid.sum(1)
    ends = pos[None,:] == end[:,None]
    last = (right * ends[:,1:]).sum(1,keepdim=True)
    stops = prefix + F.pad(left,(0,1)) + last*ends
    distance = pos[None,:]-pos[:,None]+1
    real = (distance > 0) & (pos[None,None,:] <= end[:,None,None])
    width = (stops[:,None,:]-prefix[:,:,None]).masked_fill(~real,0).float()
    s = width/(1+width)
    count = distance.expand_as(width).masked_fill(~real,0).float()
    r = count/(1+count)
    basis = torch.stack((real.float(),s,r,s.square(),s*r,r.square()),dim=-1)
    return basis, real


class Network(base.Network):
    def __init__(self, arm):
        require(arm in ARMS, "Invalid partition model")
        super().__init__("context")
        self.arm = arm
        self.query = nn.Linear(base.HIDDEN,RANK)
        self.key = nn.Linear(base.HIDDEN,RANK)
        self.width = nn.Linear(6,1,bias=False)
        nn.init.zeros_(self.query.weight)
        nn.init.zeros_(self.query.bias)
        nn.init.zeros_(self.width.weight)

    def forward(self, features, valid):
        require(features.ndim == 3 and features.shape[-1] == base.FEATURES == 134
                and features.dtype == torch.float32 and valid.dtype == torch.bool
                and features.shape[:2] == valid.shape and valid.device == features.device,
                "Invalid feature batch")
        x = self.stem(features.masked_fill(~valid[...,None],0))
        if valid.shape[1]:
            for block in self.blocks:
                x = block(x,valid[...,None],True)
        hidden = self.output[0](x).masked_fill(~valid[...,None],0)
        logits = self.output[1](hidden).squeeze(-1).masked_fill(~valid,0)
        left = self.query(F.pad(hidden,(0,0,1,0)))
        right = self.key(F.pad(hidden,(0,0,0,1)))
        basis, real = geometry(features,valid)
        spans = torch.bmm(left,right.transpose(1,2))/4 + self.width(basis).squeeze(-1)
        return logits, spans.masked_fill(~real,0)


def local(logits, spans, valid):
    """The first superdiagonal scores two runs centered on the candidate."""
    return (logits+spans.diagonal(offset=1,dim1=1,dim2=2)).masked_fill(~valid,0)


def log_partition(unary, arc, ends):
    """For fixed end j, sum all paths to earlier i, then add the score at j."""
    columns = arc.unbind(2)
    values = [unary.new_zeros(len(unary))]
    for j,col in enumerate(columns):
        prefix = torch.stack(values,dim=1)
        total = torch.logsumexp(prefix + col[:,:j+1],dim=1)
        values.append(total + unary[:,j] if j < unary.shape[1] else total)
    # Padded nodes cannot influence a valid node to their left.
    return torch.stack(values[1:],dim=1).masked_fill(~ends,0).sum(1)


def joint_losses(logits, spans, flags, valid):
    """One FP64 negative log likelihood per line, including empty rows."""
    require(logits.shape == flags.shape == valid.shape and valid.dtype == torch.bool
            and spans.shape == (len(logits),logits.shape[1]+1,logits.shape[1]+1),
            "Invalid partition loss inputs")
    cuts = valid & flags.bool()
    end = torch.arange(valid.shape[1]+1,device=valid.device)[None,:] == valid.sum(1,keepdim=True)
    # Consecutive selected endpoints have equal prefix counts between them.
    counts = F.pad(cuts.long().cumsum(1),(1,0))
    left = F.pad(cuts,(1,0),value=True)
    right = F.pad(cuts,(0,1)) | end
    path = left[:,:,None] & right[:,None,:] & (counts[:,:,None] == counts[:,None,:])
    path = torch.triu(path)
    unary, arc = logits.masked_fill(~valid,0).double(), spans.double()
    target = unary.masked_fill(~cuts,0).sum(1) + arc.masked_fill(~path,0).sum((1,2))
    return log_partition(unary,arc,end)-target


def objective(arm, logits, spans, flags, valid):
    require(arm in ARMS, "Unexpected objective")
    if arm == "joint":
        return joint_losses(logits,spans,flags,valid).sum()
    scores = local(logits,spans,valid).double()
    value = F.binary_cross_entropy_with_logits(scores,flags.masked_fill(~valid,0).double(),reduction="none")
    return value.masked_fill(~valid,0).sum()
