"""Local handwriting shape and thickness variation applied only during fitting."""
import math

import torch
from torch.nn import functional as F

from line_crnn import augment as original, check

MODES = ("original", "shape", "stroke", "both")
SEED_OFFSET = 61000


def draws(n, generator, receipt):
    """Independent CPU stream shared across all four conditions."""
    u = torch.rand((n, 8), generator=generator)
    receipt.update(n.to_bytes(4,"little"))
    receipt.update(u.numpy().astype("<f4", copy=False).tobytes())
    return u


def offsets(x, u, width):
    """Displacements in normalized sampling coordinates before the fixed affine transform."""
    position = (x + 1)*(width*.5)
    horizontal = torch.sin(math.tau*(position/(96+96*u[:,1:2]) + u[:,2:3]))
    vertical = torch.sin(math.tau*(position/(160+160*u[:,4:5]) + u[:,5:6]))
    dx = (6/width)*u[:,0:1]*horizontal*(1-x.square())
    dy = (4/48)*u[:,3:4]*vertical
    return dx, dy


def grid(shape, params, u, bend):
    """Map grid centers once. Shape is (B, 1, 48, W) with eight blank columns at each edge."""
    n, _, h, w = shape
    theta = params.new_zeros((n,2,3))
    theta[:,0,0] = 1 + params[:,0]*.13
    theta[:,1,1] = 1 + params[:,1]*.22
    theta[:,1,2] = (params[:,2]-.5)*(theta[:,1,1]-1)
    theta[:,0,1] = (params[:,3]-.5)*10/w
    if not bend:
        return F.affine_grid(theta, shape, align_corners=False)
    x = (torch.arange(w, device=u.device, dtype=u.dtype)+.5)*(2/w)-1
    y = (torch.arange(h, device=u.device, dtype=u.dtype)+.5)*(2/h)-1
    dx, dy = offsets(x[None], u, w)
    out = u.new_empty((n,h,w,2))
    yp = y[None,:,None]+dy[:,None,:]*(1-y.square())[None,:,None]
    out[...,0] = ((x[None] + dx)*theta[:,0,0:1])[:,None,:]+yp*theta[:,0,1,None,None]
    out[...,1] = yp*theta[:,1,1,None,None]+theta[:,1,2,None,None]
    return out


def thicken_or_thin(pixels, u):
    sign = torch.where(u[:,6] < .5, -1., 1.)[:,None,None,None]
    extreme = sign*F.max_pool2d(pixels*sign, 3, stride=1, padding=1)
    return torch.lerp(pixels, extreme, .35*u[:,7,None,None,None])


def augment(ink, params, u, condition):
    n = len(ink)
    check(ink.ndim == 4 and ink.shape[1:3] == (1,48) and ink.shape[-1] >= 512 and n > 0
          and params.shape == (n,6) and u.shape == (n,8) and condition in MODES
          and ink.dtype == params.dtype == u.dtype == torch.float32 and ink.device == params.device == u.device,
          "Unexpected image or variation table")
    if condition == "original":
        return original(ink,params)
    sampling = grid(ink.size(), params, u, condition in ("shape","both"))
    pixels = F.grid_sample(ink, sampling, align_corners=False)
    if condition in ("stroke","both"):
        pixels = thicken_or_thin(pixels, u)
    contrast = .75 + params[:,4,None,None,None]*.55
    tone = (params[:,5,None,None,None] - .5)*.16
    return (pixels*contrast+tone).clamp_(0,1).contiguous(memory_format=torch.channels_last)
