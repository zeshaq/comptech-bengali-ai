"""Single-column text-line voting on anonymous, fixed-size grayscale cue maps."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

H, W = 768, 128
DIMS = 5


def check(ok, message):
    if not ok:
        raise ValueError(message)


class Block(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.branch = nn.Sequential(
            nn.BatchNorm1d(channels), nn.SiLU(),
            nn.Conv1d(channels, channels, 5, padding=2*dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(channels), nn.SiLU(), nn.Conv1d(channels, channels, 1, bias=False))

    def forward(self, x):
        return self.branch(x) + x


def conv(a, b, k, stride):
    return nn.Sequential(nn.Conv2d(a,b,k,stride,padding=k//2,bias=False), nn.BatchNorm2d(b), nn.SiLU())


class Lines(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Sequential(conv(2,12,5,(2,2)), conv(12,20,3,(2,2)), conv(20,24,3,(1,2)),
                                     conv(24,24,3,(1,1)))
        self.column = nn.Sequential(nn.Conv1d(24*16,96,1,bias=False),
                                    *(Block(96,d) for d in (1,2,4,8,16,8,4,2,1)),
                                    nn.BatchNorm1d(96),nn.SiLU(),nn.Conv1d(96,4*DIMS,1))

    def forward(self, x):
        features = self.spatial(x)
        # Keep column order. No adaptive pooling over horizontal support.
        sequence = features.transpose(2,3).reshape(len(x),24*16,H//4)
        return self.column(sequence).transpose(1,2).reshape(len(x), H, DIMS)


def inputs(cues):
    """Decode a batch of fixed-size pages. Leave the original in uint8 for the control."""
    check(isinstance(cues,np.ndarray) and cues.dtype == np.uint8 and cues.ndim == 4
          and cues.shape[1:] == (2,H,W) and len(cues), "Expected nonempty grayscale cue batch")
    return torch.from_numpy(np.ascontiguousarray(cues)).float().div_(96.).clamp_(0,2.5)


def project(row):
    rect = np.array(row["boxes"],dtype=np.float32)
    rect[:,::2] *= 1/row["width"]
    rect[:,1::2] *= H/row["height"]
    return rect


def targets(rect):
    """Rows in the central band vote for a single line. Ties go to the earlier annotation."""
    check(rect.ndim == 2 and rect.shape[1] == 4 and len(rect) and np.isfinite(rect).all(), "Bad targets")
    a,b,u,v = rect.T
    height = v-b
    check(((height > 0) & (u > a)).all(), "Nonpositive target")
    centers = (b+v)/2
    y = np.arange(H,dtype=np.float32)+.5
    delta = centers[None,:]-y[:,None]
    dist = np.abs(delta)/height[None,:]
    j = dist.argmin(axis=1)
    i = np.arange(H)
    d = dist[i,j]
    confidence = np.clip((.32-d)/.20,0.,1.)
    return np.stack([confidence,delta[i,j]/16.,np.log(height[j]/40.)*2,
                     a[j]*6-.5, (1-u[j])*4-.5],1).astype(np.float32)


def augment(rect, rng):
    """Bounded translations and scale, with no clipped-out lines or new center collisions."""
    sy, sx = rng.uniform(.82,1.09,2)
    a,b,u,v = rect.T
    low_y, high_y = -b.min()*sy, H-v.max()*sy
    low_x, high_x = -a.min()*sx, 1.-u.max()*sx
    if low_y >= high_y:
        sy, dy = 1., 0.
    else:
        dy = rng.uniform(max(low_y,-.1*H),min(high_y,(1-sy+.1)*H))
    if low_x >= high_x:
        sx, dx = 1.,0.
    else:
        dx = rng.uniform(max(low_x,-.1),min(high_x,1-sx+.1))
    r = rect.copy()
    r[:,::2] = r[:,::2]*sx+dx
    r[:,1::2] = r[:,1::2]*sy+dy
    if len(np.unique(np.floor((r[:,1]+r[:,3])/2))) != len(r):
        sy, dy = 1.,0.
        r[:,1::2] = rect[:,1::2]
    # Map output pixel centers to input pixel centers, align_corners=False.
    transform = [[1/sx, 0., (1-2*dx)/sx-1], [0.,1/sy,(1-2*dy/H)/sy-1]]
    return transform, targets(r)


def training_batch(tensor, rects, indices, rng, warp):
    x = tensor[indices]
    if warp:
        matrices, expected = zip(*(augment(rects[i],rng) for i in indices))
        theta = torch.tensor(matrices,dtype=x.dtype)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x,grid,align_corners=False,padding_mode="zeros")
        factors = rng.uniform(.74,1.22,(len(x),1,1,1)).astype(np.float32)
        x.mul_(torch.from_numpy(factors)).clamp_(0,2.5)
    else:
        expected = [targets(rects[i]) for i in indices]
    return x, torch.from_numpy(np.stack(expected))


def loss(pred, gold):
    active = gold[...,0]
    classification = F.binary_cross_entropy_with_logits(pred[...,0],active)
    error = F.smooth_l1_loss(pred[...,1:],gold[...,1:],reduction="none",beta=.12)
    w = active.unsqueeze(-1)
    offsets = (error*w).sum((0,1))/active.sum().clamp_min(1.)
    return classification + offsets @ pred.new_tensor([.8,.5,.28,.28])


def proposals(row):
    """Use the predicted center displacement to vote, removing small jitter before finding peaks."""
    check(row.shape == (H, DIMS) and np.isfinite(row).all(), "Bad line map")
    y = np.flatnonzero(row[:,0] > -3.)
    if not len(y):
        return []
    a = row[y].astype(np.float64)
    cy = y+.5+16*a[:,1]
    height = 40*np.exp(np.clip(a[:,2]/2,-1.65,1.65))
    prob = 1/(1+np.exp(-np.clip(a[:,0],-30,30)))
    weight = prob**2/(.37*height)
    base = np.floor(cy-.5).astype(int)
    dt = cy-.5-base
    votes = np.zeros(H,dtype=np.float64)
    for ix,wt in ((base,weight*(1-dt)),(base+1,weight*dt)):
        ok = (ix >= 0) & (ix < H)
        votes += np.bincount(ix[ok],weights=wt[ok],minlength=H)
    smooth = np.convolve(votes,np.exp(-.5*(np.arange(-12,13)/3.)**2),"same")
    peaks = np.flatnonzero((smooth > .04) & (smooth > np.r_[-1.,smooth[:-1]]) &
                           (smooth >= np.r_[smooth[1:],-1.]))
    result = []
    for i in sorted(peaks, key=lambda j:-smooth[j]):
        w = weight*np.exp(-.5*((cy-(i+.5))/(.14*height))**2)
        w /= w.sum()
        mid, h = w @ cy, w @ height
        if any(abs(mid-c) < .38*min(h,z) for _,c,z,_,_ in result):
            continue
        left, right = (w @ a[:,3]+.5)/6, 1-(w @ a[:,4]+.5)/4
        if max(0.,left) < min(1.,right) and max(0.,mid-h/2) < min(H,mid+h/2):
            result.append(tuple(map(float,(smooth[i],mid,h,left,right))))
    return sorted(result,key=lambda q:q[1])


def boxes(candidates, width, height, threshold):
    check(type(width) is type(height) is int and min(width,height) > 0
          and .04 <= threshold < 2, "Bad dimensions or threshold")
    result = []
    for score,mid,h,left,right in candidates:
        if score < threshold:
            continue
        def edge(x, size):
            return max(0,min(size, round(x*size)))
        x,y,u,v = edge(left,width),edge((mid-h/2)/H,height),edge(right,width),edge((mid+h/2)/H,height)
        if x < u and y < v:
            result.append([x,y,u,v])
    return result


@torch.inference_mode()
def predict(model, x, batch=12):
    model.eval()
    return torch.cat([model(block) for block in x.split(batch)]).numpy()
