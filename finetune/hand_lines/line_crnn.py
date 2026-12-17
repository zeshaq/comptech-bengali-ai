"""Standalone line recognizer with logical and reordered CTC variants."""
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


NAME = "bn-lines-crnn-v1"
FIT = {512: 4395, 768: 5801, 1024: 968, 1280: 67, 1536: 3}
BLIND = {512: 242, 768: 394, 1024: 66}
TRAIN_PIN = "39eaf35f1c265c90ba6b6dfc8b808a1e6ead33b4c2ef5337dca51f35c0823810"
BLIND_PIN = "89d866af697ed8c7fab4355cee201bc3d50b1c4d8191fe2b086049f9790233d0"
ARMS = ("logical", "reordered")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    check(path.is_file() and not path.is_symlink(), "Missing local file")
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def write(path, data):
    with path.open("x", encoding="utf8") as f:
        print(json.dumps(data, allow_nan=False, sort_keys=True), file=f)


def load(root, fit):
    part, expected, pin = ("fit", FIT, TRAIN_PIN) if fit else ("blind", BLIND, BLIND_PIN)
    manifest = root / "hashes.json"
    check(not root.is_symlink() and digest(manifest) == pin, "Changed array manifest")
    doc = json.loads(manifest.read_bytes())
    check(doc["version"] == f"hand-lines-{part}-v1" and doc["n"] == sum(expected.values())
          and set(p.name for p in root.iterdir()) == {"hashes.json", *doc["sha256"]}, "Changed array inventory")

    def read(key, w, shape, dtype):
        name = f"{key}_{w}.npy"
        f = root / name
        check(digest(f) == doc["sha256"][name], "Changed array")
        data = np.load(f, allow_pickle=False)
        check(data.shape == shape and data.dtype.str == dtype and data.flags.c_contiguous, "Bad layout")
        return torch.from_numpy(data)

    result = {}
    for w, n in expected.items():
        images = read("images", w, (n, 48, w), "|u1")
        check((images[:, :, :8] == 255).all() and (images[:, :, -8:] == 255).all(), "Missing margin")
        if not fit:
            result[w] = images
            continue
        sizes = read("lengths", w, (n,), "<i4").long()
        targets = read("targets", w, (n, 128), "<i4").long()
        validate_targets(targets, sizes, w, 161)
        result[w] = images, targets, sizes
    return result


def validate_targets(targets, sizes, width, limit):
    check(0 < sizes.min() and sizes.max() <= targets.shape[1]
          and torch.equal(targets != 0, torch.arange(targets.shape[1]) < sizes[:, None])
          and targets.min() >= 0 and targets.max() <= limit, "Unexpected target encoding")
    repeated = ((targets[:, 1:] == targets[:, :-1]) & (targets[:, 1:] != 0)).sum(1)
    check((sizes + repeated <= width//4).all(), "Insufficient CTC frames")


def conv(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride=stride, padding=1, bias=False),
                         nn.BatchNorm2d(b), nn.SiLU(inplace=True))


class Block(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.path = nn.Sequential(conv(n, n), nn.Conv2d(n, n, 3, padding=1, bias=False), nn.BatchNorm2d(n))

    def forward(self, x):
        return F.silu(x + self.path(x))


class LineReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = nn.Sequential(conv(1, 32), nn.MaxPool2d(2), Block(32),
                                    conv(32, 64), nn.MaxPool2d(2), Block(64),
                                    conv(64, 128, (2, 1)), Block(128), Block(128),
                                    conv(128, 192, (2, 1)), Block(192), Block(192),
                                    nn.Conv2d(192, 256, (3, 1), bias=False),
                                    nn.BatchNorm2d(256), nn.SiLU(inplace=True))
        self.sequence = nn.LSTM(256, 256, batch_first=True, num_layers=3, dropout=.25, bidirectional=True)
        self.head = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 165))
        with torch.no_grad():
            self.head[-1].bias[0] = 2.

    def forward(self, pixels):
        check(pixels.ndim == 4 and tuple(pixels.shape[1:3]) == (1, 48)
              and pixels.shape[-1] % 4 == 0, "Wrong input size")
        sequence = self.vision(pixels).squeeze(2).transpose(1, 2).contiguous().float()
        with torch.autocast(device_type=pixels.device.type, enabled=False):
            return self.head(self.sequence(sequence)[0])


def transform(images):
    return (1 - images[:, None].float()/255.).contiguous(memory_format=torch.channels_last)


def augment(ink, params):
    """Shrink the entire line into the empty margin, perturb slant, brightness and ink."""
    device = ink.device
    check(params.shape == (len(ink), 6), "Bad transform table")
    theta = torch.zeros((len(ink), 2, 3), device=device)
    theta[:, 0, 0] = 1 + params[:, 0]*.13
    theta[:, 1, 1] = 1 + params[:, 1]*.22
    theta[:, 1, 2] = (params[:, 2]-.5) * (theta[:, 1, 1]-1)
    theta[:, 0, 1] = (params[:, 3]-.5)*10/ink.shape[-1]
    grid = F.affine_grid(theta, ink.size(), align_corners=False)
    pixels = F.grid_sample(ink, grid, align_corners=False)
    contrast = .75 + params[:, 4, None, None, None]*.55
    tone = (params[:, 5, None, None, None] - .5) * .16
    return (pixels*contrast+tone).clamp_(0, 1).contiguous(memory_format=torch.channels_last)


def loss(logits, labels, sizes):
    check(logits.ndim == 3 and logits.shape[2] == 165, "Unexpected head")
    lp = logits.float().log_softmax(-1).transpose(0, 1).contiguous()
    lengths = torch.full((len(logits),), logits.shape[1], dtype=torch.long, device="cpu")
    return F.ctc_loss(lp, labels, lengths, sizes, reduction="mean", zero_infinity=False)


def greedy(path):
    return [v for i, v in enumerate(path) if v and (i == 0 or path[i-1] != v)]


def environment():
    gpu = torch.cuda.get_device_properties(0)
    check(torch.cuda.device_count() == 1 and gpu.name == "NVIDIA L40S"
          and torch.__version__ == "2.8.0+cu128", "Use one reviewed L40S")
    return dict(torch=str(torch.__version__), gpu=str(gpu.uuid), device=gpu.name,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                source=digest(Path(__file__)), order=digest(Path(__file__).with_name("order.py")))
