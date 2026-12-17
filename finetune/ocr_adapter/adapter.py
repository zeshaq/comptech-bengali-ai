"""Attention-only LoRA for either pinned parent. Always merge into a fresh model."""
from pathlib import Path
import hashlib
import json

import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import save_file

RANK = 16
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
VISION_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "out_proj")
VISION_TAIL = 4
FORMATS = {False: "ocr-lora-1", True: "ocr-lora-vision4-1"}


class LowRank(nn.Module):
    """Keep master parameters and optimizer state in FP32, multiply in input dtype."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = nn.Parameter(torch.empty(RANK, base.in_features, device=base.weight.device,
                                             dtype=torch.float32))
        self.up = nn.Parameter(torch.zeros(base.out_features, RANK, device=base.weight.device,
                                           dtype=torch.float32))
        nn.init.kaiming_uniform_(self.down, a=5**0.5)

    def forward(self, x):
        z = nn.functional.linear(x, self.down.to(x.dtype))
        return self.base(x) + 2 * nn.functional.linear(z, self.up.to(x.dtype))


def adapter_format(vision_tail):
    if type(vision_tail) is not bool:
        raise ValueError("unknown adapter target")
    return FORMATS[vision_tail]


def projections(model, vision_tail):
    """Preserve the original text initialization sequence before any optional modules."""
    layers = model.model.language_model.layers
    if len(layers) != 18:
        raise ValueError("expected 18 text layers")
    for layer in layers:
        for name in PROJECTIONS:
            yield layer.self_attn, name
    if vision_tail:
        vision = model.model.visual.vision_model.encoder.layers
        if len(vision) != 27:
            raise ValueError("expected 27 vision layers")
        for layer in vision[-VISION_TAIL:]:
            for name in VISION_PROJECTIONS:
                yield layer.self_attn, name


def attach(model, vision_tail=False):
    if getattr(model, "_ocr_adapter_attached", False):
        raise ValueError("adapter already applied, reload the original checkpoint")
    model.requires_grad_(False)
    targets = list(projections(model, vision_tail))
    # Do not let an incomplete merge be retried on partially changed weights.
    model._ocr_adapter_attached = True
    for attention, name in targets:
        base = getattr(attention, name)
        if not isinstance(base, nn.Linear):
            raise ValueError("expected unmodified linear projections")
        setattr(attention, name, LowRank(base))
    return {k: v for k, v in model.named_parameters() if v.requires_grad}


def check_vision_grads(params):
    # The down weights have zero gradient until the first update to the zero-initialized up weights.
    selected = [p.grad for k, p in params.items() if k.startswith("model.visual.") and k.endswith(".up")]
    if len(selected) != VISION_TAIL * len(VISION_PROJECTIONS) or any(g is None for g in selected):
        raise ValueError("missing vision gradients")
    norms = torch.stack([g.norm() for g in selected])
    if not torch.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("invalid vision gradients")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(params, out, revision, vision_tail=False):
    fmt = adapter_format(vision_tail)
    if vision_tail != any(key.startswith("model.visual.") for key in params):
        raise ValueError("vision parameters and adapter format disagree")
    save_file({k: v.detach().cpu() for k, v in params.items()}, out,
              metadata={"base_revision": revision, "format": fmt})


@torch.no_grad()
def merge(model, directory, revision):
    """Merge once into the ephemeral BF16 model. Never write to the snapshot."""
    path = directory / "adapter.safetensors"
    summary = json.loads((directory / "training.json").read_text())
    sha = digest(path)
    if sha != summary["adapter_sha256"] or summary["base_revision"] != revision:
        raise ValueError("adapter checksum or base revision mismatch")
    vision_tail = summary.get("vision_tail", False)
    fmt = adapter_format(vision_tail)
    with safe_open(path, framework="pt", device="cpu") as f:
        if f.metadata() != {"base_revision": revision, "format": fmt}:
            raise ValueError("unexpected adapter metadata")
        params = attach(model, vision_tail)
        if set(params) != set(f.keys()):
            raise ValueError("adapter keys do not match")
        for key, param in params.items():
            tensor = f.get_tensor(key)
            if (tensor.shape != param.shape or tensor.dtype != torch.float32
                    or not torch.isfinite(tensor).all()):
                raise ValueError("invalid adapter tensor")
            param.copy_(tensor)
    for attention, name in projections(model, vision_tail):
        wrapper = getattr(attention, name)
        weight = wrapper.base.weight
        weight.copy_(weight.float() + 2 * (wrapper.up @ wrapper.down))
        if not torch.isfinite(weight).all():
            raise ValueError("nonfinite merged weights")
        setattr(attention, name, wrapper.base)
    return {"adapter_sha256": sha}
