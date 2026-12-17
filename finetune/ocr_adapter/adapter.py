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


def attach(model):
    if getattr(model, "_ocr_adapter_attached", False):
        raise ValueError("adapter already applied, reload the original checkpoint")
    model.requires_grad_(False)
    layers = model.model.language_model.layers
    if len(layers) != 18:
        raise ValueError("expected 18 text layers")
    # Do not let an incomplete merge be retried on partially changed weights.
    model._ocr_adapter_attached = True
    for layer in layers:
        for name in PROJECTIONS:
            base = getattr(layer.self_attn, name)
            if not isinstance(base, nn.Linear):
                raise ValueError("expected unmodified linear projections")
            setattr(layer.self_attn, name, LowRank(base))
    return {k: v for k, v in model.named_parameters() if v.requires_grad}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(params, out, revision):
    save_file({k: v.detach().cpu() for k, v in params.items()}, out,
              metadata={"base_revision": revision, "format": "ocr-lora-1"})


@torch.no_grad()
def merge(model, directory, revision):
    """Merge once into the ephemeral BF16 model. Never write to the snapshot."""
    path = directory / "adapter.safetensors"
    summary = json.loads((directory / "training.json").read_text())
    sha = digest(path)
    if sha != summary["adapter_sha256"] or summary["base_revision"] != revision:
        raise ValueError("adapter checksum or base revision mismatch")
    with safe_open(path, framework="pt", device="cpu") as f:
        if f.metadata() != {"base_revision": revision, "format": "ocr-lora-1"}:
            raise ValueError("unexpected adapter metadata")
        params = attach(model)
        if set(params) != set(f.keys()):
            raise ValueError("adapter keys do not match")
        for key, param in params.items():
            tensor = f.get_tensor(key)
            if (tensor.shape != param.shape or tensor.dtype != torch.float32
                    or not torch.isfinite(tensor).all()):
                raise ValueError("invalid adapter tensor")
            param.copy_(tensor)
    for layer in model.model.language_model.layers:
        for name in PROJECTIONS:
            wrapper = getattr(layer.self_attn, name)
            weight = wrapper.base.weight
            weight.copy_(weight.float() + 2 * (wrapper.up @ wrapper.down))
            if not torch.isfinite(weight).all():
                raise ValueError("nonfinite merged weights")
            setattr(layer.self_attn, name, wrapper.base)
    return {"adapter_sha256": sha}
