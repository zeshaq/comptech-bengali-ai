"""Pre-fit checks on invented inputs. The CLI is for the isolated lab GPU only."""
from hashlib import sha256
import json
import os
from pathlib import Path

import torch
from safetensors.torch import save

import height85 as h

base, check = h.base, h.base.check


def compare(device, bf16):
    """Equivalence at initialization, exact enabled axes and training signal for one batch."""
    torch.manual_seed(1217)
    model = base.LineReader()
    initial = sha256(save(model.state_dict())).hexdigest()
    model.eval().to(device=device,memory_format=torch.channels_last)
    pixels = base.transform(torch.randint(0,256,(3,48,256),dtype=torch.uint8,device=device))

    @torch.no_grad()
    def predict(net):
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=bf16):
            return net(pixels)

    plain = predict(model)
    check(plain.dtype == torch.float32 and plain.shape == (3,64,165) and torch.isfinite(plain).all(),
          "Invalid baseline response")
    gradients = {}
    for mode in h.MODES:
        torch.manual_seed(1217)
        net = base.LineReader()
        before = torch.get_rng_state()
        h.attach(net,mode)
        common = {k:t for k,t in net.state_dict().items() if k != h.GATE}
        check(torch.equal(before,torch.get_rng_state()) and sha256(save(common)).hexdigest() == initial,
              "Changed original parameters or RNG")
        net.eval().to(device=device,memory_format=torch.channels_last)
        check(torch.equal(plain,predict(net)), "Changed initial forward")
        gate = net.vision.height
        dtype = torch.bfloat16 if bf16 else torch.float32
        x = torch.linspace(0.,1.,6,device=device).view(1,1,6,1).expand(2,128,6,13)
        x = x.to(dtype=dtype,memory_format=torch.channels_last).detach().clone().requires_grad_(True)
        with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=bf16):
            y = gate(x)
        check(y.dtype == dtype and torch.equal(x,y) and y.is_contiguous(memory_format=torch.channels_last),
              "Invalid feature buffer")
        y.float().sum().backward()
        grad = gate.weight.grad
        fixed = mode == "uniform"
        check(torch.equal(x.grad,torch.ones_like(x)) and torch.isfinite(grad).all()
              and bool(grad.count_nonzero()) != fixed, "Unexpected first-step gradient")
        gradients[mode] = float(grad.norm())
        with torch.no_grad():
            gate.weight[3,0] = 2.
            z = x.detach().clone()
            z[:,0,:,1:] = 0
            with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=bf16):
                updated = gate(z)
                a = gate.gains(z)
            expected = torch.ones_like(a)
            if not fixed:
                expected[:,3,:,0] = (.5+3*(2*z[:,0,:,0].float()).softmax(dim=1)).to(dtype)
            check(torch.allclose(a,expected,atol=1e-6,rtol=1e-6)
                  and torch.allclose(updated,z*expected.repeat_interleave(16,dim=1),atol=1e-6,rtol=1e-6), "Wrong axis or channel block")
    return dict(bf16=bf16, init=initial, gradients=gradients, params=h.PARAMS)


if __name__ == "__main__":
    check(os.environ.get("HF_HUB_OFFLINE") == "1", "Offline only")
    env = base.environment()
    check(env["gpu"] == "b6199613-49c6-6fcb-4e28-4115d6bda130", "Use reserved device")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    print(json.dumps(dict(archive=env["source"], source=base.digest(Path(__file__)),
                          model=base.digest(Path(h.__file__)), checks=[compare("cuda",b) for b in (False,True)]),
                     sort_keys=True,allow_nan=False))
