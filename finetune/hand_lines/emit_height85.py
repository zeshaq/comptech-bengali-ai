"""Observe one sealed study 85 fit with the unchanged study 61 FP32 collector.

The workstation seal audits the schedule, paired training traces and probe.
Here the full roster and source pins bind the one mounted checkpoint. The
mode switch is not a parameter, so reconstruct it from the verified tag
and check the gate itself on CPU before opening the blind arrays.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import time

import torch

import emit_variation as prior
import height85 as height
from emit_variation import check, net, order, reader


TAGS = ("uniform-1217", "adaptive-1217", "adaptive-1218",
        "uniform-1218", "uniform-1219", "adaptive-1219")
ARCHIVE = "6a51fee5c53de60652891ca108d68a5d7f2ce1141f50c047fc285262a174216d"
INHERITED = "2222471ab143f1b7c42c1408673f443187a1c4c20372d334ccdd894dc31f54bf"
TRAINING = {
    **prior.TRAINING,
    "height85.py": "831f18bb9d9536ea6a4e19ec7ddbee3a11b43017d945ee133d03342d4e9b5529",
    "fit_height85.py": "c68e59cd7992661955f5fecc2842e706fc82e2c5dce9d93ffcd5bfa2895d0792",
    "check_height85.py": "d24351fc17b6fe1dcae8d7bf8c45891fc0cd5bf512f4e53208e856e17c726ed3",
}


def _pin(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value)


def _sources(lock):
    root = Path(__file__).resolve().parent
    check(lock["observer"] == net.digest(Path(__file__))
          and lock["inherited"] == INHERITED == net.digest(Path(prior.__file__))
          and lock["emitter"] == prior.EMITTER == net.digest(Path(prior.archive.__file__))
          and lock["loader"] == prior.LOADER == net.digest(Path(reader.__file__))
          and lock["scripts"] == TRAINING and height.base is net
          and all(net.digest(root/name) == pin for name,pin in TRAINING.items())
          and all(net.digest(Path(module.__file__)) == TRAINING[name] for module,name in
                  ((net,"line_crnn.py"), (order,"order.py"), (height,"height85.py"))),
          "Changed observation or training code")


def _gate(mode, norm):
    check(mode in height.MODES and type(norm) is float and math.isfinite(norm)
          and (norm > 0 if mode == "adaptive" else norm == 0.), "Invalid gate norm for condition")


def _switch(model, mode):
    enabled = model.vision.height.enabled
    check(type(enabled) is float and enabled == float(mode == "adaptive"), "Incorrect height switch")


def verify(args):
    lock = prior._document(args.lock, args.pin)
    check(lock.keys() == {"version","env","inputs","loader","emitter","observer","inherited",
                          "schedule","models","scripts","archived","probe"}
          and lock["schedule"] == list(TAGS) and args.tag in TAGS
          and lock["archived"] == ARCHIVE and _pin(lock["probe"])
          and type(lock["models"]) is dict and lock["models"].keys() == set(TAGS),
          "Wrong study lock or roster")
    for entry in lock["models"].values():
        check(type(entry) is dict and entry.keys() == {"config","training","weights"}
              and all(map(_pin,entry.values())), "Malformed checkpoint receipt")
    check(len({v["weights"] for v in lock["models"].values()}) == len(TAGS), "Repeated final model")
    _sources(lock)
    env = net.environment()
    check(lock["env"] == env and env["gpu"] == prior.GPU and env["cuda"] == "12.8"
          and lock["version"] == net.NAME and lock["inputs"] == net.BLIND_PIN
          and reader.BATCH == 32 and order.CLASSES == 165, "Unexpected runtime or study settings")

    folder = args.checkpoint
    check(folder.is_dir() and not folder.is_symlink()
          and {p.name for p in folder.iterdir()} == {"config.json","training.json","lines.safetensors"},
          "Use one sealed checkpoint directory")
    pins = lock["models"][args.tag]
    config = prior._document(folder/"config.json", pins["config"])
    training = prior._document(folder/"training.json", pins["training"])
    mode, seed = args.tag.split("-")
    expected = dict(env=env, version=net.NAME, inputs=net.TRAIN_PIN, scripts=TRAINING,
                    condition=mode, augmentation="both", seed=int(seed), extra_seed=int(seed)+61000,
                    arm="logical", dtype="bfloat16", tf32=False, n=11234, params=height.PARAMS,
                    batch=64, warmup_steps=537, peak_lr=.0012)
    # Compare typed JSON, including false vs 0 and integer vs float fields.
    def contains(data, fields):
        return json.dumps({k:data.get(k) for k in fields}, sort_keys=True, allow_nan=False) == \
               json.dumps(fields, sort_keys=True, allow_nan=False)

    check(config.keys() == expected.keys() | {"start","prepared_seconds","init"}
          and contains(config,expected) and contains(training,config), "Changed fit or condition")
    epochs = training.get("epochs")
    check(type(training.get("steps")) is int and training["steps"] == 11456
          and type(epochs) is list and len(epochs) == 64
          and all(type(e) is dict and contains(e,dict(epoch=i,steps=179*i))
                  for i,e in enumerate(epochs,1))
          and training.get("weights") == pins["weights"] == net.digest(folder/"lines.safetensors"),
          "Unverified final state")
    norm = training.get("gate_norm")
    _gate(mode,norm)
    identity = dict(env=env, inputs=net.BLIND_PIN, lock=args.pin, pins=pins, tag=args.tag,
                    source=lock["observer"], loader=prior.LOADER, emitter=prior.EMITTER,
                    condition=mode, seed=int(seed), arm="logical")
    return identity, norm


def restore(folder, pin, mode, norm):
    """Check the CPU state, including the exact FP64 norm used by fit_height85."""
    _gate(mode,norm)
    model = height.attach(net.LineReader(),mode)
    _switch(model,mode)
    path = folder/"lines.safetensors"
    state = reader.load_file(path, device="cpu")
    expected = model.state_dict()
    check(state.keys() == expected.keys() and all(
        t.device.type == "cpu" and t.shape == expected[k].shape and t.dtype == expected[k].dtype
        and torch.isfinite(t).all().item() for k,t in state.items()), "Invalid model tensors")
    check(float(state[height.GATE].double().flatten().norm()) == norm, "Gate norm mismatch")
    check(net.digest(path) == pin, "Checkpoint changed during loading")
    model.load_state_dict(state, strict=True)
    _switch(model,mode)
    return model.eval()


@torch.inference_mode()
def run(args):
    check(os.environ.get("HF_HUB_OFFLINE") == "1"
          and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
          and not os.path.lexists(args.out) and args.out.resolve() == args.out.absolute()
          and not any((p/".git").exists() for p in args.out.resolve().parents)
          and all(not args.out.resolve().is_relative_to(p.resolve()) for p in (args.blind,args.checkpoint)),
          "Fresh private offline output and pinned cuBLAS settings required")
    torch.manual_seed(1217)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.perf_counter()
    identity, norm = verify(args)
    model = restore(args.checkpoint, identity["pins"]["weights"], identity["condition"], norm)
    t0 = time.perf_counter()
    arrays = net.load(args.blind, False)
    prep = time.perf_counter()-t0
    model.cuda()
    torch.cuda.synchronize()
    loaded = time.perf_counter()-start-prep
    _switch(model,identity["condition"])
    args.out.mkdir(mode=0o700)
    stats = prior.collect(model, arrays, args.out)
    _switch(model,identity["condition"])
    net.write(args.out/"summary.json", dict(**identity, **stats, prep_seconds=prep, load_seconds=loaded))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("checkpoint", "out", "blind", "lock"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--tag", choices=TAGS, required=True)
    run(parser.parse_args())
