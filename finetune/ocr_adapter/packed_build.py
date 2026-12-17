"""Build a fresh private CPU or reviewed GPU bundle from exact archived source24 bytes."""
import argparse
import json
import os
from pathlib import Path

import packed_schedule as plan
from packed_schedule import ROOT, canonical, digest, require, verified

HERE = Path(__file__).resolve().parent
SOURCE = {
    "scripts/bench_ocr.py": "dfcac7c6bb47abeec62950342f6f6ca86483deeef7ac7453109514df90f1e5e7",
    ROOT + "train.py": "a74bcf5e4ca090f0ce6074578cdb9a52417b73636b5562fcac4967e2a34450ad",
    ROOT + "train_inputs.py": "b01a49b8025212ba04de77cffecc7bea861d0fb5d5cb1244d11f0768f66a49db",
    ROOT + "adapter.py": "ecbb8a5b49bf1d3e00d69c3981740cc285c2b6eadaa4660770f243cf4d7c496b",
    ROOT + "projection_reuse.py": "ccb1a5edb0c51a73bec90cc49ad581f3d5811c6b98299d12fdbcc5cfaeb859ec",
    ROOT + "strict_training.py": "8b5116a5968f3f0ce0e52527b7152fbffaeefc078168d53aa3cba27722b17380",
    ROOT + "compare_inputs.py": "91b0bf2aa137eb71fea554aa1806d1a7b32294414120a146b6efe66725722392",
    ROOT + "compare_reuse.py": "4fb78765996a7b254a7693a624e34c6e39d50b72f54700586353a413c3ecedc6",
}


def patch(raw, changes):
    """Only exact, unique substitutions. Disable standalone training and audit entry points."""
    text = raw.decode()
    for before, after in changes:
        require(text.count(before) == 1, "Missing or ambiguous source operation")
        text = text.replace(before, after)
    marker = 'if __name__ == "__main__":'
    require(text.count(marker) == 1, "Missing standalone entry point")
    return (text.split(marker)[0] + marker + '\n    raise SystemExit("Use packed_run.py")\n').encode()


def cpu_files(src):
    trainer = patch(src[ROOT + "train.py"], [
        ("import adapter\n", "import adapter\nimport packed_schedule as packed\n"),
        ("rng.shuffle(train)", "packed.shuffle(train, rng, epoch)"),
        ("steps=steps, lr=LR", "recipe=packed.identity(), steps=steps, lr=LR")])
    inputs = patch(src[ROOT + "train_inputs.py"], [
        ("import resource\n", "import resource\nimport packed_schedule as packed\n"),
        ("for _ in range(train.EPOCHS):", "for epoch in range(train.EPOCHS):"),
        ("order.shuffle(shuffled)", "packed.shuffle(shuffled, order, epoch)"),
        ("return dict(mode=self.mode,", "return dict(mode=self.mode, recipe=packed.identity(),")])
    return {ROOT + "train.py": trainer, ROOT + "train_inputs.py": inputs,
            ROOT + "adapter.py": src[ROOT + "adapter.py"], "scripts/bench_ocr.py": src["scripts/bench_ocr.py"],
            ROOT + "packed_schedule.py": (HERE / "packed_schedule.py").read_bytes(),
            ROOT + "packed_run.py": (HERE / "packed_run.py").read_bytes()}


def manifest(files, stage, **extra):
    return dict(stage=stage, archive=plan.ARCHIVE, source=SOURCE, recipe=plan.identity(),
                builder_sha256=digest(Path(__file__).read_bytes()),
                files={k: digest(v) for k, v in files.items()}, **extra)


def assemble(source, cpu=None):
    require(not source.is_symlink(), "Unexpected source link")
    verified(source / "commit", digest((plan.ARCHIVE + "\n").encode()))
    src = {name: verified(source / name, pin) for name, pin in SOURCE.items()}
    files = cpu_files(src)
    meta = manifest(files, "cpu")
    if cpu is not None:
        folder, approved = cpu
        report = json.loads(verified(Path(folder) / "inputs.json", approved))
        cpu_bundle = digest(canonical(meta))
        order = plan.check_inputs(report, cpu_bundle, meta["files"])
        from packed_variant import gpu_files
        files.update(gpu_files(src, files, patch, order, approved))
        meta = manifest(files, "gpu", cpu_bundle=cpu_bundle, inputs_sha256=approved, order=order,
                        variant_sha256=digest((HERE / "packed_variant.py").read_bytes()))
    for name, raw in files.items():
        compile(raw, name, "exec")
    files["bundle.json"] = canonical(meta)
    return files


def build(source, destination, cpu=None):
    parent = destination.parent.resolve(strict=True)
    require(not destination.is_symlink() and not destination.exists()
            and parent.stat().st_uid == os.getuid() and not parent.stat().st_mode & 0o077
            and not any((d / ".git").exists() for d in (parent, *parent.parents)),
            "Use a fresh path under a private directory outside Git")
    files = assemble(source, cpu)
    destination.mkdir(mode=0o700)
    for name, raw in files.items():
        path = destination / name
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(raw)
        path.chmod(0o400)
        verified(path, digest(raw))
    return digest(files["bundle.json"])


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--cpu", nargs=2, metavar=("PRIVATE_DIR", "REVIEWED_INPUTS_SHA256"))
    print(build(**vars(parser.parse_args())))
