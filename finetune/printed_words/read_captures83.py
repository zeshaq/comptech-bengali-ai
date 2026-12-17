"""Apply the original and robust field observers and the archived Varied line cuts to every PNG."""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic

import torch

import read_tracking as prior
from read_tracking import trial, ink, fields, obs, digest, require
import tracking_lock as lock

MODES = ("original", "robust", "line")
TOTAL, BATCH = 7680, 32
ARCHIVE = "faef16a1cbd917ee3fa3a939a206499f357bbd499b77bef8ec2baf8199dfb487"


def verify(args):
    require(args.history.is_file() and not args.history.is_symlink() and digest(args.history) == ARCHIVE,
            "Require the original spacing 59 lock")
    archive = json.loads(args.history.read_bytes())
    sources = dict(archive["sources"], **{Path(__file__).name:digest(Path(__file__))})
    require(all(not Path(__file__).with_name(k).is_symlink() and digest(Path(__file__).with_name(k)) == v
                for k,v in sources.items()), "Changed observation code")
    original = archive["heads"]["varied"]
    require(sha256(lock.record(args.varied, lock.FILES)).hexdigest() == original["receipt"] and
            digest(args.varied/"context.safetensors") == original["weights"], "Changed historical Varied head")
    return dict(archive, heads={"varied":original}, sources=sources)


def prepare(pixels, robust):
    """Retain the mask and any corrected intensities of each mode. Only the last allows cuts."""
    lines = [robust(p) for p in pixels]
    return {"original":[fields.observe(p, "field") for p in pixels],
            "robust":[replace(line, gaps=[]) for line in lines], "line":lines}


def observe(runtime, mode, lines):
    model, narrow, heads, _, device = runtime
    require(mode in MODES, "Unexpected mode")
    if mode == "line":
        scores = obs.decisions("context", narrow, heads["varied"], lines, device)
    else:
        require(not any(line.gaps for line in lines), "Field mode must suppress every possible cut")
        scores = []
    return obs.read_regions(model, lines, scores, device)


@torch.inference_mode()
def collect(folder, items, out, runtime):
    require(len(items) == TOTAL and [k["id"] for k in items] == sorted({k["id"] for k in items})
            and all((k["width"], k["height"]) == (512,80) for k in items), "Wrong blind roster")
    rows = {m:[] for m in MODES}
    signs = {m:sha256() for m in MODES}
    times, gaps = [], 0
    for i in range(0, TOTAL, BATCH):
        start = monotonic()
        group = items[i:i+BATCH]
        images = [ink.load_image(folder, k) for k in group]
        views = prepare(images, runtime[3])
        gaps += sum(len(line.gaps) for line in views["line"])
        for mode in MODES:
            lines = views[mode]
            results = observe(runtime, mode, lines)
            for item,line,result in zip(group,lines,results,strict=True):
                signs[mode].update(lock.dump(dict(id=item["id"], **prior.project(line, result))))
                rows[mode].append(dict(item, words=result["words"]))
        torch.cuda.synchronize()
        times.append(monotonic()-start)
    out.mkdir(mode=0o700)
    reports = {}
    for mode,data in rows.items():
        require(len(data) == TOTAL, "Dropped input")
        path = out/(mode+".jsonl")
        fields.write(path, data)
        reports[mode] = dict(sha256=digest(path), geometry=signs[mode].hexdigest(), n=len(data),
                             regions=sum(len(r["words"]) for r in data))
    return dict(gaps=gaps, receipts=reports, batch_seconds=times)


def run(args):
    require(os.environ.get("HF_HUB_OFFLINE") == "1" and not os.path.lexists(args.out)
            and not any((p/".git").exists() for p in args.out.resolve().parents)
            and args.data.resolve() not in args.out.resolve().parents, "Use fresh private offline output")
    archive = verify(args)
    timestamp = datetime.now(timezone.utc).isoformat()
    runtime = prior.setup(args,archive)
    items = ink.manifest(args.data,args.input_sha256)
    body = collect(args.data, items, args.out, runtime)
    model, narrow, heads, _, _ = runtime
    require(trial.fingerprint(model.reader) == archive["models"][str(args.seed)]["reader"]
            and trial.fingerprint(model.cuts) == archive["cuts"] and trial.fingerprint(narrow) == archive["frozen"]
            and trial.fingerprint(heads["varied"]) == archive["heads"]["varied"]["state"]
            and verify(args) == archive and ink.manifest(args.data,args.input_sha256) == items,
            "Observer or input drift")
    result = dict(seed=args.seed, lock=ARCHIVE, inputs=args.input_sha256, scripts=archive["sources"],
                  gpu=archive["gpu"], timestamp=timestamp, torch=torch.__version__, cuda=torch.version.cuda,
                  benchmark=torch.backends.cudnn.benchmark, tf32=torch.backends.cuda.matmul.allow_tf32,
                  conv_tf32=torch.backends.cudnn.allow_tf32, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20, **body)
    with (args.out/"summary.json").open("xb") as f:
        f.write(lock.dump(result))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for flag in ("parent", "weights", "model", "varied", "data", "history", "out"):
        cli.add_argument("--"+flag, type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=lock.SEEDS, required=True)
    cli.add_argument("--input-sha256", required=True)
    run(cli.parse_args())
