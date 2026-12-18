"""Blind 2×2 padding and scale diagnostic on the frozen hand50 development panel."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image, __version__ as pillow
import torch

import hand_ctc as h
import read_hand
import route_read as old


MODES = ("full_white", "full_border", "ink_white", "ink_border")
GATES = ("distinct", "repeat", "intruder")
ROUTERS = "c655038109630b687a92983c0d4f1cc6543838fd55a804cd73c84b402bb7a78d"
FITTED = "8b8be972ccd01b7967dcdc5b41e2bc6be65614ae245cd96c6ca5d37f306d79b3"
W, H = h.WIDTH, h.HEIGHT


def foreground(pixels):
    """Measure deviations from a robust paper plane. Both light and dark excursions count."""
    height, width = pixels.shape
    edge = np.zeros_like(pixels, dtype=bool)
    edge[[0, -1], :] = True
    edge[:, [0, -1]] = True
    pad = round(float(np.median(pixels[edge])))
    dx = np.median(pixels[:, -1])-np.median(pixels[:, 0])
    dy = np.median(pixels[-1, :])-np.median(pixels[0, :])
    residual = pixels - dx*np.linspace(0., 1., width) - dy*np.linspace(0., 1., height)[:, None]
    deviation = np.abs(residual-np.median(residual[edge]))
    sigma = 1.4826*float(np.median(deviation[edge]))
    high, low = max(6, math.ceil(5*sigma)), max(3, math.ceil(3*sigma))
    mask = deviation >= high
    weak = deviation >= low
    # Require local support to trigger a zoom. Retain even isolated foreground once triggered.
    m = mask.astype(np.uint8)
    signal = bool(np.any(m[1:, 1:]+m[1:, :-1]+m[:-1, 1:]+m[:-1, :-1] >= 3))
    ys, xs = mask.nonzero()
    box = [int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)] if len(xs) else None
    info = dict(border=pad, high=high, low=low, detected=int(mask.sum()), weak=int(weak.sum()),
                touches_border=bool(mask[edge].any()), box=box, signal=signal)
    return info, mask, weak


def full_size(w, ht):
    factor = min(H/ht, W/w)
    rw, rh = max(1, round(w*factor)), max(1, round(ht*factor))
    return rw, rh, (W-rw)//2, (H-rh)//2


def fit_size(w, ht, box):
    """Resize the whole paper. Use integer arithmetic so neither projected ink span exceeds its cap."""
    left, top, right, bottom = box
    rw = min(w*264//(right-left), w*32//(bottom-top))
    rh = min(ht*264//(right-left), ht*32//(bottom-top))
    x = (W*w-(left+right)*rw)//(2*w)
    y = (H*ht-(top+bottom)*rh)//(2*ht)
    return rw, rh, x, y


def outside(mask, layout):
    """Count source pixels whose projected footprints are at least partly outside the canvas."""
    ht, w = mask.shape
    rw, rh, x, y = layout
    left, top = max(0, -(x*w//rw)), max(0, -(y*ht//rh))
    right, bottom = min(w, (W-x)*w//rw), min(ht, (H-y)*ht//rh)
    count = int(mask.sum()-mask[top:bottom, left:right].sum())
    return count, w*ht-max(0, right-left)*max(0, bottom-top)


def render(im, layout, pad):
    rw, rh, x, y = layout
    # Interpolate real source pixels once, before introducing either padding color.
    scaled = im.resize((rw, rh), Image.Resampling.LANCZOS)
    out = []
    for color in (255, pad):
        canvas = Image.new("L", (W, H), color)
        canvas.paste(scaled, (x, y))
        out.append(np.asarray(canvas, dtype=np.uint8))
    return out


def variants(im):
    """Do not mask the image. Only scale, translation and pixels outside the source may change."""
    info, mask, weak = foreground(np.asarray(im))
    full = full_size(*im.size)
    normal = render(im, full, info["border"])
    chosen, ink = full, normal
    reason = "no_signal"
    if info["signal"] and info["touches_border"]:
        reason = "source_border"
    elif info["signal"]:
        proposed = fit_size(*im.size, info["box"])
        if min(proposed[:2]) < 1:
            reason = "resize_failure"
        elif outside(mask, proposed)[0]:
            reason = "unsafe"
        else:
            try:
                ink = render(im, proposed, info["border"])
            except (ValueError, OSError, OverflowError):
                reason = "resize_failure"
            else:
                chosen, reason = proposed, "ink"
    lost, paper = outside(mask, chosen)
    h.check(lost == 0, "Lost detected foreground")
    info.update(reason=reason, layout=list(chosen), discarded=lost, cropped_pixels=paper,
                weak_discarded=outside(weak, chosen)[0])
    return dict(zip(MODES, normal+ink, strict=True)), info


def prepare(root):
    ids, original = read_hand.prepare(root, old.N, old.BLIND, True)
    h.check(sha256(original).hexdigest() == FITTED, "Original fit changed")
    images = {mode: np.empty_like(original) for mode in MODES[1:]}
    images[MODES[0]] = original
    records = []
    for j, key in enumerate(ids):
        raw = (root/(key+".png")).read_bytes()
        h.check(sha256(raw).hexdigest() == key, "Changed image")
        with Image.open(BytesIO(raw)) as im:
            variants_, info = variants(im)
        h.check(np.array_equal(variants_[MODES[0]], original[j]), "Full image differs from control")
        for mode in MODES[1:]:
            images[mode][j] = variants_[mode]
        records.append(dict(id=key, **info))
    return ids, images, records


@torch.inference_mode()
def measure(reader, gates, ids, images):
    """One common reader call and three gate calls per batch on exactly the same FP32 input."""
    def predict(batch):
        x = h.ink_tensor(torch.from_numpy(batch).cuda())
        readings = h.predictions(reader(x))
        scores = {}
        for arm in GATES:
            logits = gates[arm](x)
            h.check(logits.shape == (len(batch),) and torch.isfinite(logits).all().item(), "Invalid gate")
            scores[arm] = logits.sigmoid().tolist()
        return readings, scores

    size = read_hand.BATCH
    predict(np.full((size, H, W), 255, dtype=np.uint8))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    outputs = {arm: [] for arm in GATES}
    times = []
    start = datetime.now(timezone.utc).isoformat()
    for i in range(0, len(images), size):
        begin = time.perf_counter()
        readings, probs = predict(images[i:i+size])
        for arm in GATES:
            outputs[arm].extend(dict(id=key, hyp=text, ctc=p, gate=g)
                                for key, (text, p), g in zip(ids[i:i+size], readings, probs[arm], strict=True))
        torch.cuda.synchronize()
        times.append(time.perf_counter()-begin)
    h.check(all(len(rows) == len(ids) == len(images) for rows in outputs.values()), "Missing rows")
    return outputs, start, times


def save(path, rows):
    with path.open("x", encoding="utf8") as f:
        for row in rows:
            print(json.dumps(row, sort_keys=True, allow_nan=False, ensure_ascii=False), file=f)
    return h.digest(path)


def run(args):
    h.check(args.pin == ROUTERS and h.digest(Path(read_hand.__file__)) == old.LOADER and read_hand.BATCH == 128
            and pillow == "11.0.0" and torch.cuda.device_count() == 1, "Changed pin, preparation or device")
    torch.manual_seed(1217)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    args.out.mkdir(mode=0o700, exist_ok=False)
    start = time.perf_counter()
    reader_tag = f"varied-{args.seed}"
    reader, reader_pins = read_hand.load_state(args.reader_lock, old.READER, reader_tag, args.reader)
    gates, pins = {}, {}
    for arm in GATES:
        tag = f"{arm}-{args.seed}"
        gates[arm], pins[arm] = old.load(args.lock, args.pin, tag, args.routers/tag)
    torch.cuda.synchronize()
    loaded = time.perf_counter()
    ids, images, records = prepare(args.input)
    prepared = time.perf_counter()
    geometry = save(args.out/"geometry.jsonl", records)
    runs = {}
    for mode in MODES:
        outputs, stamp, times = measure(reader, gates, ids, images[mode])
        hashes = {arm: save(args.out/f"{mode}-{arm}.jsonl", outputs[arm]) for arm in GATES}
        runs[mode] = dict(fitted=sha256(images[mode]).hexdigest(), start=stamp, batch_seconds=times,
                          predictions=hashes, peak_allocated=torch.cuda.max_memory_allocated(),
                          peak_reserved=torch.cuda.max_memory_reserved())
    h.write_json(args.out/"summary.json", dict(
        seed=args.seed, source=h.digest(Path(__file__)), lock=args.pin, pins=pins, reader=old.READER,
        reader_tag=reader_tag, reader_pins=reader_pins, env=h.environment(), inputs=old.BLIND,
        loader=h.digest(Path(read_hand.__file__)), n=old.N, batch=read_hand.BATCH, pillow=pillow,
        numpy=np.__version__, geometry=geometry, runs=runs, load_seconds=loaded-start,
        preparation_seconds=prepared-loaded))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("input", "out", "reader-lock", "reader", "lock", "routers"):
        cli.add_argument("--"+key, type=Path, required=True)
    cli.add_argument("--pin", required=True)
    cli.add_argument("--seed", choices=h.SEEDS, type=int, required=True)
    run(cli.parse_args())
