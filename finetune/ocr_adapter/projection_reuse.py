"""Offline experiment for the frozen visual encoder only. Audit both shuffles before reuse."""
from hashlib import sha256
import json
from pathlib import Path
import random
import time
from types import SimpleNamespace

from train_inputs import Inputs

# Use the same trainer and adapter implementation as the paired serial and prefetch measurements.
LEGACY = {
    "train.py": "a74bcf5e4ca090f0ce6074578cdb9a52417b73636b5562fcac4967e2a34450ad",
    "adapter.py": "ecbb8a5b49bf1d3e00d69c3981740cc285c2b6eadaa4660770f243cf4d7c496b",
    "train_inputs.py": "b01a49b8025212ba04de77cffecc7bea861d0fb5d5cb1244d11f0768f66a49db",
    "bench_ocr.py": "dfcac7c6bb47abeec62950342f6f6ca86483deeef7ac7453109514df90f1e5e7",
}
PADDLE = "29bc56d41c1741b79eb6b004587a6730ec9c1ffef0e6b651976e5fb0312b7467"
ORDER = "6b8862766271db8df1e5da1041c1bc492871d763cfae619e1c8bf82e7ef2d67e"
MAX_BYTES = 12 * 2**30
TRAIN_CALLS = 1937
CALLS = TRAIN_CALLS + 126
IMAGES = 15492 + 996


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def check_frozen(body):
    if any(p.requires_grad for m in (body.visual, body.projector) for p in m.parameters()):
        raise ValueError("Cannot reuse trainable features")
    layers = body.visual.vision_model.encoder.layers
    if (len(layers) != 27 or any(layer.self_attn.attention_dropout != 0
                                 or layer.self_attn.config._attn_implementation != "sdpa"
                                 for layer in layers) or tuple(body.projector.merge_kernel_size) != (2, 2)):
        raise ValueError("Unexpected visual sequence or dropout")


def lengths(grid, n):
    if len(grid) != n or any(t != 1 or min(h, w) < 2 or h % 2 or w % 2 for t, h, w in grid):
        raise ValueError("Expected one image and even patch dimensions per row")
    return [h * w // 4 for t, h, w in grid]


def keys(batch, phase):
    return [(phase, r["id"], r["image_sha256"]) for r in batch]


def check_output(tensor, sizes, torch):
    if (tensor.requires_grad or tensor.dtype != torch.bfloat16 or not tensor.is_contiguous()
            or tuple(tensor.shape) != (sum(sizes), 1024)):
        raise ValueError("Unexpected projected features")


class Schedule:
    """Each observation occurs once per pass. Preserve phase, identity, grid and packed order."""

    def __init__(self):
        self.first, self.first_batches, self.repeated, self.second = {}, [], set(), []
        self.size = self.invocations = 0

    def visit(self, identities, grid, hashes):
        sizes = lengths(grid, len(identities))
        if len(identities) != len(set(identities)):
            raise ValueError("Repeated image in a single batch")
        self.invocations += 1
        matches = []
        for key, shape, size, value in zip(identities, grid, sizes, hashes, strict=True):
            if self.invocations <= CALLS:
                if key in self.first:
                    raise ValueError("Image repeated during first pass")
                self.first[key] = (shape, value)
                self.size += 2048 * size
            else:
                if (key in self.repeated or key not in self.first or self.first[key][0] != shape):
                    raise ValueError("Second pass inventory or grid changed")
                self.repeated.add(key)
                matches.append(value == self.first[key][1])
        if matches:
            # Any disagreement forces the entire original packed batch to be recomputed.
            self.second.append([batch_hash(identities, grid), len(matches), matches.count(False)])
        else:
            self.first_batches.append(batch_hash(identities, grid))

    def result(self):
        if (self.invocations != 2 * CALLS or self.repeated != self.first.keys()
                or len(self.first) != IMAGES or len(self.second) != CALLS):
            raise ValueError("Incomplete feature audit")
        return dict(storage_bytes=self.size, first=self.first_batches, second=self.second,
                    changed_images=sum(row[2] for row in self.second),
                    training_hits=sum(row[2] == 0 for row in self.second[:TRAIN_CALLS]),
                    eligible_batches=sum(row[2] == 0 for row in self.second),
                    eligible_images=sum(n for _, n, misses in self.second if misses == 0))


def batch_hash(identities, grid):
    return sha256(json.dumps([identities, grid]).encode()).hexdigest()


def identity(train):
    from transformers.models.paddleocr_vl import modeling_paddleocr_vl as paddle
    import train_inputs

    torch = train.torch
    files = (train.__file__, train.adapter.__file__, train_inputs.__file__, train.bench.__file__)
    if (torch.__version__ != "2.8.0+cu128" or train.tr.__version__ != "5.14.1"
            or torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA L40S"
            or {Path(p).name: digest(p) for p in files} != LEGACY or digest(paddle.__file__) != PADDLE):
        raise ValueError("Require the pinned fields11 trainer and runtime")
    return dict(runner=digest(__file__), scripts=LEGACY, implementation=PADDLE,
                gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
                base_revision=train.bench.MODELS["base"].revision, order=ORDER)


def audit(args, train):
    """Recompute the exact original batches on both passes. No gradients or optimizer work."""
    torch = train.torch
    profile = identity(train)
    torch.manual_seed(train.SEED)
    order = random.Random(train.SEED)
    rows, dev, sources = train.partitions(args.data, True, True, True)
    folder = train.bench.verify_snapshot(args.lab, train.bench.MODELS["base"])
    processor, model = train.bench.load_model(folder, torch, train.tr)
    train.encode(processor, args.data, train.probes(rows, sources), verify_prefix=True)
    train.adapter.attach(model)
    check_frozen(model.model)
    schedule, encoded = Schedule(), sha256()
    cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    started = time.monotonic()
    with Inputs("prefetch", torch) as inputs:
        def observe(group, phase):
            encode = lambda batch: train.encode(processor, args.data, batch)
            for batch, prepared in inputs.stream(train.batches(group), encode):
                x, _ = prepared.take()
                grid = x.image_grid_thw.tolist()
                sizes = lengths(grid, len(batch))
                x = x.to(model.device).to(torch.bfloat16)
                z = model.model.get_image_features(x.pixel_values, x.image_grid_thw,
                                                    return_dict=True, use_cache=False).pooler_output
                check_output(z, sizes, torch)
                if not torch.isfinite(z).all():
                    raise ValueError("Nonfinite vision features")
                packed = z.view(torch.uint8).cpu()
                encoded.update(packed.numpy())
                hashes = [sha256(block.numpy()).digest() for block in packed.split(sizes)]
                schedule.visit(keys(batch, phase), grid, hashes)
                if schedule.invocations % 250 == 0:
                    print(schedule.invocations, "batches", time.monotonic() - started, flush=True)

        for _ in range(2):
            order.shuffle(rows)
            model.train()
            observe(rows, "train")
            model.eval()
            with torch.inference_mode():
                for group in dev.values():
                    observe(group, "dev")
        if (inputs.order.hexdigest() != ORDER or not torch.equal(torch.get_rng_state(), cpu_rng)
                or not torch.equal(torch.cuda.get_rng_state(), gpu_rng)):
            raise ValueError("Unexpected order or random state")
    result = dict(profile=profile, encoded_sha256=encoded.hexdigest(), seconds=time.monotonic() - started,
                  peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20, **schedule.result())
    with (args.out / "audit.json").open("x") as file:
        print(json.dumps(result, allow_nan=False), file=file)
    print({k: v for k, v in result.items() if k not in ("first", "second", "profile")})


def validate_audit(result, profile):
    table = result["second"]
    if (result["profile"] != profile or len(table) != CALLS
            or len(result["first"]) != CALLS or len(set(result["first"])) != CALLS
            or not 0 < result["storage_bytes"] <= MAX_BYTES
            or result["storage_bytes"] % 2048 or not 0 < result["eligible_batches"] <= CALLS
            or len({key for key, _, _ in table}) != CALLS
            or sum(x == 0 for _, _, x in table[:TRAIN_CALLS]) != result["training_hits"]
            or any(not 0 <= misses <= n <= 8 or n == 0 for _, n, misses in table)
            or sum(n for _, n, _ in table) != IMAGES
            or sum(x for _, _, x in table) != result["changed_images"]
            or sum(x == 0 for _, _, x in table) != result["eligible_batches"]
            or sum(n for _, n, x in table if not x) != result["eligible_images"]):
        raise ValueError("Unexpected audit profile, storage or batch eligibility")


class Cache:
    """Ephemeral BF16 slices for a fixed model instance. No gradients, disk or cross-run reuse."""

    def __init__(self, plan, torch):
        self.torch, self.plan = torch, plan
        self.values, self.used = {}, set()
        self.slab = None
        self.calls = self.total = self.hits = self.training_hits = self.images = 0

    def apply(self, ids, grid, original):
        sizes = lengths(grid, len(ids))
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate input in a training batch")
        i = self.calls
        self.calls += 1
        if i < CALLS:
            if set(ids).intersection(self.values) or batch_hash(ids, grid) != self.plan["first"][i]:
                raise ValueError("Changed first-pass identities, packing or grid")
            result = original()
            z = result.pooler_output
            check_output(z, sizes, self.torch)
            if self.slab is None:
                self.slab = z.new_empty((self.plan["storage_bytes"] // 2048, 1024))
            start = self.total // 2048
            self.total += z.numel() * z.element_size()
            if self.total > self.plan["storage_bytes"]:
                raise ValueError("Cache budget exceeded")
            # Never keep a view into a model-owned allocation. Bound storage by the
            # audited payload. The live model and CUDA allocator require extra space.
            saved = self.slab[start:self.total // 2048]
            saved.copy_(z)
            for key, part in zip(ids, saved.split(sizes), strict=True):
                self.values[key] = part
            return result
        if i >= 2 * CALLS or set(ids).intersection(self.used):
            raise ValueError("Duplicate second-pass observation")
        expected, count, misses = self.plan["second"][i - CALLS]
        if (batch_hash(ids, grid) != expected or len(ids) != count
                or any(k not in self.values or self.values[k].size(0) != size
                       for k, size in zip(ids, sizes, strict=True))):
            raise ValueError("Changed packed order, shape or image")
        self.used.update(ids)
        parts = [self.values.pop(k) for k in ids]
        if misses:
            return original()
        self.hits += 1
        self.training_hits += int(i - CALLS < TRAIN_CALLS)
        self.images += len(ids)
        return SimpleNamespace(pooler_output=self.torch.cat(parts, dim=0))

    def summary(self):
        if (self.values or len(self.used) != IMAGES or self.calls != 2 * CALLS
                or self.total != self.plan["storage_bytes"] or self.hits != self.plan["eligible_batches"]
                or self.training_hits != self.plan["training_hits"]
                or self.images != self.plan["eligible_images"]):
            raise ValueError("Incomplete cache replay")
        return dict(storage_bytes=self.total, hits=self.hits, training_hits=self.training_hits,
                    reused_images=self.images,
                    live_calls=self.calls - self.hits)


class ReuseInputs(Inputs):
    """Intercept the projected output only. Preserve the model's scatter, positions and text path."""

    def __init__(self, train, path, reviewed_sha):
        profile = identity(train)
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != reviewed_sha:
            raise ValueError("Reviewed projection audit required")
        plan = json.loads(raw)
        validate_audit(plan, profile)
        if not plan["training_hits"]:
            raise ValueError("Replaying validation alone is not a training optimization")
        super().__init__("prefetch", train.torch)
        self.train, self.audit_sha = train, reviewed_sha
        self.cache = Cache(plan, self.torch)
        self.body = None

    def metadata(self):
        return dict(super().metadata(), projections=dict(script=digest(__file__), audit=self.audit_sha))

    def summary(self):
        if self.order.hexdigest() != ORDER:
            raise ValueError("Unexpected input order")
        return dict(super().summary(), projections=self.cache.summary())

    def __enter__(self):
        super().__enter__()
        self.loss = self.train.loss
        self.train.loss = self.cached_loss
        return self

    def __exit__(self, *exc):
        self.train.loss = self.loss
        super().__exit__(*exc)

    def cached_loss(self, model, processor, folder, batch, prepared):
        body = model.model
        if self.body is None:
            check_frozen(body)
            self.body = body
        if (body is not self.body or "get_image_features" in vars(body)
                or body.training == self.torch.is_inference_mode_enabled()):
            raise ValueError("Changed model, feature path or phase")
        # BatchFeature.to mutates the inputs, so capture grid dimensions while still on CPU.
        grid = prepared.values[0].image_grid_thw.tolist()
        ids = keys(batch, "train" if body.training else "dev")
        original, start = body.get_image_features, self.cache.calls

        def projected(*args, **kwargs):
            if kwargs.get("return_dict") is not True or self.cache.calls != start:
                raise ValueError("Unexpected model projection call")
            return self.cache.apply(ids, grid, lambda: original(*args, **kwargs))

        body.get_image_features = projected
        try:
            result = self.loss(model, processor, folder, batch, prepared)
            if self.cache.calls != start + 1:
                raise ValueError("Projection hook unused")
            if self.cache.calls == 2 * CALLS:
                self.summary()  # Verify replay and full order before the trainer saves.
            return result
        finally:
            del body.get_image_features


def main():
    import train

    parser = train.arguments(__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--audit", action="store_true")
    group.add_argument("--reuse", nargs=2, metavar=("AUDIT_JSON", "REVIEWED_SHA256"))
    args = parser.parse_args()
    if (args.model != "base" or not (args.fields and args.full and args.rehearsal)
            or getattr(args, "vision_tail", False)):
        parser.error("Requires the fixed fields11 full base schedule and frozen vision weights")
    if args.audit:
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        audit(args, train)
        return
    with ReuseInputs(train, Path(args.reuse[0]), args.reuse[1]) as inputs:
        train.run(args, inputs)


if __name__ == "__main__":
    main()
