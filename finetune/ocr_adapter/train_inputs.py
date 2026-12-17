"""Optional serial instrumentation, one-batch CPU prefetch and exact input audit."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import resource
from time import perf_counter


class Prepared:
    """Release the CPU container when consumed. BatchFeature.to mutates it in place."""

    def __init__(self, values, seconds, threads):
        x, mask = values
        tensors = [*x.values(), mask]
        if any(t.device.type != "cpu" for t in tensors):
            raise ValueError("input preparation must stay on CPU")
        self.nbytes = sum(t.numel() * t.element_size() for t in tensors)
        self.seconds = seconds
        self.threads = threads
        self.values = values

    def take(self):
        if self.values is None:
            raise RuntimeError("batch already consumed")
        values, self.values = self.values, None
        return values


class Inputs:
    def __init__(self, mode, torch):
        if mode not in ("serial", "prefetch"):
            raise ValueError("unexpected input mode")
        self.torch = torch
        self.mode = mode
        self.pool = None
        self.stats = {}
        self.order = sha256()

    def __enter__(self):
        if self.mode == "prefetch":
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ocr-input")
        return self

    def __exit__(self, *exc):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None

    def metadata(self):
        return dict(mode=self.mode, script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                    torch_threads=self.torch.get_num_threads(),
                    omp_threads=os.environ.get("OMP_NUM_THREADS"),
                    tokenizer_parallelism=os.environ.get("TOKENIZERS_PARALLELISM"))

    def summary(self):
        return dict(phases=self.stats, order_sha256=self.order.hexdigest(),
                    process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    def stream(self, batches, encode):
        """Only one thread uses the processor. No shuffling or GPU work here."""
        inference = self.torch.is_inference_mode_enabled()
        grad = self.torch.is_grad_enabled()
        phase = "dev" if inference else "train"
        stats = self.stats.setdefault(phase, dict(
            batches=0, images=0, encode_seconds=0., wait_seconds=0., peak_batch_bytes=0))

        def prepare(rows):
            start = perf_counter()
            values = encode(rows)
            return Prepared(values, perf_counter() - start, self.torch.get_num_threads())

        def worker(rows):
            # Torch modes are thread-local, including validation inference tensors.
            with self.torch.inference_mode(inference), self.torch.set_grad_enabled(grad):
                return prepare(rows)

        if self.mode == "prefetch" and self.pool is None:
            raise RuntimeError("use the input provider as a context manager")
        batches = iter(batches)
        batch = next(batches, None)
        pending = None
        while batch is not None:
            start = perf_counter()
            if self.pool is None:
                item = prepare(batch)
            else:
                if pending is None:
                    pending = self.pool.submit(worker, batch)
                item = pending.result()
            stats["wait_seconds"] += perf_counter() - start
            following = next(batches, None)
            if self.pool is not None and following is not None:
                pending = self.pool.submit(worker, following)
            stats["encode_seconds"] += item.seconds
            stats["batches"] += 1
            stats["images"] += len(batch)
            stats["peak_batch_bytes"] = max(stats["peak_batch_bytes"], item.nbytes)
            stats["encoder_threads"] = item.threads
            identities = [(row["id"], row.get("img"), row.get("image_sha256")) for row in batch]
            self.order.update(json.dumps([phase, identities]).encode() + b"\n")
            yield batch, item
            if item.values is not None:
                raise RuntimeError("unused prepared batch")
            batch = following


def tensor_digest(torch, prepared):
    """Include every feature and the loss mask, including strides and exact bytes."""
    x, mask = prepared.take()
    digest = sha256()
    for key, value in [*sorted(x.items()), ("target_mask", mask)]:
        meta = [key, str(value.dtype), list(value.shape), list(value.stride()), value.is_inference()]
        digest.update(json.dumps(meta).encode() + b"\n")
        digest.update(value.contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.digest()


def audit(args, train):
    """Run every original batch through both CPU paths with no model or GPU."""
    import numpy as np

    torch = train.torch
    torch.manual_seed(train.SEED)
    rows, dev, sources = train.partitions(args.data, args.rehearsal, args.full)
    snapshot = train.bench.MODELS[args.model]
    folder = train.bench.verify_snapshot(args.lab, snapshot)
    processor = train.tr.AutoProcessor.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False)
    processor.tokenizer.padding_side = "left"
    probe = [next(r for r in rows if r["img"].startswith(source[1] + "/")) for source in sources]
    train.encode(processor, args.data, probe, verify_prefix=True)

    def random_state():
        name, state, pos, has_gauss, cached = np.random.get_state()
        return (torch.get_rng_state().numpy().tobytes(), random.getstate(),
                name, state.tobytes(), pos, has_gauss, cached)

    def check(mode):
        initial = random_state()
        order = random.Random(train.SEED)
        shuffled = list(rows)
        hashes = sha256()

        def encode(batch):
            return train.encode(processor, args.data, batch)

        with Inputs(mode, torch) as inputs:
            for _ in range(train.EPOCHS):
                order.shuffle(shuffled)
                for _, prepared in inputs.stream(train.batches(shuffled), encode):
                    hashes.update(tensor_digest(torch, prepared))
                with torch.inference_mode():
                    for group in dev.values():
                        for _, prepared in inputs.stream(train.batches(group), encode):
                            hashes.update(tensor_digest(torch, prepared))
        if initial != random_state():
            raise ValueError("encoding consumed randomness")
        return dict(metadata=inputs.metadata(), tensors_sha256=hashes.hexdigest(), **inputs.summary())

    serial = check("serial")
    prefetched = check("prefetch")
    if any(serial[key] != prefetched[key] for key in ("order_sha256", "tensors_sha256")):
        raise ValueError("serial and prefetched inputs differ")
    return dict(base_revision=snapshot.revision, sources=sources, serial=serial, prefetch=prefetched,
                torch=torch.__version__, transformers=train.tr.__version__,
                trainer_sha256=train.adapter.digest(train.__file__))


def main():
    import train

    parser = train.arguments(__doc__)
    parser.add_argument("--mode", choices=("audit", "serial", "prefetch"), required=True)
    args = parser.parse_args()
    if args.mode == "audit":
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        result = audit(args, train)
        (args.out / "inputs.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result))
        return
    with Inputs(args.mode, train.torch) as inputs:
        train.run(args, inputs)


if __name__ == "__main__":
    main()
