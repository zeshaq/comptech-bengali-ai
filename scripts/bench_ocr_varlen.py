"""Pinned, offline experiment replacing only the vision SDPA calls with native packed attention."""
import argparse
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stdout
from functools import partial
from hashlib import sha256
from io import StringIO
from itertools import accumulate
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import bench_ocr as bench
import bench_ocr_graph as graph

KERNEL = "aten::_flash_attention_forward"
SCHEMA = (KERNEL + "(Tensor query, Tensor key, Tensor value, Tensor? cum_seq_q, Tensor? cum_seq_k, "
          "SymInt max_q, SymInt max_k, float dropout_p, bool is_causal, bool return_debug_mask, *, "
          "float? scale=None, SymInt? window_size_left=None, SymInt? window_size_right=None, "
          "Tensor? seqused_k=None, Tensor? alibi_slopes=None) -> (Tensor output, Tensor softmax_logsumexp, "
          "Tensor rng_state, Tensor unused, Tensor debug_attn_mask)")
PINS = {
    "bench_ocr.py": "dfcac7c6bb47abeec62950342f6f6ca86483deeef7ac7453109514df90f1e5e7",
    "bench_ocr_graph.py": "27b4a23821fb147a3635fdbe8810bd50c68f3fff0b3ef1b8bcf7f972b1c82aba",
    "modeling_paddleocr_vl.py": "29bc56d41c1741b79eb6b004587a6730ec9c1ffef0e6b651976e5fb0312b7467",
    "vision_utils.py": "23828876bb2fe9700d0d68a3374cf9e38086964f97375c9d46d376ab85b265de",
    "sdpa_attention.py": "b72c5c96ea070d594f36e774cfc799160a0ecb157353502a61eb3c5ea1e35b46",
}
CONFIG = {
    "base": "ce7f4565f8b1db78532ad5d1b9ebe55c2139d49bd4cb04778b580a08a598f171",
    "v1": "e7fcbbcac243d70c5abab5a4ce4db7be9cfae6bb8dc3cca9b8ce6201188a8ee3",
}
HEADS, DIM, BLOCKS, MERGE, WIDTH = 16, 72, 27, 2, 1024


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    file = Path(path)
    require(file.is_file() and not file.is_symlink(), "Expected a regular file")
    return sha256(file.read_bytes()).hexdigest()


def offsets(grid):
    """Validate before allocating int32 boundaries. Still images only, no padding in the stream."""
    require(isinstance(grid, list) and grid, "Empty image batch")
    lengths = []
    for shape in grid:
        require(isinstance(shape, list) and len(shape) == 3 and all(type(x) is int for x in shape),
                "Invalid image grid")
        t, h, w = shape
        require(t == 1 and h > 0 and w > 0 and h % MERGE == w % MERGE == 0, "Expected mergeable still images")
        lengths.append(h*w)
    require(sum(lengths) < 2**31, "Patch count exceeds int32 offsets")
    return list(accumulate(lengths, initial=0))


def runtime(torch, tr, args, rows):
    import accelerate
    import numpy as np
    import PIL
    from transformers import vision_utils
    from transformers.integrations import sdpa_attention
    from transformers.models.paddleocr_vl import modeling_paddleocr_vl as source

    snapshot = bench.MODELS[args.model]
    folder = args.lab / snapshot.repo.split("/")[-1] / snapshot.revision
    modules = (bench, graph, source, vision_utils, sdpa_attention)
    require({Path(m.__file__).name: digest(m.__file__) for m in modules} == PINS
            and digest(folder / "config.json") == CONFIG[args.model], "Unreviewed code or model configuration")
    require(torch.__version__ == "2.8.0+cu128" and torch.version.cuda == "12.8" and tr.__version__ == "5.14.1"
            and torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA L40S"
            and torch.backends.cuda.is_flash_attention_available() and torch.backends.cuda.flash_sdp_enabled()
            and torch._C._dispatch_has_kernel_for_dispatch_key(KERNEL, "CUDA"), "Unsupported CUDA runtime")
    op = torch.ops.aten._flash_attention_forward.default
    require(str(op._schema) == SCHEMA, "Unreviewed native attention schema")
    evidence = dict(pins=PINS, script_sha256=digest(__file__), config_sha256=CONFIG[args.model],
                    model=args.model, revision=snapshot.revision, snapshot_sha256=snapshot.digest,
                    input_sha256=sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
                    n=len(rows), batch_size=args.batch_size, limit=args.limit, seed=bench.SEED,
                    torch=str(torch.__version__), cuda=torch.version.cuda, transformers=tr.__version__,
                    python=sys.version.split()[0], numpy=np.__version__, pillow=PIL.__version__,
                    accelerate=accelerate.__version__,
                    gpu=torch.cuda.get_device_name(), gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
                    kernel=KERNEL, schema=SCHEMA, configured_attention="sdpa", dropout=0., causal=False,
                    heads=HEADS, head_dim=DIM, blocks=BLOCKS, merge=MERGE, dtype="torch.bfloat16")
    return source, op, evidence


def check_tensor(tensor, shape, torch):
    require(tensor.shape == shape and tensor.dtype == torch.bfloat16 and tensor.is_cuda
            and tensor.device.index == 0 and not tensor.requires_grad, "Unexpected BF16 inference tensor")


class Packed:
    """One encoder call at a time. Never share a boundary tensor with another forward."""

    def __init__(self, torch, source, op, batches):
        self.torch, self.source, self.op = torch, source, op
        self.batches = batches
        self.cu = None
        self.stats = dict(forwards=0, images=0, patches=0, calls=0)

    def prepare(self, module, args, kwargs):
        torch = self.torch
        require(self.cu is None and not module.training and torch.is_inference_mode_enabled()
                and not args and "cu_seqlens" not in kwargs and "position_ids" not in kwargs
                and kwargs.get("attention_mask") is None
                and module.config._attn_implementation == "sdpa", "Unexpected vision encoder call")
        grid = kwargs["grid_thw"]
        i = self.stats["forwards"]
        require(grid.is_cuda and grid.device.index == 0 and grid.dtype in (torch.int32, torch.int64)
                and i < len(self.batches) and grid.tolist() == self.batches[i], "Unaudited image layout")
        bounds = offsets(self.batches[i])
        self.total = bounds[-1]
        check_tensor(kwargs["inputs_embeds"], (self.total, HEADS*DIM), torch)
        self.longest = max(b-a for a, b in zip(bounds, bounds[1:]))
        self.cu = torch.tensor(bounds, device=grid.device, dtype=torch.int32)
        self.index = 0
        self.stats["images"] += len(bounds)-1
        self.stats["patches"] += self.total
        return args, dict(kwargs, cu_seqlens=self.cu)

    def attend(self, index, module, hidden_states, cu_seqlens, position_embeddings, **kwargs):
        torch = self.torch
        # The pinned generation helper forwards this default even on still images.
        require(kwargs.pop("pixel_values_videos", None) is None, "Video input is unsupported")
        require(self.cu is not None and cu_seqlens is self.cu and index == self.index
                and not module.training and torch.is_inference_mode_enabled()
                and all(k in ("output_attentions", "output_hidden_states", "return_dict")
                        and (v is None or v is False or k == "return_dict" and v is True)
                        for k, v in kwargs.items()), f"Unexpected attention arguments or order at {index}: {sorted(kwargs)}")
        check_tensor(hidden_states, (self.total, HEADS*DIM), torch)
        shape = (self.total, HEADS, DIM)
        q = module.q_proj(hidden_states).view(shape)
        k = module.k_proj(hidden_states).view(shape)
        v = module.v_proj(hidden_states).view(shape)
        cos, sin = position_embeddings
        require(cos.shape == sin.shape == (self.total, DIM), "Unexpected rotary positions")
        q, k = self.source.apply_rotary_pos_emb_vision(q, k, cos, sin)
        for tensor in (q, k, v):
            check_tensor(tensor, shape, torch)
            require(tensor.stride() == (HEADS*DIM, DIM, 1), "Unexpected packed QKV stride")
        output = self.op(q, k, v, self.cu, self.cu, self.longest, self.longest,
                         0., False, False, scale=module.scaling)[0]
        check_tensor(output, shape, torch)
        self.stats["calls"] += 1
        self.index += 1
        return module.out_proj(output.reshape(self.total, HEADS*DIM).contiguous()), None

    def finish(self, module, args, result):
        require(self.cu is not None and self.index == BLOCKS, "Incomplete vision stack")
        self.cu = None
        self.stats["forwards"] += 1

    @contextmanager
    def installed(self, model):
        src = self.source
        enc = model.model.visual.vision_model.encoder
        cfg = enc.config
        require(type(model) is src.PaddleOCRVLForConditionalGeneration and not model.training
                and model.dtype == self.torch.bfloat16 and type(enc) is src.PaddleOCRVisionEncoder
                and len(enc.layers) == cfg.num_hidden_layers == BLOCKS
                and cfg.hidden_size == HEADS*DIM and cfg.num_attention_heads == HEADS
                and cfg.spatial_merge_size == MERGE and model.model.projector.merge_kernel_size == (MERGE, MERGE)
                and model.model.projector.linear_2.out_features == WIDTH, "Unexpected vision architecture")
        with ExitStack() as stack:
            for i, layer in enumerate(enc.layers):
                attn = layer.self_attn
                require(type(attn) is src.PaddleOCRVisionAttention and not attn.training
                        and attn.config._attn_implementation == "sdpa" and "forward" not in vars(attn)
                        and attn.attention_dropout == 0 and attn.is_causal is False
                        and attn.num_heads == HEADS and attn.head_dim == DIM and attn.num_key_value_groups == 1
                        and attn.scaling == DIM**-.5, "Unreviewed vision attention")
                attn.forward = partial(self.attend, i, attn)
                stack.callback(delattr, attn, "forward")
            stack.callback(enc.register_forward_pre_hook(self.prepare, with_kwargs=True).remove)
            stack.callback(enc.register_forward_hook(self.finish).remove)
            yield
            require(self.cu is None and self.stats["forwards"] == len(self.batches)
                    and self.stats["calls"] == len(self.batches)*BLOCKS, "Unexpected attention call count")


def difference(left, right):
    """Count BF16 bit-pattern changes (including signed zero), then use float64 arithmetic."""
    import numpy as np

    require(left.shape == right.shape and left.ndim == 2 and left.size
            and left.dtype == right.dtype == np.uint16, "Invalid feature pair")
    x, y = [(t.astype(np.uint32) << 16).view(np.float32).astype(np.float64) for t in (left, right)]
    require(np.isfinite(x).all() and np.isfinite(y).all(), "Nonfinite projected features")
    delta = x-y
    changed = int(np.count_nonzero(left != right))
    norm = math.sqrt(float((x*x).sum()) * float((y*y).sum()))
    require(norm > 0, "Zero feature norm")
    cosine = float((x*y).sum()) / norm
    return dict(values=left.size, changed=changed, changed_pct=100*changed/left.size,
                max_abs=float(np.abs(delta).max()), rms=math.sqrt(float((delta*delta).mean())),
                cosine=min(1., max(-1., cosine)))


def isolated(before, after, bounds, changed):
    """Every unmodified image, including both immediate neighbours, must be bit-identical."""
    import numpy as np

    require(0 <= changed < len(bounds)-1 and before.shape == after.shape
            and before.shape[0]*MERGE**2 == bounds[-1], "Probe shape mismatch")
    for i, (a, b) in enumerate(zip(bounds, bounds[1:])):
        region = slice(a//MERGE**2, b//MERGE**2)
        require(np.array_equal(before[region], after[region]) == (i != changed),
                "Cross-image change or ineffective perturbation")


def audit(args, rows, proof, torch, tr, source, op):
    from PIL import Image

    elapsed = perf_counter()
    snapshot = bench.MODELS[args.model]
    directory = bench.verify_snapshot(args.lab, snapshot)
    torch.manual_seed(bench.SEED)
    processor, model = bench.load_model(directory, torch, tr)
    features, batches = [], []
    fingerprints = {"stock": sha256(), "packed": sha256()}

    def project(pixels, grid, use_packed):
        sizes = grid.tolist()
        bounds = offsets(sizes)
        require(len(pixels) == bounds[-1], "Incomplete patch stream")
        context = Packed(torch, source, op, [sizes]).installed(model) if use_packed else nullcontext()
        with context:
            torch.cuda.synchronize()
            start = perf_counter()
            value = model.get_image_features(pixels, grid, return_dict=True).pooler_output
            torch.cuda.synchronize()
            seconds = perf_counter() - start
        check_tensor(value, (bounds[-1]//MERGE**2, WIDTH), torch)
        bits = value.contiguous().view(torch.int16).cpu().numpy().view("uint16")
        require(not ((bits & 0x7f80) == 0x7f80).any(), "Nonfinite BF16 projection")
        return bits, seconds

    def probe(pixels, grid, reference):
        bounds = offsets(grid.tolist())
        for j, (a, b) in enumerate(zip(bounds, bounds[1:])):
            perturbed = pixels.clone()
            perturbed[a:b].neg_().add_(.125)
            altered, _ = project(perturbed, grid, True)
            isolated(reference, altered, bounds, j)
        return len(bounds)-1

    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            prompts = []
            for row in rows[start:start+args.batch_size]:
                with Image.open(args.input / row["img"]) as image:
                    prompts.append(bench.conversation(image.convert("RGB")))
            batch = processor.apply_chat_template(prompts, tokenize=True, add_generation_prompt=True,
                                                  return_tensors="pt", return_dict=True,
                                                  processor_kwargs={"padding": True})
            batch = batch.to(model.device).to(torch.bfloat16)
            pixels, grid = batch.pixel_values, batch.image_grid_thw
            sizes = grid.tolist()
            bounds = offsets(sizes)
            require("mm_token_type_ids" in batch and len(sizes) == len(prompts), "Expected one image per row")
            if start == 0:
                project(pixels, grid, False)
                project(pixels, grid, True)
            order = ("packed", "stock") if len(batches) % 2 else ("stock", "packed")
            result, times = {}, {}
            for name in order:
                result[name], times[name] = project(pixels, grid, name == "packed")
                fingerprints[name].update(result[name])
            for j, (a, b) in enumerate(zip(bounds, bounds[1:])):
                part = slice(a//MERGE**2, b//MERGE**2)
                delta = difference(result["stock"][part], result["packed"][part])
                features.append(dict(index=start+j, grid=sizes[j], **delta))
            probes = 0
            if len(sizes) > 1:
                probes = probe(pixels, grid, result["packed"])
            elif start == 0:
                # A singleton-only run has no adjacent streams. Exercise a separate duplicate pair.
                pair = torch.cat([pixels, pixels]), torch.cat([grid, grid])
                reference, _ = project(*pair, True)
                probes = probe(*pair, reference)
            batches.append(dict(n=len(sizes), patches=bounds[-1], probes=probes, seconds=times))
    report = dict(proof=proof, images=features, batches=batches, elapsed_seconds=perf_counter()-elapsed,
                  feature_sha256={name: value.hexdigest() for name, value in fingerprints.items()})
    validate(report, proof)
    raw = (json.dumps(report, allow_nan=False, sort_keys=True) + "\n").encode()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    (args.out / "audit.json").write_bytes(raw)
    print(json.dumps(dict(audit_sha256=sha256(raw).hexdigest(), **totals(report))))


def totals(report):
    items = report["images"]
    n = sum(r["values"] for r in items)
    return dict(images=len(items), changed_pct=100*sum(r["changed"] for r in items)/n,
                elapsed_seconds=report["elapsed_seconds"],
                min_cosine=min(r["cosine"] for r in items), max_abs=max(r["max_abs"] for r in items),
                rms=math.sqrt(math.fsum(r["values"]*r["rms"]**2 for r in items)/n),
                probes=sum(b["probes"] for b in report["batches"]),
                seconds={k: math.fsum(b["seconds"][k] for b in report["batches"]) for k in ("stock", "packed")})


def validate(report, proof):
    require(report["proof"] == proof and len(report["images"]) == proof["n"]
            and 0 < report["elapsed_seconds"] < math.inf, "Changed audit population or runtime")
    for name in ("stock", "packed"):
        value = report["feature_sha256"][name]
        require(isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value),
                "Missing or malformed feature fingerprint")
    grids = []
    size = proof["batch_size"]
    for i, batch in zip(range(0, proof["n"], size), report["batches"], strict=True):
        images = report["images"][i:i+size]
        n = len(images)
        grid = [item["grid"] for item in images]
        bounds = offsets(grid)
        require(batch["n"] == n and batch["patches"] == bounds[-1]
                and batch["probes"] == (n if n > 1 else 0 if i else 2)
                and all(0 < batch["seconds"][k] < math.inf for k in ("stock", "packed")), "Incomplete batch audit")
        for j, r in enumerate(images):
            values = (bounds[j+1]-bounds[j])//MERGE**2 * WIDTH
            require(r["index"] == i+j and r["values"] == values
                    and type(r["changed"]) is int and 0 <= r["changed"] <= values
                    and r["changed_pct"] == 100*r["changed"]/values
                    and 0 <= r["rms"] <= r["max_abs"] < math.inf and -1 <= r["cosine"] <= 1
                    and (r["changed"] or not r["max_abs"]),
                    "Invalid feature metrics")
        grids.append(grid)
    return grids


def run(args, proof, torch, source, op):
    require(args.audit_file.is_file() and not args.audit_file.is_symlink(), "Expected a regular audit")
    raw = args.audit_file.read_bytes()
    require(sha256(raw).hexdigest() == args.audit_sha, "Unapproved feature audit")
    report = json.loads(raw)
    grids = validate(report, proof)
    state = Packed(torch, source, op, [grids[0], *grids])  # historical warmup, then all batches
    info = dict(**proof, audit_sha256=args.audit_sha, audit=totals(report), counts=state.stats,
                decode_strategy="graph" if args.graph else "dynamic")
    args.out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as scratch:
        work = Path(scratch) / "run"
        options = argparse.Namespace(**dict(vars(args), out=work))
        with ExitStack() as stack, redirect_stdout(StringIO()):
            def install(model):
                stack.enter_context(state.installed(model))
                extra = graph.install(model, "graph") if args.graph else {}
                return dict(extra, vision_varlen=info)
            bench.run(options, adapt=install)
        # Publish only after all hooks ran, and never identify the effective kernel as stock SDPA.
        path = work / "summary.json"
        result = json.loads(path.read_bytes())
        require(result["vision_varlen"] == info and result["vision_attention"] == "sdpa"
                and result["text_attention"] == "sdpa" and result["batches"] == len(grids)
                and all(result[k] == proof[k] for k in ("input_sha256", "batch_size", "n", "gpu_uuid",
                                                         "revision", "seed", "dtype")),
                "Benchmark and audit disagree")
        result["vision_attention"] = KERNEL
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        require(not args.out.exists() and not args.out.is_symlink(), "Unexpected output directory")
        work.rename(args.out)
    print(json.dumps(result))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("lab", "input", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model", choices=bench.MODELS, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--audit-file", type=Path)
    parser.add_argument("--audit-sha")
    args = parser.parse_args()
    if args.batch_size < 1 or args.limit is not None and args.limit < 1:
        parser.error("Expected positive batch size and limit")
    if args.out.exists() or args.out.is_symlink():
        parser.error("Use a new output directory")
    if args.audit:
        if args.graph or args.audit_file or args.audit_sha:
            parser.error("Audit runs compare vision features only")
    elif not args.audit_file or not args.audit_sha:
        parser.error("Benchmark requires --audit-file and --audit-sha")
    import torch
    import transformers as tr

    rows = bench.load_records(args.input, args.limit)
    source, op, proof = runtime(torch, tr, args, rows)
    if args.audit:
        audit(args, rows, proof, torch, tr, source, op)
    else:
        run(args, proof, torch, source, op)


if __name__ == "__main__":
    main()
