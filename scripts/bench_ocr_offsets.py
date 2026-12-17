"""Pinned SDPA experiment. Compute image boundaries once on the CPU before vision attention."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import bench_ocr as bench
import bench_ocr_graph

MODEL_SOURCE = "29bc56d41c1741b79eb6b004587a6730ec9c1ffef0e6b651976e5fb0312b7467"
VISION_UTILS = "23828876bb2fe9700d0d68a3374cf9e38086964f97375c9d46d376ab85b265de"


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


class Boundaries:
    """Pass one host int32 tensor per batch. Do not share it between forwards."""

    def __init__(self, compute):
        self.compute = compute
        self.stats = dict(script_sha256=digest(__file__), model_source=MODEL_SOURCE,
                          vision_utils=VISION_UTILS, forwards=0, images=0, patches=0, projections=0)

    def __call__(self, module, args, kwargs):
        if (args or "cu_seqlens" in kwargs or module.config._attn_implementation != "sdpa"
                or module.training):
            raise ValueError("Expected a fresh SDPA encoder in evaluation mode")
        grid = kwargs["grid_thw"]
        if grid.ndim != 2 or grid.shape[1] != 3 or not grid.shape[0]:
            raise ValueError("Expected a nonempty temporal, height, width grid")
        # The SDPA path in every vision block converts the lengths to
        # Python lists for the three splits. One CPU copy avoids repeated
        # synchronizations. Keep the actual features and rotary IDs on CUDA.
        offsets = self.compute(grid.cpu())
        count = kwargs["inputs_embeds"].shape[0]
        if (offsets.shape != (grid.shape[0] + 1,) or offsets[0].item() != 0
                or offsets[-1].item() != count or not (offsets[1:] > offsets[:-1]).all().item()):
            raise ValueError("Image boundaries do not cover the encoded patches")
        self.stats["forwards"] += 1
        self.stats["images"] += grid.shape[0]
        self.stats["patches"] += count
        return args, dict(kwargs, cu_seqlens=offsets)

    def projector(self, module, args, kwargs):
        # The pinned projector uses grid entries only as split and reshape
        # sizes. Keep the features on CUDA. Take a new copy from this call
        # instead of retaining a grid from a previous forward.
        if module.training or len(args) != 2 or kwargs:
            raise ValueError("Expected the original two-argument projector")
        features, grid = args
        if grid.ndim != 2 or grid.shape[1] != 3 or not grid.shape[0]:
            raise ValueError("Unexpected projector grid")
        self.stats["projections"] += 1
        return (features, grid.cpu()), kwargs


def attach(model, projector):
    import torch
    import transformers as tr
    from transformers import vision_utils
    from transformers.models.paddleocr_vl import modeling_paddleocr_vl

    if (torch.__version__ != "2.8.0+cu128" or tr.__version__ != "5.14.1"
            or type(model) is not tr.PaddleOCRVLForConditionalGeneration
            or digest(modeling_paddleocr_vl.__file__) != MODEL_SOURCE
            or digest(vision_utils.__file__) != VISION_UTILS):
        raise ValueError("Unexpected vision model or software stack")
    encoder = model.model.visual.vision_model.encoder
    if (len(encoder.layers) != 27 or any(layer.self_attn.config._attn_implementation != "sdpa"
                                         for layer in encoder.layers)):
        raise ValueError("Expected exactly 27 SDPA attention blocks")
    hook = Boundaries(vision_utils.get_vision_cu_seqlens)
    handles = [encoder.register_forward_pre_hook(hook, with_kwargs=True)]
    if projector:
        handles.append(model.model.projector.register_forward_pre_hook(hook.projector, with_kwargs=True))
    return handles, hook.stats


def install(model, graph, projector):
    _, stats = attach(model, projector)
    info = bench_ocr_graph.install(model, "graph") if graph else {}
    return dict(info, vision_offsets=stats)


def audit(args):
    """Compare projected feature bytes with and without host offsets on every batch."""
    from PIL import Image
    import torch
    import transformers as tr

    if torch.cuda.device_count() != 1:
        raise ValueError("Expose one reserved GPU")
    snapshot = bench.MODELS[args.model]
    directory = bench.verify_snapshot(args.lab, snapshot)
    rows = bench.load_records(args.input)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    torch.manual_seed(bench.SEED)
    processor, model = bench.load_model(directory, torch, tr)
    times = dict(stock=[], offsets=[])
    checksum = sha256()
    patches = 0

    def compare(x, use_offsets, warmup=False):
        handles, stats = attach(model, args.projector) if use_offsets else ([], None)
        try:
            torch.cuda.synchronize()
            start = perf_counter()
            result = model.get_image_features(x.pixel_values, x.image_grid_thw, return_dict=True)
            torch.cuda.synchronize()
            seconds = perf_counter() - start
            if stats and (stats["forwards"] != 1 or stats["images"] != len(x.image_grid_thw)
                          or stats["projections"] != int(args.projector)
                          or stats["patches"] != len(x.pixel_values)):
                raise ValueError("Vision hook did not cover the complete batch")
            if not warmup:
                times["offsets" if use_offsets else "stock"].append(seconds)
            return result.pooler_output
        finally:
            for handle in handles:
                handle.remove()

    with torch.inference_mode():
        for offset in range(0, len(rows), args.batch_size):
            batch = []
            for row in rows[offset:offset + args.batch_size]:
                with Image.open(args.input / row["img"]) as image:
                    batch.append(bench.conversation(image.convert("RGB")))
            features = processor.apply_chat_template(
                batch, add_generation_prompt=True, tokenize=True, return_dict=True,
                return_tensors="pt", processor_kwargs={"padding": True})
            x = features.to(model.device).to(torch.bfloat16)
            if not offset:
                warmup_patches = len(x.pixel_values)
                for mode in (False, True):
                    compare(x, mode, warmup=True)
                torch.cuda.reset_peak_memory_stats()
            first = bool((offset // args.batch_size) % 2)
            left, right = compare(x, first), compare(x, not first)
            if (left.dtype != torch.bfloat16 or left.dtype != right.dtype or left.shape != right.shape
                    or not torch.isfinite(left).all() or not torch.equal(left.view(torch.uint8), right.view(torch.uint8))):
                raise ValueError("Projected vision features differ or are not finite")
            checksum.update(json.dumps(list(left.shape)).encode() + b"\n")
            checksum.update(left.contiguous().view(torch.uint8).cpu().numpy())
            patches += len(x.pixel_values)
            del left, right, x, features
    summary = dict(revision=snapshot.revision, batch_size=args.batch_size, n=len(rows), projector=args.projector,
                   torch=torch.__version__, cuda=torch.version.cuda, transformers=tr.__version__,
                   seed=bench.SEED, vision_attention=model.config.vision_config._attn_implementation,
                   dtype=str(model.dtype), warmup_patches=warmup_patches,
                   gpu_uuid=str(torch.cuda.get_device_properties(0).uuid), gpu=torch.cuda.get_device_name(),
                   input_sha256=sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
                   script_sha256=digest(__file__), loader_sha256=digest(bench.__file__),
                   model_source=MODEL_SOURCE, vision_utils=VISION_UTILS, feature_sha256=checksum.hexdigest(),
                   patches=patches, seconds=times, peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
    (args.out / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(dict(images=len(rows), patches=patches, stock=sum(times["stock"]), offsets=sum(times["offsets"]))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("lab", "input", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--model", choices=bench.MODELS, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--projector", action="store_true", help="Also use CPU grid sizes in the projector")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--audit", action="store_true")
    options.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    if args.audit:
        audit(args)
    else:
        args.limit = None
        bench.run(args, adapt=lambda model: install(model, args.graph, args.projector))
