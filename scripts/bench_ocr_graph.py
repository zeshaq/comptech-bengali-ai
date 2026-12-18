#!/usr/bin/env python3
"""Experimental single-worker CUDA graph decode for the pinned PaddleOCR benchmark."""
import argparse
import hashlib
from pathlib import Path

import bench_ocr as bench


class DecodeGraph:
    """Capture only one-token decode. Generation still owns image prefill, masks and stopping."""

    def __init__(self, model, torch, cache_type, stats):
        self.model = model
        self.torch = torch
        self.cache_type = cache_type
        self.stats = stats
        self.stream = torch.cuda.Stream()
        self.cache = None

    def __call__(self, *, input_ids, attention_mask, position_ids, past_key_values,
                 use_cache, logits_to_keep, return_dict, pixel_values=None,
                 pixel_values_videos=None, video_grid_thw=None, image_grid_thw=None,
                 mm_token_type_ids=None):
        # The pinned model only reads grid and modality IDs to encode images or
        # derive missing positions. Decode receives explicit 3D RoPE positions.
        torch = self.torch
        cache = past_key_values
        batch = input_ids.shape[0]
        if (self.model.training or not torch.is_inference_mode_enabled()
                or not isinstance(cache, self.cache_type)
                or not use_cache or not return_dict or logits_to_keep != 1
                or pixel_values is not None or pixel_values_videos is not None or video_grid_thw is not None
                or input_ids.shape != (batch, 1) or position_ids.shape != (4, batch, 1)
                or attention_mask.shape != (batch, 1, 1, cache.get_max_length())):
            raise ValueError("Expected single-token static-cache PaddleOCR inference")

        if self.cache is not cache:
            # Transformers replaces the cache on a larger context or smaller
            # final batch. Never replay a graph pointing to old KV tensors.
            self.cache = cache
            self.graph = self.result = self.buffers = None
            self.warmups = 2
        inputs = dict(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids)
        options = dict(past_key_values=cache, use_cache=True, logits_to_keep=1, return_dict=True)

        if self.warmups:
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                result = self.model(**inputs, **options)
            torch.cuda.current_stream().wait_stream(self.stream)
            self.warmups -= 1
            return result

        if self.graph is None:
            self.buffers = {k: v.clone() for k, v in inputs.items()}
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                output = self.model(**self.buffers, **options)
            # The greedy loop consumes only logits and the in-place cache.
            # Do not retain per-prompt metadata from the first capture.
            self.result = type(output)(logits=output.logits, past_key_values=cache)
            self.stats["captures"] += 1
        else:
            for key, buf in self.buffers.items():
                source = inputs[key]
                if (buf.shape, buf.device, buf.dtype) != (source.shape, source.device, source.dtype):
                    raise ValueError("Decode input changed without a fresh cache")
                buf.copy_(source)
        # Capture records operations. Replay once, including on the first step.
        self.graph.replay()
        self.stats["replays"] += 1
        return self.result


def install(model, strategy):
    import torch
    import transformers as tr

    if (torch.__version__ != "2.8.0+cu128" or tr.__version__ != "5.14.1"
            or type(model) is not tr.PaddleOCRVLForConditionalGeneration):
        raise RuntimeError("This experiment requires the pinned PaddleOCR software stack")
    config = model.generation_config
    config.use_cache = True
    config.cache_implementation = "static"
    config.max_cache_len = 512  # Initial floor. Transformers can grow this for a larger prompt.
    config.disable_compile = strategy == "static"
    stats = dict(strategy=strategy, cache_floor=config.max_cache_len, captures=0, replays=0,
                 script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if strategy == "graph":
        decoder = DecodeGraph(model, torch, tr.StaticCache, stats)
        # GenerationMixin calls this per-model hook only for the decode loop.
        # No compiler, third-party kernel or process-wide patch is required.
        model.get_compiled_call = lambda _: decoder
    return {"decode_experiment": stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("lab", "input", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--model", choices=bench.MODELS, required=True)
    parser.add_argument("--strategy", choices=["static", "graph"], required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch size and limit must be positive")
    bench.run(args, adapt=lambda model: install(model, args.strategy))


if __name__ == "__main__":
    main()
