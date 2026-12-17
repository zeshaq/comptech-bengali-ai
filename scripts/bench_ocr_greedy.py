#!/usr/bin/env python3
"""Offline PaddleOCR experiment. Compare stock decode graphs with a graph of the greedy step."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import bench_ocr as bench
import bench_ocr_graph as stock

CAP, FLOOR, EOS, PAD = 256, 512, 2, 0
PINS = {
    "bench_ocr.py": "dfcac7c6bb47abeec62950342f6f6ca86483deeef7ac7453109514df90f1e5e7",
    "bench_ocr_graph.py": "27b4a23821fb147a3635fdbe8810bd50c68f3fff0b3ef1b8bcf7f972b1c82aba",
    "modeling_paddleocr_vl.py": "29bc56d41c1741b79eb6b004587a6730ec9c1ffef0e6b651976e5fb0312b7467",
    "sdpa_attention.py": "b72c5c96ea070d594f36e774cfc799160a0ecb157353502a61eb3c5ea1e35b46",
    "cache_utils.py": "ee7902fbd031ed332b5e26d07756a33f09b5c90a435b8363b9330876dc33ce0e",
    "masking_utils.py": "5f48e428ea02d1b6008acb45c147fcdb4eba89deea69627744662aa05da1b9f2",
    "utils.py": "ec9e5bce8b654d5ef8169ddf595be18a06a95c87568fcd909d37d88255ffb8f7",
    "configuration_utils.py": "cd1f545feac3ab97a5f9c0dc6bc4c934f282e5799fec3053fb244c465d0a110a",
    "logits_process.py": "3aefb9fd5d35a2efb37c2bde596b0a2c55ab1bfa82b55de2df2b16062b3eb957",
    "stopping_criteria.py": "060afd23782fc61f7774b90a92447f36c1f596de21e940560e7afb86598f4a17",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), "Expected regular source file")
    return sha256(path.read_bytes()).hexdigest()


def preflight(torch, tr):
    from transformers import cache_utils, masking_utils
    from transformers.generation import utils, configuration_utils, logits_process, stopping_criteria
    from transformers.integrations import sdpa_attention
    from transformers.models.paddleocr_vl import modeling_paddleocr_vl

    modules = (bench, stock, modeling_paddleocr_vl, sdpa_attention, cache_utils, masking_utils,
               utils, configuration_utils, logits_process, stopping_criteria)
    require({Path(m.__file__).name: digest(m.__file__) for m in modules} == PINS, "Changed pinned sources")
    require(torch.__version__ == "2.8.0+cu128" and torch.version.cuda == "12.8" and tr.__version__ == "5.14.1"
            and torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA L40S",
            "Expected pinned single L40S lab")
    return cache_utils, stopping_criteria


def validate(config, width, processors, criteria, stops):
    require(config.do_sample is False and config.num_beams == config.num_return_sequences == 1
            and not config.return_dict_in_generate and not config.is_assistant and config.prefill_chunk_size is None
            and config.use_cache and config.cache_implementation == "static" and config.max_cache_len == FLOOR
            and config.max_new_tokens == CAP and config.max_length == width + CAP
            and config.pad_token_id == PAD and config.eos_token_id == EOS and not processors
            and list(map(type, criteria)) == [stops.MaxLengthCriteria, stops.EosTokenCriteria]
            and criteria[0].max_length == width + CAP and criteria[1].eos_token_id is config._eos_token_tensor,
            "Only unchanged greedy EOS/cap generation without logits processors is supported")


def choose(output, cache, torch, batch):
    logits = output.logits
    require(output.past_key_values is cache and logits.shape[:2] == (batch, 1)
            and logits.ndim == 3 and logits.dtype == torch.bfloat16, "Unexpected PaddleOCR output")
    return logits[:, -1].to(dtype=torch.float32, copy=True).argmax(dim=-1, keepdim=True)


class Step:
    """Stable private pointers for one static KV allocation. Reinitialize between prompts."""

    def __init__(self, model, torch, cache, stats):
        self.model, self.torch, self.cache, self.stats = model, torch, cache, stats
        self.stream = torch.cuda.Stream()
        self.graph, self.inputs, self.warmups = None, None, 2

    def reset(self, prepared, batch):
        torch = self.torch
        shapes = dict(input_ids=((batch, 1), torch.long), position_ids=((4, batch, 1), torch.long),
                      attention_mask=((batch, 1, 1, self.cache.get_max_length()), torch.bool))
        require(prepared["past_key_values"] is self.cache and prepared["use_cache"] is True
                and prepared["logits_to_keep"] == 1 and not set(prepared).difference(
                    shapes, {"past_key_values", "logits_to_keep", "use_cache", "mm_token_type_ids",
                             "image_grid_thw", "pixel_values", "pixel_values_videos", "video_grid_thw"})
                and all(prepared.get(k) is None for k in ("pixel_values", "pixel_values_videos", "video_grid_thw")),
                "Unexpected image or decode options")
        for k, (shape, dtype) in shapes.items():
            t = prepared[k]
            require(t.shape == shape and t.dtype == dtype and t.device == self.model.device, "Changed decode input")
        if self.inputs is None:
            self.inputs = {k: torch.empty_like(prepared[k], memory_format=torch.contiguous_format) for k in shapes}
            token = self.inputs["input_ids"]
            self.output = token.new_empty((batch, CAP))
            self.done = torch.empty_like(token, dtype=torch.bool)
            self.at = token.new_empty((1,))
            self.stop = token.new_empty((1,))
        for k, t in self.inputs.items():
            t.copy_(prepared[k])
        first = self.inputs["input_ids"]
        self.output[:, :1].copy_(first)
        self.done.copy_(first.eq(EOS))
        self.at.fill_(1)
        self.stop.zero_()

    def forward(self):
        torch, cache = self.torch, self.cache
        token = self.inputs["input_ids"]
        # The first mask comes from Transformers. Each later input exposes precisely
        # the current KV slot. Do this before the forward, never past the last slot.
        column = cache.get_seq_length().view(1, 1, 1, 1).expand(len(token), 1, 1, 1)
        self.inputs["attention_mask"].scatter_(3, column, True)
        output = self.model(**self.inputs, past_key_values=cache, use_cache=True, logits_to_keep=1, return_dict=True)
        token.copy_(choose(output, cache, torch, len(token)))
        token.masked_fill_(self.done, PAD)
        self.done.logical_or_(token.eq(EOS))
        self.output.index_copy_(1, self.at, token)
        self.inputs["position_ids"].add_(1)
        self.at.add_(1)
        # Latch the first all-finished length. Later steps can only emit PAD.
        self.stop.copy_(torch.where(self.done.all() & self.stop.eq(0), self.at, self.stop))

    def launch(self):
        cuda = self.torch.cuda
        if self.warmups:
            self.stream.wait_stream(cuda.current_stream())
            with cuda.stream(self.stream):
                self.forward()
            cuda.current_stream().wait_stream(self.stream)
            self.warmups -= 1
            return
        if self.graph is None:
            self.graph = cuda.CUDAGraph()
            with cuda.graph(self.graph, stream=self.stream):
                self.forward()
            self.stats["captures"] += 1
        self.graph.replay()
        self.stats["replays"] += 1


def finish(step, poll):
    """The first token was emitted and checked by prefill. Never overrun the cap."""
    issued, checks = 1, 1
    while issued < CAP:
        for _ in range(min(poll, CAP - issued)):
            step.launch()
            issued += 1
        checks += 1
        stopped = step.stop.item()
        if stopped:
            require(1 < stopped <= issued and issued - stopped < poll, "Invalid completion latch")
            return stopped, issued, checks
    return CAP, issued, checks


class Greedy:
    """Model-local Transformers decoding callable. No repo code, global generation changes or concurrency."""

    def __init__(self, torch, cache_utils, stops, poll, stats):
        self.torch, self.caches, self.stops = torch, cache_utils, stops
        self.poll, self.stats, self.step = poll, stats, None
        self.last = None

    def __call__(self, model, input_ids, logits_processor, stopping_criteria, generation_config, **model_kwargs):
        torch, cache = self.torch, model_kwargs["past_key_values"]
        batch, width = input_ids.shape
        validate(generation_config, width, logits_processor, stopping_criteria, self.stops)
        require(not model.training and torch.is_inference_mode_enabled() and input_ids.is_cuda
                and input_ids.dtype == torch.long and model_kwargs.get("use_cache") is True
                and model_kwargs.get("logits_to_keep") == 1 and type(cache) is self.caches.StaticCache
                and cache is model._cache and not cache.offloading and cache.get_max_length() >= width + CAP - 1
                and len(cache.layers) == model.config.text_config.num_hidden_layers
                and all(type(x) is self.caches.StaticLayer for x in cache.layers),
                "Expected pinned non-sliding static PaddleOCR cache")
        if self.step is not None and self.step.cache is not cache:
            self.step = None
        output = model._prefill(input_ids, generation_config, model_kwargs, is_first_iteration=True)
        with model._optimize_model_for_decode():
            kwargs = model._update_model_kwargs_for_generation(output, model_kwargs)
            first = choose(output, cache, torch, batch)
            del output
            prefix = torch.cat([input_ids, first], dim=1)
            # Check prefill length and immediate EOS together, in a single host read.
            status = (first.eq(EOS).all().long() + cache.get_seq_length().ne(width).long() * 2).item()
            require(status in (0, 1), "Static cache was not reset")
            if status:
                self.last = (1, 1, 1)
                return prefix
            prepared = model.prepare_inputs_for_generation(prefix, next_sequence_length=1, **kwargs)
            if self.step is None:
                self.step = Step(model, torch, cache, self.stats)
            self.step.reset(prepared, batch)
            self.last = finish(self.step, self.poll)
            return torch.cat([input_ids, self.step.output[:, :self.last[0]]], dim=1)


def batch_report(ids, timing, capacity, progress, captures, replays, poll):
    """Account for ordinary staggered EOS separately from late polling after every row ended."""
    n, width = timing["n"], timing["padded_input_width"]
    visible, issued, checks = progress
    require(len(ids) == n and 1 <= visible <= issued <= CAP and issued - visible < poll
            and capacity >= max(FLOOR, width + CAP - 1) and 0 <= captures <= min(1, replays)
            and 0 <= issued - 1 - replays <= 2 and checks == 1 + (issued - 1 + poll - 1) // poll,
            "Invalid decode step counts")
    lengths = []
    for seq in ids:
        length = seq.index(EOS) + 1 if EOS in seq else CAP
        require(len(seq) == visible and length <= visible and all(x == PAD for x in seq[length:]),
                "Early stop or non-padding IDs after EOS")
        lengths.append(length)
    require(max(lengths) == visible and sum(lengths) == timing["tokens"], "Useful token counts disagree")
    return dict(n=n, padded_input_width=width, cache_capacity=capacity,
                visible_steps=visible, issued_steps=issued, tokens=sum(lengths),
                pad_slots=n*visible - sum(lengths), tail_steps=issued - visible,
                tail_slots=n*(issued - visible), eager=issued - 1 - replays, captures=captures,
                replays=replays, completion_polls=checks,
                ids_sha256=sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest())


def record(args, torch, tr, modules, work):
    proof = dict(strategy=args.strategy, poll=args.poll, runner_sha256=digest(__file__), sources=PINS)
    ids, logs = [], []
    predict, decode = bench.predict, bench.decode

    def install(model):
        nonlocal decoder, stats
        require(type(model) is tr.PaddleOCRVLForConditionalGeneration and model.dtype == torch.bfloat16
                and model.config.text_config._attn_implementation == "sdpa"
                and model.config.vision_config._attn_implementation == "sdpa", "Expected stock BF16/SDPA")
        if args.strategy == "graph":
            stats = stock.install(model, "graph")["decode_experiment"]
        else:
            config = model.generation_config
            config.use_cache, config.cache_implementation, config.max_cache_len = True, "static", FLOOR
            stats = dict(strategy="greedy", cache_floor=FLOOR, captures=0, replays=0,
                         script_sha256=proof["runner_sha256"])
            decoder = Greedy(torch, *modules, args.poll, stats)
            model.generate = partial(model.generate, custom_generate=decoder)
        return {"decode_experiment": stats}

    def observe(processor, tokens):
        # bench.predict has already copied these IDs to the CPU. Hash after timing.
        ids.append(tokens)
        return decode(processor, tokens)

    def timed(processor, model, paths, runtime):
        nonlocal began
        if len(logs) == 1:
            proof["start_utc"] = datetime.now(timezone.utc).isoformat()
            began = perf_counter()
        start, c, r = len(ids), stats["captures"], stats["replays"]
        if decoder:
            decoder.last = None
        rows, timing = predict(processor, model, paths, runtime)
        if logs:
            proof["span_seconds"] = perf_counter() - began
            proof["end_utc"] = datetime.now(timezone.utc).isoformat()
        visible = len(ids[start])
        steps = decoder.last if decoder else (visible, visible, visible)
        require(steps is not None and steps[0] == visible, "Decode hook bypassed")
        logs.append((ids[start:], timing, model._cache.get_max_length(), steps,
                     stats["captures"] - c, stats["replays"] - r))
        return rows, timing

    decoder = stats = began = None
    # Single worker only. Restore the two local observers even after an exception.
    bench.predict, bench.decode = timed, observe
    try:
        with redirect_stdout(StringIO()):
            bench.run(argparse.Namespace(**dict(vars(args), out=work)), adapt=install)
    finally:
        bench.predict, bench.decode = predict, decode

    summary = json.loads((work / "summary.json").read_bytes())
    warmup, *measured = (batch_report(*log, args.poll) for log in logs)
    total = {k: sum(row[k] for row in measured) for k in measured[0]
             if k not in ("ids_sha256", "padded_input_width", "cache_capacity")}
    require(len(measured) == summary["batches"] and total["n"] == summary["n"]
            and total["tokens"] == summary["tokens"] and warmup["ids_sha256"] == measured[0]["ids_sha256"]
            and all(total[k] + warmup[k] == stats[k] for k in ("captures", "replays")),
            "Benchmark and greedy traces disagree")
    summary["greedy_experiment"] = dict(proof, warmup=warmup, batches=measured, measured=total)
    return summary


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("lab", "input", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--model", choices=bench.MODELS, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--strategy", choices=("graph", "greedy"), required=True)
    parser.add_argument("--poll", type=int, choices=(1, 2, 4, 8))
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch size and limit must be positive")
    if args.strategy == "graph" and args.poll not in (None, 1):
        parser.error("The graph control always checks every step")
    args.poll = args.poll or (1 if args.strategy == "graph" else 4)
    import torch
    import transformers as tr

    modules = preflight(torch, tr)
    args.out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(not args.out.exists() and not args.out.is_symlink(), "Expected a new private output")
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        work = Path(tmp) / "run"
        summary = record(args, torch, tr, modules, work)
        (work / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        require(not args.out.exists() and not args.out.is_symlink(), "Unexpected output")
        work.rename(args.out)
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
