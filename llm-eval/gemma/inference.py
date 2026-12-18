"""Offline text generation on GPU devices already reserved by the caller."""

from cases import FIELDS

EOS = [1, 106, 50]
SEED = 42
SCHEMA = {
    "type": "object",
    "properties": {name: {"anyOf": [{"type": "string"}, {"type": "null"}]} for name in FIELDS},
    "required": list(FIELDS),
    "additionalProperties": False,
}


def decode(tokenizer, key, ids):
    """Drop the stop token and batch padding only. Retain any other model output."""
    end = next((i for i, token in enumerate(ids) if token in EOS), len(ids))
    stopped = end < len(ids)
    return {
        "key": key, "stopped": stopped, "tokens": end + int(stopped),
        "text": tokenizer.decode(ids[:end], skip_special_tokens=False, clean_up_tokenization_spaces=False),
    }


class Transformers:
    def __init__(self, folder, devices, batch_size):
        import torch
        from transformers import Gemma4ForConditionalGeneration

        if devices != 2:
            raise ValueError("Transformers requires two reserved GPUs for these checkpoints")
        self.torch = torch
        self.devices = range(devices)
        torch.manual_seed(SEED)
        self.model, info = Gemma4ForConditionalGeneration.from_pretrained(
            folder, local_files_only=True, use_safetensors=True,
            dtype=torch.bfloat16, device_map="auto", max_memory={0: "39GiB", 1: "39GiB", "cpu": 0},
            output_loading_info=True,
        )
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            if info.get(key):
                raise ValueError(f"checkpoint mismatch ({key}): {len(info[key])}")
        if any(p.device.type != "cuda" for p in self.model.parameters()):
            raise ValueError("model fell back to CPU or disk")
        self.model.eval()
        self.sync()

    def sync(self):
        for index in self.devices:
            self.torch.cuda.synchronize(index)

    def peaks(self):
        return [round(self.torch.cuda.max_memory_allocated(i) / 2**20) for i in self.devices]

    def generate(self, ids, limit):
        torch = self.torch
        # Left-pad decoder-only batches. The common padded width is the continuation boundary.
        width = max(map(len, ids))
        x = torch.tensor([[0] * (width - len(row)) + row for row in ids], device=self.model.device)
        mask = torch.tensor([[0] * (width - len(row)) + [1] * len(row) for row in ids], device=x.device)
        with torch.inference_mode():
            y = self.model.generate(input_ids=x, attention_mask=mask, max_new_tokens=limit,
                                    do_sample=False, use_cache=True, eos_token_id=EOS, pad_token_id=0)
        outputs = y[:, width:].cpu().tolist()
        self.sync()
        return outputs


class Vllm:
    guided = False

    def __init__(self, folder, devices, batch_size, *, cuda_graphs=False, memory_fraction=0.90):
        from vllm import LLM, SamplingParams

        self.sampling = SamplingParams
        options = {}
        if cuda_graphs:
            # Capture uniform decode only, leaving prefill eager and torch.compile off.
            options["compilation_config"] = {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}
        self.model = LLM(
            model=str(folder), trust_remote_code=False, load_format="safetensors", dtype="bfloat16",
            tensor_parallel_size=devices, max_model_len=1024, max_num_seqs=batch_size,
            max_num_batched_tokens=1024, gpu_memory_utilization=memory_fraction, seed=SEED,
            limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0},
            enable_prefix_caching=False, enforce_eager=not cuda_graphs, generation_config="vllm", **options,
        )

    def peaks(self):
        # vLLM workers can be in other processes. Use external NVML samples for memory.
        return None

    def generate(self, ids, limit):
        options = {}
        if self.guided:
            from vllm.sampling_params import StructuredOutputsParams

            options["structured_outputs"] = StructuredOutputsParams(json=SCHEMA)
        params = self.sampling(temperature=0, max_tokens=limit, stop_token_ids=EOS,
                               detokenize=False, **options)
        prompts = [{"prompt_token_ids": row} for row in ids]
        results = self.model.generate(prompts, params, use_tqdm=False)
        if [r.prompt_token_ids for r in results] != ids:
            raise ValueError("engine changed tokenized inputs")
        return [list(r.outputs[0].token_ids) for r in results]


ENGINES = {"transformers": Transformers, "vllm": Vllm}
