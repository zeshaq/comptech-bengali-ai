"""Bind each per-token observation to the full original development run and known model."""
from argparse import ArgumentParser
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
from uuid import UUID

from ocr_cpu import anonymous
from score_ocr_lines import UNTRIMMED, bench, check_experiment, load_run, read_rows
import bench_ocr_tokens as probe

RUNNER = "1ec18f6fecac7f305152f88a17154fc6543328e68d426f05c692ea52f42a46a7"
ARMS = {"base": ("base", None), "v1": ("v1", None),
        "paired10-v1-full": ("v1", "ea8e187ff83c729d631b3a6c0682364d77fd76e2f6a1c39ad0268f9c1521eeeb"),
        "fields11-v1-full": ("v1", "a53e993b18b8a92a49214159a46c77c72951a85ff92bf355ef13d5f83c7b91be")}
INPUTS = {
    "print": "0b661a7f76424fc1a42a588c293dc77c168be1b1d9db3fa06fc0c1ed59a89ee3",
    "bn": "1c9c9dd42f06bdd13f93333f0728e15fc68642eb1dd380952fb43d95138702c2",
    "bps": "9f2a352f60338536154af59608c0b95edd5dba165831763f187be3bbe57d0118",
    "contrast": "32daeec9f70ec101c2469d7d946774a13f8ee90016f7bd703951e4a788ad9064",
}


def join(a, b, prob):
    fields = ("raw_hyp", "hyp", "prompt_tokens", "tokens", "truncated", "engine", "revision", "image_sha256")
    if (any(a[k] != b[k] for k in fields) or prob.keys() != {"id", "first_eos", "token_probs"}
            or b["id"] != prob["id"]):
        raise ValueError("Prediction, order or token counters changed")
    ps, eos = prob["token_probs"], prob["first_eos"]
    if (not isinstance(ps, list) or len(ps) != b["tokens"] or not ps
            or any(type(p) is not float or not 0. < p <= 1. for p in ps)
            or type(eos) is not float or not 0 <= eos <= ps[0]
            or (len(ps) == 1 and eos != ps[0])
            or (len(ps) > 1 and eos + ps[0] > 1.00001)):
        raise ValueError("Inconsistent probabilities or EOS")
    return dict(a, token_probs=ps, first_eos=eos)


def load_pair(original_dir, observed_dir, manifest, tag):
    model, adapter_hash = ARMS[tag]
    snapshot = bench.MODELS[model]
    options = dict(allow_adapter=bool(adapter_hash), adapter_parents=(model,))
    control, old = load_run(original_dir, manifest, **options)
    check_experiment(control, old, read_rows(original_dir / "batches.jsonl"))
    summary, new = load_run(observed_dir, anonymous(manifest), token_probe=True, **options)
    filename = observed_dir / "token_stats.jsonl"
    expected = dict(script=RUNNER, loader=UNTRIMMED, images=len(manifest), sha256=probe.digest(filename))
    if adapter_hash:
        expected["merge"] = probe.MERGE
    fixed = dict(gpu="NVIDIA L40S", gpu_uuid=control["gpu_uuid"], batch_size=8,
                 repo=snapshot.repo, revision=snapshot.revision, adapter_sha256=adapter_hash)
    before, after = (datetime.fromisoformat(x["timestamp"]) for x in (control, summary))
    if (probe.digest(probe.__file__) != RUNNER or probe.digest(bench.__file__) != UNTRIMMED
            or control["input_sha256"] not in INPUTS.values() or not UUID(control["gpu_uuid"]).int
            or before.tzinfo is None or after.tzinfo is None or before >= after
            or summary["token_probe"] != expected
            or any(run.get(k) != v for run in (summary, control) for k, v in fixed.items())):
        raise ValueError("Changed development input, GPU, runner, model or trace")
    for run in (control, summary):
        if not 0 < run["peak_allocated_mib"] <= run["peak_reserved_mib"] < math.inf:
            raise ValueError("Unexpected memory counters")
    return summary, [join(a, b, item) for a, b, item in zip(old, new, read_rows(filename), strict=True)]


def score(tag, kind, data, original, observed):
    from token_diagnostic import metrics
    rows = bench.load_records(data)
    if sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() != INPUTS[kind]:
        raise ValueError("Not the requested development set")
    info, pairs = load_pair(original, observed, rows, tag)
    runtime = ("tokens", "seconds", "images_per_second", "peak_allocated_mib", "peak_reserved_mib")
    return dict(tag=tag, runtime={k: info[k] for k in runtime}, counts=metrics(pairs, kind))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=ARMS)
    parser.add_argument("kind", choices=INPUTS)
    for key in ("data", "original", "observed"):
        parser.add_argument(key, type=Path)
    print(json.dumps(score(**vars(parser.parse_args())), indent=2, allow_nan=False))
