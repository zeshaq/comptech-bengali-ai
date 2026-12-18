"""Compare projection reuse with the original prefetch timing and exact training outcome."""
import argparse
import copy
from hashlib import sha256
import json
from pathlib import Path

from compare_inputs import load, same_weights
import projection_reuse as reuse

INPUT_AUDIT = "499edb24dc65c0b24cde71217d09ca98a2418c79d7f4d810e37f164d1e8651c9"


def compare(inputs, audit, reviewed, control, cached):
    before = (inputs / "inputs.json").read_bytes()
    raw = (audit / "audit.json").read_bytes()
    if sha256(before).hexdigest() != INPUT_AUDIT or sha256(raw).hexdigest() != reviewed:
        raise ValueError("Expected reviewed input and projection checks")
    cpu, plan = json.loads(before), json.loads(raw)
    config, a, weights = load(control, cpu, "prefetch")
    runner = reuse.digest(reuse.__file__)
    profile = dict(runner=runner, scripts=reuse.LEGACY, implementation=reuse.PADDLE,
                   gpu_uuid=config["gpu_uuid"], base_revision=config["base_revision"], order=reuse.ORDER)
    reuse.validate_audit(plan, profile)
    if (config["trainable"] != 2506752 or config["steps"] != 3874 or config["epochs"] != 2
            or not plan["training_hits"] or config["batch"] != 8 or config["seed"] != 1217
            or any(config["scripts"][k] != v for k, v in reuse.LEGACY.items() if k != "train_inputs.py")):
        raise ValueError("Wrong prefetch control")
    expected = copy.deepcopy(cpu)
    expected["prefetch"]["metadata"]["projections"] = dict(script=runner, audit=reviewed)
    candidate, b, updated = load(cached, expected, "prefetch")
    stats = dict(storage_bytes=plan["storage_bytes"], hits=plan["eligible_batches"],
                 training_hits=plan["training_hits"], reused_images=plan["eligible_images"],
                 live_calls=2 * reuse.CALLS - plan["eligible_batches"])
    if (candidate != config or b["input_timing"]["projections"] != stats
            or b["metrics"] != a["metrics"] or not same_weights(weights, updated, config)):
        raise ValueError("Inconsistent schedule, losses, training evidence or adapter bytes")

    def metrics(report):
        return {k: report[k] for k in ("seconds", "examples_per_second", "peak_allocated_mib", "peak_reserved_mib")}

    return dict(prefetch=metrics(a), reuse=metrics(b), projections=stats, exact_metrics_and_weights=True,
                speedup=a["seconds"] / b["seconds"], audit_seconds=plan["seconds"],
                with_audit_seconds=b["seconds"] + plan["seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "audit", "control", "cached"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--reviewed", required=True)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2, allow_nan=False))
