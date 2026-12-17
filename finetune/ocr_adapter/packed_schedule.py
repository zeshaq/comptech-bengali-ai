"""Identity and row order for a separate two-epoch, intact-batch experiment."""
from hashlib import sha256
import json
import math
from pathlib import Path
import re

RECIPE = "fields11-packed-v1"
ARCHIVE = "ea07a6c9c95d87aba0295e7bfb4365861484e347"
PARENT = "1429249a4aff1455812af052e58701cf2462684c"
SOURCES = "af9438e4b4a955520326e0bdf362fed6f52b4f29d9a67cdaa0fdb26e78c560c3"
ORIGINAL_ORDER = "6b8862766271db8df1e5da1041c1bc492871d763cfae619e1c8bf82e7ef2d67e"
PERMUTATION = "a3f9a249353e601418271e3df37f7907cee91c9b54aa8fa808f359a6ccebeb9a"
ROOT = "finetune/ocr_adapter/"


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def verified(path, expected):
    require(path.is_file() and not path.is_symlink(), "Expected regular file")
    raw = path.read_bytes()
    require(digest(raw) == expected, "Incorrect file digest")
    return raw


def identity():
    return dict(recipe=RECIPE, helper_sha256=digest(Path(__file__).read_bytes()), permutation_sha256=PERMUTATION)


def shuffle(rows, rng, epoch):
    """Use the original epoch one, then permute 1,936 whole batches before the four-row tail."""
    require(len(rows) == 15492 and epoch in (0, 1), "Wrong packed schedule")
    if epoch == 0:
        rng.shuffle(rows)
        return
    indices = list(range(1936))
    rng.shuffle(indices)
    indices.append(1936)
    require(digest(canonical(indices)) == PERMUTATION, "Changed batch permutation or RNG state")
    rows[:] = [row for i in indices for row in rows[8 * i:8 * i + 8]]


def check_inputs(report, bundle_sha, files):
    """Bind the two CPU paths to the generated trainer and the new, independently reviewed order."""
    require(report["cpu_bundle"] == bundle_sha and report["recipe"] == identity()
            and type(report["seconds"]) in (int, float) and 0 < report["seconds"] < math.inf
            and report["trainer_sha256"] == files[ROOT + "train.py"]
            and report["base_revision"] == PARENT and digest(canonical(report["sources"])) == SOURCES
            and (report["torch"], report["transformers"]) == ("2.8.0+cu128", "5.14.1"),
            "Unexpected CPU bundle, training source, data or runtime")
    a, b = report["serial"], report["prefetch"]
    for key in ("tensors_sha256", "order_sha256"):
        require(re.fullmatch("[0-9a-f]{64}", a[key]) and a[key] == b[key], "CPU replay mismatch")
    require(a["order_sha256"] != ORIGINAL_ORDER, "Refuse historical shuffle")
    for mode, result in (("serial", a), ("prefetch", b)):
        meta = result["metadata"]
        require(meta["mode"] == mode and meta["recipe"] == identity()
                and meta["script_sha256"] == files[ROOT + "train_inputs.py"]
                and meta["omp_threads"] == "4" and meta["torch_threads"] == 4,
                "Unexpected CPU pipeline")
        for phase, n, batches in (("train", 30984, 3874), ("dev", 1992, 252)):
            part = result["phases"][phase]
            require(part["images"] == n and part["batches"] == batches
                    and part["peak_batch_bytes"] > 0 and part["encoder_threads"] > 0,
                    "Incomplete CPU traversal")
    require(dict(a["metadata"], mode="prefetch") == b["metadata"], "Mismatched CPU settings")
    return b["order_sha256"]
