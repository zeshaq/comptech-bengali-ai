"""Verify one frozen OCR study arm and emit only aggregate development results."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from uuid import UUID

import development
from bps_integrity import TRAIN_SHA as BPS
import field_contrast
from gcer import norm
from prepare import digest, records
from score_ocr_lines import UNTRIMMED, bench, check_experiment, load_run, measure

# Pin the actual training files, independent of the checkout used for scoring.
TRAINERS = {
    "paired10": "cf41059effa14d9a5f2a3dde94c7dc4e1674748d12c43afbe826879aeb9c0330",  # 71cd1bb
    "fields11": "a74bcf5e4ca090f0ce6074578cdb9a52417b73636b5562fcac4967e2a34450ad",  # 5237448
    "vision12": "3cab3d60aa636263e4302392e97f25d0fc302a87b1401185177aa569df6f4330",  # ce09eec
}
TEXT = "ecbb8a5b49bf1d3e00d69c3981740cc285c2b6eadaa4660770f243cf4d7c496b"
VISION = "7dbeb29802d3e68345a18f59c663e966a4a3106d125180be8ade765997867def"
SERIAL = "b01a49b8025212ba04de77cffecc7bea861d0fb5d5cb1244d11f0768f66a49db"
SERIAL_ORDER = "6b8862766271db8df1e5da1041c1bc492871d763cfae619e1c8bf82e7ef2d67e"
BN = {
    "small": "6e23883e82e5f4e10fbfb60e0d78ae85678045883ef734d8857af964084d91db",
    "full": "4187f02ad4109b586652f641eb7ce6301119130cf17c7138ab28b65c02b97619",
}
PAPER = "34cdc30fec99bed04f968ef9106d1b2196950ef09fbcc6b390032a8d6d2a1106"
FIELDS = "4fed1d934f7932f5045d57dd2cdad2431955d0d732f20bf076bfb57e2b341542"
CONTRAST = "5bebc480038a1d5eda78a09e0d7ba50b7fe58a9859c7cbaffcd624701c6cce1c"
SPLITS = {name: sha for sha, name in development.SPLITS.items()}
DEV = dict(bn=SPLITS["bn-verified"], bps=SPLITS["bps"], paper=SPLITS["paper"], print=SPLITS["print"])
RUNTIME = dict(gpu="NVIDIA L40S", torch="2.8.0+cu128", cuda="12.8", transformers="5.14.1")
MEMORY = ("peak_allocated_mib", "peak_reserved_mib")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_keys(pairs):
    item = dict(pairs)
    require(len(item) == len(pairs), "duplicate JSON key")
    return item


def expect(actual, expected):
    """Compare JSON fields strictly, including booleans versus numbers."""
    for key, value in expected.items():
        require(key in actual and type(actual[key]) is type(value) and actual[key] == value,
                f"missing or incorrect {key}")


def number(x, *, positive=True):
    return type(x) in (int, float) and math.isfinite(x) and (x > 0 if positive else x >= 0)


def device(info):
    expect(info, RUNTIME)
    uid = info["gpu_uuid"]
    require(isinstance(uid, str) and str(UUID(uid)) == uid and UUID(uid).int, "invalid GPU UUID")
    allocated, reserved = (info[key] for key in MEMORY)
    require(number(allocated) and number(reserved) and allocated <= reserved, "invalid peak memory")
    return sha256(uid.encode()).hexdigest()


def check_serial(report):
    """Only fields11/base/full used the serial instrumentation wrapper."""
    expect(report["input_pipeline"], dict(mode="serial", script_sha256=SERIAL,
                                           torch_threads=4, omp_threads="4", tokenizer_parallelism=None))
    timing = report["input_timing"]
    expect(timing, dict(order_sha256=SERIAL_ORDER))
    require(number(timing["process_peak_rss_kib"]), "invalid process memory")
    # Tensor payload and presentation counts were independently checked on CPU.
    for stage, images, batches, peak in (("train", 30984, 3874, 44153952), ("dev", 1992, 252, 40764128)):
        phase = timing["phases"][stage]
        expect(phase, dict(images=images, batches=batches, encoder_threads=4, peak_batch_bytes=peak))
        require(all(number(phase[k]) for k in ("encode_seconds", "wait_seconds")),
                "invalid serial timing")


def training_report(study, model, size, training, adapter_sha256):
    """Bind one independently measured adapter digest to its parent and final epoch."""
    require(model in ("base", "v1"), "unknown parent")
    if study == "stock":
        require(size == "stock" and training is None and adapter_sha256 is None,
                "stock requires size stock and no training or adapter")
        return None
    require(study in TRAINERS and size in BN and (study != "vision12" or model == "base"),
            "unknown study, size or parent combination")
    require(training is not None and isinstance(adapter_sha256, str)
            and re.fullmatch("[a-f0-9]{64}", adapter_sha256),
            "supply training.json and an independent adapter SHA-256")
    raw = Path(training).read_bytes()
    report = json.loads(raw, object_pairs_hook=unique_keys)
    parent = bench.MODELS[model]
    examples = {"small": 5105, "full": 15492}[size]
    fields, vision = study == "fields11", study == "vision12"
    fixed = dict(repository=parent.repo, base_revision=parent.revision, adapter_sha256=adapter_sha256,
                 seed=1217, epochs=2, batch=8, rank=16, lr=0.0002, examples=examples,
                 steps=2 * math.ceil(examples / 8), trainable=3096576 if vision else 2506752,
                 scripts={"train.py": TRAINERS[study], "adapter.py": VISION if vision else TEXT,
                          "bench_ocr.py": UNTRIMMED},
                 sources=[["bps", "train", BPS, "dev", DEV["bps"]],
                          ["bn", "rehearsal/train", BN[size], "rehearsal/val", DEV["bn"]],
                          ["paper", "paper/train", FIELDS if fields else PAPER, "paper/dev", DEV["paper"]]])
    if vision:
        fixed["vision_tail"] = True
    expect(report, fixed)
    gpu = device(report)
    optional = {"input_pipeline", "input_timing"}
    if optional.intersection(report):
        require(fields and model == "base" and size == "full" and optional <= report.keys(),
                "unexpected input instrumentation")
        check_serial(report)
    allowed = {*fixed, *RUNTIME, *optional, *MEMORY, "metrics", "gpu_uuid", "seconds", "examples_per_second"}
    require(set(report) <= allowed, "unexpected training metadata")
    require(number(report["seconds"]) and number(report["examples_per_second"])
            and math.isclose(report["examples_per_second"], examples * 2 / report["seconds"]),
            "inconsistent training duration")
    metrics = report["metrics"]
    require(isinstance(metrics, list) and len(metrics) == 2, "expected two completed epochs")
    for index, epoch in enumerate(metrics, 1):
        require(set(epoch) == {"epoch", "targets", "paper_targets", "train_nll", "dev_nll"},
                "unexpected epoch metrics")
        expect(epoch, dict(epoch=index, paper_targets=256 if fields else 512))
        targets = epoch["targets"]
        require(type(targets) is int and targets >= 2 * examples - epoch["paper_targets"]
                and targets == metrics[0]["targets"], "inconsistent supervised token counts")
        losses = epoch["dev_nll"]
        require(set(losses) == {"bps", "bn", "paper"}
                and all(number(x, positive=False) for x in (epoch["train_nll"], *losses.values())),
                "invalid training or development losses")
    return dict(**fixed, gpu_uuid_sha256=gpu, metrics=metrics, report_sha256=sha256(raw).hexdigest(),
                serial="input_pipeline" in report,
                **{name: report[name] for name in (*MEMORY, "seconds", "examples_per_second")})


def manifest(path, expected):
    path = Path(path)
    if path.is_dir():
        path = path / "manifest.jsonl"
    require(digest(path) == expected, "incorrect reference manifest or split")
    return list(records(path))


def wording_pools(paths, validation):
    result = {}
    for size, expected in BN.items():
        path = Path(paths[size])
        folder = path if path.is_dir() else path.parent
        require((path.is_dir() or path.name == "manifest.jsonl")
                and digest(folder / "manifest.jsonl") == expected, "incorrect BN wording pool")
        result[size] = development.shared_references(folder, validation)
    require(result["small"] <= result["full"], "BN pools are not nested")
    return result


def bn_counts(rows, pools):
    """Use the same full-pool definition for all parents, including the small runs."""
    small, full = pools["small"], pools["full"]
    result = development.handwriting(rows, full)
    groups = {}
    for name, known in (("small_shared", small), ("full_only", full - small)):
        groups[name] = development.handwriting([r for r in rows if norm(r["ref"]) in known], None)
    groups["neither"] = result["wording"]["other"]
    require([g["lines"] for g in groups.values()] == [23, 31, 445], "unexpected BN wording counts")
    return dict(result, wording_source=BN["full"], wording_by_pool=groups)


def matched_fields():
    cases = field_contrast.build()
    manifest = [item for item, _, _ in cases]
    serialized = "".join(json.dumps(item) + "\n" for item in manifest)
    require(sha256(serialized.encode()).hexdigest() == CONTRAST, "changed contrast render")
    return manifest, [label for _, _, label in cases]


def inference(folder, items, model, adapter):
    """Recheck the ordered image and label join, complete batches and runtime."""
    folder = Path(folder)
    # The common scorer validates content and order. Refuse ambiguous JSON before parsing there.
    for file in ("summary.json", "predictions.jsonl", "batches.jsonl"):
        data = (folder / file).read_bytes()
        for record in ([data] if file == "summary.json" else data.splitlines()):
            json.loads(record, object_pairs_hook=unique_keys)
    summary, rows = load_run(folder, items, allow_adapter=adapter is not None,
                             adapter_parents=(model,))
    parent = bench.MODELS[model]
    expect(summary, dict(repo=parent.repo, revision=parent.revision, batch_size=8))
    require(summary.get("adapter_sha256") == adapter, "wrong or missing adapter in inference")
    check_experiment(summary, rows, list(records(folder / "batches.jsonl")))
    outputs = {"engine", "revision", "raw_hyp", "hyp", "tokens", "prompt_tokens", "truncated"}
    require(all(row.keys() == ref.keys() | outputs for row, ref in zip(rows, items, strict=True)),
            "unexpected prediction fields")
    require(number(summary["load_seconds"]) and number(summary["warmup"]["generate_seconds"])
            and number(summary["warmup"]["seconds"])
            and summary["warmup"]["generate_seconds"] <= summary["warmup"]["seconds"],
            "invalid inference timings")
    timing = {k: summary[k] for k in (*MEMORY, "seconds", "images_per_second", "tokens", "input_sha256")}
    return dict(timing, gpu_uuid_sha256=device(summary),
                predictions_sha256=digest(folder / "predictions.jsonl")), rows


def verify(study, model, size, runs, manifests, *, training=None, adapter_sha256=None):
    train = training_report(study, model, size, training, adapter_sha256)
    require(set(runs) == {*DEV, "contrast"} and set(manifests) == {*DEV, *BN},
            "expected five runs, four development manifests and two BN wording pools")
    references = {name: manifest(manifests[name], sha) for name, sha in DEV.items()}
    pools = wording_pools(manifests, references["bn"])
    references["contrast"], labels = matched_fields()
    report = dict(study=study, model=model, size=size, parent=bench.MODELS[model].revision,
                  training=train, runtime=RUNTIME, bn_pools=BN, manifests=dict(DEV, contrast=CONTRAST),
                  inference=dict(script_sha256=UNTRIMMED, prompt=bench.PROMPT, seed=bench.SEED,
                                 batch_size=8, decode=bench.DECODE, dtype="torch.bfloat16"))
    expected_gpu = train["gpu_uuid_sha256"] if train else None
    for name, items in references.items():
        timing, rows = inference(runs[name], items, model, adapter_sha256)
        expected_gpu = expected_gpu or timing["gpu_uuid_sha256"]
        # The original printed stock control ran the separate contrast probe on another L40S.
        if (study, model, name) != ("stock", "base", "contrast"):
            require(timing["gpu_uuid_sha256"] == expected_gpu, "different GPU within study arm")
        if name == "contrast":
            counts = field_contrast.compare(labels, rows)
        elif name == "bn":
            counts = bn_counts(rows, pools)
        elif name == "bps":
            counts = development.handwriting(rows, None)
        else:
            counts = Counter()
            for row in rows:
                counts.update(measure(row))
        report[name] = dict(counts, **timing)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--study", choices=["stock", *TRAINERS], required=True)
    parser.add_argument("--model", choices=["base", "v1"], required=True)
    parser.add_argument("--size", choices=["stock", *BN], default="stock")
    parser.add_argument("--training", type=Path, help="completed training.json")
    parser.add_argument("--adapter-sha256", help="from the separately hashed adapter file")
    for size in BN:
        parser.add_argument("--bn-" + size, type=Path, required=True, metavar="TRAIN_MANIFEST")
    for name in DEV:
        parser.add_argument("--" + name, nargs=2, type=Path, required=True, metavar=("MANIFEST", "RUN"))
    parser.add_argument("--contrast", type=Path, required=True, metavar="RUN")
    args = parser.parse_args()
    inputs = {key: getattr(args, key)[0] for key in DEV}
    inputs.update(small=args.bn_small, full=args.bn_full)
    runs = {key: getattr(args, key)[1] for key in DEV}
    runs["contrast"] = args.contrast
    try:
        result = verify(args.study, args.model, args.size, runs, inputs,
                        training=args.training, adapter_sha256=args.adapter_sha256)
        print(json.dumps(result, allow_nan=False, sort_keys=True))
    except (KeyError, TypeError, ValueError, OSError, AttributeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
