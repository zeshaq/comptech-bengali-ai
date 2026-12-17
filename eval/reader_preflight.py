"""Estimate the example Gateway budgets on the frozen Reader line layouts, without dispatch."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys
import tempfile

from reader_gateway import GATEWAY, LAB, REVISIONS, check, export

LINE_READER = "95ab266cddf4993e5901908e07efc4d68795dae4"
# Frozen benchmark hashes recorded independently by Reader in bench/line_pages/README.md.
MEASURED = {
    "hasanmdsadadul/PaddleOCR-VL-1.6-Bangla": "c5191c5c293a8323c729d7b110f6b43e722cb82d2562632755105e309b3f459b",
    "zeshaq/comptech-paddleocr-bangla": "6f0bb69100474e4a94b514498c1f8d07e368c89da96b40ed1980f3820d66ee83",
}


def bounds(values):
    return [min(values), max(values)]


def inputs():
    from bench.line_pages.check import check_page, pages
    from reader import layout, png

    images = {}
    for name, reference, raw in pages():
        count = check_page(name, reference, raw)
        page, pixels = layout.prepare_with_pixels(*png.decode(raw), reference["clockwise"])
        width, version = page["width"], page["copy_version"]
        bands = layout.line_bands(width, page["height"], pixels)
        check(count == len(bands), "Crop count mismatch")
        lines = {}
        for i, (top, bottom) in enumerate(bands):
            # Same length as reader.engine.read_lines' random hexadecimal prefix.
            crop_version = f"{version}-line-v1-{'0' * 32}-{i}"
            lines[f"{name}-{i}"] = (layout.line_png(width, pixels, top, bottom), crop_version, i)
        images[name] = {"page": {name: (page["image_base64"], version, None)}, "lines": lines}
    return images


def preflight(images, lab, issuer, application):
    from gateway.comptech.limits import estimate, limits_from_settings
    from reader import engine

    limits = limits_from_settings(issuer["default_limits"], issuer.get("application_limits", {}).get(application))
    cap = issuer["default_max_tokens"]
    identity = dict(zip(engine.IDENTITY, engine.CALLERS[lab], strict=True))
    request = dict(identity, call_id="a" * 32, correlation_id="b" * 32, model_policy="offline", sensitivity="synthetic")
    result = dict(vars(limits), default_max_tokens=cap)
    for mode in ("page", "lines"):
        sizes, reserves, totals, calls = [], [], [], []
        for group in images.values():
            page_tokens = 0
            for image, version, index in group[mode].values():
                body = engine.payload(dict(request, image_base64=image), version, line_index=index)
                size = len(body.encode("utf-8"))
                reserved, _ = estimate("chat", json.loads(body), size, cap)
                sizes.append(size)
                reserves.append(reserved)
                page_tokens += reserved
            totals.append(page_tokens)
            calls.append(len(group[mode]))
        result[mode] = dict(
            calls_per_page=bounds(calls), body_bytes=bounds(sizes), reserved_per_call=bounds(reserves),
            reserved_per_page_before_reports=bounds(totals),
            pages_over_rpm=sum(n > limits.requests_per_minute for n in calls),
            pages_over_tpm_before_reports=sum(n > limits.tokens_per_minute for n in totals),
            all_six_requests=sum(calls), all_six_reserved_before_reports=sum(totals))
    return result


def usage(path, images):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    check(digest in MEASURED.values(), "Expected a frozen Reader benchmark prediction file")
    model = next(repo for repo, expected in MEASURED.items() if expected == digest)
    rows = {row["id"]: row for row in map(json.loads, raw.splitlines())}
    result = {"model": model, "revision": REVISIONS[model]}
    for mode in ("page", "lines"):
        prompt_tokens = output_tokens = 0
        totals = []
        for group in images.values():
            total = 0
            for key, (image, _, _) in group[mode].items():
                row = rows.pop(key)
                check(row["engine"] == model and row["revision"] == REVISIONS[model]
                      and row["image_sha256"] == hashlib.sha256(base64.b64decode(image, validate=True)).hexdigest(),
                      "Mismatched input or revision")
                prompt_tokens += row["prompt_tokens"]
                output_tokens += row["tokens"]
                total += row["prompt_tokens"] + row["tokens"]
            totals.append(total)
        result[mode] = dict(input_tokens=prompt_tokens, output_tokens=output_tokens,
                            total=sum(totals), per_page=bounds(totals))
    check(not rows, "Unexpected predictions")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", type=Path, default=Path.home() / "comptech-document-reader")
    parser.add_argument("--gateway", type=Path, default=Path.home() / "comptech-ai-gateway")
    parser.add_argument("predictions", nargs="*", type=Path, help="Optional archived predictions.jsonl files")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as workspace:
        root = Path(workspace)
        export(args.reader, LINE_READER, root, "reader", "config/gateway-signin.dev.example.yaml", "bench/line_pages")
        export(args.gateway, GATEWAY, root, "gateway/comptech")
        for package in ("gateway", "bench"):
            (root / package / "__init__.py").touch()
        sys.path.insert(0, workspace)
        from gateway.comptech.signin import load_settings_file

        images = inputs()
        settings = load_settings_file(root / "config/gateway-signin.dev.example.yaml")
        example = {}
        for issuer in settings["issuers"]:
            application, = issuer["applications"]
            caller = issuer["label"] + "/" + application
            example[caller] = preflight(images, LAB[caller], issuer, application)
        print(json.dumps(dict(reader=LINE_READER, gateway=GATEWAY, example=example,
                              offline_ocr=[usage(path, images) for path in args.predictions]), indent=2))


if __name__ == "__main__":
    main()
