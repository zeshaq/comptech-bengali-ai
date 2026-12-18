"""Evaluate one ephemeral LoRA merge with the exact parent snapshot it was trained on."""
import argparse
from pathlib import Path
import sys

import adapter
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import bench_ocr as bench


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("lab", "input", "out", "adapter"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--model", choices=bench.MODELS, default="v1")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    args.limit = None
    bench.run(args, adapt=lambda model: adapter.merge(model, args.adapter, bench.MODELS[args.model].revision))


if __name__ == "__main__":
    main()
