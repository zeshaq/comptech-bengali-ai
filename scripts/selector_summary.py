"""Project the Selector 01 receipts into an identifier-free dashboard snapshot."""
import argparse
import json
from pathlib import Path

FIELDS = ("pages", "crops", "words", "numbers", "words_read", "numbers_read",
          "extra_words", "extra_numbers", "numbers_sound", "changes", "conflicts",
          "calls", "referrals")
MODES = {"primary": "Muse only", "always": "Always call both", "selective": "Selective fallback"}


def project(replay, folder):
    ratings = json.loads(replay.read_text())
    ocr = {mode: {k: ratings[mode][k] for k in FIELDS} for mode in MODES}
    cpu = []
    for n, split in ((1, [2459]), (16, [1536, 923]), (32, [1536, 923])):
        r = json.loads((folder/f"{n}.json").read_text())
        parts = r["shards"]
        if (r["workload"] != "real118-lines" or r["items"] != 2459 or r["workers"] != n
                or r["stop"] is not None or r["parity"] is not True
                or [p["completed"] for p in parts] != split
                or sum(p["workers"] for p in parts) != n):
            raise ValueError("Incomplete CPU run")
        cpu.append(dict(workers=n, parity=r["parity"], rate=round(r["items_per_second"], 2),
                        p95=round(1000 * max(p["p95_seconds"] for p in parts), 2),
                        wait=round(100 * max(p["io_wait_fraction"] for p in parts), 4),
                        rss=round(max(p["peak_worker_rss_bytes"] for p in parts)/1048576, 2)))
    return dict(schema=1, study="selector-01", date="2026-12-26", cpu=cpu, ocr=ocr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(project(args.replay, args.folder), indent=2, allow_nan=False))
