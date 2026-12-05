#!/usr/bin/env python3
"""Score an OCR jsonl ({ref,hyp,...}) with gcer.py and write a .score.json."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
# also allow /scripts or sibling gcer
for p in (Path(__file__).resolve().parent, Path("/scripts"), Path("/eval/scripts")):
    if (p / "gcer.py").is_file():
        sys.path.insert(0, str(p))
        break
from gcer import evaluate
from collections import defaultdict

def main():
    src = Path(sys.argv[1])
    dest = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".score.json")
    recs = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    pairs = [(r["ref"], r.get("hyp") or "") for r in recs]
    overall = evaluate(pairs)
    slices = {}
    for keyfn, name in (
        (lambda r: r.get("kind"), "kind"),
        (lambda r: r.get("condition"), "condition"),
        (lambda r: r.get("font"), "font"),
        (lambda r: f"{r.get('kind')}_{r.get('condition')}", "kind_condition"),
    ):
        g = defaultdict(list)
        for r in recs:
            g[keyfn(r)].append((r["ref"], r.get("hyp") or ""))
        slices[name] = {k: evaluate(v) for k, v in g.items() if k and k != "None_None"}
    dest.write_text(json.dumps({"engine": recs[0].get("engine") if recs else src.stem,
                                "n": len(recs), "overall": overall, "slices": slices},
                               ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    o = overall
    print(f"{src} n={len(recs)} CER={o['CER_%']:.2f} GER={o['GER_%']:.2f} WER={o['WER_%']:.2f} conj={o['conjunct_recall_all_%']:.2f} by={o['conjunct_recall_%']}")

if __name__ == "__main__":
    main()
