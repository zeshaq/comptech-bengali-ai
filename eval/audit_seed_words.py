#!/usr/bin/env python3
"""Recompute conjunct classes and write a native-speaker proof-read list.

Usage: python3 audit_seed_words.py  # writes suspect_seed_words.md and prints a summary
"""
from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[1]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
import csv, sys
from pathlib import Path
from collections import Counter
sys.path.insert(0, str(Path(__file__).parent))
from gcer import seg, conj_class, norm

ROOT = Path(__file__).parent
TSV = ROOT / "conjunct_seed_words.tsv"
OUT = ROOT / "suspect_seed_words.md"

# Manual review notes (not automatic errors). Keep conservative: flag, don't "correct".
NOTES = {
    "সাল্লাল্লাহু": "Fragment of the ṣalawāt (usually সাল্লাল্লাহু আলাইহি ওয়াসাল্লাম). Spelling of this piece is standard; confirm you want the fragment alone.",
    "রাদিয়াল্লাহু": "Fragment of রাদিয়াল্লাহু আনহু / আনহা. Some BD religious publishers write রাদ্বিয়াল্লাহু (with নুক্তা). Confirm preferred form.",
    "ইনশাআল্লাহ": "Common packed form; alternatives ইনশা'আল্লাহ, ইন শাআল্লাহ, ইনশা আল্লাহ. Confirm.",
    "আলহামদুলিল্লাহ": "Packed form; also আলহামদু লিল্লাহ / আল হামদুলিল্লাহ.",
    "সুবহানাল্লাহ": "Packed form; also সুবহানাল্লাহ with different vowelisation (সুবহা-নাল্লাহ).",
    "মুহাম্মাদ": "Shadda-style (ম্মা). In Bangla the more common everyday spelling is মুহাম্মদ (one ম্). Both are used; confirm.",
    "ক্বিয়ামত": "নুক্তা on ক (qāf). Everyday Bangla is often কিয়ামত without নুক্তা. Good stress item if intentional.",
    "তাক্বওয়া": "নুক্তা on ক. Alternative তাকওয়া. Good stress item if intentional.",
    "কুরআন": "Also কোরআন / কুরআন শরীফ. No conjunct; included as a religious-loan control.",
    "হাদীস": "Also হাদিস (short ই). Confirm long-ী form.",
    "নামাজ": "Also নামায (য) in more Persianising/formal BD usage. নামাজ is very common.",
    "রমজান": "Also রমযান. রমজান is very common in BD.",
    "অ্যাকাউন্ট পেয়ী": "Cheque 'A/C Payee'. পেয়ী looks slightly unusual (পেয়ী vs পেয়ি / পেয়ী). Confirm against a real BD cheque wording (often 'এ/সি পেয়ী' or English 'A/C PAYEE').",
    "পাঁচ হাজার সাতশত টাকা মাত্র": "সাতশত is formal/Sanskritising; spoken/cheque style is often সাতশো. Confirm.",
    "জনাব, যথাবিহিত সম্মানপূর্বক বিনীত নিবেদন এই যে": "Classic letter opening. যথাবিহিত is correct (not যথাবিহীত). Some templates write সম্মান প্রদর্শনপূর্বক. Confirm this exact boilerplate.",
    "ধন্যবাদান্তে": "Common close. Occasionally written ধন্যবাদান্তে / with a comma. Looks fine; quick confirm.",
    "মুর্শিদ": "Also মুর্শীদ (long ী) in some spellings.",
}

def classes_of(text: str):
    seen = []
    for c in seg(norm(text)):
        k = conj_class(c)
        if k:
            seen.append((c, k))
    return seen

def main():
    rows = list(csv.DictReader(open(TSV, encoding="utf-8"), delimiter="\t"))
    # header keys may include the long name
    key_text = "text"
    key_bucket = "bucket"
    key_auto = [k for k in rows[0].keys() if k != "text" and k != "bucket"][0]
    mismatches = []
    flagged = []
    counts = Counter()
    n_items = 0
    for r in rows:
        text = r[key_text]
        bucket = r[key_bucket]
        auto = (r.get(key_auto) or "").strip()
        found = classes_of(text)
        n_items += 1
        for _, k in found:
            counts[k] += 1
        computed = "|".join(k for _, k in found)
        if computed != auto:
            mismatches.append((bucket, text, auto, computed, found))
        if text in NOTES:
            flagged.append((bucket, text, NOTES[text], computed))
    # also flag empty-class religious items already in NOTES
    md = []
    md.append("# Seed-word proof-read list (please review)")
    md.append("")
    md.append("Generated from `conjunct_seed_words.tsv` plus a conservative native-speaker pass.")
    md.append("Nothing here has been silently “corrected”. The test set still uses the original text.")
    md.append("")
    md.append(f"- Items: **{n_items}**")
    md.append(f"- Conjunct occurrences by class (recomputed with `gcer.conj_class`): " + ", ".join(f"{k}={counts[k]}" for k in ("reph","ya-phala","ra-phala","other-2c","3+consonant")))
    md.append(f"- Auto-label mismatches vs TSV: **{len(mismatches)}**")
    md.append(f"- Spelling / convention flags: **{len(flagged)}**")
    md.append("")
    md.append("## Auto-class mismatches")
    md.append("")
    if not mismatches:
        md.append("None. Every TSV `auto_conjunct_classes` cell matches `gcer.conj_class` (including empty cells on words with no conjunct).")
    else:
        md.append("| bucket | text | TSV label | computed | clusters |")
        md.append("|---|---|---|---|---|")
        for bucket, text, auto, computed, found in mismatches:
            cl = ", ".join(f"{c}={k}" for c,k in found) or "(none)"
            md.append(f"| {bucket} | {text} | {auto or '∅'} | {computed or '∅'} | {cl} |")
    md.append("")
    md.append("## Flags for a native-speaker pass")
    md.append("")
    md.append("These are not necessarily errors. Most are religious-loan spelling variants, cheque/letter boilerplate, or incomplete Arabic formulas.")
    md.append("")
    md.append("| bucket | text | why to check | computed classes |")
    md.append("|---|---|---|---|")
    for bucket, text, note, computed in flagged:
        md.append(f"| {bucket} | {text} | {note} | {computed or '∅'} |")
    md.append("")
    md.append("## Looks fine (no flag)")
    md.append("")
    md.append("All remaining seed items (the conjunct buckets, most NID/letter/cheque lines, and unflagged religious words such as আল্লাহ, জান্নাত) looked orthographically standard in this pass.")
    OUT.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(OUT)
    print(f"items={n_items} mismatches={len(mismatches)} flags={len(flagged)} counts={dict(counts)}")

if __name__ == "__main__":
    main()
