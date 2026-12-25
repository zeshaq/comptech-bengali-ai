"""Build the local inventory or the reviewed research dashboard.

Use --results for the pinned Selector 01 and CPU measurements.

Run python3 -B scripts/lab_dashboard.py --demo inventory.html or omit
--demo and pipe one synthetic JSON object matching demo() on stdin.
Use the receipt date (YYYY-MM-DD). Omitted group counters mean zero as
in document_catalogue.build. Never pass a ledger or a private receipt.
"""
import argparse
import hashlib
from datetime import date
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


FAMILIES = {
    "BangladeshGazette2026": "Bangladesh Gazette",
    "books": "Books",
    "handwriting": "Handwriting",
    "personal": "Personal scans",
    "top-level": "Top-level PDFs",
}
TOTALS = {"collections", "pdfs", "distinct", "extra_copies", "duplicate_groups", "pages"}
COUNTERS = {"files", "pages", "held_out", "failed"}
STALE_AFTER_DAYS = 7


def demo():
    return dict(schema=1, date="2026-12-20", collections=6, pdfs=40, pages=432,
                distinct=37, extra_copies=3, duplicate_groups=2, groups={
                    "BangladeshGazette2026": dict(files=16, pages=120),
                    "books": dict(files=12, pages=264, held_out=2),
                    "handwriting": dict(files=6, pages=36, failed=1),
                    "personal": dict(files=2, held_out=2),
                    "top-level": dict(files=4, pages=12),
                })


def check_counts(values):
    if any(type(n) is not int or n < 0 for n in values):
        raise ValueError("Expected nonnegative integer counts")


def validate(data, today):
    if type(data) is not dict or data.keys() != TOTALS | {"schema", "date", "groups"}:
        raise ValueError("Invalid snapshot fields")
    if type(data["schema"]) is not int or data["schema"] != 1:
        raise ValueError("Unsupported schema")
    stamp = data["date"]
    if type(stamp) is not str or len(stamp) != 10:
        raise ValueError("Expected a receipt date")
    received = date.fromisoformat(stamp)
    if received.isoformat() != stamp or received > today:
        raise ValueError("Invalid receipt date")

    check_counts(data[k] for k in TOTALS)
    groups = data["groups"]
    if type(groups) is not dict or not groups or not groups.keys() <= FAMILIES.keys():
        raise ValueError("Invalid source families")
    files = pages = held = failed = 0
    for group in groups.values():
        if type(group) is not dict or "files" not in group or not group.keys() <= COUNTERS:
            raise ValueError("Invalid family fields")
        check_counts(group.values())
        reserved = group.get("held_out", 0)
        errors = group.get("failed", 0)
        inspected = group["files"] - reserved - errors
        counted = group.get("pages", 0)
        if inspected < 0 or counted < inspected or (not inspected and counted):
            raise ValueError("Inconsistent file coverage or page count")
        files += group["files"]
        pages += counted
        held += reserved
        failed += errors
    if (files, pages) != (data["pdfs"], data["pages"]):
        raise ValueError("Family totals disagree with snapshot")
    distinct, extra, duplicates = (data[k] for k in ("distinct", "extra_copies", "duplicate_groups"))
    if (distinct + extra != files or bool(distinct) != bool(files)
            or bool(extra) != bool(duplicates) or duplicates > min(distinct, extra)):
        raise ValueError("Inconsistent duplicate counts")
    return (today - received).days, held, failed


STYLE = """
* {box-sizing:border-box}
body {margin:0;background:#f3f5f1;color:#152f32;font:1rem/1.55 system-ui,sans-serif;
      font-variant-numeric:tabular-nums}
main {max-width:1100px;margin:auto;padding:clamp(16px,4vw,48px)}
header {background:#10383c;color:white;border-radius:20px;padding:clamp(20px,4vw,40px)}
.brand {letter-spacing:.14em;text-transform:uppercase;font-size:.8rem;font-weight:700;color:#93e1cb}
h1 {font-size:clamp(2rem,5vw,3.4rem);line-height:1.1;letter-spacing:-.045em;margin:24px 0 12px}
h2 {font-size:1.3rem;margin:0 0 12px}
p {margin:8px 0}
header p {color:#dcf0eb}
.cards {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,205px),1fr));gap:12px;margin:20px 0}
article,section {background:white;border:1px solid #d6dfda;border-radius:16px;padding:20px}
article {color:#476064}
strong {display:block;font-size:2rem;color:#0b5953;overflow-wrap:anywhere}
small {display:block;font-size:.88rem}
mark {display:inline-block;background:#cff4e6;color:#104e40;padding:3px 12px;border-radius:20px;font-weight:650}
.warn {background:#ffedc3;color:#764100}
.scroll {overflow:auto}
table {border-collapse:collapse;width:100%;white-space:nowrap;text-align:right}
td,th {padding:12px;border-bottom:1px solid #dee6e2}
th:first-child {text-align:left}
thead {background:#edf4f1;color:#385757;font-size:.87rem}
meter {display:block;width:100%;accent-color:#087565}
footer {padding:18px 4px;color:#476064;font-size:.9rem}
"""


def render(data, today):
    age, held, failed = validate(data, today)
    freshness = '<mark class="warn">Stale</mark>' if age > STALE_AFTER_DAYS else "<mark>Current</mark>"
    total = data["pdfs"]
    coverage = total - held - failed
    rows = []
    for key, name in FAMILIES.items():
        if key not in data["groups"]:
            continue
        group = data["groups"][key]
        files = group["files"]
        reserved = group.get("held_out", 0)
        errors = group.get("failed", 0)
        known = files - reserved - errors
        pages = f'{group["pages"]:,}' if known else "Unknown"
        rows.append(f"""<tr><th scope="row">{name}
        <meter aria-label="Share of PDFs" min="0" max="{total or 1}" value="{files}"></meter></th>
        <td>{files:,}</td><td>{known:,}</td><td>{pages}</td>
        <td>{reserved:,}</td><td>{errors:,}</td><td><mark class="warn">Pending</mark></td></tr>""")
    counted = f'{data["pages"]:,}' if coverage else "Unknown"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Inventory · Bengali AI Lab</title><style>{STYLE}</style></head>
<body><main><header>
<div class="brand">Bengali AI Lab &nbsp; / &nbsp; DATA-01</div>
<h1>Document inventory</h1>
<p>Synthetic fixture · Read-only · Schema 1</p>
<p>{freshness} Last validated snapshot · <time>{data['date']}</time> · {age} day{'s' if age != 1 else ''} old</p>
</header>
<div class="cards">
<article>PDF files<strong>{total:,}</strong><small>{data['collections']:,} collections in catalogue</small></article>
<article>Distinct files<strong>{data['distinct']:,}</strong><small>{data['extra_copies']:,} extra copies · Duplicate groups {data['duplicate_groups']:,}</small></article>
<article>Counted pages<strong>{counted}</strong><small>{coverage:,} of {total:,} PDFs inspected</small></article>
<article>Usable pages<strong>Unknown</strong><small>Rights and overlap review pending</small></article>
</div>
<section><h2>PDF source families</h2>
<div class="scroll" tabindex="0" role="region" aria-label="Inventory by family">
<table aria-label="PDF inventory"><thead><tr><th>Family</th><th>PDFs</th><th>Inspected</th>
<th>Counted pages</th><th>Held out</th><th>Unreadable</th><th>Review</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<p><b>Excluded from page counts</b> · {held:,} held out · {failed:,} unreadable</p>
<p>Bars show each family’s share of all PDFs. Page counts cover inspected files only.</p>
<p>Rights · Unknown &nbsp; / &nbsp; Split · Unknown &nbsp; / &nbsp; Pending review count · Unknown</p>
<small>Review is pending by default. This snapshot grants no training clearance.</small></section>
<footer>Generated {today.isoformat()} · Freshness at generation · Refresh after {STALE_AFTER_DAYS} days</footer>
</main></body></html>
"""


# Only render the reviewed aggregate. The narrative is specific to this experiment.
REVIEWED = "68638403f52e41a7ec11b510953f080745db75deacb2f5e9cd47c0163222d8c6"


def reviewed_snapshot():
    source = Path(__file__).resolve().parents[1] / "results/SELECTOR-01.md"
    raw = source.read_text(encoding="utf-8").partition("```json\n")[2].partition("\n```")[0]
    return json.loads(raw, object_pairs_hook=unique_fields)


def research(data, today):
    if hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest() != REVIEWED:
        raise ValueError("Unreviewed results")
    ocr, cpu = data["ocr"], data["cpu"]
    primary, selective = ocr["primary"], ocr["selective"]
    delta = selective["extra_words"] - primary["extra_words"]
    calls = selective["calls"] - primary["calls"]
    controls = []
    for key, name in (("primary", "Muse only"), ("always", "Always call both"),
                      ("selective", "Selective fallback")):
        row = ocr[key]
        values = "".join(f"<td>{row[k]:,}</td>" for k in (
            "words_read", "extra_words", "numbers_read", "extra_numbers", "calls",
            "changes", "referrals", "conflicts"))
        controls.append(f'<tr><th scope="row">{name}</th>{values}</tr>')
    peak = cpu[-1]["rate"]
    chart = []
    for r in cpu:
        chart.append(f"""<tr><th scope="row">{r['workers']}</th>
        <td><meter aria-label="Crops per second" min="0" max="{peak}" value="{r['rate']}"></meter></td>
        <td>{r['rate']:,.2f}</td><td>{r['rate']/cpu[0]['rate']:.1f}×</td>
        <td>{r['p95']:.2f} ms</td><td>{r['rss']:.2f} MiB</td><td>{r['wait']:.3f}%</td>
        <td><mark>Exact</mark></td></tr>""")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>OCR research · Bengali AI Lab</title><style>{STYLE}
section {{margin-top:16px}} tbody tr:last-child {{background:#edf8f4}}
td meter {{width:clamp(80px,14vw,175px)}} .loss strong {{color:#a24422}}
section p {{color:#425d60}} details {{margin-top:14px}} summary {{cursor:pointer;font-weight:650}}
</style></head><body><main>
<header><div class="brand">Bengali AI Lab &nbsp; / &nbsp; Selector 01 &nbsp; · &nbsp; {data['date']}</div>
<h1>Hybrid OCR results</h1>
<p><mark class="warn">Keep offline</mark> &nbsp; Fallback added words without increasing exact matches.</p>
<p>Development replay · 6 books · 91 pages · 2,459 line crops</p></header>
<div class="cards">
<article>Exact words<strong>{selective['words_read']/selective['words']:.2%}</strong>
<small>{selective['words_read']:,} of {selective['words']:,} · Same as Muse</small></article>
<article class="loss">Extra words vs Muse<strong>{delta:+}</strong>
<small>{selective['changes']} crop readings changed</small></article>
<article>Additional calls<strong>{calls}</strong><small>Simulated · {selective['referrals']} crops flagged</small></article>
<article>CPU preparation<strong>{peak:,.0f}</strong><small>Line crops/s · 32 workers</small></article></div>
<section><h2>Reader comparison</h2>
<p>All three strategies matched 228 of 298 numbers. Only 29 of 91 pages had every number correct and none added.</p>
<div class="scroll" tabindex="0" role="region" aria-label="Reader metrics"><table>
<thead><tr><th>Strategy</th><th>Words hit</th><th>Extra</th><th>Numbers hit</th><th>Extra</th>
<th>Calls</th><th>Changed</th><th>Review</th><th>Number conflicts</th></tr></thead>
<tbody>{"".join(controls)}</tbody></table></div>
<details><summary>How to interpret these counts</summary>
<p>Calls replay stored readings. Review and conflict counts cover only flags raised by the selector.
Muse alone performs no cross-check. The selective rule asks syllable-27 for at most one in five crops
per page and retains the primary reading on numeric disagreement.</p>
<p>An earlier reference-assisted choice gained 237 words on these same books.
This run made decisions without the answer key. New sources are needed to test generalization.</p></details></section>
<section><h2>CPU preparation on real scans</h2>
<p>32 workers processed {peak/cpu[0]['rate']:.1f}× as many crops per second as the serial control.
All 2,459 outputs matched in order.</p>
<div class="scroll" tabindex="0" role="region" aria-label="CPU results"><table>
<thead><tr><th>Workers</th><th>Throughput</th><th>Crops/s</th><th>Speedup</th>
<th>p95</th><th>Peak RSS</th><th>I/O wait</th><th>Parity</th></tr></thead>
<tbody>{"".join(chart)}</tbody></table></div>
<small>Read, verify, decode, threshold and measure ink. OCR inference and transfers excluded.
Largest host p95 and single-process RSS shown. Single run per size, subject to host clock uncertainty.</small></section>
<footer>Generated {today.isoformat()} · Offline snapshot · No live model or routing changes</footer>
</main></body></html>"""


def unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Repeated field")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--results", action="store_true", help="Show reviewed OCR and CPU results")
    mode.add_argument("--demo", action="store_true", help="Use the built-in synthetic example")
    parser.add_argument("output", type=Path, help="Local .html destination")
    args = parser.parse_args(argv)
    if args.output.suffix.lower() != ".html":
        parser.error("Expected an .html destination")
    try:
        if args.results:
            page = research(reviewed_snapshot(), date.today())
        else:
            data = demo() if args.demo else json.load(sys.stdin, object_pairs_hook=unique_fields)
            page = render(data, date.today())
        with TemporaryDirectory(dir=args.output.parent) as folder:
            temp = Path(folder) / "inventory.html"
            temp.write_text(page, encoding="utf-8")
            temp.replace(args.output)
    except (ValueError, OSError, RecursionError):
        print("Import failed. Check the snapshot and output destination. "
              "Any previous dashboard is unchanged.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
