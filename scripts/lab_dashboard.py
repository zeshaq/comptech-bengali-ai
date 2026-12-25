"""Build a local LAB-01 page from a synthetic DATA-01 projection.

Run python3 -B scripts/lab_dashboard.py --demo inventory.html or omit
--demo and pipe one synthetic JSON object matching demo() on stdin.
Use the receipt date (YYYY-MM-DD). Omitted group counters mean zero as
in document_catalogue.build. Never pass a ledger or a private receipt.
"""
import argparse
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


def unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Repeated field")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Use the built-in synthetic example")
    parser.add_argument("output", type=Path, help="Local .html destination")
    args = parser.parse_args(argv)
    if args.output.suffix.lower() != ".html":
        parser.error("Expected an .html destination")
    try:
        data = demo() if args.demo else json.load(sys.stdin, object_pairs_hook=unique_fields)
        page = render(data, date.today())
        with TemporaryDirectory(dir=args.output.parent) as folder:
            temp = Path(folder) / "inventory.html"
            temp.write_text(page, encoding="utf-8")
            temp.replace(args.output)
    except (ValueError, OSError, RecursionError):
        print("Import failed. Check the synthetic snapshot and output destination. "
              "Any previous dashboard is unchanged.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
