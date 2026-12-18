"""In-process study 103. Report only aggregate preflight, parser and field evidence results.

Run with python -IB in the pinned study 99 drill interpreter. The trial's
closed approved() entry point remains untouched. No socket, service,
sign-in, real token use, model execution or on-disk request/response logs.
"""
import argparse
from base64 import b64decode, b64encode
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
import secrets
from statistics import median
import sys
from time import monotonic
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parent
PLAN = "d66a69ad5da897e2c23ab4fac227063cd8ed55cce560caafe47fce965a84e00c"
PRIOR = "8d3b38b5abd23e758b4dbd2c9266ab9523db64eb6f9bbe44781eca46d1b51130"
RECEIPT = "a3cce23360e916b1ceb548f7b8588b18f947ac19afc881a19c8db2cc6971e542"
SOURCE = "d5702134c5e2a03c37041158438eb6da668b94872e7565346c23ec64ecdf57db"
RECORDS = "7165f8124e87bc966eb8d4757b59d1d3ddb28a219fdeecc8cbcec4df70b2c581"
SCORE = "ba647ecfb5ac1fec96263249c17419da95bc004bfea1d3c19340477e5caa307a"
BANDS = 8
CAP = 2048
POLICIES = dict(sample=3, development=10)
MINUTE, DAY = 80000, 240000
USAGE = ("prompt_tokens","completion_tokens","total_tokens")


def pinned(name, pin):
    path = ROOT/name
    if path.is_symlink() or sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError("Different protocol or dependency")


pinned("reader_role99.py", PRIOR)
if __package__:
    from . import reader_role99 as prior, reader_fields92_metrics as fields
else:
    if sys.flags.isolated:
        sys.path.insert(0, str(ROOT))
    import reader_role99 as prior
    import reader_fields92_metrics as fields


check, same, encode, digest = prior.check, prior.same, prior.encode, prior.digest
transport, extraction, audit = prior.transport, prior.extraction, fields.audit


def identity():
    pinned("READER-BUDGET103.md", PLAN)
    pinned("reader_role99.py", PRIOR)
    previous = prior.identity()
    check(extraction is fields.adapter and audit.reader is extraction.local
          and digest(audit.encode(audit.sources())) == SOURCE, "Different evidence loader")
    return dict(source=digest(Path(__file__).read_bytes()), plan=PLAN, prior=PRIOR, receipt=RECEIPT,
                records=RECORDS, score=SCORE, environments=previous)


def stats(values):
    values = sorted(values)
    check(values and all(type(v) is int and v >= 0 for v in values), "Expected nonnegative integer costs")
    return dict(n=len(values), total=sum(values), minimum=values[0], median=median(values),
                p95=values[(95*len(values)-1)//100], maximum=values[-1])


def permits(api, parts, calls, minute, day):
    allowed = len(parts) <= calls and sum(p.reserved for p in parts) <= min(minute,day)
    try:
        api.Limits(calls, minute, day).check(parts)
        verdict = True
    except api.GatewayError as exc:
        check(exc.code == "page_limit", "Unexpected local failure")
        verdict = False
    check(allowed == verdict, "Budget mismatch")
    return verdict


def preflight(api, parts):
    n, cost = len(parts), sum(p.reserved for p in parts)
    check(n > 0 and cost > 0 and api.ANSWER_CAP == CAP
          and api.Limits() == api.Limits(POLICIES["sample"], MINUTE, DAY))
    check(permits(api, parts, n, cost, cost)
          and not permits(api, parts, n-1, cost, cost)
          and not permits(api, parts, n, cost-1, cost)
          and not permits(api, parts, n, cost, cost-1), "Boundary check failed")
    return {name:permits(api, parts, calls, MINUTE, DAY) for name,calls in POLICIES.items()}


def prepare(lab, page, engine):
    """Rebuild the pinned synthetic receipt with the current Reader before issuing any part."""
    folder = lab/"reader31"
    key = page["original_sha256"]
    raw = audit.old.checked(folder/"originals"/(key+".png"), key)
    original = b64encode(raw).decode("ascii")
    rebuilt, image, _ = audit.old.prepare(engine, original, page["clockwise"], page["nonce"])
    same(rebuilt, {k:page[k] for k in rebuilt})
    check(not rebuilt["error"] and len(rebuilt["bands"]) == BANDS
          and digest(image) == page["prepared_sha256"], "Different reading copy")
    return audit.upright(folder, page)


def build_page(api, account, page, pixels):
    copy = page["copy"]
    version, w, h = copy["copy_version"], copy["width"], copy["height"]
    call, corr, nonce = [secrets.token_hex(16) for _ in range(3)]
    check(len({call,corr,nonce,page["nonce"]}) == 4)
    req = dict(account.identity, call_id=call, correlation_id=corr, model_policy="offline", sensitivity="synthetic")
    parts = []
    for i, band in enumerate(page["bands"]):
        left, top, right, bottom = band["bounds"]
        check(left == 0 and right == w and 0 <= top < bottom <= h
              and band["crop_version"] == f"{version}-line-v1-{page['nonce']}-{i}")
        encoded = api.layout.line_png(w,pixels,top,bottom)
        current = f"{version}-line-v1-{nonce}-{i}"
        part = api._part(dict(req, image_base64=encoded), current, band["id"], i, top, bottom)
        check(part.version == current and part.reserved == (len(part.body)+1)//2 + CAP)
        parts.append(part)
    return api.Page(call,corr,api.MAX_MS,version,w,h,copy["clockwise"],tuple(parts))


def prepared_call(api, account, parent, band, part, ids):
    """Exercise only the pure parser and preparation functions on a temporary in-memory fixture."""
    from gateway.comptech import reader_body as body, reader_route as route
    other, = [a for a in api.ACCOUNTS if a != account]
    key = f"{parent.version}-line-v1-{part.index}"
    fixture = {key:frozenset([band["id"]])}
    permit = body.ReaderGrant(**account.identity, fixtures=fixture)
    wrong = body.ReaderGrant(**other.identity, fixtures=fixture)
    page_only = body.ReaderGrant(**account.identity, fixtures={parent.version:frozenset([parent.image])})
    for grant,status in ((wrong,403),(page_only,400)):
        result = body.parse_reader(part.body, api.MODEL, grant)
        check(isinstance(result,body.ReaderRejection) and result.status == status, "Unexpected fixture admission")
    policy = SimpleNamespace(model=api.MODEL,revision=api.REVISION)
    admission = route.Admission(account.label+"/"+account.application, permit, monotonic()+2, CAP)
    result = route._prepare(part.body,admission,policy)
    check(not isinstance(result,route.Denied), "Unexpected synthetic body rejection")
    data = api.engine.parse(part.body.decode("utf8"))
    meta = data.pop("metadata")
    same(meta, dict(account.identity, call_id=parent.call, correlation_id=parent.correlation,
                    model_policy="offline",sensitivity="synthetic",reader_version="lab-3",
                    line_index=part.index,copy_version=part.version))
    same(result.data,dict(data,max_tokens=CAP))
    same(api.engine.parse(result.body.decode("utf8")),result.data)
    image = data["messages"][0]["content"][1]["image_url"]["url"]
    check(image.startswith("data:image/png;base64,"))
    raw = b64decode(image.split(",",1)[1],validate=True)
    check(digest(raw) == band["id"])
    call = result.attempt.gateway_call_id
    check(api.TRACE.fullmatch(call) and call not in ids and call not in (parent.call,parent.correlation))
    ids.add(call)
    same(dict(result.attempt.fields()),dict(meta,gateway_call_id=call,expected_model_revision=api.REVISION,
                                            reserved_tokens=part.reserved))
    return call, len(raw)


def replies(page, bands, lookup):
    for i,(band,part) in enumerate(zip(bands,page.parts,strict=True)):
        item,obs,confidence = lookup[band["id"]]
        check(item["id"] == band["id"] and item["width"] == page.width and item["height"] == part.bottom-part.top)
        raw = audit.reader.content(item,obs,confidence,part.version)
        obj = audit.reader.parse(raw)
        line, = obj["lines"]
        check(transport._wire(dict(page=1,copy_version=part.version,lines=[line])) == raw)
        yield transport.Crop(part.top,part.bottom,line,prior.pilot.usage(i)), len(raw)


def exchange(backend, page, calls, crops):
    """The parser probe is independent of budget admission. Do not retain partial text."""
    lines, attempts = [], []
    remaining = transport.LIMIT
    check(len(calls) == len(page.parts) == len(crops) and backend._active)
    for i,(call,part,(crop,content)) in enumerate(zip(calls,page.parts,crops,strict=True)):
        if not remaining:
            return "page_exhausted", [], attempts
        check((part.index,part.top,part.bottom) == (i,crop.top,crop.bottom))
        record = dict(line_index=i)
        native = transport._native(crop,prior.MODEL,part.version)
        stage, positioned, size = transport._attempt(crop,page,part,call,backend._seen,remaining,record)
        for field in ("reader_usage","native_usage"):
            if field in record:
                same(record[field],prior.pilot.usage(i))
        # The parser reports bytes only for accepted crops, including those on a later failed page.
        record.update(content=content, native=len(native), accepted_rebuilt=size, stage=stage)
        attempts.append(record)
        if stage != "accepted":
            check(not positioned and not size, "Partial crop evidence")
            return stage, [], attempts
        check(len(positioned) == 1 and 0 < size <= remaining and {"native_usage","reader_usage"} <= record.keys()
              and call in backend._seen, "Incomplete receipt")
        lines.extend(positioned)
        remaining -= size
    return "accepted", lines, attempts


def review(adapter, page, pixels, lines):
    """Pass the positioned line evidence itself through Reader's original template in each mode."""
    evidence = dict(page=1,copy_version=page.version,lines=lines)
    reports = {}
    for name in fields.CONDITIONS:
        candidate, template = deepcopy(evidence), extraction.template()
        enabled = name == "enabled"
        report = adapter._review_page(candidate,page.width,page.height,pixels,
                                      template=template,check_amounts=enabled)
        same(candidate,evidence)
        same(template,extraction.template())
        extraction._extracted(report,evidence,enabled)
        reports[name] = report
    return reports


def one(api, backend, adapter, ordinal, account, archived, pixels, lookup, target, ids, versions):
    page = build_page(api, account, archived, pixels)
    fresh = {part.version for part in page.parts}
    check(len(fresh) == BANDS and not fresh & versions, "Reused crop version")
    versions.update(fresh)
    check(archived["id"] == target["id"] and not target["rejected"]
          and len(target["lines"]) == len(page.parts) == BANDS)
    admission = preflight(api,page.parts)
    context = SimpleNamespace(version=page.version, image=archived["prepared_sha256"],
                              call=page.call_id, correlation=page.correlation_id)
    calls, images = zip(*(prepared_call(api,account,context,band,part,ids)
                          for band,part in zip(archived["bands"],page.parts,strict=True)),strict=True)
    crops = list(replies(page,archived["bands"],lookup))
    stage, lines, attempts = exchange(backend,page,calls,crops)
    check((stage == "accepted") == bool(lines))
    reports = review(adapter,page,pixels,lines) if lines else {}
    same_lines = [encode(a) == encode(b) for a,b in zip(lines,target["lines"])]
    matching = {k:int(k in reports and encode(reports[k]) == encode(target["reports"][k]))
                for k in fields.CONDITIONS}
    complete = dict(id=archived["id"], lines=lines, reports=reports, rejected={})
    check(not lines or len(lines) == BANDS)
    return dict(ordinal=ordinal, turn=page.clockwise, style=archived["style"], admitted=admission,
                png=list(images), wire=[len(p.body) for p in page.parts], reserved=[p.reserved for p in page.parts],
                attempts=attempts, stage=stage, equal_lines=sum(same_lines), equal_reports=matching,
                equal_record=encode(complete) == encode(target), observed=digest(encode(complete)),
                words=sum(len(x["words"]) for x in lines))


def group(rows):
    budgets = [sum(r["reserved"]) for r in rows]
    return dict(reserved=stats(budgets), above_minute=sum(n > MINUTE for n in budgets),
                above_day=sum(n > DAY for n in budgets),
                admitted={k:sum(r["admitted"][k] for r in rows) for k in POLICIES})


def costs(values):
    check(all(sum(row) >= 0 for row in values))
    return dict(ordered=digest(encode(values)), page=stats(list(map(sum,values))),
                crop=stats([x for row in values for x in row]))


def aggregate(rows):
    check(len(rows) == 96 and [r["ordinal"] for r in rows] == list(range(96)))
    all_attempts = [a for r in rows for a in r["attempts"]]
    counts = dict(pages=len(rows), planned=len(rows)*BANDS, attempts=len(all_attempts),
                  requested=sum(len(r["wire"]) for r in rows), words=sum(r["words"] for r in rows),
                  equal_lines=sum(r["equal_lines"] for r in rows),
                  equal_record=sum(r["equal_record"] for r in rows),
                  equal_reports={k:sum(r["equal_reports"][k] for r in rows) for k in fields.CONDITIONS},
                  stages=dict(Counter(r["stage"] for r in rows)))
    counts["opposite_caller_denied"] = counts["page_only_denied"] = counts["requested"]
    usage = {}
    for k in ("reader_usage","native_usage"):
        accepted = [a[k] for a in all_attempts if k in a]
        usage[k] = dict(n=len(accepted),**{field:sum(a[field] for a in accepted) for field in USAGE})
    request = {k:costs([row[k] for row in rows]) for k in ("png","wire","reserved")}
    response = {k:costs([[a[k] for a in row["attempts"]] for row in rows])
                for k in ("content","native","accepted_rebuilt")}
    p = group(rows)
    partitions = {}
    for key in ("turn","style"):
        subsets = {str(v):group([row for row in rows if row[key] == v]) for v in sorted({row[key] for row in rows})}
        check(len(subsets) == 4 and all(t["reserved"]["n"] == 24 for t in subsets.values())
              and sum(t["reserved"]["total"] for t in subsets.values()) == p["reserved"]["total"])
        partitions[key] = subsets
    check(p["reserved"] == request["reserved"]["page"] and counts["planned"] == counts["requested"])
    return dict(budget=p, partitions=partitions, observations=counts, usage=usage, request=request, response=response,
                archive_identical=counts["equal_record"] == len(rows))


def compare(left,right):
    check(len(left) == len(right) == 96)
    changes = Counter()
    for a,b in zip(left,right,strict=True):
        same([a[k] for k in ("ordinal","turn","style","png")], [b[k] for k in ("ordinal","turn","style","png")])
        changes.update(budget=int(a["admitted"] != b["admitted"]), stage=int(a["stage"] != b["stage"]),
                       cost=int(a["reserved"] != b["reserved"]), evidence=int(a["observed"] != b["observed"]))
    return dict(changes)


def run(lab, reader, gateway, out):
    sys.addaudithook(transport._forbid_sockets)
    before = identity()
    prior.private(lab)
    prior.private(out.parent)
    check(not os.path.lexists(out), "Use an unused score destination")
    pages, lookup = audit.verify(lab,reader)
    targets, summary = fields.frozen(lab/"fields92",RECEIPT,SOURCE)
    check(summary["records"] == RECORDS)
    # Verify the historical fields and scores first. Supply no target strings to the parser.
    _, documents = audit.old.source(lab/"receipt30")
    archived = audit.reader.parse(prior.frozen(lab/"scores/fields92.json",SCORE))
    evidence = fields.summary(documents,pages,targets,lookup)
    same(evidence,{k:archived[k] for k in evidence})
    ids, versions, collected = set(), set(), {name:[] for name in prior.ISSUERS}
    with transport.isolated(reader,gateway) as backend, extraction.isolated(reader,gateway) as adapter:
        from bench.bridge import contract as api
        check(api.MODEL == prior.MODEL and api.REVISION == "a"*40 and transport.LIMIT == 262144)
        for ordinal,(page,target) in enumerate(zip(pages,targets,strict=True)):
            pixels = prepare(lab,page,api.engine)
            for account in api.ACCOUNTS:
                row = one(api,backend,adapter,ordinal,account,page,pixels,lookup,target,ids,versions)
                collected[account.product].append(row)
        prepared, received = len(ids), backend.distinct_ids
        check(received <= prepared == len(versions) == 2*96*BANDS and backend._seen <= ids)
    issuers = {k:aggregate(v) for k,v in collected.items()}
    comparison = compare(*(collected[k] for k in prior.ISSUERS))
    same(before,identity())
    intact = all(x["archive_identical"] for x in issuers.values())
    check(not intact or comparison["evidence"] == 0, "Inconsistent records")
    return prior.write(out,encode(dict(**before, issuers=issuers, differences=comparison,
                                      prepared=prepared, received=received, archived_placement=evidence["placement"],
                                      all_evidence_identical=intact)))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("lab","reader","gateway","out"):
        cli.add_argument(name,type=Path)
    print(run(**vars(cli.parse_args())))
