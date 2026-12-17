"""Reconstruct paired table outcomes. Return aggregates only, including all missing content."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path

import grid62_stage as stage
import grid62_coverage as coverage

grid, metrics = stage.grid, stage.metrics


def project(engine, route, source):
    """Exercise only eligible crops and lift local occurrence offsets to the original order."""
    keep = [i for i,c in enumerate(route["crops"]) if c["eligible"]]
    reduced = dict(route, crops=[route["crops"][i] for i in keep])
    lines, rejected = grid.readings(engine, reduced, source)
    if len(keep) < len(route["crops"]):
        rejected["unsupported dimensions"] += len(route["crops"])-len(keep)
    return [dict(line, crop=keep[line["crop"]]) for line in lines], rejected


def content(engine, records, source):
    raw, accepted = [], []
    checks = defaultdict(lambda:defaultdict(lambda:dict(activity=Counter(),rejected=Counter())))
    for record in records:
        page, routes = record["page"], record["routes"]
        raw_lines, allowed_lines = {}, {}
        for method, route in routes.items():
            lines, reasons = project(engine, route, source)
            raw_lines[method] = lines
            allowed_lines[method] = [] if reasons else lines
            n = len(route["crops"])
            for scope in metrics._slices(page):
                cell = checks[scope][method]
                cell["activity"].update(pages=1, positive=int(not page["blank"]), calls=n,
                    reviewed=n-reasons["unsupported dimensions"], rejected=reasons.total(),
                    withheld=int(bool(reasons)), blank_withheld=int(page["blank"] and bool(reasons)),
                    withheld_regions=len(lines) if reasons else 0, withheld_words=sum(
                        len(line["words"]) for line in lines) if reasons else 0,
                    available=int(n>0 and not reasons and not page["blank"]),
                    blank_no_calls=int(page["blank"] and n==0))
                cell["rejected"].update(reasons)
        raw.append(dict(record, lines=raw_lines))
        accepted.append(dict(record, lines=allowed_lines))
    # In the withheld simulation a blank cannot earn positive page credit.
    # Absence of projected regions in that simulation is not evidence of a clean blank.
    return raw, accepted, checks


def study(folder, pin, repository=None, observations=None, scored=None, model=None):
    meta, records = stage.lock(folder, pin)
    baseline = grid.summary(meta, pin)
    if repository is None:
        empty = [dict(r, lines={name:[] for name in metrics.METHODS}) for r in records]
        return dict(**baseline, geometry=coverage.score(empty))
    pins, source = grid.validate(folder/"inputs", observations, scored, model, meta["inputs_sha256"])
    with grid.reader.pinned(repository) as engine:
        raw, accepted, checks = content(engine,records,source)
    for method, count in meta["calls"].items():
        grid.require(sum(checks[g][method]["activity"]["calls"] for g in ("tables","controls")) == count,
                     "Missing logical call")
    return dict(**baseline, pins=pins, reader=grid.reader.READER, checks=checks,
                raw=metrics.score(raw), after_content=metrics.score(accepted))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(required=True)
    for mode in ("geometry","recognition"):
        sub = subs.add_parser(mode)
        sub.add_argument("folder", type=Path)
        sub.add_argument("--pin", required=True)
        if mode == "recognition":
            for argument in ("repository","observations","scored","model"):
                sub.add_argument(argument,type=Path)
    result = study(**vars(cli.parse_args()))
    print(json.dumps(dict(result, code=stage.digest(stage.read(Path(__file__)))), allow_nan=False, sort_keys=True))
