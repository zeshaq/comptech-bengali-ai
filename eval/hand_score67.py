"""Private joined-page and matched-line evaluation on the frozen development roster."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path

if __package__:
    from . import hand_layout67 as layout, hand_metrics67 as metrics, hand_observe67 as obs
else:
    import hand_layout67 as layout, hand_metrics67 as metrics, hand_observe67 as obs

pilot, previous, check = obs.pilot, obs.previous, obs.check
PINS = {layout: "b8404587f821a9f29804b88ce0f1b00d146df1f995d5ec600eb3b9b525f4e3c2",
        layout.pages: "455247a4fc186afdc97e0cccfa5e87a547f0de85bc211db1a97d5d74358d895f",
        obs: "172575d39b65fcf2bee7e1134953ed4d2cabe4410495ce0064860a2a0ef24ad4",
        metrics: "8a14c4f1fc2c7767551e5c1e709f645debe8909addfcfd8bf662d4a8df9ce183",
        metrics.grid: "47b9dab70a64f4215324de3995c2f385ca7a4f28391f4b0a4f3021dec1b89c10",
        metrics.grid.spotting: "f2cbbc9f1c3b7f1f630b4925c9670c2d1e1ca2f7052dba2945d601569f00cbea"}


def differences(bounds, a, b):
    changes = []
    for left, right in zip(a["folders"], b["folders"], strict=True):
        diff = Counter(right)
        diff.subtract(left)
        check(all(diff[k] == 0 for _, k in pilot.RATES.values()), "Unpaired reference counts")
        changes.append(diff)
    return previous.metrics._effect(bounds, a["folders"], changes)


def summarize(report, bounds, historic):
    for method, cuts in report["routes"].items():
        for cut, data in cuts.items():
            total = data["total"]
            check(total == previous.metrics._sum(data["folders"]) and
                  total["n"] == {"pages": 31, "all": 702, "strict": 564}[cut]
                  and len(data["folders"]) == 8 and all(r["n"] for r in data["folders"]),
                  "Changed line or page accounting")
            if cut == "pages":
                check(total["ref_lines"] == 667, "Changed complete page set")
            elif method == "jpeg":
                earlier = historic[cut]
                check(all(total[k] == v for k, v in earlier.items() if k != "percent"),
                      "Archived diagnostic disagreement")
            data["percent"] = pilot.summary(total, total, Counter())["logical"]["percent"]
    for contrast, cuts in report["paired"].items():
        after, before = contrast.split("_minus_")
        for cut, events in cuts.items():
            left, right = (report["routes"][m][cut] for m in (before, after))
            effect = differences(bounds, left, right)
            check(effect["delta_counts"]["g_err"] == events["total"]["g_delta"] and
                  events["total"]["n"] == left["total"]["n"] and
                  events["total"] == previous.metrics._sum(events["folders"]), "Bad paired totals")
            events.update(effect)
    return report


def decode(rows, key, chars):
    result = {}
    for row, slot in zip(rows, obs.SLOTS, strict=True):
        ids, _ = obs.replay.order.logical(row["raw"][key])
        check(len(ids) <= slot[0]//4 and all(type(i) is int and 1 <= i <= len(chars) for i in ids)
              and (row["bucket"], row["slot"]) == slot, "Invalid logical path")
        result[slot] = "".join(chars[i-1] for i in ids)
    return result


def score(lab, pin, frozen):
    for m, h in PINS.items():
        check(obs.digest(Path(m.__file__)) == h, "Different scoring source")
    evidence = obs.reviewed(lab, pin)
    check(pilot.pinned(lab/"page67/decoded.lock", frozen) == obs.seal.encode(evidence),
          "Changed CPU decode")
    history = json.loads(pilot.pinned(lab/"scores/variation61.json", obs.RESULT))
    check(history["emission_pin"] == obs.ARCHIVE, "Different archive")
    meta = layout.verify(lab/"hand-layout67", obs.LAYOUT)
    pages = layout.pages.verify(lab/"hand-page67", layout.SOURCE)
    plan = metrics.prepare(pages, meta)
    check(plan.slots == set(obs.SLOTS), "Inconsistent detector ledger")
    refs = pilot.reference(lab)
    bounds = previous.metrics._Bounds()
    results = {}
    for arm in obs.TARGETS:
        digest = evidence["results"][arm]["traces"]
        raw = pilot.pinned(lab/"page67"/arm/"traces.jsonl", digest)
        rows = list(map(json.loads, raw.splitlines()))
        results[arm] = {}
        for name, key in previous.NAMES.items():
            expected = history["decoders"][arm]["native"]["files"][name]
            path = lab/"variation61/native"/arm/(name+".jsonl")
            check(sha256(pilot.pinned(path, expected)).hexdigest() ==
                  history["decoders"][arm]["python"]["files"][name], "Different archival predictions")
            older = pilot.predictions(refs, path)
            observation = decode(rows, key, refs.characters)
            report = metrics.score(plan, refs, observation, older)
            historic = {cut: history["scopes"][cut][name]["arms"][arm] for cut in ("all", "strict")}
            results[arm][name] = summarize(report, bounds, historic)
    primary = results["both"]["prior"]["paired"]["v5_minus_direct"]["pages"]
    return dict(source=obs.digest(Path(__file__)), decoded=frozen, emissions=pin, tasks=evidence["results"],
                archive=obs.RESULT, layout=obs.LAYOUT, reference=layout.SOURCE, geometry=plan.geometry,
                primary=dict(delta_pp=primary["delta_pp"]["ger"], **primary["bootstrap"]["metrics"]["ger"]),
                results=results)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    cli.add_argument("--pin", required=True)
    cli.add_argument("--decoded", required=True)
    args = cli.parse_args()
    print(json.dumps(score(args.lab, args.pin, args.decoded), allow_nan=False, sort_keys=True))
