"""Study 102. Decompose four readings of each identical matched detection, with explicit edit ties."""
import argparse
from collections import Counter
from itertools import product
import os
from pathlib import Path

from . import hand_paired101 as pairs, hand_common102 as crops, hand_common102_decode as decoder

study, metrics, gcer = pairs.study, pairs.metrics, pairs.gcer
check, seal, digest = pairs.check, pairs.seal, pairs.digest
CROPS = "52b3e22fdd2755be8df4f339f35eb017ca2be350b1db30c86387560daa5df557"
INPUTS = "d1256fdea4e0560b5d53ce0741298152fd52bd25f30161106e7156f483a9d967"
OUTCOME = "8cc578fd084024cd112836e4db819de7b84ee51445346cfc75bcecc087729197"
SOURCES = {pairs:"1e32416e90cb756d4af41376446bf9cf463c2ff69aa4a4689324eef742885954",
           crops:"83669e73efa70aa8be765ec8a9dbda640444b445d4436fa63fa2d077079cf9ed",
           decoder:"3e499c9de10b896fef4dd8ac8e363554507eb892025da329c574a9e2628a8ca0"}
PATTERNS = tuple("".join(bits) for bits in product("01", repeat=4))
STEPS = dict(B_BC=(0,1), BC_GC=(1,2), GC_G=(2,3), B_G=(0,3))
PARTITIONS = (("strict", "complement"), ("same_width", "different_width"),
              ("same_batch_size", "different_batch_size"), ("same_shape", "different_shape"))
SCOPES = ("all", *(key for part in PARTITIONS for key in part))


def patterns(readings, mask):
    """Intersect reference positions for each four-way event. Allow independent optimal ties."""
    table = {}
    for bits in PATTERNS:
        observed = forced = possible = mask
        for bit, (_, hit, paths) in zip(bits, readings, strict=True):
            if bit == "1":
                observed &= hit
                forced &= paths.always
                possible &= paths.possible
            else:
                observed &= ~hit
                forced &= ~paths.possible
                possible &= ~paths.always
        check(not (forced & ~observed or observed & ~possible), "Inconsistent tie flags")
        table[bits] = Counter(observed=observed.bit_count(), forced=forced.bit_count(),
                              possible=possible.bit_count())
    return table


def endpoint_losses(readings, mask):
    """Limit the denominator to actual B → G losses under the original traceback."""
    return patterns(readings, mask & readings[0][1] & ~readings[3][1])


def changes(readings, mask):
    result = {}
    for name, (i,j) in STEPS.items():
        before, after = readings[i], readings[j]
        u, v = before[2], after[2]
        result[name] = pairs.events(before, after, mask)
        result[name].update(possible_lost=(mask & u.possible & ~v.always).bit_count(),
                            possible_gained=(mask & v.possible & ~u.always).bit_count())
    return result


def batch(slot):
    w, i = slot
    check(w in decoder.SIZES and 0 <= i < decoder.SIZES[w], "Invalid crop slot")
    return min(32, decoder.SIZES[w]-32*(i//32))


def groups(strict, a, b):
    width, n = a[0] == b[0], batch(a) == batch(b)
    return ("all", *(keys[0 if same else 1] for keys,same in zip(
            PARTITIONS,(strict, width, n, width and n), strict=True)))


def empty():
    return dict(steps={k:Counter() for k in STEPS}, patterns={k:Counter() for k in PATTERNS})


def check_group(group):
    transitions, table = group["steps"], group["patterns"]
    for counts in table.values():
        check(counts["forced"] <= counts["observed"] <= counts["possible"], "Invalid pattern bounds")
    for name, (i, j) in STEPS.items():
        step = transitions[name]
        check(step["reference"] == sum(c["observed"] for c in table.values())
              and step["after"]-step["before"] == step["gained"]-step["lost"]
              and step["lower"] <= step["after"]-step["before"] <= step["upper"], "Improper step bounds")
        for token, bits in (("gained","01"), ("lost","10")):
            hits = [r for key,r in table.items() if key[i]+key[j] == bits]
            check(step[token] == sum(c["observed"] for c in hits)
                  and sum(c["forced"] for c in hits) <= step["guaranteed_"+token]
                  <= step[token] <= step["possible_"+token] <= sum(c["possible"] for c in hits),
                  "Step does not reconcile with patterns")
    path = [transitions[name] for name in ("B_BC","BC_GC","GC_G")]
    for key in (*pairs.METRICS, "minimum", "maximum"):
        left, right = "before_"+key, "after_"+key
        check(transitions["B_G"][left] == path[0][left] and transitions["B_G"][right] == path[2][right]
              and all(a[right] == b[left] for a,b in zip(path, path[1:])), "Broken chain")


def reconcile(groups, original):
    for group in groups.values():
        check_group(group)
    for a,b in PARTITIONS:
        for family,tables in groups["all"].items():
            for key,counts in tables.items():
                total = groups[a][family][key].copy()
                total.update(groups[b][family][key])
                check(total == counts, "Incomplete group partition")
    for name,scope in (("all","same"),("strict","same/strict"),("complement","same/complement"),
                       ("same_width","same/bucket/equal"),("different_width","same/bucket/lower")):
        expected = original[scope]
        actual = {k:v for k,v in groups[name]["steps"]["B_G"].items() if not k.startswith("possible_")}
        check(actual == expected, "Archived endpoint changed")


def comparison(plan, records, refs, full, common, original):
    results = {k:empty() for k in SCOPES}
    lost = {k:Counter() for k in PATTERNS}
    roster = Counter()
    chars = set(refs.characters)
    check(len(refs.lines) == 702 and tuple((r.folder,r.strict) for r in refs.lines) == plan.membership,
          "Changed reference set")
    for i, ((_, labels, slots), row) in enumerate(zip(plan.pages, records, strict=True)):
        a,b = ({j:k for k,j in plan.matches[route][i]} for route in ("v3","v5"))
        roster.update(pages=1, proposals=len(row["routes"]["base"]["crops"]))
        for j, index in enumerate(labels):
            if index is None:
                roster["unlinked"] += 1
                continue
            kind = pairs.category(a.get(j), b.get(j))
            roster[kind] += 1
            if kind != "same":
                continue
            k = a[j]
            sides = [row["routes"][s]["crops"][k] for s in ("base","guard")]
            sa, sb = [metrics._slot(c) for c in sides]
            for side,c,(w,idx) in zip(("v3","v5"), sides, (sa,sb), strict=True):
                check(c["ordinal"] == k+1 and slots[side][k] == (w, idx+pairs.obs.old.COUNTS[w]),
                      "Wrong paired occurrence")
            line = refs.lines[index]
            ref = metrics._parse(line.text)
            units = gcer.seg(ref.norm)
            mask = sum(1 << n for n,u in enumerate(units) if gcer.conj_class(u) is not None)
            readings = [pairs.measure(ref, text, chars, units, mask)
                        for text in (full[sa],common[sa],common[sb],full[sb])]
            entry = dict(steps=changes(readings,mask), patterns=patterns(readings,mask))
            for bits, counts in endpoint_losses(readings,mask).items():
                lost[bits].update(counts)
            for key in groups(line.strict, sa, sb):
                for family, tables in entry.items():
                    for name, counts in tables.items():
                        results[key][family][name].update(counts)
    check(roster == Counter(pages=33,proposals=705,same=697,gained=1,neither=4,unlinked=4),
          "Unexpected shared roster")
    reconcile(results,original)
    whole = results["all"]
    check(sum(c["observed"] for c in lost.values()) == whole["steps"]["B_G"]["lost"]
          and all(c["observed"] == (whole["patterns"][bits]["observed"] if bits[0]+bits[-1] == "10" else 0)
                  and c["possible"] <= whole["patterns"][bits]["possible"] for bits,c in lost.items()),
          "Endpoint losses do not reconcile")
    return results, roster, lost


def geometry(lab, records, earlier):
    layout = study.original.layout
    pages = layout.pages.verify(lab/"hand-page67", layout.SOURCE)
    direct = layout.verify(lab/"hand-layout67", pairs.obs.old.LAYOUT)
    rows = []
    for page, full, known in zip(pages, records, direct, strict=True):
        check(page["id"] == full["id"] == known["id"], "Reordered layout")
        routes = full["routes"]
        rows.append(dict(id=page["id"], routes=dict(direct=known["routes"]["direct"],
                         v3=study.offset(routes["base"], pairs.obs.old.COUNTS),
                         v5=study.offset(routes["guard"], pairs.obs.old.COUNTS))))
    plan = metrics.prepare(pages, rows)
    check(plan.geometry["v3"] == earlier["geometry"]["base"]
          and plan.geometry["v5"] == earlier["geometry"]["guard"]
          and study.assignments(plan) == earlier["assignments"]["guard_minus_base"],
          "Unexpected detector assignment")
    return plan


def score(lab, decoded):
    check(all(digest(Path(m.__file__)) == h for m,h in SOURCES.items())
          and digest(Path(study.__file__)) == pairs.SOURCE
          and digest(seal.CODE/"PAIRED101.md") == pairs.PROTOCOL, "Changed study implementation")
    new, masked = decoder.verified(lab, decoded)
    summary = crops.verify(lab, CROPS)
    previous, archived = study.sealed(lab, pairs.DECODED)
    proof = new["observations"]["proof"]
    check(previous["emissions"] == new["observations"]["original"]
          and summary["inputs"] == new["observations"]["common"]["inputs"] == INPUTS
          and summary["counts"]["changed_slots"] == proof["changed"]
          and summary["counts"]["slots"] == proof["unchanged"]+proof["changed"]
          and summary["plan"] == new["observations"]["protocol"], "Different masked or original observations")
    prior = seal.document(lab/"scores/paired101.json", OUTCOME)
    earlier = seal.document(lab/"scores/guard98.json", pairs.SCORE)
    records, _ = study.crops.verify(lab, study.CROPS)
    check(prior["reference"] == pairs.SCORE and prior["decoded"] == earlier["decoded"] == pairs.DECODED
          and earlier["crops"] == summary["archive"] == study.CROPS, "Different archived comparison")
    plan = geometry(lab, records, earlier)
    refs = study.pilot.reference(lab)
    zeros = dict.fromkeys(decoder.SIZES, 0)
    results, roster, lost = {}, {}, {}
    for name,key in study.MODES.items():
        original = prior["results"]["guard_minus_base"][name]["scopes"]
        raw, common = [study.transport(rows, decoder.SIZES, zeros, key, refs.characters)
                       for rows in (archived, masked)]
        results[name], roster, lost[name] = comparison(plan, records, refs, raw, common, original)
    main = results["prior"]["all"]
    check(main["steps"]["B_G"]["lost"] == 31 and main["steps"]["B_G"]["gained"] == 17,
          "Original gains or losses changed")
    return dict(plan=summary["plan"], source=digest(Path(__file__)), crops=CROPS, inputs=INPUTS,
                decoded=decoded, previous=pairs.DECODED, comparison=OUTCOME, evidence=proof, roster=roster,
                results=results, endpoint_losses=lost, primary=lost["prior"]["1100"])


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    cli.add_argument("decoded")
    args = cli.parse_args()
    pairs.obs._private(args.lab/"scores", True)
    print(decoder.save(args.lab/"scores/common102-fixed.json", seal.encode(score(**vars(args)))))
