"""Compare two offline pilot ledgers after scripted Gateway and Reader parsing.

Pipe reader_pilot_sheet.py into a fresh isolated interpreter. No document
paths, real replies or live calls. The fixed cases test parser/accounting
semantics. Repeated turns and callers are never independent OCR evidence.
"""
import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__:
    from . import reader_pilot_projection as adapter, reader_pilot_transport as t
else:
    if sys.flags.isolated:
        sys.path.insert(0,str(Path(__file__).resolve().parent))
    import reader_pilot_projection as adapter
    import reader_pilot_transport as t


check = adapter.check
# Hand counts in one original frame. The same expectations apply to both
# issuers and every rotation. These are test assertions, never fitted data.
KEYS = ("emitted_words","located_words","raw_exact_words","delivered_words","exact_words",
        "raw_exact_pages","exact_pages","numeric_errors","silent_numeric_errors")
SHARED = ("predictions","matched","raw_correct","automatic_predictions","automatic_correct",
          "raw_exact_pages","exact_pages")
TYPO = (9,9,8,9,8,0,0,1,1)
LOST = (0,0,0,0,0,0,0,4,4)
VISIBLE = (0,0,0,0,0,0,0,4,0)
LEDGER = {
    "intact": (9,9,9,9,9,1,1,0,0),
    "ordinary_space": (9,9,9,9,9,0,0,0,0),
    "ordinary_typo": (9,9,8,9,8,0,0,0,0),
    "fraction": (9,9,8,9,8,0,0,0,0),
    "roman": (9,9,8,9,8,0,0,0,0),
    "attached_minus": (9,9,8,9,8,0,0,0,0),
    "detached_plus": TYPO,
    "sign_warning": (9,9,8,7,7,0,0,1,1),
    "digits_warning": (9,9,8,7,7,0,0,1,1),
    "both_warning": (9,9,8,7,7,0,0,1,0),
    "absent_warning": (8,8,8,8,8,0,0,1,0),
    "word_space": (9,9,8,9,8,0,0,2,2),
    "script": TYPO,
    "leading_zero": TYPO,
    "point": TYPO,
    "warning": (9,9,8,8,8,0,0,1,0),
    "partial": (9,9,8,8,8,0,0,1,1),
    "review": (9,9,9,0,0,1,0,0,0),
    "tie": (10,9,8,10,8,0,0,0,0),
    "invented": (9,9,8,9,8,0,0,1,1),
    "repeated_number": (10,9,9,10,9,0,0,1,1),
    "merge": (8,7,7,8,7,0,0,2,2),
    "split": (10,9,8,10,8,0,0,1,1),
    "line_only": (9,9,9,9,9,0,0,1,1),
    "line_only_box": (9,9,9,8,8,0,0,1,1),
    "line_only_covered": (9,9,9,7,7,0,0,1,0),
    "stale": LOST,
    "visible_stale": VISIBLE,
    "repeat": LOST,
    "revision": LOST,
    "plain": LOST,
    "duplicate": LOST,
    "usage": LOST,
    "model": LOST,
    "refused": LOST,
    "overflow": LOST,
}
FAULTS = {"stale":"wrong_version","visible_stale":"wrong_version","repeat":"repeat_id",
          "revision":"wrong_revision","plain":"plain","duplicate":"duplicate_inner",
          "model":"wrong_model","refused":"refused"}
FAILURES = {"stale":"content_rejected","visible_stale":"content_rejected","repeat":"headers_rejected",
            "revision":"headers_rejected","plain":"content_rejected","duplicate":"content_rejected",
            "usage":"native_rejected","model":"native_rejected","refused":"refused","overflow":"page_too_large"}
UNSUPPORTED = {"line_only":"line_text","line_only_box":"line_text","line_only_covered":"line_text",
               "partial":"partial_area","word_space":"word_boundary","absent_warning":"scope_assignment"}
PLUS = ("detached_plus","sign_warning","digits_warning","both_warning")
USAGE = ("prompt_tokens","completion_tokens","total_tokens")


def label(text):
    bn = any("\u0980" <= c <= "\u09ff" for c in text)
    latin = any(c.isascii() and c.isalpha() for c in text)
    return "Mixed" if bn and latin else "Bengali" if bn else "Latin"


def usage(i):
    return dict(prompt_tokens=101+7*i,completion_tokens=11+i,total_tokens=112+8*i)


def crops(data, name):
    check(name in LEDGER,"Unrecognized scenario")
    lines = deepcopy(data["lines"])
    labels = {"ordinary_typo":"Coda","attached_minus":"Code−",**dict.fromkeys(PLUS,"+"),
              "fraction":"½","roman":"Ⅻ"}
    if name in labels:
        lines[1]["words"][0]["text"] = labels[name]
    if name in ("script","warning","partial"):
        lines[1]["words"][1]["text"] = "07"
    if name == "leading_zero":
        lines[1]["words"][1]["text"] = "৭"
    if name == "word_space":
        lines[1]["words"][1]["text"] = "০ ৭"
    if name == "absent_warning":
        lines[1]["words"].pop()
    if name == "point":
        lines[2]["words"][1]["text"] = "৭৫০০"
    if name == "tie":
        first = lines[1]["words"][0]
        lines[1]["words"].insert(0,dict(first,text="Coda"))
    if name == "invented":
        lines[0]["words"][0]["text"] = "৯"
    if name == "repeated_number":
        lines[1]["words"].append(deepcopy(lines[1]["words"][1]))
    if name == "merge":
        words = lines[3]["words"]
        words[1:] = [dict(text="12৩৬",bounds=[128,18,273,42])]
    if name == "split":
        words = lines[2]["words"]
        words[1:] = [dict(text="৭৫.",bounds=[128,21,168,42]),dict(text="০০",bounds=[168,21,208,42])]
    items = []
    for i,source in enumerate(lines):
        words = [dict(w,script=label(w["text"]),confidence=.998) for w in source["words"]]
        separator = "\u00a0" if i == 0 and name == "ordinary_space" else " "
        text = separator.join(w["text"] for w in words)
        if i == 0 and name.startswith("line_only"):
            text += " ৯"
        if name == "overflow":
            # Each scripted response fits. The fourth exceeds the remaining page budget.
            text += " "*65536
        line = dict(text=text,script=label(text),confidence=.999,bounds=source["bounds"],words=words)
        items.append(t.Crop(source["top"],source["bottom"],line,usage(i)))
    if name == "usage":
        items[-1] = replace(items[-1],usage=dict(items[-1].usage,total_tokens=1))
    if name in FAULTS:
        items[-1] = replace(items[-1],fault=FAULTS[name])
    return items


def warnings(ref, name):
    """Simulate an explicit caller decision. Never infer one from an exception or a score."""
    flags = []
    if name in ("sign_warning","both_warning"):
        flags.append(list(ref["lines"][1]["words"][0]["box"]))
    if name in ("warning","partial","absent_warning","digits_warning","both_warning"):
        b = list(ref["lines"][1]["words"][1]["box"])
        if name == "partial":
            b[0] += 1
        flags.append(b)
    if name == "line_only_box":
        flags.append(ref["lines"][0]["words"][0]["box"])
    if name == "line_only_covered":
        flags.append(ref["lines"][0]["box"])
    return dict(page_flag=name in ("review","visible_stale"),flags=flags)


def receipts(result, name):
    """Bind each usage tuple at the layer where it was actually verified."""
    stage = FAILURES.get(name,"accepted")
    status = "ok" if stage == "accepted" else "overflow" if name == "overflow" else "rejected"
    check((result["status"],result["stage"]) == (status,stage) and len(result["attempts"]) == 4,
          "Unexpected transport outcome")
    counts = Counter()
    for i,record in enumerate(result["attempts"]):
        expected = dict(line_index=i,stage="accepted" if i < 3 else stage)
        if expected["stage"] not in ("native_rejected","refused"):
            expected["native_usage"] = usage(i)
            if expected["stage"] in ("accepted","content_rejected"):
                expected["reader_usage"] = usage(i)
        check(json.dumps(record,sort_keys=True) == json.dumps(expected,sort_keys=True),"Unexpected retained usage")
        for key in ("native_usage","reader_usage"):
            if key in record:
                counts[key+"_attempts"] += 1
                for field in USAGE:
                    counts[key+"_"+field] += record[key][field]
    return counts


def locations(name):
    """Manual numeric addresses. Preserve distinctions between omissions, fragments and extras."""
    code,amount,first,last = [1,1,2],[2,1,2],[3,1,2],[3,2,3]
    if name in FAILURES:
        return [(field,[]) for field in (code,amount,first,last)]
    if name.startswith("line_only"):
        return [(None,[])]
    if name in ("script","leading_zero","warning","partial"):
        return [(code,[[1,1]])]
    if name in PLUS:
        return [(code,[[1,0],[1,1]])]
    if name == "absent_warning":
        return [(code,[])]
    if name == "word_space":
        return [(code,[[1,1]]),(None,[])]
    if name == "merge":
        return [(first,[[3,1]]),(last,[[3,1]])]
    if name == "split":
        return [(amount,[[2,1],[2,2]])]
    if name == "point":
        return [(amount,[[2,1]])]
    if name in ("invented","repeated_number"):
        return [(None,[[0,0]] if name == "invented" else [[1,2]])]
    return []


def compare(name, ref, obs, counts, events):
    """Keep every Reader result even when exact projection is impossible."""
    ledger = tuple(counts[k] for k in KEYS)
    check(ledger == LEDGER[name],"Reader differs from the hand ledger for "+name+" "+str(ledger))
    check(counts["words"] == 9 and counts["lines"] == 4 and counts["numeric_fields"] == 4
          and counts["numeric_errors"] == counts["covered_numeric_errors"]+counts["silent_numeric_errors"]
          and counts["failed_pages"] == int(name in FAILURES),"Incomplete Reader accounting")
    kinds = []
    if name.startswith("line_only"):
        kinds = [["extra","line_conflict"]]
        check(len(events) == 1 and events[0]["field"] is None and events[0]["observed"] == []
              and events[0]["conflict_lines"] == [0],"Unpositioned number disappeared")
    elif name in ("script","warning","partial"):
        kinds = [["misread","script"]]
    elif name == "leading_zero":
        kinds = [["leading_zero","misread"]]
    elif name == "point":
        kinds = [["misread","separator"]]
    elif name in PLUS:
        kinds = [["misread","sign"]]
    elif name == "word_space":
        kinds = [["line_conflict","split"],["extra","line_conflict"]]
    elif name == "absent_warning":
        kinds = [["omitted"]]
    elif name in ("invented","repeated_number"):
        kinds = [["extra"]]
    elif name == "merge":
        kinds = [["merged"],["merged"]]
    elif name == "split":
        kinds = [["split"]]
    elif name in FAILURES:
        kinds = [["omitted"]]*4
    check([(e["field"],e["observed"]) for e in events] == locations(name)
          and [e["kinds"] for e in events] == kinds
          and all(e["conflict_lines"] == ([1] if name == "word_space" else [0] if name.startswith("line_only")
                                          else []) for e in events)
          and all(e["covered"] is (name in ("warning","line_only_covered","visible_stale",
                                            "absent_warning","both_warning"))
              for e in events),"Wrong numeric event or coverage")
    addressed = [e for e in events if e["field"] is not None]
    attributed = dict(reader_field_errors=len(addressed),reader_extras=len(events)-len(addressed))
    check(attributed["reader_extras"] == int(name in ("invented","repeated_number","word_space") or
          name.startswith("line_only")),"Unexpected extra attribution")
    try:
        projected = adapter.project(ref,obs)
    except adapter.Unsupported as error:
        check(UNSUPPORTED.get(name) == str(error),"Unexplained projection refusal")
        return dict(projection=str(error),**attributed)
    check(name not in UNSUPPORTED,"Lossy projection accepted")
    result = adapter.pilot_score.page(*projected)
    total,numeric = result["counts"],result["numeric"]
    # The vocabularies differ for non-digit Unicode numbers and attached
    # signs. Preserve both silent-page decisions for these explicit cases.
    different_risk = name in ("fraction","roman","attached_minus")
    # A flag on only one side of a detached sign suppresses both
    # words in Reader. The AI ledger withholds only the flagged box.
    expected_words = list(ledger[:len(SHARED)])
    if name in ("sign_warning","digits_warning"):
        expected_words[3:5] = [8,8 if name == "sign_warning" else 7]
    check([total[k] for k in SHARED] == expected_words
          and total["silent_pages"] == int(ledger[-1] > 0 or different_risk)
          and total["words"] == counts["words"] and numeric["fields"] == counts["numeric_fields"]
          and total["referred_pages"] == counts["reviewed_pages"]
          and total["page_failure"] == int(name == "visible_stale"),
          "Shared pilot counts differ for "+name)
    # Reader excludes a second identical envelope from secondary
    # geometry links. Bengali AI keeps that link, recording both a
    # split of the field and an extra token. Never sum those counts.
    duplicate = int(name == "repeated_number")
    additional_field = duplicate+int(name == "attached_minus")
    check(numeric["raw_error_fields"] == len(addressed)+additional_field
          and numeric["silent_fields"] == sum(not e["covered"] for e in addressed)+additional_field
              - int(name == "digits_warning"),
          "Unexpected field ownership difference")
    # Reader attributes both split fragments to one field. The AI ledger
    # also counts an unmatched numeric token. These have different units.
    extra = int(name in ("split","merge","invented","repeated_number","fraction","roman"))
    stray = int(name in (*PLUS,"attached_minus"))
    check(numeric["raw_extra_numeric_words"] == numeric["silent_extra_numeric_words"] == extra
          and numeric["raw_split_fields"] == int(name == "split")+duplicate
          and numeric["raw_merge_fields"] == 2*int(name == "merge")
          and numeric["raw_stray_fragments"] == stray
          and numeric["silent_stray_fragments"] == stray-int(name in ("sign_warning","both_warning")),
          "Unexpected fragment attribution")
    attribution = {"repeated_number":"duplicate_link","split":"fragment","merge":"fragment",
                   "fraction":"unicode_number","roman":"unicode_number",
                   "attached_minus":"attached_sign",**dict.fromkeys(PLUS,"sign_fragment")}.get(name,"same")
    return dict(projection="shared",attribution=attribution,**attributed,ai_extra_numeric_words=extra,
                ai_silent_page=total["silent_pages"],silent_page_difference=different_risk,
                ai_field_errors=numeric["raw_error_fields"],
                ai_silent_fields=numeric["silent_fields"],ai_silent_extra_numeric_words=numeric["silent_extra_numeric_words"],
                ai_stray_fragments=numeric["raw_stray_fragments"],ai_silent_stray=numeric["silent_stray_fragments"],
                ai_delivered=total["automatic_predictions"],ai_correct=total["automatic_correct"])


def scenario(lab, issuer, data, turn, document, pin, name):
    from bench.pilot import evaluate,roster_digest

    check(roster_digest(document) == pin,"Changed roster")
    ref, = document["pages"]
    items = crops(data,name)
    original = deepcopy(items)
    result = lab.read(issuer,data["width"],data["height"],turn,items)
    check(items == original,"Mutated responses")
    charges = receipts(result,name)
    lines = adapter.observation(result,original,data,turn)
    obs = dict(id=ref["id"],sha256=ref["sha256"],status=result["status"],lines=lines,**warnings(ref,name))
    output = dict(version=adapter.VERSION,roster_sha256=pin,revision="scripted-90",pages=[obs])
    reading = evaluate(document,output)
    counts = reading["total"]
    projection = compare(name,ref,obs,counts,reading["pages"][ref["id"]]["events"])
    check(roster_digest(document) == pin,"Roster changed during replay")
    return dict(status=result["status"],stage=result["stage"],**projection,
                **{k:counts[k] for k in KEYS},**charges)


def run(data, reader, gateway):
    modules = (t,adapter,adapter.pilot_score,adapter.pilot_score.geometry,adapter.pilot_score.numbers)
    files = [Path(m.__file__) for m in modules]+[Path(__file__),Path(__file__).with_name("reader_pilot_sheet.py")]
    def sources():
        check(all(p.parent.resolve() == Path(__file__).parent.resolve() and not p.is_symlink()
                  for p in files),"Unexpected scoring sources")
        return {p.name:sha256(p.read_bytes()).hexdigest() for p in files}
    before = sources()
    with t.isolated(reader,gateway) as lab:
        frozen = {turn:adapter.roster(data,turn) for turn in adapter.TURNS}
        check(len({doc["pages"][0]["sha256"] for doc,_ in frozen.values()}) == len(frozen),
              "Not all rotations were distinct")
        contexts = {}
        for issuer in t.ISSUERS:
            for turn,(roster,pin) in frozen.items():
                contexts[issuer,turn] = {name:scenario(lab,issuer,data,turn,roster,pin,name) for name in LEDGER}
        base = next(iter(contexts.values()))
        check(all(value == base for value in contexts.values()),"Issuer or rotation disagreement")
        n = len(contexts)
        check(lab.distinct_ids == (4*len(LEDGER)-3)*n and before == sources(),"Identifier inventory or source drift")
        return dict(version="scripted-90",reader=t.READER,gateway=t.GATEWAY,source=adapter.SHEET,
                    reader_sources=t.READER_SOURCES,gateway_sources=t.GATEWAY_SOURCES,code=before,
                    issuer_contexts=len(t.ISSUERS),rotations=len(frozen),distinct_source_pages=1,
                    scenarios_per_context=len(LEDGER),pages_exercised=len(LEDGER)*n,
                    simulated_attempts=4*len(LEDGER)*n,registered_ids=lab.distinct_ids,
                    per_context=dict(stages=Counter(x["stage"] for x in base.values()),
                                     differing_safety=sum(x.get("silent_page_difference",False) for x in base.values()),
                                     projection=Counter(x["projection"] for x in base.values()),
                                     attribution=Counter(x["attribution"] for x in base.values() if "attribution" in x),
                                     statuses=Counter(x["status"] for x in base.values()),
                                     usage={k:sum(v[k] for v in base.values()) for k in base["intact"]
                                            if k.startswith(("native_usage","reader_usage"))}),
                    scenarios=base)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("--reader",required=True,type=Path)
    cli.add_argument("--gateway",required=True,type=Path)
    args = cli.parse_args()
    doc = adapter.page(sys.stdin.buffer.read(128*1024))
    print(json.dumps(run(doc,args.reader,args.gateway),allow_nan=False,sort_keys=True))
