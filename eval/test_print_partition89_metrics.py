"""Invented pixels, contacts, source reuse and gates. No study files or model needed."""
from collections import Counter
from copy import deepcopy
from decimal import Decimal
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import print_partition89_metrics as s
else:
    import print_partition89_metrics as s


def word(text, a, b, score=1):
    return dict(text=text, box=[a, 4, b, 18], score=score)


def observation(gold, mask, words, codes=()):
    """Allow faint words to have real ink but no detected support."""
    def paint(items):
        data = np.zeros((30, 180), dtype=bool)
        for obj in items:
            a, y, b, v = obj["box"]
            data[y:v, a:b] = True
        return data
    line = s.ink.Line.observe(np.where(paint(mask), 12, 237).astype(np.uint8))
    ref = dict(words=gold, roles=["code" if j in codes else "item" for j in range(len(gold))],
               code_indices=list(codes), blank=not gold)
    rows = words if isinstance(words, dict) else {seed: words for seed in s.SEEDS}
    return s.observe(ref, rows, line, paint(gold) | paint(mask), s.opportunities(gold, line))


class Geometry(unittest.TestCase):
    def test_one_gap_spanning_two_spaces_owns_only_the_left(self):
        a, b, c = word("A", 1, 11), word("01", 15, 22), word("01", 28, 38)
        missing = observation([a, b, c], [a, c], [a, c], [1, 2])
        geom = missing.geometry
        self.assertEqual((geom["spaces"], geom["candidates"], geom["correct_cuts"]), (2, 1, 1))
        self.assertEqual((geom["collision_gaps"], geom["collision_misses"], geom["missed_cuts"]), (1, 1, 1))
        self.assertEqual((geom["spaces_without_gap"], geom["reachable_spaces"], geom["central_cut"]), (0, 1, 0))
        self.assertEqual([t["right_missed"] for t in missing.terms], [0, 1, 0])
        self.assertEqual([t["left_missed"] for t in missing.terms], [0, 0, 1])
        self.assertEqual((geom["all_reachable"], geom["oracle_partition"], geom["partition_exact"]), (0, 0, 0))
        whole = observation([a, b, c], [a, c], [word("A", 1, 38)], [1, 2])
        movement = s.compare(whole, missing).geometry
        self.assertEqual((movement["fixed_miss"], movement["new_false"]), (1, 0))

    def test_half_open_midpoint_and_iou(self):
        gold = [word("A", 1, 11), word("B", 21, 31)]
        for gap, hit in (((15, 16), 0), ((16, 17), 1), ((15, 17), 1), ((17, 18), 0)):
            items = [word("A", 1, gap[0]), word("B", gap[1], 31)]
            g = observation(gold, items, items).geometry
            self.assertEqual((g["reachable_spaces"], g["oracle_partition"], g["partition_exact"]), (hit,)*3)
            self.assertEqual((g["unreachable_spaces"], g["false_cuts"], g["missed_cuts"]), (1-hit,)*3)
        for right, exact in ((6, 1), (5, 0)):
            items = [word("A", 1, right), gold[1]]
            g = observation(gold, items, items).geometry
            self.assertEqual((g["all_reachable"], g["oracle_partition"], g["partition_exact"]), (1, exact, exact))
        self.assertEqual(observation(gold, [], []).geometry["spaces_without_gap"], 1)

    def test_oracle_bounds_every_reachable_partition(self):
        gold = [word("01", 2, 23), word("09", 30, 54), word("N", 62, 72)]
        parts = [word("", *span) for span in ((2, 11), (14, 23), (30, 43), (45, 54), (62, 72))]
        exact = 0
        for flags in product((False, True), repeat=4):
            starts = [0]+[i+1 for i,flag in enumerate(flags) if flag]+[5]
            words = [word("", parts[a]["box"][0], parts[b-1]["box"][2]) for a,b in zip(starts, starts[1:])]
            result = observation(gold, parts, words, [0, 1])
            g = result.geometry
            exact += g["partition_exact"]
            self.assertEqual(g["oracle_partition"], 1)
            self.assertEqual(g["false_cuts"], flags[0]+flags[2])
            self.assertEqual(g["missed_cuts"], 2-flags[1]-flags[3])
            self.assertEqual(result.reads[1217]["complete"], 0)
        self.assertEqual(exact, 1)

    def test_unreachable_or_reader_dependent_boxes(self):
        a, b = word("A", 1, 11), word("B", 21, 31)
        with self.assertRaisesRegex(ValueError, "Reader-dependent"):
            observation([a, b], [a, b], {1217:[a,b], 1218:[a], 1219:[a,b]})
        with self.assertRaisesRegex(ValueError, "Unreachable"):
            observation([a, b], [a, b], [a, word("B", 22, 31)])
        with self.assertRaisesRegex(ValueError, "ordered"):
            observation([b, a], [a, b], [a, b])


class Readings(unittest.TestCase):
    def test_one_reader_loses_while_another_gains(self):
        a, b = word("০১", 1, 14), word("০১", 18, 31)
        bad = [a, dict(b, text="01")]
        before = observation([a,b], [a,b], {1217:[a,b], 1218:bad, 1219:bad}, [0,1])
        after = observation([a,b], [a,b], {1217:bad, 1218:bad, 1219:[a,b]}, [0,1])
        change = s.compare(before, after)
        self.assertEqual(sum(change.reads[k]["pair_exact_lost"] for k in s.SEEDS), 1)
        self.assertEqual(change.geometry["pair_exact_lost_any"], 1)
        self.assertEqual(change.geometry["pair_exact_gained_any"], 1)
        self.assertEqual(change.reads[1217]["digit_exact_lost"], 1)
        self.assertEqual(change.reads[1217]["digit_value_lost"], 0)
        self.assertEqual(change.reads[1217]["literal_lost"], 1)
        self.assertEqual(change.reads[1217]["digit_script_only_gained"], 1)
        self.assertEqual(change.details[1217][1]["script_only_gained"], 1)
        self.assertEqual(change.details[1217][1]["high_wrong_matched_gained"], 1)
        self.assertEqual(change.details[1219][1]["high_wrong_matched_lost"], 1)
        self.assertEqual(after.reads[1217]["script_only"], 1)
        self.assertEqual(after.reads[1217]["high_wrong_matched"], 1)
        self.assertEqual(after.geometry["pair_separate"], 1)
        merged = observation([a,b], [a,b], [word("০১০১", 1, 31)], [0,1])
        self.assertEqual(s.compare(after, merged).reads[1219]["exact_pair_to_join"], 1)

    def test_split_still_matched_with_extra_digit(self):
        a = word("09", 1, 40)
        parts = [word("09", 1, 25), word("9", 29, 40, Decimal(".99"))]
        full = observation([a], parts, [a], [0])
        broken = observation([a], parts, parts, [0])
        self.assertEqual(broken.geometry["single_split"], 1)
        for k in s.SEEDS:
            c = broken.reads[k]
            self.assertEqual((c["correct"], c["complete"], c["single_exact"]), (1, 0, 0))
            self.assertEqual((c["extra_digits"], c["high_extra"], c["high_wrong_matched"]), (1, 1, 0))
        change = s.compare(full, broken)
        self.assertEqual(change.geometry["single_exact_lost_any"], 1)
        self.assertEqual(sum(change.reads[k]["single_exact_lost"] for k in s.SEEDS), 3)

    def test_punctuation_dropped_zero_blank_and_omission(self):
        a = word("০১.৫০", 1, 40)
        c = observation([a], [a], {1217:[dict(a,text="০১৫০")], 1218:[dict(a,text="১.৫০")],
                                    1219:[dict(a,text="১.৫", score=Decimal(".989999"))]})
        self.assertEqual((c.reads[1217]["correct"], c.reads[1217]["digit_exact"]), (0, 1))
        self.assertEqual(c.reads[1218]["dropped_zero"], 1)
        self.assertEqual(c.reads[1219]["high_wrong"], 0)
        self.assertEqual(s.compare(c, observation([a], [a], [a])).reads[1218]["dropped_zero_lost"], 1)
        self.assertEqual(observation([a], [], []).reads[1218]["missed"], 1)
        self.assertEqual(observation([], [], []).reads[1218]["blank_correct"], 1)
        empty = observation([], [a], [dict(a,text="")]).reads[1218]
        self.assertEqual((empty["blank_correct"], empty["blank_regions"], empty["blank_text"]), (0, 1, 0))
        self.assertEqual((empty["high_extra"], empty["high_wrong_matched"]), (1, 0))

    def test_high_score_matched_wrong_emission_and_extra_are_distinct(self):
        a, b = word("A", 1, 26), word("B", 33, 50)
        parts = [word("1", 1, 19), word("2", 21, 26), b]
        problem = observation([a, b], parts, parts)
        fixed = observation([a, b], parts, [a, b])
        move = s.compare(problem, fixed)
        counts = problem.reads[1217]
        self.assertEqual((counts["high_wrong"], counts["high_wrong_matched"], counts["high_extra"]), (2, 1, 1))
        self.assertEqual(move.reads[1217]["high_wrong_matched_lost"], 1)
        self.assertEqual(move.reads[1217]["unexpected_digit_words_lost"], 1)
        self.assertEqual(move.details[1217][1]["high_wrong_matched_lost"], 0)


def fixture(variant):
    """Two page groups of 82 and 86 words respectively, with controllable cut errors."""
    panel = s.metric.panel
    cfg = dict(dimensions=[164, 32], group="rectangle"+str(variant), ruled=bool(variant),
               paper="strong", order=[*panel.k.KINDS,"negative","target"])
    rows, pixels, bands = [], {}, {}
    streams = {a:{k:[] for k in s.SEEDS} for a in s.ARMS}
    for kind in cfg["order"]:
        for view in (panel.k.CODES if kind == "target" else ("negative",) if kind == "negative" else panel.k.VIEWS):
            values = ["Q"]*(0 if kind == "negative" else 3 if kind == "bn" else 4)
            roles = ["item"]*len(values)
            if kind == "target":
                slot = 4*variant
                code = ["01","01"] if view.endswith("two") else ["0101"]
                values[slot:slot] = code
                roles[slot:slot] = ["code"]*len(code)
            if kind == "amount":
                values[0], roles[0] = ("০৯" if variant else "09"), "number"
            if kind == "mixed" and variant:
                values.append("A09")
                roles.append("stock")
            words = [word(label, 4+22*j, 16+22*j) for j,label in enumerate(values)]
            image, paper = panel.canvas(cfg,kind)
            for item in words:
                image.paste(30,item["box"])
            if (kind,view) == ("bn","uneven"):
                image.paste(image.getpixel((0,0)),[9,4,11,18])
            key = kind+view
            item = dict(id=key,img=key+".png",image_sha256=key,width=image.width,height=image.height)
            ref = dict(item,words=words,roles=roles,group=cfg["group"],face="Sans",paper=paper,
                       kind=kind,view=view,blank=not words,script="ascii",
                       code_indices=[j for j,r in enumerate(roles) if r == "code"])
            rows.append((len(rows),ref,item))
            pixels[key] = np.asarray(image)
            bands[kind,view] = image,ref
            for arm in s.ARMS:
                reads = words
                if (kind,view) == ("en","compact") and arm == "varied":
                    reads = [word("QQ",4,38),*words[2:]]
                if (kind,view) == ("bn","uneven") and arm != "joint":
                    reads = [word("Q",4,9),word("",11,16),*words[1:]]
                for seed in s.SEEDS:
                    streams[arm][seed].append(json.dumps(dict(item,words=reads)).encode())
    pages = [panel.page_map(cfg,bands,p,q) for p in panel.k.VIEWS for q in panel.k.CODES]
    shifts = {key:s.metric.Tables() for key in s.PLAN}
    with patch.object(s.ink,"load_image",side_effect=lambda _,obj:pixels[obj["id"]]):
        report = s.group(Path("."),rows,pages,streams,shifts)
    return report, {key:value.result() for key,value in shifts.items()}


class Populations(unittest.TestCase):
    def test_aggregate_reuse_and_pair_balances(self):
        groups = [fixture(i) for i in (0,1)]
        outputs = {a:s.metric.Tables() for a in s.ARMS}
        changes = {k:s.metric.Tables() for k in s.PLAN}
        sources = {}
        for i in range(256):
            methods, shifts = groups[i%2]
            for a in outputs:
                outputs[a].merge(methods[a])
            for k in changes:
                changes[k].merge(shifts[k])
            sources[str(i)] = s.rate_data(methods)
        results = {k:t.result() for k,t in outputs.items()}
        paired = {k:t.result() for k,t in changes.items()}
        rates = s.estimate(sources)
        s.reconcile(results,paired,rates,16384+256)
        self.assertTrue(s.decision(rates,paired)["advance"])
        self.assertEqual(results["joint"]["pooled"]["placed"]["correct"],86016*3)
        self.assertEqual(results["joint"]["geometry"]["unique"]["oracle_partition"],5120)
        primary = rates["joint-varied"]
        self.assertEqual(primary["ordinary_partition"]["interval_pp"],[12.5,12.5])
        self.assertEqual(primary["pages"]["delta"],8*256*3)
        self.assertEqual(primary["missed_cuts"]["delta"],-256)
        self.assertEqual(primary["false_cuts"]["delta"],-256)
        self.assertEqual(rates["joint-unary"]["ordinary_partition"]["delta"],256)
        self.assertEqual(rates["unary-varied"]["ordinary_partition"]["delta"],256)
        paired["joint-varied"]["geometry"]["target"]["single_exact_lost_any"] = 1
        with self.assertRaises(ValueError):
            s.reconcile(results,paired,rates,16384+256)

    def test_common_draws_and_pooled_rates(self):
        values = {"x":[2,3,5,9],"v":[1,1,1,2],"k":[2,2,1,3],"w":[3,2,0,4]}
        data = {k:[v.copy() for _ in s.RATES] for k,v in values.items()}
        rates = s.estimate(data)
        rows = [values[k] for k in sorted(values)]
        samples = np.random.default_rng(8901).integers(0,4,(2000,4))
        for name,i,j in (("joint-varied",2,0),("joint-unary",2,1),("unary-varied",1,0)):
            draws = [100*sum(rows[x][i]-rows[x][j] for x in ids)/sum(rows[x][3] for x in ids)
                     for ids in samples]
            expected = np.percentile(draws,[2.5,97.5],method="linear").tolist()
            for key,value in rates[name].items():
                self.assertEqual(value["n"],18)
                self.assertEqual(value["interval_pp"],expected,key)
                self.assertEqual(value["up"]+value["down"]+value["tied"],4)
        with self.assertRaises(ValueError):
            s.estimate({"x":[[0,0,0,0] for _ in s.RATES]})
        with self.assertRaises(ValueError):
            s.estimate({"x":[[2,2,2,1] for _ in s.RATES]})

    def test_gates(self):
        key = "joint-varied"
        diffs = {key:{"geometry":{"target":Counter(single_exact_lost_any=0,pair_exact_lost_any=0)}}}
        point = {name:{"delta":-1 if name in ("missed_cuts","false_cuts") else 0} for name in s.RATES}
        point["ordinary_partition"]["interval_pp"] = [.01,1.]
        self.assertTrue(s.decision({key:point},diffs)["advance"])
        for rate,bad in (("missed_cuts",0),("false_cuts",0),("placed",-1),("pages",-1),
                         ("partition_compact",-1),("single_split",1),("pair_join",1)):
            trial = deepcopy(point)
            trial[rate]["delta"] = bad
            self.assertFalse(s.decision({key:trial},diffs)["advance"],rate)
        for prefix in ("single","pair"):
            trial = deepcopy(diffs)
            trial[key]["geometry"]["target"][prefix+"_exact_lost_any"] = 1
            self.assertFalse(s.decision({key:point},trial)["advance"])
        point["ordinary_partition"]["interval_pp"][0] = 0.
        self.assertFalse(s.decision({key:point},diffs)["primary_supported"])

    def test_pins_and_counts(self):
        with self.assertRaisesRegex(ValueError, "frozen study 89"):
            s.score(None, "f"*64, {}, {})
        for module,digest in s.PINS.items():
            self.assertEqual(s.ink.digest(Path(module.__file__)),digest)
        folder = Path(self.enterContext(TemporaryDirectory()))
        paths = {a:{k:folder/(a+str(k)) for k in s.SEEDS} for a in s.ARMS}
        pins = {a:{} for a in s.ARMS}
        for a,files in paths.items():
            for k,path in files.items():
                raw = b"{}\n"*5376
                path.write_bytes(raw)
                path.chmod(0o600)
                pins[a][k] = sha256(raw).hexdigest()
        self.assertEqual(len(s.files(paths,pins)["joint"][1219]),5376)
        path.write_bytes(b"{}\n"*5375)
        with self.assertRaises(ValueError):
            s.files(paths,pins)
        pins[a][k] = s.ink.digest(path)
        with self.assertRaises(ValueError):
            s.files(paths,pins)
        del paths[a][k]
        with self.assertRaises(ValueError):
            s.files(paths,pins)


if __name__ == "__main__":
    unittest.main()
