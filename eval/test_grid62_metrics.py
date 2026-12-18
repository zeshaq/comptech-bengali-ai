"""Only invented, in-memory polygons and observations. No model or real panel files."""
from copy import deepcopy
import json
from math import cos, radians, sin
import unittest

import grid62_metrics as m


def quad(box, angle=0):
    a,b,c,d = box
    t = radians(angle)
    return [[cos(t)*x+sin(t)*y,cos(t)*y-sin(t)*x] for x,y in ((a,b),(c,b),(c,d),(a,d))]


def source(view="grid", group=0, control="columns"):
    table, around = view in m.VIEWS[:4], view in ("surround","both")
    angle = -1.5 if view in ("tilt","both","control_tilt") else 0.
    kind = "table" if table else control
    page = dict(id=f"id-{group}-{view}",group=f"private-{group}",table=table,kind=kind,surrounded=around,
                view=view,angle=angle,shape=[2,3] if table else [0,0],blank=kind=="blank",cells=[],lines=[],
                surface="ruled" if kind=="blank" else "ink", width=350,height=255,face="NotoSerif-Bold",
                size=25,shade=60,rule_width=2)

    def add(x,y,role,text,key=None,part=0):
        words = [[x,y,x+20,y+12],[x+30,y+2,x+50,y+12]]
        box = [x,y,x+50,y+12]
        page["lines"].append(dict(ref=text,quad=quad(box,angle),box=box,words=[quad(q,angle) for q in words],
                                  word_boxes=words,cell=key,role=role,part=part))

    if around:
        add(145,8,"title","হাওয়া Tone")
    labels = iter(("শহর ০9","পথ 23","খাতা Lake","তীর ১২","শহর ০9"))
    if table:
        for r,c,span,n in ((0,0,2,1),(0,2,1,2),(1,0,1,1),(1,1,1,0),(1,2,1,1)):
            x,y = 20+100*c,40+80*r
            box = [x,y,x+100*span,y+80]
            page["cells"].append(dict(cell=[r,c],span=[1,span],count=n,quad=quad(box,angle),box=box))
            for part in range(n):
                add(x+8,y+9+part*40,"cell",next(labels),[r,c],part)
    elif not page["blank"]:
        for i in range(2):
            add(30,45+50*i,"item",next(labels))
    if around:
        add(144,224,"footer","মাটি Vine")
    return page


def observation(page, method="closed"):
    active = page["table"] and method != "v5"
    route = dict(structural=active,active=active,crops=[])
    if method == "closed" and active:
        route["cells"] = deepcopy(page["cells"])
    cells = {tuple(c["cell"]):c for c in page["cells"]}
    lines = []
    for i,r in enumerate(page["lines"]):
        a,b,c,d = r["box"]
        crop = dict(actual=quad([a-2,b-2,c+2,d+2],page["angle"]),id="private-pixels-"+r["ref"])
        if active and r["cell"] is not None:
            crop.update(cell=r["cell"][:],span=cells[tuple(r["cell"])]["span"][:],part=r["part"])
        route["crops"].append(crop)
        words = [dict(text=t,quad=deepcopy(q)) for t,q in zip(r["ref"].split(),r["words"],strict=True)]
        lines.append(dict(crop=i,text=r["ref"],quad=deepcopy(r["quad"]),words=words))
    return route,lines


def change(line,k,text):
    line["words"][k]["text"] = text
    line["text"] = " ".join(w["text"] for w in line["words"])


def records():
    data = []
    for i in range(32):
        for view in m.VIEWS:
            p = source(view,i,("ruled","detached","columns","blank")[i%4])
            routes, lines = {},{}
            for method in m.METHODS:
                routes[method],lines[method] = observation(p,method)
            if not i:
                if view == "surround":
                    change(lines["closed"][0],0,"synthetic-private-answer")
                if view == "both":
                    change(lines["closed"][1],0,"wrong")
                if view == "grid":
                    lines["v5"].pop(0)
                    change(lines["v5"][0],0,"wrong")
            data.append(dict(page=p,routes=routes,lines=lines))
    return data


class Geometry(unittest.TestCase):
    def test_original_equivalence_and_tilt(self):
        for view in ("grid","both","control_tilt"):
            p = source(view)
            route, lines = observation(p)
            counts, _ = m.quality(p,route,lines,"closed")
            old, _ = m.grid.quality(p,route,lines)
            for section, values in old.items():
                self.assertEqual({key:counts[section][key] for key in values},dict(values))
            self.assertEqual(counts["joint"]["ordered_complete"],1)
            self.assertEqual(counts["joint"]["inventory_proved"],int(p["table"]))
            self.assertEqual(counts["joint"]["empty_cells"],int(p["table"]))

    def test_duplicate_first_indices_ignore_text(self):
        p = source()
        route, lines = observation(p)
        route["crops"].append(deepcopy(route["crops"][0]))
        lines.append(dict(deepcopy(lines[0]),crop=len(lines)))
        change(lines[0],0,"wrong")
        counts, _ = m.quality(p,route,lines)
        for name,n in (("lines",1),("words",2)):
            self.assertEqual((counts[name]["extra"],counts[name]["duplicate"],counts[name]["split"]),(n,n,n))
            self.assertEqual(counts[name]["wrong"],1)
        self.assertEqual(counts["roles"]["repeated"]["joint"],1)
        self.assertEqual(counts["digits"]["extra_digit_words"],1)
        self.assertEqual(counts["labels"]["collisions"],1)

    def test_same_text_wrong_placement_or_order(self):
        p = source()
        route, lines = observation(p)
        lines[0]["words"],lines[4]["words"] = lines[4]["words"],lines[0]["words"]
        counts,_ = m.quality(p,route,lines)
        self.assertEqual((counts["lines"]["exact"],counts["words"]["exact"]),(5,10))
        self.assertEqual(counts["joint"]["lines_exact_with_words"],3)
        self.assertGreater(counts["words"]["inversions"],0)
        self.assertFalse(counts["joint"]["ordered_complete"])
        route, lines = observation(p)
        route["crops"].reverse()
        lines = [dict(line,crop=i) for i,line in enumerate(reversed(lines))]
        counts,_ = m.quality(p,route,lines)
        self.assertEqual((counts["lines"]["inversions"],counts["lines"]["inverted_items"]),(10,5))
        self.assertEqual(counts["joint"]["owned_exact"],5)
        self.assertEqual(counts["joint"]["cells_exact"],3)
        self.assertEqual(counts["joint"]["rows_exact"],0)
        self.assertFalse(counts["joint"]["positioned_complete"])

    def test_pair_order_requires_common_locations(self):
        p = source()
        route,lines = observation(p)
        _,a = m.quality(p,route,lines)
        route["crops"].reverse()
        backwards = [dict(line,crop=i) for i,line in enumerate(reversed(lines))]
        _,b = m.quality(p,route,backwards[1:])
        paired = m._paired(a,b)
        self.assertEqual((paired["line_order"]["n"],paired["line_order"]["lost"]),(6,6))
        self.assertEqual((paired["word_order"]["n"],paired["word_order"]["lost"]),(28,24))
        self.assertEqual(paired["exact_tag"]["lost"],1)

    def test_merged_and_split_word(self):
        p = source()
        route, lines = observation(p)
        a,b = lines[:2]
        union = [26,47,280,63]
        route["crops"][0]["actual"] = quad(union)
        both = dict(crop=0,quad=quad(union),words=a["words"]+b["words"],text=a["text"]+" "+b["text"])
        counts,_ = m.quality(p,route,[both,*lines[2:]])
        self.assertEqual(counts["words"]["exact"],10)
        self.assertEqual((counts["lines"]["merged"],counts["lines"]["extra"],counts["lines"]["missed"]),(1,1,2))
        self.assertEqual(counts["joint"]["lines_exact_with_words"],3)
        route, lines = observation(p)
        left = dict(text="ক",quad=quad([28,49,38,61]))
        right = dict(text="শহর",quad=quad([38,49,48,61]))
        lines[0]["words"][:1] = [left,right]
        change(lines[0],0,"ক")
        counts,_ = m.quality(p,route,lines)
        # Both fragments reach IoU exactly 0.5. Only the earlier one is matched.
        self.assertEqual((counts["words"]["split"],counts["words"]["duplicate"],counts["words"]["wrong"]),(1,1,1))

    def test_digit_script_value_and_extra_characters(self):
        p = source()
        route,lines = observation(p)
        change(lines[0],1,"০৯")
        change(lines[1],1,"x23")
        change(lines[2],0,"4")
        change(lines[4],1,"9")
        counts, _ = m.quality(p,route,lines)
        d = counts["digits"]
        self.assertEqual((d["digit_words"],d["digit_exact"],d["digit_value"],d["digit_script_only"]),(4,2,3,1))
        self.assertEqual((d["numeric_exact"],d["numeric_clean_value"],d["digit_exact_with_other_text"]),(1,2,1))
        self.assertEqual((d["leading_words"],d["leading_value"],d["dropped_zero"]),(2,1,1))
        self.assertEqual(d["unexpected_digit_words"],1)
        self.assertEqual(counts["scripts"]["mixed"]["digit_words"],2)
        self.assertEqual(counts["joint"]["positioned_complete"],1)
        self.assertFalse(counts["joint"]["ordered_complete"])

    def test_inventory_distinct_and_empty(self):
        p = source()
        route,lines = observation(p,"small")
        counts,_ = m.quality(p,route,lines,"small")
        self.assertEqual(counts["joint"]["structural_complete"],1)
        self.assertEqual(counts["inventory"]["empty_without_inventory"],1)
        self.assertEqual(counts["joint"]["structural_missing_empty_proof"],1)
        self.assertEqual(counts["joint"]["inventory_proved"],0)
        for mut in (dict(count=1),dict(span=[1,2]),dict(cell=[9,9])):
            route,lines = observation(p)
            route["cells"][3].update(mut)
            counts,_ = m.quality(p,route,lines,"closed")
            self.assertEqual(counts["inventory"]["contradiction"],1)
            self.assertEqual(counts["joint"]["structural_complete"],0)
        route,lines = observation(p)
        route["cells"][3]["quad"] = route["cells"][2]["quad"]
        counts,_ = m.quality(p,route,lines,"closed")
        self.assertEqual(counts["joint"]["structural_complete"],1)
        self.assertEqual(counts["joint"]["inventory_proved"],0)
        self.assertEqual(counts["inventory"]["empty_proved"],0)
        route["cells"] = []
        counts,_ = m.quality(p,route,lines,"closed")
        self.assertEqual(counts["joint"]["structural_complete"],0)

    def test_cell_labels_containment_and_surroundings(self):
        p = source("surround")
        for i, change_ in ((1,dict(span=[1,1])), (2,dict(part=1)), (1,dict(cell=[1,1])),
                           (1,dict(actual=quad([18,45,84,75]))),(1,dict(actual=quad([32,45,84,75]))),
                           (0,dict(cell=[9,9])), (6,dict(part=1))):
            route,lines = observation(p)
            route["crops"][i].update(change_)
            counts,_ = m.quality(p,route,lines,"closed")
            self.assertEqual(counts["joint"]["ordered_complete"],1)
            self.assertEqual(counts["joint"]["structural_complete"],0)
            self.assertEqual(counts["joint"]["owner_lines"],5)
            self.assertEqual(counts["labels"]["outside_tagged"],int(i in (0,6)))
            self.assertEqual(counts["joint"]["empty_tagged"],int(change_.get("cell")==[1,1]))
        route,lines = observation(p)
        route["crops"][3].pop("part")
        counts,_ = m.quality(p,route,lines,"closed")
        self.assertEqual(counts["labels"]["wrong_part"],1)
        self.assertEqual(counts["roles"]["surroundings"]["joint"],2)


class Endpoints(unittest.TestCase):
    def test_no_regions_and_extra_nonemitting_positive(self):
        p = source()
        route,lines = observation(p)
        route["crops"].append(dict(id="unused",actual=quad([0,0,10,10])))
        counts,_ = m.quality(p,route,lines)
        self.assertEqual(counts["activity"]["no_regions"],1)
        self.assertEqual(counts["words"]["ordered_exact_pages"],1)
        self.assertEqual(counts["lines"]["ordered_exact_pages"],1)
        self.assertFalse(counts["joint"]["ordered_complete"])
        self.assertFalse(counts["joint"]["structural_complete"])
        empty,_ = m.quality(p,route,[])
        self.assertEqual(empty["activity"]["no_regions"],6)
        self.assertEqual((empty["words"]["missed"],empty["lines"]["missed"]),(10,5))
        self.assertEqual(empty["digits"]["numeric_missed"],4)
        self.assertEqual(empty["digits"]["digit_exact"],0)

    def test_budget_boundary_uses_calls_not_unique_images(self):
        # Over-sized synthetic oracle isolates the ceiling, even if all crops read perfectly.
        for n in (16,17):
            p = source()
            c, line = p["cells"][0],p["lines"][0]
            p.update(cells=[],lines=[],shape=[1,n],width=220*n)
            for i in range(n):
                def shifted(q):
                    return [[x+210*i,y] for x,y in q]
                p["cells"].append(dict(c,cell=[0,i],quad=shifted(c["quad"]),span=[1,1]))
                p["lines"].append(dict(line,cell=[0,i],quad=shifted(line["quad"]),
                                       words=[shifted(q) for q in line["words"]]))
            route,lines = observation(p)
            for crop,r in zip(route["crops"],p["lines"],strict=True):
                crop["actual"] = r["quad"]
            self.assertEqual(len({v["id"] for v in route["crops"]}),1)
            counts,points = m.quality(p,route,lines,"closed")
            self.assertEqual(counts["activity"]["over_limit"],int(n>16))
            self.assertEqual(counts["words"]["exact"],2*n)
            for metric in ("ordered_complete","positioned_complete","structural_complete","inventory_proved"):
                self.assertEqual(counts["joint"][metric],1)
                self.assertEqual(counts["joint"][metric+"16"],int(n==16))
                self.assertEqual(len(points[metric+"16"][1]),int(n==16))

    def test_control_tag_and_unread_blank(self):
        p = source("control")
        route,lines = observation(p)
        route["crops"][0]["cell"] = [0,0]
        counts,_ = m.quality(p,route,lines)
        self.assertEqual(counts["joint"]["ordered_complete"],1)
        self.assertEqual(counts["joint"]["owner_lines"],0)
        self.assertEqual(counts["activity"]["false_tag_pages"],1)
        self.assertEqual(counts["activity"]["false_declaration"],0)
        self.assertEqual(counts["activity"]["false_label_pages"],1)
        p = source("control",control="blank")
        route,lines = observation(p)
        counts,_ = m.quality(p,route,lines)
        self.assertEqual(counts["activity"]["blank_zero_calls"],1)
        self.assertEqual(counts["joint"]["ordered_complete"],0)
        box = quad([5,5,20,20])
        route.update(structural=True,crops=[dict(id="unused",actual=box)])
        counts,_ = m.quality(p,route,[])
        self.assertEqual(counts["activity"]["blank_clean"],1)
        self.assertEqual(counts["activity"]["blank_zero_calls"],0)
        self.assertEqual(counts["activity"]["false_declaration"],1)
        for text in ("","৩"):
            line = dict(crop=0,quad=box,words=[dict(text=text,quad=box)],text=text)
            counts,_ = m.quality(p,route,[line])
            self.assertEqual(counts["activity"]["blank_clean"],0)
            self.assertEqual(counts["activity"]["blank_regions"],1)
            self.assertEqual(counts["activity"]["blank_text"],int(bool(text)))
            self.assertEqual(counts["words"]["extra"],1)
            self.assertEqual(counts["digits"]["extra_digit_words"],int(bool(text)))
            self.assertFalse(counts["joint"]["ordered_complete"])

    def test_reject_inconsistent_projection_input(self):
        p = source()
        route,lines = observation(p)
        for update in (dict(crop=False),dict(crop=1),dict(crop=-1),dict(text="rewritten"),
                       dict(quad=quad([1,1,1,2])),dict(quad=quad([0,0,3,4])[::-1]),
                       dict(quad=quad([0,float("inf"),5,9]))):
            with self.assertRaises(ValueError):
                m.quality(p,route,[dict(lines[0],**update),*lines[1:]])
        route["crops"][0]["part"] = False
        with self.assertRaises(ValueError):
            m.quality(p,route,lines)


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = m.score(records())

    def test_matched_aggregate(self):
        groups = self.report["groups"]
        self.assertEqual(self.report["sources"],32)
        self.assertEqual(groups["all"]["v5"]["activity"]["pages"],192)
        self.assertEqual(groups["tables"]["v5"]["activity"]["positive"],128)
        self.assertEqual(groups["controls"]["v5"]["activity"]["positive"],48)
        self.assertEqual(groups["blank"]["small"]["activity"]["blank_clean"],16)
        self.assertEqual(groups["tables"]["small"]["joint"]["structural_missing_empty_proof"],128)
        self.assertEqual(groups["tables"]["closed"]["joint"]["inventory_proved"],126)
        self.assertEqual(groups["tables"]["v5"]["joint"]["owned_exact"],0)
        facts = groups["grid"]["paired"]["closed-v5"]
        self.assertEqual((facts["lines"]["gained_from_miss"],facts["lines"]["gained_from_wrong"]),(1,1))
        self.assertEqual(facts["cell_joint"]["gained"],2)
        self.assertEqual(facts["ordered_complete"]["gained"],1)
        self.assertEqual(groups["both"]["paired"]["closed-small"]["lines"]["lost_to_wrong"],1)
        self.assertEqual(groups["both"]["paired"]["closed-small"]["inventory_proved"]["gained"],31)
        self.assertEqual(groups["all"]["closed"]["activity"]["distinct_images"],6)
        text = json.dumps(self.report,allow_nan=False,ensure_ascii=False)
        for secret in ("private-", "শহর", "synthetic-private-answer", "০9", "id-1-surround"):
            self.assertNotIn(secret,text)

    def test_common_body_axes_and_interaction(self):
        axes = self.report["axes"]["closed"]
        change = axes["tilt_surrounded"]
        self.assertEqual((change["joint"]["gained"],change["joint"]["lost"]),(1,1))
        self.assertEqual((change["cell_joint"]["n"],change["cell_joint"]["lost"]),(160,1))
        self.assertEqual(change["title_joint"]["gained"],1)
        self.assertEqual(axes["surround"]["ordered_complete"]["lost"],1)
        self.assertEqual(axes["surround"]["joint"]["lost"],0)
        self.assertEqual(axes["surround_tilted"]["joint"]["lost"],1)
        self.assertEqual(axes["control_tilt"]["blank_clean"]["both"],8)
        self.assertEqual(axes["control_tilt"]["joint"]["both"],48)
        self.assertEqual(axes["interaction"]["ordered_complete"]["delta"],0)
        self.assertNotIn("title_joint",axes["interaction"])
        interaction = axes["interaction"]["cell_joint"]
        self.assertEqual((interaction["delta"],interaction["negative"],interaction["groups"]),(-1,1,32))
        self.assertEqual(interaction["delta_pp"],-100/160)

    def test_no_missing_or_mutated_pairs(self):
        data = records()
        for invalid in (data[:-1],[data[0],*data[:-1]]):
            with self.assertRaises(ValueError):
                m.score(invalid)
        data[2]["page"]["lines"][1]["ref"] = "changed label"
        with self.assertRaisesRegex(ValueError,"Unpaired|Changed body"):
            m.score(data)


if __name__ == "__main__":
    unittest.main()
