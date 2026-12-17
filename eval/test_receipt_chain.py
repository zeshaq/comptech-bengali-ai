"""Invent small private pairs in memory. No model, frozen receipts, prior cases or files."""
from copy import deepcopy
import hashlib
import json
import unittest

import receipt_chain as chain

NUMBER, AMOUNT, DATE = chain.FIELDS


def synthetic(kind="value", repeated=False):
    """Invent two receipts independently of the rendering and extraction code."""
    refs, docs, observed = {}, [], []
    for member in ("A", "B"):
        second = member == "B"
        omitted = kind == "absent" or (kind == "role" and second)
        number = "০০৯৮" if kind == "value" and second else "০০৯৭"
        other = "৮৬৩২" if second else "৮৬৩১"
        lines = [
            ("membership" if omitted else "receipt_number", None if omitted else NUMBER,
             "ক্লাব নম্বর:" if omitted else "রসিদ নম্বর:", number),
            ("grand_total", AMOUNT, "মোট:", "৫৫.৫০ টাকা"),
            ("issue_date", DATE, "রসিদের তারিখ:", "০৮/০৩/২০২৬"),
        ]
        if kind in ("distractor", "absent"):
            lines.append(("order", None, "সূচি কোড:", other))
        if repeated:
            lines += [("notebook_price", None, "দর এক:", "A12"), ("pen_price", None, "দর দুই:", "A12")]
        keys, roles, labels = [], [], []
        offset = 0
        targets = dict.fromkeys(chain.FIELDS)
        for role, field, prefix, value in lines:
            label = prefix + " " + value
            key = hashlib.sha256(("sample-frame-" + label).encode()).hexdigest()
            keys.append(key)
            labels.append(label)
            words = [dict(text=w, box=[20*i+1, 1, 20*i+17, 17]) for i, w in enumerate(label.split())]
            refs[key] = dict(id=key, img=key + ".png", image_sha256=key, width=180, height=22,
                             label=label, words=words)
            roles.append(dict(role=role, field=field, first=len(prefix.split()), stop=len(words),
                              start=offset+len(prefix)+1, end=offset+len(label)))
            offset += len(label) + 1
            if field:
                targets[field] = value
        edits = dict(value=(0, 2), role=(0, 0), distractor=(3, 2), absent=(3, 2))
        i, j = edits[kind]
        docs.append(dict(id="private-" + member, pair="private", member=member, style="test",
                         focus=NUMBER, duplicate=repeated, kind=kind, lines=keys, source="\n".join(labels),
                         roles=roles, reference=targets, changed_line=i, changed_word=j))
    for r in refs.values():
        ident = {k: r[k] for k in chain.geometry.IDENTITY}
        observed.append(dict(ident, words=[dict(deepcopy(w), score=.75) for w in r["words"]],
                             gaps=[], contrast=210, extent=[]))
    rows = [dict(key=d["id"], tokens=28, text=json.dumps(d["reference"]), stopped=True) for d in docs]
    return list(refs.values()), docs, observed, {"frozen": dict(source=rows, ocr=deepcopy(rows))}


def answer(data, name, i, **changes):
    key = data[3]["frozen"][name][i]
    key["text"] = json.dumps(dict(json.loads(key["text"]), **changes))


class TestReceiptChain(unittest.TestCase):
    def test_exact_evidence_and_review_coverage(self):
        data = synthetic()
        out = chain.compare(*data)
        self.assertEqual(out["ocr"]["distinct"]["images"], 4)
        self.assertEqual(out["ocr"]["occurrences"]["images"], 6)
        self.assertEqual(out["ocr"]["edited_word"]["value"]["both_exact"], 1)
        for arm in (out["deterministic"], out["models"]["frozen"]):
            for view in chain.VIEWS:
                stats = arm[view]
                for key in ("exact", "unique_exact", "evidence_exact", "surviving", "surviving_exact"):
                    self.assertEqual(stats["receipts"][key], 2)
                self.assertEqual(stats["pairs"]["all"]["change_exact"], 1)
                self.assertEqual(stats["pairs"]["all"]["both_exact"], 1)
                self.assertEqual(stats["fields"]["role_copy"], 6)
                for gate in stats["reviews"].values():
                    self.assertEqual(gate["counts"]["retained_exact"], 2)
        report = json.dumps(out, ensure_ascii=False)
        self.assertFalse(any(x in report for x in ("private-", "০০৯৭", data[0][0]["id"], "৫৫.৫০")))

    def test_right_value_wrong_geometry(self):
        data = synthetic()
        data[2][1]["words"][1]["box"] = [85, 2, 102, 18]
        out = chain.compare(*data)
        metric = out["ocr"]["distinct"]
        self.assertEqual(metric["missed"], 1)
        self.assertEqual(metric["extra"], 1)
        self.assertEqual(metric["position_errors"], 1)
        self.assertEqual(metric["missing_digit_count"], 4)
        self.assertEqual(metric["extra_digit_count"], 4)
        self.assertEqual(metric["digit_edits"], 8)
        self.assertEqual(metric["word_edits"], 0)
        ocr = out["models"]["frozen"]["ocr"]
        self.assertEqual(ocr["receipts"]["exact"], 2)
        self.assertEqual(ocr["receipts"]["unique_exact"], 2)
        self.assertEqual(ocr["receipts"]["evidence_exact"], 0)
        self.assertEqual(ocr["by_field"][AMOUNT]["exact_without_role"], 2)
        self.assertEqual(out["ocr"]["by_field"][AMOUNT]["value_located"], 0)

    def test_copy_corruption_guess_and_script_change(self):
        data = synthetic()
        data[2][0]["words"][2]["text"] = "0097"
        data[2][3]["words"][2]["text"] = "০৯৮"
        answer(data, "ocr", 0, **{NUMBER: "0097"})
        out = chain.compare(*data)
        words = out["ocr"]["distinct"]
        self.assertEqual(words["digit_script_only"], 1)
        self.assertEqual(words["dropped_zero"], 1)
        self.assertEqual(words["digit_edits"], 5)
        self.assertEqual(words["digit_value_edits"], 1)
        model = out["models"]["frozen"]
        fields = model["ocr"]["by_field"][NUMBER]
        self.assertEqual(fields["corrupt_copy"], 1)
        self.assertEqual(fields["digit_script_only"], 1)
        self.assertEqual(fields["exact_without_quote"], 1)
        self.assertEqual(out["ocr"]["by_field"][NUMBER]["dropped_leading_zero"], 1)
        self.assertEqual(fields["unsupported"], 1)
        self.assertEqual(fields["exact_without_role"], 1)
        self.assertEqual(fields["exact"], 1)
        self.assertEqual(fields["evidence_exact"], 0)
        self.assertEqual(model["transition"]["receipts"]["lost"], 1)
        self.assertEqual(model["transition"]["pairs"]["lost"], 1)
        self.assertEqual(model["transition"]["receipts"]["evidence_lost"], 2)

    def test_wrong_role_despite_literal_and_missing_false_fill(self):
        data = synthetic("role")
        answer(data, "ocr", 0, **{NUMBER: data[1][0]["reference"][DATE]})
        answer(data, "ocr", 1, **{NUMBER: data[1][0]["reference"][NUMBER]})
        model = chain.compare(*data)["models"]["frozen"]
        number = model["ocr"]["by_field"][NUMBER]
        self.assertEqual(number["unique"], 2)
        self.assertEqual(number["wrong_role"], 2)
        self.assertEqual(number["false_fill"], 1)
        self.assertEqual(number["wrong_value"], 1)
        self.assertEqual(model["source"]["pairs"]["role"]["focus_exact_both"], 1)
        self.assertEqual(model["ocr"]["pairs"]["role"]["focus_exact_both"], 0)

    def test_separate_distractors_and_stable_absence(self):
        data = synthetic("absent", True)
        answer(data, "ocr", 1, **{NUMBER: "A12"})
        result = chain.compare(*data)
        out = result["models"]["frozen"]["ocr"]
        self.assertEqual(out["by_field"][NUMBER]["ambiguous"], 1)
        self.assertEqual(out["by_field"][NUMBER]["correct_null"], 1)
        self.assertEqual(out["pairs"]["repeated"]["spurious_change"], 1)
        self.assertEqual(out["pairs"]["repeated"]["focus_false_fill"], 1)
        self.assertEqual(out["pairs"]["absent"]["one_exact"], 1)
        self.assertEqual(out["reviews"]["role"]["counts"]["retained"], 0)
        stable = chain.compare(*synthetic("distractor"))["models"]["frozen"]["ocr"]
        self.assertEqual(stable["pairs"]["distractor"]["stable_exact"], 1)

    def test_unrecognized_role_and_ocr_gain(self):
        data = synthetic()
        data[2][1]["words"][0]["text"] = "হার:"
        answer(data, "source", 0, **{AMOUNT: None})
        model = chain.compare(*data)["models"]["frozen"]
        self.assertEqual(model["transition"]["receipts"]["gained"], 1)
        self.assertEqual(model["ocr"]["fields"]["unique_exact"], 6)
        self.assertEqual(model["ocr"]["fields"]["evidence_exact"], 4)
        self.assertEqual(model["ocr"]["receipts"]["surviving"], 0)
        self.assertEqual(model["ocr"]["reviews"]["agreement"]["counts"]["retained"], 0)

    def test_empties_kept_and_later_spans_shift(self):
        data = synthetic()
        data[2][0]["words"][1]["text"] = ""
        data[2][1]["words"] = []
        raw = chain.ocr_text(data[1][0], {r["id"]: r for r in data[2]})
        self.assertIn("  ", raw)
        self.assertIn("\n\n", raw)
        out = chain.compare(*data)
        self.assertEqual(out["ocr"]["distinct"]["empty_regions"], 1)
        self.assertEqual(out["ocr"]["distinct"]["missed"], 3)
        fields = out["models"]["frozen"]["ocr"]["by_field"]
        self.assertEqual(fields[DATE]["evidence_exact"], 2)
        self.assertEqual(fields[AMOUNT]["unsupported"], 2)
        self.assertEqual(fields[NUMBER]["exact_without_role"], 1)

    def test_caps_invalid_json_schema_and_abstention(self):
        data = synthetic("role")
        rows = data[3]["frozen"]
        rows["source"][0].update(tokens=128, stopped=False)
        rows["source"][1].update(text="{}")
        rows["ocr"][0].update(text='{"a":1,"a":2}')
        rows["ocr"][1].update(text="[]", tokens=128, stopped=False)
        out = chain.compare(*data)["models"]["frozen"]
        for key in chain.VIEWS:
            self.assertEqual(out[key]["receipts"]["caps"], 1)
            self.assertEqual(out[key]["receipts"]["invalid_schema"], 1)
            self.assertEqual(out[key]["receipts"]["exact"], 0)
            self.assertEqual(out[key]["fields"]["unavailable"], 6)
            self.assertEqual(out[key]["fields"]["correct_null"], 0)
            self.assertEqual(out[key]["fields"]["false_fill"], 0)
        self.assertEqual(out["ocr"]["receipts"]["invalid_json"], 1)
        self.assertEqual(out["source"]["receipts"]["schema"], 1)

    def test_identity_stop_boundary_and_multiple_models(self):
        data = synthetic()
        data[3]["second"] = deepcopy(data[3]["frozen"])
        data[3]["second"]["ocr"][0].update(tokens=128, stopped=True)
        data[3]["second"]["ocr"][1].update(text="no JSON")
        before = deepcopy(data)
        result = chain.compare(*data)
        self.assertEqual(result["models"]["second"]["ocr"]["receipts"]["exact"], 1)
        self.assertEqual(result["models"]["frozen"]["ocr"]["receipts"]["exact"], 2)
        self.assertTrue(data == before)

    def test_geometry_at_iou_cutoff_and_empty_slot(self):
        data = synthetic()
        box = data[2][0]["words"][2]["box"]
        box[2] = box[0] + 8
        self.assertEqual(chain.compare(*data)["ocr"]["distinct"]["missed"], 0)
        box[2] -= 1
        self.assertEqual(chain.compare(*data)["ocr"]["distinct"]["missed"], 1)
        data[2][0]["words"][2]["text"] = ""
        self.assertEqual(chain.compare(*data)["ocr"]["by_field"][NUMBER]["role_quote"], 1)

    def test_invalid_order_fields_outputs_and_spans(self):
        for edit in (lambda x: x[2].reverse(), lambda x: x[1].reverse(),
                     lambda x: x[2][0]["words"][0].update(score=2.),
                     lambda x: x[1][0]["roles"][0].update(start=0),
                     lambda x: x[1][0].update(changed_word=0),
                     lambda x: x[3]["frozen"]["source"].pop(),
                     lambda x: x[3]["frozen"].pop("ocr"),
                     lambda x: x[3].update(frozen=None),
                     lambda x: x[3]["frozen"]["ocr"][1].update(stopped=False),
                     lambda x: x[3]["frozen"]["ocr"][0].update(tokens=True),
                     lambda x: x[3]["frozen"]["ocr"][0].update(tokens=129),
                     lambda x: x[3]["frozen"]["ocr"].reverse()):
            data = synthetic()
            edit(data)
            with self.assertRaises(ValueError):
                chain.compare(*data)
