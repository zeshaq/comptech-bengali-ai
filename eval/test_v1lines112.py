"""Checks for the text-only scoring of PaddleOCR v1 beside the scratch reader on the Blur 111 crops."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import pages104 as base
import blur111 as panel
import reader_formats as formats
import v1lines112 as v

N = len(v.ARMS)


class Text(unittest.TestCase):
    def test_constants_match_the_protocol(self):
        self.assertEqual((v.V1["repo"], v.V1["revision"], v.V1["prompt"], v.V1["batch_size"], v.V1["seed"]),
                         ("zeshaq/comptech-paddleocr-bangla", "89dff80b34cb7c70e914d75deb67d3ab414a3c02", "OCR:", 1, 42))
        self.assertEqual(v.V1["decode"], dict(do_sample=False, max_new_tokens=256, use_cache=True))
        self.assertEqual((v.WORDS_PERCENT, v.NUMERIC_PERCENT, v.READERS), (98, 99, ("v1", "scratch")))
        self.assertEqual((v.ARMS, v.SHARP, v.KNEE), (panel.ARMS, ("png", "jpeg48", "noise"),
                                                     ("blur085", "blur095", "blur105")))
        script = Path(__file__).resolve().parents[1] / "scripts" / "bench_ocr.py"
        self.assertEqual(hashlib.sha256(script.read_bytes()).hexdigest(), v.V1["script_sha256"])
        self.assertEqual(base.digest((Path(__file__).with_name("blur111.py")).read_bytes()), v.PINS["blur111.py"])

    def test_tokens_use_nfc_and_white_space_only(self):
        self.assertEqual(v.tokens("  a\tb \n"), ["a", "b"])
        self.assertEqual(v.tokens("ক\u09c7\u09be"), ["ক\u09cb"])
        self.assertEqual(v.tokens("১২,৩ 12,3"), ["১২,৩", "12,3"])
        self.assertEqual(v.tokens(""), [])
        self.assertEqual(v.tokens("Sender sender"), ["Sender", "sender"])
        self.assertEqual(v.tokens("12,300."), ["12,300."])

    def test_scratch_words_are_joined_in_order_without_positions(self):
        rows = [dict(id="a", words=[dict(text="১২", box=[9, 0, 12, 5], score=.5), dict(text="Sender", box=[0, 0, 5, 5])]),
                dict(id="b", words=[])]
        self.assertEqual(v.joined(rows), dict(a="১২ Sender", b=""))

    def test_matched_aligns_words_in_order(self):
        self.assertEqual(v.matched(list("abcd"), list("abcd")), ([True] * 4, []))
        self.assertEqual(v.matched(list("abcd"), list("axcde")), ([True, False, True, True], ["x", "e"]))
        self.assertEqual(v.matched(list("abcd"), list("bcda")), ([False, True, True, True], ["a"]))
        self.assertEqual(v.matched(list("ab"), []), ([False, False], []))
        self.assertEqual(v.matched(["12,300", "x"], ["12.300", "x"]), ([False, True], ["12.300"]))
        self.assertEqual(v.matched(["ab"], ["a", "b"]), ([False], ["a", "b"]))


class Counts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        formats.preflight()
        cls.ledger, cls.texts = [], {}
        for index in range(v.PAGES):
            spec = panel.design(index)
            gold = base.compose(spec)[1]
            for arm in v.ARMS:
                bands = [dict(id=f"{arm}-{index}-{i}", source=[0, row["box"][1] - 5, 1024, row["box"][3] + 5])
                         for i, row in enumerate(gold)]
                cls.ledger.append(dict(index=index, format=arm, gold=gold, error=None, bands=bands))
                cls.texts.update({band["id"]: row["text"] for band, row in zip(bands, gold)})
        cls.words = sum(len(row["words"]) for page in cls.ledger[:: N] for row in page["gold"])
        cls.lines = sum(len(page["gold"]) for page in cls.ledger[:: N])

    def first(self, arm, start, numeric):
        """The first page from `start` with a line of two or more words that has, or has no, numeric word."""
        for page in self.ledger:
            if page["format"] != arm or page["index"] < start:
                continue
            for band, row in zip(page["bands"], page["gold"]):
                words = [w["text"] for w in row["words"]]
                if any(base.numeric(w) for w in words) == numeric and len(words) > 1:
                    return page["index"], band["id"], words
        raise AssertionError("no such line")

    def test_exact_text_scores_everything(self):
        groups, outcomes = v.tally(self.ledger, self.texts)
        self.assertEqual(set(groups), set(v.ARMS) | {"sharp", "knee"})
        self.assertEqual(self.lines, 540)
        for arm in v.ARMS:
            self.assertEqual(dict(groups[arm]), dict(lines=540, lines_exact=540, words=self.words,
                                                     words_exact=self.words, numeric_words=408, numeric_exact=408,
                                                     extra_words=0, empty_lines=0, pages=48, pages_exact=48,
                                                     numeric_error_pages=0))
        self.assertEqual((groups["knee"]["pages"], groups["sharp"]["words"]), (144, 3 * self.words))
        self.assertEqual(len(outcomes), 48 * N)
        self.assertEqual(sum(len(o["number"]) for (arm, _), o in outcomes.items() if arm == "png"), 408)

    def test_each_kind_of_error_lands_in_the_right_count(self):
        texts = dict(self.texts)
        a, key, words = self.first("blur095", 0, True)
        number = next(i for i, w in enumerate(words) if base.numeric(w))
        texts[key] = " ".join(w + "9" if i == number else w for i, w in enumerate(words))  # a changed number
        b, key, words = self.first("blur095", a + 1, False)
        texts[key] = " ".join(words[:-1])                                                    # a dropped plain word
        _, key, words = self.first("png", 2, False)
        texts[key] = " ".join(words) + " 77"                                                 # an invented number
        _, key, words = self.first("noise", 3, False)
        texts[key] = ""                                                                      # an empty reading
        _, key, words = self.first("jpeg48", 4, True)
        texts[key] = "  ".join(words) + "\n"                                                 # spacing only
        _, key, words = self.first("blur125", 5, False)
        texts[key] = " ".join(reversed(words))                                               # the same words reordered
        groups, outcomes = v.tally(self.ledger, texts)
        soft = groups["blur095"]
        self.assertEqual((soft["lines_exact"], soft["words_exact"], soft["numeric_exact"], soft["extra_words"],
                          soft["pages_exact"], soft["numeric_error_pages"]),
                         (538, self.words - 2, 407, 1, 46, 1))
        clean = groups["png"]
        self.assertEqual((clean["lines_exact"], clean["words_exact"], clean["numeric_exact"], clean["extra_words"],
                          clean["pages_exact"], clean["numeric_error_pages"]), (539, self.words, 408, 1, 47, 1))
        empty = groups["noise"]
        self.assertEqual((empty["empty_lines"], empty["lines_exact"], empty["pages_exact"],
                          empty["numeric_error_pages"]), (1, 539, 47, 0))
        self.assertEqual(dict(groups["jpeg48"]), dict(groups["blur065"]))
        swapped = groups["blur125"]
        self.assertEqual((swapped["lines_exact"], swapped["pages_exact"], swapped["numeric_error_pages"]), (539, 47, 0))
        self.assertLess(swapped["words_exact"], self.words)
        self.assertEqual((groups["knee"]["numeric_error_pages"], groups["sharp"]["numeric_error_pages"]), (1, 1))
        self.assertEqual(outcomes["blur095", a]["sound"], [False])
        self.assertEqual(outcomes["blur095", b]["sound"], [True])
        self.assertEqual(outcomes["blur095", b]["page"], [False])
        before = v.tally(self.ledger, self.texts)[1]
        change = v.paired(before, outcomes)
        self.assertEqual((change["knee"]["sound_lost"], change["knee"]["number_lost"], change["knee"]["line_lost"],
                          change["knee"]["page_lost"]), (1, 1, 2, 2))
        self.assertEqual((change["sharp"]["sound_lost"], change["sharp"]["number_lost"], change["sharp"]["line_lost"]),
                         (1, 0, 2))
        back = v.paired(outcomes, before)
        self.assertEqual((back["knee"]["sound_gained"], back["knee"]["number_gained"], back["knee"]["sound_lost"]),
                         (1, 1, 0))

    def test_a_crop_that_does_not_hold_its_line_is_refused(self):
        ledger = deepcopy(self.ledger[:1])
        ledger[0]["bands"][0]["source"][3] = ledger[0]["gold"][0]["box"][3] - 1
        with self.assertRaises(ValueError):
            list(v.lines(ledger))
        ledger = deepcopy(self.ledger[:1])
        ledger[0]["bands"].pop()
        with self.assertRaises(ValueError):
            list(v.lines(ledger))

    def test_the_verdict_applies_both_lines(self):
        def groups(words, numeric, knee):
            return dict(sharp=dict(words_exact=words, words=1000, numeric_exact=numeric, numeric_words=200),
                        knee=dict(numeric_error_pages=knee))
        scratch = groups(1000, 200, 40)
        self.assertEqual(v.verdict(groups(980, 198, 20), scratch)["sharp"]["met"], True)
        self.assertEqual(v.verdict(groups(979, 200, 20), scratch)["sharp"]["met"], False)
        self.assertEqual(v.verdict(groups(1000, 197, 20), scratch)["sharp"]["met"], False)
        self.assertEqual(v.verdict(groups(900, 100, 20), scratch)["knee"], dict(scratch=40, v1=20, met=True))
        self.assertEqual(v.verdict(groups(900, 100, 21), scratch)["knee"]["met"], False)


class Run(unittest.TestCase):
    def write(self, change=lambda summary, predictions: None):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        inputs, run = folder / "inputs", folder / "run"
        inputs.mkdir()
        run.mkdir()
        rows = [dict(id="%064x" % i, img="%064x.png" % i, image_sha256="%064x" % i, width=1024, height=50)
                for i in range(3)]
        blind = b"".join(base.encode(r) for r in rows)
        (inputs / "manifest.jsonl").write_bytes(blind)
        predictions = [dict(r, engine=v.V1["repo"], revision=v.V1["revision"], raw_hyp=f" line {i} ", hyp=f"line {i}",
                            tokens=4, truncated=False, prompt_tokens=9) for i, r in enumerate(rows)]
        predictions[2].update(raw_hyp="", hyp="")
        summary = dict(v.V1, input_sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(), n=3,
                       gpu="NVIDIA L40S", torch="2.8.0+cu128", empty=1, truncated=0, seconds=1.5,
                       peak_reserved_mib=1900.0, gpu_uuid="GPU-x")
        change(summary, predictions)
        (run / "summary.json").write_text(json.dumps(summary, indent=2))
        (run / "predictions.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in predictions))
        return run, inputs, base.digest(blind)

    def test_a_complete_run_gives_one_text_per_crop(self):
        proof, texts = v.load_v1(*self.write())
        self.assertEqual(list(texts.values()), ["line 0", "line 1", ""])
        self.assertEqual((proof["count"], proof["empty"], proof["truncated"]), (3, 1, 0))

    def test_a_run_with_another_model_order_or_script_is_refused(self):
        def other_model(summary, predictions):
            summary["revision"] = "0" * 40

        def other_script(summary, predictions):
            summary["script_sha256"] = "0" * 64

        def other_prompt(summary, predictions):
            summary["prompt"] = "Spotting:"

        def swapped(summary, predictions):
            predictions[0], predictions[1] = predictions[1], predictions[0]

        def missing(summary, predictions):
            predictions.pop()

        def miscounted(summary, predictions):
            summary["empty"] = 0

        for change in (other_model, other_script, other_prompt, swapped, missing, miscounted):
            with self.assertRaises(ValueError, msg=change.__name__):
                v.load_v1(*self.write(change))
        run, inputs, expected = self.write()
        with self.assertRaises(ValueError):
            v.load_v1(run, inputs, "0" * 64)


if __name__ == "__main__":
    unittest.main()
