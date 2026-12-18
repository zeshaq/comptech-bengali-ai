"""Small fabricated paired panels and transfer receipts. No labels, checkpoints or Torch needed."""
from decimal import Decimal
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from . import field_padding_study as s
else:
    import field_padding_study as s


class Scoring(unittest.TestCase):
    def test_retention_and_recognition(self):
        refs = [dict(sheet="private"+kind, group=x, view=v, kind=k, label="৪২" if k == "digits" else "")
                for x, kind in enumerate(("blank", "mixed"))
                for k in ("digits", kind) for v in s.m.panel.VIEWS]

        def read(mode, gate, seed):
            rows = []
            for ref in refs:
                kind = ref["kind"]
                text = ref["label"]
                if kind == "blank" and seed == 1218 and mode == "full_white":
                    text = "৯"
                if kind == "mixed":
                    text = "১"
                if kind == "digits" and ref["view"] == "small" and mode.startswith("full"):
                    text = "৪"
                if kind == "digits" and ref["view"] == "normal" and mode.startswith("ink"):
                    text = "৫"
                cut = ".49" if gate == "intruder" and kind == "mixed" else ".5"
                rows.append((text, Decimal(".99"), Decimal(cut)))
            return rows

        grid = {mode: {a: {k: read(mode, a, k) for k in s.m.SEEDS} for a in s.m.ARMS} for mode in s.MODES}
        score = s.compare(refs, grid, [[0, 0], [0, 1], [1, 1]])
        raw = score["raw"]
        change = raw["contrasts"]["ink_white_minus_full_white"]
        self.assertEqual((change["positive_exact"]["gained"], change["positive_exact"]["lost"]), (6, 6))
        self.assertEqual(change["positive_exact"]["delta_pp"], 0)
        self.assertEqual(change["changed_when_both_delivered"], 12)
        self.assertEqual(change["changed_hyp"], 15)
        self.assertEqual(change["small_exact"]["paired_95_pp"], [100., 100.])
        blank = raw["contrasts"]["full_border_minus_full_white"]["blank_1218"]
        self.assertEqual((blank["lost"], blank["gained"], blank["undefined_draws"]), (3, 0, 1))
        self.assertEqual(blank["paired_95_pp"], [-100., -100.])
        self.assertEqual(raw["interaction"]["blank_1218"]["delta_pp"], 100.)
        self.assertEqual(raw["interaction"]["small_exact"]["delta_pp"], 0.)
        self.assertEqual(raw["modes"]["full_white"]["slices"]["blank_leak_1218"], 3)
        self.assertEqual(raw["modes"]["full_white"]["slices"]["blank_n_1218"], 3)
        for mode in s.MODES:
            state = score["intruder_0.50"]["modes"][mode]
            self.assertEqual(state["all"]["mixed_leaked"], 0)
            self.assertEqual(state["all"]["accepted_exact"], 12)
            self.assertEqual(score["distinct_0.50"]["modes"][mode]["all"]["mixed_leaked"], 9)
        no_delivery = score["repeat_0.90"]["interaction"]["precision"]
        self.assertEqual(no_delivery, dict(undefined_draws=3, delta_pp=None, paired_95_pp=None))
        report = json.dumps(score, ensure_ascii=False, allow_nan=False)
        self.assertNotIn("private", report)
        self.assertNotIn("৪", report)

    def test_precision_interaction(self):
        positions = [(1, 3), (2, 5), (1, 2), (4, 5)]
        states = {mode: (dict(x=[x, x], y=[y, y]),) for mode, (x, y) in zip(s.MODES, positions)}
        result = s.interaction(states, "x", "y")
        self.assertAlmostEqual(result["delta_pp"], 100*((.8-.5)-(.4-1/3)))
        self.assertEqual(result["paired_95_pp"], [result["delta_pp"]]*2)


class Integrity(unittest.TestCase):
    def test_review_flags(self):
        item = dict(id="x", width=288, height=48)
        row = dict(id="x", box=[128, 8, 160, 40], border=160, detected=32, weak=57, high=9, low=6,
                   reason="ink", signal=True, touches_border=False, layout=[288, 48, 0, 0], discarded=0,
                   weak_discarded=0, cropped_pixels=0)
        s.validate_geometry(item, row)
        for changes in (dict(id="other"), dict(discarded=1), dict(weak_discarded=1),
                        dict(box=[0, 0, 32, 32]), dict(touches_border=True),
                        dict(layout=[288, 48, 1, 0]), dict(reason="no_signal")):
            with self.assertRaises(ValueError):
                s.validate_geometry(item, row | changes)
        scaled = row | dict(box=[136, 16, 152, 32], layout=[576, 96, -144, -24],
                            cropped_pixels=288*48-144*24, weak_discarded=7)
        s.validate_geometry(item, scaled)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"geometry.jsonl"
            path.write_text(json.dumps(scaled)+"\n")
            q = s.geometry(path, [item], [dict(kind="digits", view="small")])
            self.assertEqual(q["all"]["weak_discarded_pixels"], 7)
            self.assertEqual(q["by_view"]["small"]["ink"], 1)
            with self.assertRaises(ValueError):
                s.geometry(path, [], [])

    def test_transfer_and_byte_control(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root/"1217"
            dest.mkdir()
            models = dict(env={}, models={a+"-1217": {} for a in s.m.ARMS})
            for name in s.FILES[1:]:
                (dest/name).write_text(name)
            hashes = {name: s.old.digest(dest/name) for name in s.FILES[1:]}
            runs = {mode: dict(fitted=s.FIT, start=f"2026-01-01T00:00:{i:02d}+00:00",
                               batch_seconds=[.001]*27, peak_allocated=14, peak_reserved=16,
                               predictions={a: hashes[f"{mode}-{a}.jsonl"] for a in s.m.ARMS})
                    for i, mode in enumerate(s.MODES)}
            meta = dict(seed=1217, source=s.RUNNER, lock=s.PIN, inputs=s.m.panel.INPUTS, reader=s.old.READER,
                        reader_tag="varied-1217", reader_pins={}, pins={a: {} for a in s.m.ARMS},
                        env={}, loader=s.LOADER, n=3444, batch=128, pillow="11.0.0",
                        geometry=hashes["geometry.jsonl"], load_seconds=.01, preparation_seconds=.2,
                        numpy="2.1.3", runs=runs)
            (dest/"summary.json").write_text(json.dumps(meta))
            (root/"1217.hashes").write_text("".join(s.old.digest(dest/name)+"  "+name+"\n" for name in s.FILES))
            prior = {a+"-1217": dict(predictions=hashes["full_white-"+a+".jsonl"]) for a in s.m.ARMS}
            args = (root, 1217, models, {"varied-1217": {}}, prior, 0)
            self.assertEqual(len(s.verify_run(*args)[0]["host"]), 14)
            prior["distinct-1217"]["predictions"] = "e"*64
            with self.assertRaisesRegex(ValueError, "byte replay"):
                s.verify_run(*args)
            (dest/s.FILES[-1]).write_text("changed")
            with self.assertRaisesRegex(ValueError, "host digests"):
                s.verify_run(*args)
