"""Exercise the complete role join using invented images and benchmark outputs."""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import bps_field_runs as trial
from test_bps_fields import examples, labels


def lines(items):
    return b"".join(labels(item) for item in items)


class FieldRunTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.stage = Path(tmp.name) / "stage"
        self.root = Path(tmp.name) / "runs"
        self.root.mkdir()
        inputs = self.stage / "inputs"
        inputs.mkdir(parents=True)
        refs, rows = examples()
        self.items, self.pins = [], {tag: sha256(tag.encode()).hexdigest() for tag in trial.ADAPTERS}
        for i, ref in enumerate(refs):
            key = ref["id"]
            item = dict(id=key, image_sha256=key, img=key + ".png")
            self.items.append(item)
            (inputs / item["img"]).write_bytes(str(i).encode())
        manifest, private = lines(self.items), labels(refs)
        (inputs / "manifest.jsonl").write_bytes(manifest)
        (self.stage / "refs.json").write_bytes(private)
        self.enterContext(patch.multiple(trial.fields, MANIFEST=sha256(manifest).hexdigest(),
                                         REFERENCES=sha256(private).hexdigest()))
        digest = sha256(json.dumps(self.items, sort_keys=True).encode()).hexdigest()
        self.enterContext(patch.object(trial, "INPUT", digest))
        self.cli = ["bps_field_runs.py", str(self.stage), str(self.root)]
        for tag, pin in self.pins.items():
            self.cli.extend(["--" + tag, pin])
        for n, tag in enumerate(trial.ROLES):
            folder = self.root / tag
            folder.mkdir()
            answers = []
            for i, (row, item) in enumerate(zip(rows, self.items, strict=True)):
                out = dict(row, img=item["img"], engine=trial.PARENT.repo, revision=trial.PARENT.revision,
                           prompt_tokens=29 + i % 2)
                # The first n of four fields pass all views. The rest miss normal.
                if i % 4 == 0 and i // 4 >= n:
                    out.update(hyp="private answer", raw_hyp="private answer")
                answers.append(out)
            batch = dict(n=8, padded_input_width=30, tokens=14, seconds=0.3, generate_seconds=0.2)
            summary = dict(trial.SETTINGS, input_sha256=digest, empty=4, truncated=0, warmup=batch,
                           load_seconds=1.5, peak_allocated_mib=2048, peak_reserved_mib=2304,
                           gpu_uuid=f"12345678-1234-1234-1234-12345678901{n % 2}",
                           timestamp="2026-12-17T10:30:00+00:00", **trial.bench.summarize([batch, batch]))
            if tag in self.pins:
                summary.update(adapter_sha256=self.pins[tag])
            (folder / "summary.json").write_bytes(labels(summary))
            (folder / "batches.jsonl").write_bytes(lines([batch, batch]))
            (folder / "predictions.jsonl").write_bytes(lines(answers))

    def test_cli_roles_and_pair_direction(self):
        output = StringIO()
        with patch("sys.argv", self.cli), redirect_stdout(output):
            trial.main()
        raw = output.getvalue()
        result = json.loads(raw)
        for secret in ("private answer", self.items[0]["id"], "12345678-", "raw_hyp", '"sheet"'):
            self.assertNotIn(secret, raw)
        self.assertEqual(list(result["runs"]), list(trial.ROLES))
        for n, tag in enumerate(trial.ROLES):
            arm = result["runs"][tag]
            self.assertEqual(arm["counts"]["all"]["groups"]["all_four"], n)
            self.assertEqual(arm["adapter_sha256"], self.pins.get(tag))
            self.assertEqual(arm["runtime"]["n"], 16)
            self.assertEqual(set(arm["file_sha256"]), set(trial.FILES))
        self.assertEqual(len({run["gpu_uuid_sha256"] for run in result["runs"].values()}), 2)
        gains = {pair: info["all"]["all_four"]["gained"] for pair, info in result["paired"].items()}
        self.assertEqual(gains, {"fields11-v1-small_vs_v1": 1, "fields11-v1-full_vs_v1": 2,
                                "hand20-v1-small_vs_v1": 3, "hand20-v1-full_vs_v1": 4,
                                "hand20-v1-small_vs_fields11-v1-small": 2,
                                "hand20-v1-full_vs_fields11-v1-full": 2})

    def test_required_distinct_pins_and_correct_assignment(self):
        with patch("sys.argv", self.cli + self.cli[-2:]), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            trial.main()
        first, second = trial.ADAPTERS[:2]
        for pins in ({}, dict(self.pins, extra="a" * 64), {**self.pins, first: "x" * 64},
                     {**self.pins, first: self.pins[second]},
                     {**self.pins, first: self.pins[second], second: self.pins[first]}):
            with self.subTest(pins=pins), self.assertRaises(ValueError):
                trial.score(self.stage, self.root, pins)

    def test_wrong_run_settings_or_metadata(self):
        path = self.root / "v1" / "summary.json"
        summary = json.loads(path.read_bytes())
        for change in (dict(adapter_sha256="a" * 64), dict(gpu="NVIDIA A100"), dict(gpu_uuid=""),
                       dict(repo=trial.bench.MODELS["base"].repo, revision=trial.bench.MODELS["base"].revision),
                       dict(batch_size=16), dict(input_sha256="1" * 64), dict(text_attention="eager"),
                       dict(torch="wrong"), dict(vision_offsets={}), dict(decode_experiment={}),
                       dict(timestamp="2026-12-17T10:30:00"), dict(peak_reserved_mib=1),
                       dict(warmup=dict(summary["warmup"], tokens=99)), dict(unreviewed=True)):
            path.write_bytes(labels(dict(summary, **change)))
            with self.subTest(change=change), self.assertRaises(ValueError):
                trial.score(self.stage, self.root, self.pins)
        path.write_bytes(b'{"seed": 42,' + labels(summary)[1:])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            trial.score(self.stage, self.root, self.pins)

    def test_wrong_input_or_prompt_and_unexpected_prediction_fields(self):
        path = self.root / trial.ADAPTERS[-1] / "predictions.jsonl"
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        for change in (dict(image_sha256="0" * 64), dict(ref="unexpected"), dict(prompt_tokens=28)):
            path.write_bytes(lines([dict(rows[0], **change)] + rows[1:]))
            with self.subTest(change=change), self.assertRaises(ValueError):
                trial.score(self.stage, self.root, self.pins)
        path.write_bytes(lines(rows))
        (self.stage / "inputs" / self.items[0]["img"]).write_bytes(b"new image")
        with self.assertRaisesRegex(ValueError, "checksum"):
            trial.score(self.stage, self.root, self.pins)

    def test_missing_or_extra_role_or_linked_file(self):
        (self.root / "extra").mkdir()
        with self.assertRaises(ValueError):
            trial.score(self.stage, self.root, self.pins)
        (self.root / "extra").rmdir()
        folder = self.root / "hand20-v1-full"
        path = folder / "batches.jsonl"
        path.unlink()
        path.symlink_to(self.root / "v1" / path.name)
        with self.assertRaisesRegex(ValueError, "linked"):
            trial.score(self.stage, self.root, self.pins)
        folder.rename(self.stage / "removed")
        with self.assertRaises(ValueError):
            trial.score(self.stage, self.root, self.pins)


if __name__ == "__main__":
    unittest.main()
