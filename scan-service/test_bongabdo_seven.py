"""Synthetic CPU-only checks. No source labels, real image IDs or checkpoint files."""
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eval import bongabdo_seven as trial

study = trial.study
pack = study.data.pack


class SevenTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.stage = self.root / "pages"
        self.crops = self.stage / "crops"
        self.crops.mkdir(parents=True)
        self.manifest = []
        for key in "abc":
            path = self.crops / (key + ".png")
            path.write_bytes(key.encode())
            self.manifest.append(dict(id=key, img=path.name, image_sha256=trial.pages.digest(path)))
        self.order = [dict(v3=["a", "a"], v5=["a", "c", "a"]), dict(v3=["b"], v5=["a"])]
        self.entries = [(None, "one-group", "ক ক"), (None, "one-group", "ক")]
        manifest = self.crops / "manifest.jsonl"
        manifest.write_bytes(b"\n".join(map(pack, self.manifest)))
        order = self.stage / "order.json"
        order.write_bytes(pack(self.order))
        self.enterContext(patch.object(trial.pages, "MANIFEST", trial.pages.digest(manifest)))
        self.enterContext(patch.object(trial.pages, "ORDER", trial.pages.digest(order)))
        expected = dict(pages=2, unique=3, v3=3, v5=4, shared=1, identical=0)
        self.enterContext(patch.object(trial, "POPULATION", expected))
        self.enterContext(patch.object(trial, "REFERENCE", dict(pages=2, cp_ref=4, g_ref=4, w_ref=3)))
        self.adapters = self.root / "adapters"
        self.prior = self.root / "prior.json"
        self.path = self.root / "lock.json"
        self.runs = self.root / "runs"
        self.gpu = "11111111-1111-4444-aaaa-111111111111"
        evidence = {}
        for tag in study.ADAPTERS:
            folder = self.adapters / tag
            folder.mkdir(parents=True)
            weights, report = folder / "adapter.safetensors", folder / "training.json"
            weights.write_bytes(tag.encode())
            checksum = trial.pages.digest(weights)
            result = study.training_recipe(tag, checksum)
            result["metrics"] = [dict(epoch=i, targets=100, train_nll=1., dev_nll=dict(bn=1., bps=2., paper=1.),
                                      paper_targets=256 if tag.startswith("fields") else 512) for i in (1, 2)]
            if tag.startswith("vision"):
                result["vision_tail"] = True
            report.write_bytes(pack(result))
            evidence[tag] = dict(adapter_sha256=checksum, training_sha256=trial.pages.digest(report))
        self.prior.write_bytes(pack(dict(study.study_settings(), adapters=evidence,
                                         created=datetime.now(timezone.utc).isoformat(),
                                         gpu_uuid="22222222-2222-4444-aaaa-222222222222")))
        self.enterContext(patch.object(trial, "PRIOR", trial.pages.digest(self.prior)))

    def test_blind_replay(self):
        self.assertEqual(trial.inputs(self.stage), (self.manifest, self.order))
        extra = self.crops / "answers.json"
        extra.write_bytes(b"[]")
        with self.assertRaises(ValueError):
            trial.inputs(self.stage)
        extra.unlink()
        (self.crops / "a.png").write_bytes(b"other")
        with self.assertRaises(ValueError):
            trial.inputs(self.stage)
        (self.crops / "a.png").write_bytes(b"a")
        (self.stage / "order.json").write_bytes(pack(self.order[::-1]))
        with self.assertRaises(ValueError):
            trial.inputs(self.stage)

    def test_no_reference_field_even_if_rehashed(self):
        path = self.crops / "manifest.jsonl"
        path.write_bytes(b"\n".join(pack(dict(row, ref="hidden")) for row in self.manifest))
        with patch.object(trial.pages, "MANIFEST", trial.pages.digest(path)), self.assertRaises(ValueError):
            trial.inputs(self.stage)

    def test_exact_prior_training_and_weights(self):
        trial.settings(self.adapters, self.prior)
        folder = self.adapters / study.ADAPTERS[0]
        for path in (self.prior, folder / "training.json", folder / "adapter.safetensors"):
            old = path.read_bytes()
            path.write_bytes(old + b" ")
            with self.assertRaises(ValueError):
                trial.settings(self.adapters, self.prior)
            path.write_bytes(old)

    def lock(self):
        self.plan = trial.settings(self.adapters, self.prior)
        self.checksum = trial.create(self.path, self.plan, "GPU-" + self.gpu)
        self.locked = trial.reviewed(self.path, self.plan, self.checksum)

    def test_private_fresh_lock_and_integrity(self):
        self.lock()
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.locked["gpu_uuid"], self.gpu)
        with self.assertRaises(FileExistsError):
            self.lock()
        with self.assertRaises(ValueError):
            trial.reviewed(self.path, self.plan, "0" * 64)
        with self.assertRaises(ValueError):
            trial.reviewed(self.path, dict(self.plan, batch_size=4), self.checksum)
        public = self.root / "shared"
        public.mkdir()
        public.chmod(0o755)
        with self.assertRaises(ValueError):
            trial.create(public / "lock.json", self.plan, self.gpu)

    def mock_runs(self):
        self.lock()
        for i, (tag, parent) in enumerate(study.PARENTS.items(), 1):
            folder = self.runs / tag
            folder.mkdir(parents=True)
            model = trial.bench.MODELS[parent]
            rows = []
            for j, item in enumerate(self.manifest):
                hyp = "" if j == 2 else "খ" if tag == "v1" else "ক"
                capped = tag == "v1" and j == 1
                rows.append(dict(item, hyp=hyp, raw_hyp=hyp, tokens=256 if capped else 2 if hyp else 1,
                                 truncated=capped, prompt_tokens=5, engine=model.repo, revision=model.revision))
            batch = dict(n=3, tokens=sum(r["tokens"] for r in rows), padded_input_width=5,
                         seconds=.5, generate_seconds=.25)
            time = datetime.fromisoformat(self.locked["created"]) + timedelta(seconds=i)
            summary = dict(study.RUNTIME, timestamp=time.isoformat(), gpu_uuid=self.gpu, repo=model.repo,
                           revision=model.revision, seed=42, prompt="OCR:", batch_size=8, warmup=batch,
                           decode=trial.bench.DECODE, script_sha256=study.UNTRIMMED, dtype="torch.bfloat16",
                           text_attention="sdpa", vision_attention="sdpa", mrope_section=[16, 24, 24],
                           peak_allocated_mib=100., peak_reserved_mib=200., load_seconds=.1,
                           empty=1, truncated=int(tag == "v1"), **trial.bench.summarize([batch]),
                           input_sha256=sha256(json.dumps(self.manifest, sort_keys=True).encode()).hexdigest())
            if tag in study.ADAPTERS:
                summary["adapter_sha256"] = self.locked["adapters"][tag]["adapter_sha256"]
            (folder / "summary.json").write_bytes(pack(summary))
            (folder / "batches.jsonl").write_bytes(pack(batch))
            (folder / "predictions.jsonl").write_bytes(b"\n".join(map(pack, rows)))

    def test_common_edit_pair_does_not_share_cap_or_empty_evidence(self):
        self.mock_runs()
        runtime, data = trial.validate_runs(self.runs, self.manifest, self.locked)
        result = trial.compare(self.entries, self.order, data)
        self.assertEqual(len(result["models"]), 9)
        self.assertEqual(len(result["v5_minus_v3"]), 7)
        self.assertEqual(runtime["v1"]["truncated"], 1)
        self.assertEqual(result["pages"]["base"]["v3"]["exact_pages"], 2)
        self.assertEqual(result["pages"]["v1"]["v3"]["truncated"], 1)
        self.assertEqual(result["pages"]["v1"]["v5"]["truncated"], 0)
        self.assertEqual(result["pages"]["v1"]["v5"]["empty_crops"], 1)
        pair = result["models"]["v1 minus base"]
        self.assertEqual(pair["v3"]["g_err_delta"], 3)
        self.assertEqual(pair["v3"]["g_delta_pp"], 75.)
        self.assertEqual(pair["v3"]["paired_ger_delta_95"], [75., 75.])
        self.assertEqual(pair["v3"]["w_delta_pp"], 100.)
        self.assertEqual(pair["v3"]["worse"], 2)
        self.assertEqual(pair["v3"]["cap_page_delta"], 1)
        self.assertEqual(pair["v5"]["pages_with_cap"], 0)
        self.assertEqual(result["v5_minus_v3"]["v1"]["tied"], 2)
        report = json.dumps(dict(result, runs=runtime), ensure_ascii=False)
        for private in ("one-group", "ক", "খ", "a.png", self.gpu):
            self.assertNotIn(private, report)

    def test_wrong_parent_cache_hardware_order_or_adapter(self):
        self.mock_runs()
        summary = self.runs / study.ADAPTERS[0] / "summary.json"
        original = json.loads(summary.read_bytes())
        for bad in (dict(repo="other"), dict(adapter_sha256="0" * 64), dict(gpu_uuid="other"),
                    dict(timestamp=self.locked["created"]), dict(prompt="other"), dict(decode_experiment={}),
                    dict(batch_size=4), dict(warmup=dict(original["warmup"], tokens=1))):
            summary.write_bytes(pack(dict(original, **bad)))
            with self.subTest(change=bad), self.assertRaises(ValueError):
                trial.validate_runs(self.runs, self.manifest, self.locked)

    def command(self, *args):
        output = StringIO()
        with patch("sys.argv", ["tool", *map(str, args)]), redirect_stdout(output):
            trial.main()
        return output.getvalue().strip()

    def test_cli_protects_inputs_and_keeps_sources_local(self):
        paths = (self.stage, self.adapters, self.prior)
        with self.assertRaises(ValueError):
            self.command("lock", *paths, self.crops / "lock.json", "--gpu", self.gpu)
        with patch.object(trial.pages, "pages") as source:
            checksum = self.command("lock", *paths, self.path, "--gpu", self.gpu)
            output = self.command("validate", *paths, self.path, "--lock-sha", checksum)
            source.assert_not_called()
        self.assertEqual(json.loads(output), dict(lock_sha256=checksum, population=trial.POPULATION))

    def test_cli_aggregate_score(self):
        self.mock_runs()
        with patch.object(trial.pages, "pages", return_value=self.entries):
            result = self.command("score", self.stage, self.adapters, self.prior, self.path,
                                  "--lock-sha", self.checksum, "--source", self.root, "--runs", self.runs,
                                  "--workers", 1)
        report = json.loads(result)
        self.assertEqual(report["pages"]["v1"]["v3"]["ger"], 75.)
        self.assertEqual(report["runs"]["base"]["n"], 3)

    def test_incomplete_or_unpaired_predictions(self):
        self.mock_runs()
        path = self.runs / "base" / "predictions.jsonl"
        rows = trial.read_rows(path)
        changed_lengths = [dict(rows[0], prompt_tokens=4), *rows[1:]]
        for bad in (rows[:-1], rows[::-1], changed_lengths, [dict(r, ref="text") for r in rows]):
            path.write_bytes(b"\n".join(map(pack, bad)))
            with self.assertRaises(ValueError):
                trial.validate_runs(self.runs, self.manifest, self.locked)
