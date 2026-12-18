"""Local-only unit tests on invented tensors. Use the study 96 CPU Python with -IB."""
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE",
                      ONEDNN_DEFAULT_FPMATH_MODE="STRICT", DNNL_DEFAULT_FPMATH_MODE="STRICT")

try:
    import torch
    import safetensors
except ImportError:
    torch = None
else:
    import numpy as np
    import train_letter100 as run
    net, data = run.net, run.data


@unittest.skipIf(torch is None, "Needs the offline CPU lab runtime")
class Local(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(os.umask, os.umask(0o077))
        run.cpu.isolate()
        run.cpu.configure()
        run.environment()

    def test_geometry_and_locality(self):
        model = net.initial()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 51961)
        self.assertEqual(run.state(model, 0), "0994e4c9dfd58b513155ae0c3715d0fa9a9881b3426b04ae9bcd69b89b8fbede")
        conv = [layer for layer in model.modules() if isinstance(layer, (torch.nn.Conv2d, torch.nn.Conv1d))]
        self.assertEqual([layer.out_channels for layer in conv], [12, 24, 32, 48, 64, 64, 1])
        self.assertEqual([layer.stride for layer in conv], [(2, 1), (2, 2), (2, 1), (1, 1), (1, 1), (1,), (1,)])
        self.assertEqual([layer.kernel_size for layer in conv], [(3, 3)]*4+[(5, 1), (3,), (1,)])
        self.assertEqual([layer.bias is not None for layer in conv], [False]*6+[True])
        self.assertEqual(sum(isinstance(m, torch.nn.SiLU) for m in model.modules()), 6)
        model.eval().requires_grad_(False)
        pixels = torch.zeros((2, 80, 512), dtype=torch.uint8)
        pixels[1, :, 256] = 255
        with torch.inference_mode():
            scores = model(pixels)
            # A logit at t sees input columns [4*t-16, 4*t+17].
            self.assertEqual(scores.shape, (2, 128))
            changed = torch.nonzero(scores[0] != scores[1]).flatten()
            self.assertTrue(len(changed) and changed.min() >= 60 and changed.max() <= 68)
            with self.assertRaises(ValueError):
                net.maxima(model, pixels)
            for invalid in (pixels.float(), pixels[:, 1:], pixels[:, :, 2:], pixels[:0]):
                with self.assertRaises(ValueError):
                    model(invalid)

    def test_targets_loss_and_gradient(self):
        centers = torch.tensor([-1, 1, 126, 49], dtype=torch.int16)
        y = torch.zeros(4, 128, dtype=torch.float64)
        y[1, :3] = y[2, -3:] = y[3, 48:51] = 1.
        self.assertTrue(torch.equal(net.targets(centers), y.float()))
        logits = torch.linspace(-4., 4., 512).view(4, 128).requires_grad_()
        loss = net.loss(logits, centers)
        x = logits.detach().double()
        expected = (127*y*torch.log1p(torch.exp(-x))+(1-y)*torch.log1p(torch.exp(x))).mean()
        self.assertAlmostEqual(loss.item(), expected.item(), places=6)
        loss.backward()
        gradient = (torch.sigmoid(x)-y)*(1+126*y)/512
        torch.testing.assert_close(logits.grad.double(), gradient, atol=3e-8, rtol=1e-6)
        for bad in (-2, 0, 127, 128):
            with self.assertRaises(ValueError):
                net.targets(torch.tensor([bad], dtype=torch.int16))

    def test_epochs_and_learning_rates(self):
        self.assertEqual(net.COUNT, dict(train=36864, fit=6144, dev=8064))
        self.assertEqual((net.STEPS, net.WARMUP, net.EPOCHS, net.BATCH, net.POSITIVES), (6912, 576, 12, 64, 12288))
        cumulative = sha256()
        for i, (row, batches) in enumerate(run.schedule(), 1):
            self.assertEqual(batches.shape, (576, 64))
            self.assertTrue(torch.equal(batches.flatten().sort().values, torch.arange(36864)))
            raw = batches.numpy().astype("<i8").tobytes()
            cumulative.update(raw)
            self.assertEqual(row["order"], sha256(raw).hexdigest())
            self.assertEqual(row["cumulative"], cumulative.hexdigest())
            self.assertEqual((row["epoch"], row["steps"], row["rate"]), (i, 576*i, net.rate(576*i)))
        self.assertEqual(cumulative.hexdigest(), "1313962f7538f15224f62333c642c7753c984e10d65aed7b9f5698bbc36730b8")
        for i in range(1, 6913):
            rate = i*.002/576 if i <= 576 else .0001+.0019*math.cos(math.pi/2*(i-576)/6336)**2
            self.assertAlmostEqual(net.rate(i), rate, places=17)
        for i in (0, 6913, 3., True):
            with self.assertRaises(ValueError):
                net.rate(i)

    def test_clipped_adamw_update(self):
        model = net.initial()
        reference = deepcopy(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=net.rate(1), weight_decay=.01, foreach=False)
        rng = torch.Generator().manual_seed(110)
        image = torch.randint(0, 256, (1, 80, 512), dtype=torch.uint8, generator=rng)
        bands = image.expand(64, -1, -1).contiguous()
        centers = torch.full((64,), 1, dtype=torch.int16)
        net.loss(reference(bands), centers).backward()
        norm = math.sqrt(sum(p.grad.double().square().sum().item() for p in reference.parameters()))
        self.assertGreater(norm, 5)
        _, reported = run.step(model, optimizer, bands, centers, 576)
        self.assertAlmostEqual(reported/norm, 1., places=5)
        self.assertEqual(optimizer.param_groups[0]["lr"], .002)
        for p, old in zip(model.parameters(), reference.parameters(), strict=True):
            clipped = old.grad.double()*5/(norm+1e-6)
            target = old.detach().double()*(1-.002*.01)-.002*clipped/(clipped.abs()+1e-8)
            torch.testing.assert_close(p.grad.double(), clipped, rtol=1e-5, atol=1e-8)
            torch.testing.assert_close(p.detach().double(), target, rtol=1e-6, atol=5e-8)

    def test_scores_are_maximum_raw_logits(self):
        model = net.initial().eval().requires_grad_(False)
        model.local[-1].weight.zero_()
        model.local[-1].bias.fill_(-3.)
        bands = torch.zeros((64, 80, 512), dtype=torch.uint8)
        with self.assertRaises(ValueError):
            net.maxima(model, bands)
        with torch.inference_mode():
            self.assertTrue(torch.equal(net.maxima(model, bands), torch.full((64,), -3.)))
            with self.assertRaises(ValueError):
                net.maxima(model.train(), bands)


def small_run(stack):
    """Shrink only the invented fixture. The command accepts no size or schedule overrides."""
    for key, value in dict(COUNT=dict(train=192, fit=64, dev=128), EPOCHS=2, WARMUP=3, STEPS=6, POSITIVES=64).items():
        stack.enter_context(patch.object(net, key, value))
    return Path(stack.enter_context(TemporaryDirectory()))


def fixture(folder, split, *, bad=None):
    folder.mkdir(mode=0o700)
    n = net.COUNT[split]
    random = np.random.default_rng(901+len(split)+n)
    pixels = random.integers(0, 256, size=(n, 80, 512), dtype=np.uint8)
    pixels.tofile(folder/"bands.u8")
    if split == "train" or bad == "labels":
        centers = np.full(n, -1, "<i2")
        centers[::3] = np.arange(len(centers[::3])) % 126+1
        if bad == "count":
            centers[0] = -1
        elif bad == "zero":
            centers[0] = 0
        centers.tofile(folder/"targets.i16")
    meta = dict(split=split, n=n, inputs=sha256(split.encode()).hexdigest(),
                files={p.name: data.digest(p) for p in folder.iterdir()})
    if bad == "timing":
        meta["seconds"] = 3.
    return data.write(folder/"summary.json", meta)


@unittest.skipIf(torch is None, "Needs the offline CPU lab runtime")
class Packages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(os.umask, os.umask(0o077))
        run.cpu.isolate()
        run.cpu.configure()

    def test_arrays_reject_labels_wrong_stage_and_changed_bytes(self):
        with ExitStack() as stack:
            tmp = small_run(stack)
            for split, bad in (("train", "count"), ("train", "zero"), ("fit", "labels"), ("dev", "timing")):
                pin = fixture(tmp/bad, split, bad=bad)
                with self.assertRaises(ValueError):
                    run.arrays(tmp/bad, pin, split == "train")
            clean = tmp/"clean"
            pin = fixture(clean, "train")
            with self.assertRaises(ValueError):
                run.arrays(clean, pin, False)
            with (clean/"bands.u8").open("r+b") as stream:
                old = stream.read(1)
                stream.seek(0)
                stream.write(bytes([old[0] ^ 1]))
            with self.assertRaises(ValueError):
                run.arrays(clean, pin, True)

    def test_round_trip_and_scoring(self):
        with ExitStack() as stack:
            tmp = small_run(stack)
            root = tmp/"net"
            train_pin = fixture(tmp/"train", "train")
            pin = run.train(tmp/"train", train_pin, root)
            model, info = run.restore(root, pin)
            self.assertEqual(run.state(model, 6), info["final"])
            self.assertFalse(model.training or any(p.requires_grad for p in model.parameters()))
            for stage in ("fit", "dev"):
                arrays, out = tmp/stage, tmp/(stage+"-scores")
                receipt = fixture(arrays, stage)
                score_pin = run.score(arrays, receipt, root, pin, out)
                record, values = run.verify_scores(out, score_pin, receipt, pin)
                self.assertEqual((record["train"], record["final"]), (train_pin, info["final"]))
                self.assertEqual(values.dtype, np.dtype("<f4"))
                _, (pixels,) = run.arrays(arrays, receipt, False)
                with torch.inference_mode():
                    expected = torch.cat([model(batch).amax(1) for batch in pixels.split(64)]).numpy()
                np.testing.assert_array_equal(values, expected)
                with self.assertRaises(ValueError):
                    run.verify_scores(out, score_pin, train_pin, pin)
                with self.assertRaises(ValueError):
                    run.score(arrays, receipt, root, pin, out)
            for kind in ("nan", "permutation", "short"):
                dest = tmp/kind
                dest.mkdir()
                fake = deepcopy(record)
                altered = values.copy()
                if kind == "nan":
                    altered[0] = np.nan
                elif kind == "permutation":
                    fake["order"] = "c"*64
                else:
                    altered = altered[:-1]
                altered.tofile(dest/run.SCORES)
                fake["files"][run.SCORES] = data.digest(dest/run.SCORES)
                wrong = data.write(dest/"summary.json", fake)
                with self.assertRaises(ValueError):
                    run.verify_scores(dest, wrong, receipt, pin)
            with patch.object(run, "arrays", side_effect=AssertionError("Opened arrays before model verification")):
                with self.assertRaises(ValueError):
                    run.score(arrays, receipt, root, "a"*64, tmp/"bad")
            for change in ("timing", "order", "weights", "counters", "source"):
                fake = deepcopy(info)
                dest = tmp/change
                dest.mkdir()
                payload = (root/run.WEIGHTS).read_bytes()
                if change == "timing":
                    fake["seconds"] = 0.
                elif change == "order":
                    fake["epochs"][0]["order"] = "a"*64
                elif change == "source":
                    fake["sources"]["letter100.py"] = "b"*64
                elif change == "weights":
                    payload = payload[:-1]
                elif change == "counters":
                    saved = run.load(payload)
                    saved["stem.2.num_batches_tracked"] -= 1
                    payload = run.save(saved)
                    fake["files"][run.WEIGHTS] = sha256(payload).hexdigest()
                (dest/run.WEIGHTS).write_bytes(payload)
                wrong = data.write(dest/"summary.json", fake)
                with self.assertRaises(ValueError):
                    run.restore(dest, wrong)


if __name__ == "__main__":
    unittest.main()
