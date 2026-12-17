"""Synthetic receipts only. These tests use neither model weights nor line data."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main, skipUnless
from unittest.mock import patch

if __package__:
    from . import line_variation_seal as m
else:
    import line_variation_seal as m


def token(value):
    return sha256(str(value).encode()).hexdigest()


def receipt(base, tag):
    rows = "".join(f"{m.digest(base/tag/f)}  {f}\n" for f in m.FILES.values()).encode()
    (base/(tag+".hashes")).write_bytes(rows)
    return rows


class Draws(TestCase):
    @skipUnless(find_spec("torch") and find_spec("numpy"), "Optional CPU training dependencies")
    def test_extra_draw_pins(self):
        """Reproduce only batch lengths and numeric draws. No samples or labels."""
        import torch

        for seed, pin in m.EXTRA.items():
            jobs = torch.Generator(device="cpu").manual_seed(seed + 4700)
            extra = torch.Generator(device="cpu").manual_seed(seed + 61000)
            h = sha256()
            for _ in range(64):
                sizes = []
                for n in (4395, 5801, 968, 67, 3):
                    torch.randperm(n, generator=jobs, device="cpu")
                    chunks = (n + 63)//64
                    sizes.extend(n//chunks + int(i < n % chunks) for i in range(chunks))
                self.assertEqual((len(sizes), sum(sizes)), (179,11234))
                for i in torch.randperm(179, generator=jobs, device="cpu").tolist():
                    size = sizes[i]
                    torch.rand((size,6), generator=jobs, device="cpu")
                    h.update(size.to_bytes(4, "little"))
                    values = torch.rand((size,8), generator=extra, device="cpu")
                    h.update(values.numpy().astype("<f4", copy=False).tobytes())
            self.assertEqual(h.hexdigest(), pin)


class Seal(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.lab = Path(temp.name)
        self.new, old = self.lab/"variation61", self.lab/"lines47"
        src = self.new/"srcfb99864"
        src.mkdir(parents=True)
        old.mkdir()
        self.observer = self.lab/"emit_variation.py"
        self.observer.write_bytes(b"observer")
        files = ("fit_line.py", "fit_variation.py", "line_crnn.py", "order.py",
                 "test_writer_variation.py", "writer_variation.py")
        for name in files:
            (src/name).write_bytes((m.CODE/name).read_bytes())
        hashes = "".join(f"{m.digest(src/k)}  {k}\n" for k in files).encode()
        (src/"hashes").write_bytes(hashes)
        scripts = {k:m.digest(src/k) for k in files if not k.startswith("test_")}
        self.env = dict(torch="2.8.0+cu128", gpu="synthetic", device="NVIDIA L40S", cuda="12.8",
                        cudnn=91002, source=scripts["line_crnn.py"], order=scripts["order.py"])
        archive = sha256()
        for j,tag in enumerate(m.CONTROLS+m.TAGS):
            mode,n = tag.split("-")
            seed = int(n)
            home = old if mode == "logical" else self.new
            path = home/tag
            path.mkdir()
            dt = datetime(2025,1,1,tzinfo=timezone.utc)+timedelta(seconds=90*j)
            cfg = dict(seed=seed, version=m.VERSION, init=token(n), arm="logical", inputs=m.FIT,
                       n=11234, peak_lr=.0012, batch=64, params=6766725, warmup_steps=537,
                       prepared_seconds=1., start=dt.isoformat(), env=self.env)
            extra = {}
            if mode == "logical":
                cfg["trainer"] = scripts["fit_line.py"]
            else:
                cfg.update(dtype="bfloat16", tf32=False, scripts=scripts, condition=mode, extra_seed=seed+61000)
                extra.update(variations=m.EXTRA[seed], device_rng=token("rng"+n))
            weight = path/"lines.safetensors"
            weight.write_bytes((2).to_bytes(8,"little")+b"{}"+bytes([j]))
            epochs = [dict(epoch=i, loss=1., seconds=1., steps=179*i) for i in range(1,65)]
            report = dict(cfg, **extra, steps=11456, epochs=epochs, weights=m.digest(weight),
                          peak_allocated=10, peak_reserved=20, elapsed=67., seconds=65.,
                          lines_per_second=11234*64/65, plan=token("plan"+n))
            (path/"config.json").write_bytes(m.encode(cfg))
            (path/"training.json").write_bytes(m.encode(report))
            record = receipt(home,tag)
            if mode == "logical":
                archive.update(record)
        pins = dict(ARCHIVE=archive.hexdigest(), HEADER=token("{}"), HEADER_SIZE=2, SIZE=11,
                    BUNDLE=sha256(hashes).hexdigest(), OBSERVER=token("observer"), GPU=token("synthetic"))
        self.enterContext(patch.multiple(m, **pins))

    def test_complete(self):
        out = self.lab/"models.lock"
        pin = m.seal(self.lab, self.observer, out)
        self.assertEqual(pin, m.digest(out))
        lock = json.loads(out.read_bytes())
        self.assertEqual(lock, m.lock(self.lab, self.observer))
        self.assertEqual(lock["schedule"], list(m.TAGS))
        self.assertEqual(lock["env"],self.env)
        self.assertEqual(set(lock["archived"]), set(m.CONTROLS))
        self.assertEqual(set(lock["models"]), set(m.TAGS))
        self.assertEqual(out.stat().st_mode & 0o777, 0o600)
        for k,pins in lock["models"].items():
            self.assertEqual(pins, {n:m.digest(self.new/k/f) for n,f in m.FILES.items()})
        with self.assertRaises(FileExistsError):
            m.seal(self.lab, self.observer, out)

    def reject(self):
        out = self.lab/"models.lock"
        with self.assertRaises(ValueError):
            m.seal(self.lab, self.observer, out)
        self.assertFalse(out.exists())

    def test_source_and_observer(self):
        self.observer.write_bytes(b"changed")
        self.reject()
        self.observer.write_bytes(b"observer")
        (self.new/"srcfb99864/fit_line.py").write_bytes(b"changed")
        self.reject()

    def test_partial_or_corrupt(self):
        target = self.new/m.TAGS[-1]/"lines.safetensors"
        raw = target.read_bytes()
        target.unlink()
        self.reject()
        target.write_bytes(raw[:-1]+b"!")
        self.reject()
        target.write_bytes(raw[:8]+b"[]"+raw[-1:])
        receipt(self.new,m.TAGS[-1])
        self.reject()

    def test_untrusted_archive(self):
        tag = m.CONTROLS[0]
        path = self.lab/"lines47"/tag/"training.json"
        path.write_bytes(m.encode(dict(json.loads(path.read_bytes()),peak_allocated=8)))
        receipt(path.parent.parent,tag)
        self.reject()

    def test_repeated_weights(self):
        tag = m.TAGS[-1]
        dest = self.new/tag
        weights = dest/"lines.safetensors"
        weights.write_bytes((self.new/m.TAGS[0]/weights.name).read_bytes())
        path = dest/"training.json"
        path.write_bytes(m.encode(dict(json.loads(path.read_bytes()), weights=m.digest(weights))))
        receipt(self.new,tag)
        self.reject()

    def test_training_contract(self):
        tag = m.TAGS[1]
        home = self.new/tag
        original = [(home/n).read_bytes() for n in ("config.json","training.json")]
        for k,v in (("plan",token(77)), ("init",token(77)), ("device_rng", token(77)),
                    ("variations", token(77)), ("extra_seed",61000), ("seed",1219), ("tf32",0),
                    ("start","2025-01-01T00:00:01+00:00"), ("inputs",m.BLIND), ("steps",11455),
                    ("seconds",63.), ("lines_per_second",0.), ("peak_allocated",True),
                    ("unexpected",False), ("condition","both"), ("scripts",{}), ("weights",token(77)),
                    ("env",dict(self.env, cudnn=91003)), ("epochs",[]), ("epoch",True), ("loss",1e999)):
            with self.subTest(key=k):
                cfg,report = map(json.loads,original)
                if k in cfg:
                    cfg[k] = v
                if k in ("epoch","loss"):
                    report["epochs"][0][k] = v
                else:
                    report[k] = v
                (home/"config.json").write_bytes(m.encode(cfg))
                (home/"training.json").write_text(json.dumps(report, sort_keys=True)+"\n")
                receipt(self.new,tag)
                self.reject()

    def test_duplicate_key_and_unpaired_config(self):
        tag = m.TAGS[0]
        path = self.new/tag/"config.json"
        raw = path.read_bytes()
        path.write_bytes(b'{"arm": "logical", '+raw[1:])
        receipt(self.new,tag)
        self.reject()
        path.write_bytes(m.encode(dict(json.loads(raw), prepared_seconds=.5)))
        receipt(self.new,tag)
        self.reject()


if __name__ == "__main__":
    main()
