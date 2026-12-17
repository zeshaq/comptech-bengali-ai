"""Invented local CPU fixtures. No model software or hardware calls."""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from PIL import Image

import read_type63 as r


def fixture(path, n):
    path.mkdir()
    rows = []
    for i in range(n):
        img = Image.new("L", (80, 24), 240)
        img.paste(10+i, (4, 4, 28, 18))
        img.paste(35, (46, 5, 74, 21))
        buf = BytesIO()
        img.save(buf, "PNG")
        pin = sha256(buf.getvalue()).hexdigest()
        (path/(pin+".png")).write_bytes(buf.getvalue())
        rows.append(dict(id=pin, img=pin+".png", image_sha256=pin, width=80, height=24))
    file = path/"manifest.jsonl"
    file.write_bytes(b"".join(map(r.encoded, rows)))
    return r.digest(file)


class Study(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.lock = self.root/"study.lock"
        self.model = self.root/"model"
        self.model.mkdir()
        self.tag = r.FITS[0]
        trainer = "1"*64
        model, report, config = (self.model/k for k in r.FILES)
        model.write_bytes(b"synthetic checkpoint placeholder")
        cfg = dict(arm="noto", seed=1217, gpu=r.GPU,
                   scripts={"train_type63.py": trainer, "train_alpha.py": r.ALPHA, "train_retention.py": r.old.TRAIN})
        config.write_bytes(r.encoded(cfg))
        report.write_bytes(r.encoded(dict(cfg, model_sha256=r.digest(model))))
        states = {tag: {k: sha256((tag+k).encode()).hexdigest() for k in r.FILES} for tag in r.FITS}
        states[self.tag] = r.old.bundle(self.model)
        self.doc = dict(states=states, trainer=trainer, sources=r.sources(), inputs=deepcopy(r.SPLITS))

    def write(self, doc):
        self.lock.write_bytes(r.encoded(doc))
        return r.digest(self.lock)

    def verified(self, doc):
        return r.verify(self.lock, self.write(doc), self.tag, self.model)

    def test_pins(self):
        self.assertEqual([(k, mode, divmod(n, r.observer.BATCH)) for k, (mode, n, _) in r.SPLITS.items()],
                         [("fields", "field", (795, 0)), ("dev", "standard", (68, 0)), ("probe", "field", (96, 0))])
        self.assertEqual(self.verified(self.doc), r.digest(self.model/r.FILES[0]))
        with self.assertRaisesRegex(ValueError, "state list"):
            r.verify(self.lock, "0"*64, self.tag, self.model)
        for k in ("sources", "inputs", "states", "trainer"):
            doc = deepcopy(self.doc)
            if k == "trainer":
                doc[k] = "2"*64
            else:
                doc[k].pop(next(iter(doc[k])))
            with self.assertRaises(ValueError):
                self.verified(doc)

    def test_selected_checkpoint_and_distinct_states(self):
        doc = deepcopy(self.doc)
        doc["states"][r.FITS[1]] = doc["states"][self.tag]
        with self.assertRaises(ValueError):
            self.verified(doc)
        (self.model/r.FILES[0]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "bundle"):
            self.verified(self.doc)
        doc = deepcopy(self.doc)
        doc["states"][self.tag] = r.old.bundle(self.model)
        with self.assertRaisesRegex(ValueError, "fit"):
            self.verified(doc)

    def test_changed_tag_and_duplicate_key(self):
        doc = deepcopy(self.doc)
        other = r.FITS[-1]
        states = doc["states"]
        states[other], states[self.tag] = states[self.tag], states[other]
        with self.assertRaisesRegex(ValueError, "fit"):
            r.verify(self.lock, self.write(doc), other, self.model)
        self.lock.write_bytes(b'{"states": {},'+r.encoded(self.doc)[1:])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            r.verify(self.lock, r.digest(self.lock), self.tag, self.model)

    def test_bounded_output(self):
        for path in (self.model, self.model/"output"):
            args = NS(out=path, model=self.model, fields=self.root/"f", dev=self.root/"d", probe=self.root/"p")
            with self.assertRaises(ValueError):
                r.run(args)

    def test_blind_only(self):
        folder = self.root/"blind"
        pin = fixture(folder, 1)
        with patch.dict(r.SPLITS, fields=("field", 1, pin)):
            self.assertEqual(len(r.blind(folder, "fields")), 1)
            (folder/"references.jsonl").write_bytes(b"")
            with self.assertRaises(ValueError):
                r.blind(folder, "fields")
        with self.assertRaises(ValueError):
            r.blind(folder, "fields")

    def test_simulated_run(self):
        # A local stand-in emits one reading for each retained ink region.
        batches = []
        def predict(model, lines, device):
            batches.append(len(lines))
            return [[dict(text="0", box=b, score=.8) for b in line.regions([True]*len(line.gaps))]
                    for line in lines]

        root = self.root
        splits = {k: (r.SPLITS[k][0], n, fixture(root/k, n)) for k, n in (("fields", 33), ("dev", 3), ("probe", 1))}
        self.doc["inputs"] = splits
        cmd = ["read", "--model", str(self.model), "--lock", str(self.lock), "--tag", self.tag,
               "--pin", self.write(self.doc), "--out", str(root/"out")]
        for k in splits:
            cmd.extend(("--"+k, str(root/k)))
        args = r.parse(cmd)
        cuda = NS(device_count=lambda: 1, get_device_name=lambda: "NVIDIA L40S",
                  get_device_properties=lambda n: NS(uuid=r.GPU), synchronize=lambda: None,
                  reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 2**20,
                  max_memory_reserved=lambda: 2**21)
        backend = NS(cudnn=NS(allow_tf32=True), cuda=NS(matmul=NS(allow_tf32=True)))
        torch = NS(backends=backend, cuda=cuda, __version__="2.8.0+cu128", version=NS(cuda="12.8"),
                   manual_seed=lambda s: self.assertEqual(s, 1217))
        read = NS(__file__=str(Path(r.__file__).with_name("read_scratch.py")),
                  load=lambda *args: (None, None), predict=predict)
        net = NS(__file__=str(Path(r.__file__).with_name("scratch_net.py")))
        with patch.dict(r.SPLITS, splits), patch.dict(sys.modules, torch=torch, read_scratch=read, scratch_net=net), \
                patch.object(r, "os", NS(environ={"HF_HUB_OFFLINE": "1"})):
            r.run(args)
        self.assertEqual(batches, [1, 32, 1, 1, 3, 1, 1])
        self.assertFalse(backend.cuda.matmul.allow_tf32 or backend.cudnn.benchmark)
        info = json.loads((args.out/"summary.json").read_bytes())
        self.assertEqual(info["lock_sha256"], args.pin)
        self.assertEqual(info["scripts"], r.sources())
        self.assertEqual({p.name for p in args.out.iterdir()}, {"fields.jsonl", "dev.jsonl", "probe.jsonl", "summary.json"})
        for k, expected in (("fields", 33), ("dev", 6), ("probe", 1)):
            path = args.out/(k+".jsonl")
            info_k = info["results"][k]
            self.assertEqual(info_k["predictions_sha256"], r.digest(path))
            self.assertEqual(info_k["regions"], expected)
            self.assertEqual(info_k["n"], len(path.read_bytes().splitlines()))
            self.assertEqual(info_k["mode"], splits[k][0])
            self.assertEqual((info_k["peak_allocated_mib"], info_k["peak_reserved_mib"]), (1., 2.))


if __name__ == "__main__":
    unittest.main()
