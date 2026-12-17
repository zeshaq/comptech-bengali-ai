"""Synthetic metadata only. Make mode, schedule, receipt and height tensor drift fail closed."""
from hashlib import sha256
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if __package__:
    from . import line_height85_seal as s
else:
    import line_height85_seal as s


def pin(data):
    return sha256(data).hexdigest()


class Checks(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.scripts = dict(s.NEW, **{"line_crnn.py":"src","order.py":"order"})
        env = dict(torch="2.8.0+cu128", gpu="synthetic", device="NVIDIA L40S", cuda="12.8",
                   cudnn=91002, source="src",order="order")
        self.enterContext(patch.object(s.prior,"GPU",pin(b"synthetic")))
        self.config = dict(seed=1217, version=s.prior.VERSION, init=pin(b"initial"), arm="logical",
                           inputs=s.prior.FIT, n=11234, peak_lr=.0012, batch=64, params=6767749, warmup_steps=537,
                           prepared_seconds=1., start="2026-01-01T00:00:00+00:00", env=env, dtype="bfloat16",
                           tf32=False, scripts=self.scripts, condition="adaptive", extra_seed=62217,augmentation="both")
        epochs = [dict(epoch=i, loss=1., seconds=1., steps=179*i) for i in range(1,65)]
        self.report = dict(self.config, variations=s.prior.EXTRA[1217], device_rng=pin(b"rng"), steps=11456,
                           epochs=epochs, weights=pin(b"weights"),peak_allocated=10, peak_reserved=20,
                           elapsed=67., seconds=65.,lines_per_second=11234*64/65, plan=pin(b"plan"),gate_norm=2.)
        self.old = dict(self.report, condition="both")

    def test_uniform_and_adaptive(self):
        def validate(mode="adaptive", norm=2., different=None, **shared):
            return s.validate(mode+"-1217",dict(self.config,**shared),
                              dict(dict(self.report,**shared),**(different or {})),
                              self.scripts,pin(b"weights"),norm,self.old)
        start,stop = validate()
        self.assertEqual((stop-start).total_seconds(),67.)
        validate("uniform",0.,dict(gate_norm=0.),condition="uniform")
        for changed in (dict(norm=1.),dict(mode="uniform"), dict(augmentation="shape"),
                        dict(condition="uniform"),dict(params=6766725),dict(init=pin(b"new")),
                        dict(different=dict(steps=11455)),dict(different=dict(device_rng=pin(b"changed"))),
                        dict(different=dict(gate_norm=float("nan"))),dict(tf32=True),dict(gate_norm=2.),
                        dict(different=dict(variations=pin(b"changed")))):
            with self.assertRaises(ValueError):
                validate(**changed)

    def test_tensor(self):
        p = self.root/"example"
        doc = {"vision.height.weight":dict(shape=[8,128,1,1],dtype="F32",data_offsets=[0,4096])}
        raw = s.encode(doc)
        header = len(raw).to_bytes(8,"little")+raw
        state = header+struct.pack("<2f",3.,4.)+bytes(4088)
        with patch.multiple(s,SIZE=len(state),HEADER_SIZE=len(raw),HEADER=pin(raw)):
            p.write_bytes(state)
            self.assertEqual(s.gate(p),5.)
            for invalid in (state[:-1],state[:8]+b"x"+state[9:],
                            header+struct.pack("<f",float("inf"))+bytes(4092)):
                p.write_bytes(invalid)
                with self.assertRaises(ValueError):
                    s.gate(p)

    def test_probe(self):
        path = self.root/"probe.json"
        row = dict(init=self.old["init"],params=6767749,gradients=dict(uniform=0.,adaptive=10.))
        doc = dict(archive="src",model=s.NEW["height85.py"],source=s.NEW["check_height85.py"],
                   checks=[dict(row,bf16=False),dict(row,bf16=True)])
        for items in (doc["checks"],doc["checks"][::-1],doc["checks"][:1],[]):
            path.write_bytes(s.encode(dict(doc,checks=items)))
            if items == doc["checks"]:
                s.preflight(self.root,self.scripts,self.old,s.digest(path))
            else:
                with self.assertRaises(ValueError):
                    s.preflight(self.root,self.scripts,self.old,s.digest(path))

    def test_expected_pins(self):
        for name,value in s.NEW.items():
            self.assertEqual(s.digest(s.prior.CODE/name),value)
        self.assertEqual(len(s.TAGS),6)
        self.assertEqual([int(t[-4:]) for t in s.TAGS],[1217,1217,1218,1218,1219,1219])


if __name__ == "__main__":
    unittest.main()
