"""Receipt checks on invented training and observation reports. CPU only."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest

if __package__:
    from . import print_spacing78_study as study
else:
    import print_spacing78_study as study

lock = study.lock
ZERO = datetime(2026,1,1,tzinfo=timezone.utc)


def example():
    sources = {name:"1"*64 for name in lock.CODE}
    stats = dict(tokens_per_epoch=1319625, steps=4144, positives_per_epoch=206336,
                 losses=[.123]*14, order="4"*64)
    anchor = dict(config=dict(architecture="line", initial="b"*64, script="c"*64, arm="varied"),
                  evidence={"index":"a"*64}, timestamp=ZERO.isoformat(), metrics=stats,
                  peak_allocated_mib=123., peak_reserved_mib=128., encode_seconds=1., training_seconds=2.,
                  elapsed=4., final="1"*64, gpu="cpu", gpu_name="invented", torch="cpu", cuda="none",
                  strict=True, tf32=False, cudnn_tf32=True)
    fits = {}
    for i, arm in enumerate(lock.METHODS, start=1):
        config = lock.recipe(anchor,sources,arm)
        fits[arm] = dict(deepcopy(anchor), config=config, final=str(i)*64, initial_logits="0"*64,
                         timestamp=(ZERO+timedelta(seconds=5*i)).isoformat(), bce_losses=[.123]*14)
        if config["focus"]:
            fits[arm]["metrics"]["losses"] = [.15]*14
    return anchor,sources,fits


class Study(unittest.TestCase):
    def test_training(self):
        anchor,sources,fits = example()
        lock.matched(anchor,fits)
        for k,v in fits.items():
            lock.validate(k,v,anchor,sources)
        for arm,field,val in (("varied","final","c"*64), ("focus","bce_losses",[.17]*14),
                              ("relative","bce_losses",[.1]*14), ("both","evidence",{}),
                              ("relative","config",fits["focus"]["config"]),("focus","strict",1),
                              ("varied","elapsed",2.),("both","peak_reserved_mib",float("inf"))):
            with self.subTest(arm=arm,field=field), self.assertRaises(ValueError):
                lock.validate(arm,dict(fits[arm],**{field:val}),anchor,sources)

    def test_same_probe_distinct_states_ordered(self):
        anchor,_,fits = example()
        for key,val in (("initial_logits","1"*64),("final","1"*64),("timestamp",ZERO.isoformat())):
            with self.assertRaises(ValueError):
                lock.matched(anchor,dict(fits,both=dict(fits["both"],**{key:val})))

    def test_observations(self):
        seal = dict(gpu="invented",sources=study.sources())
        info = dict(seed=1217, lock="a"*64, scripts=seal["sources"], gpu=seal["gpu"], gaps=lock.GAPS,
                    torch="2.8.0+cu128", cuda="12.8", benchmark=False, tf32=False, conv_tf32=True,
                    timestamp=ZERO.isoformat(), batch_seconds=[.25]*168, peak_allocated_mib=100.,
                    peak_reserved_mib=105., receipts=dict.fromkeys(lock.METHODS))
        self.assertEqual(study.runtime(info,seal,1217,0,"a"*64),ZERO.timestamp()+42)
        for bad in [dict(seed=1218),dict(batch_seconds=[.1]*167),dict(tf32=0),dict(gaps=103830),
                    dict(timestamp=ZERO.replace(tzinfo=None).isoformat()),dict(gpu="different")]:
            with self.assertRaises(ValueError):
                study.runtime(dict(info,**bad),seal,1217,0,"a"*64)

    def test_unchanged_geometry_across_seeds_required(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"rows.jsonl"
            path.write_bytes(b'{"words":[{}]}\n'*lock.COUNT)
            row = dict(n=lock.COUNT,regions=lock.COUNT,geometry="1"*64,sha256=study.digest(path))
            seen = {}
            study.verify_row(path,row,seen,"focus")
            study.verify_row(path,dict(row,geometry="2"*64),seen,"both")
            for bad in [dict(n=1),dict(geometry="a"*64),dict(regions=0),dict(sha256="c"*64)]:
                with self.assertRaises(ValueError):
                    study.verify_row(path,dict(row,**bad),seen,"focus")
