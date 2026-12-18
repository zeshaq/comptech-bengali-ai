import hashlib
from pathlib import Path
import tempfile
import unittest

if __package__:
    from . import hand_route_study as study
else:
    import hand_route_study as study


class SealTests(unittest.TestCase):
    def test_permutation(self):
        self.assertEqual(len(study.TAGS), 9)
        for position in range(3):
            self.assertEqual({tag.split("-")[0] for tag in study.TAGS[position::3]}, set(study.metrics.ARMS))
        fits = {tag: {k: hashlib.sha256((k+tag[-4:]).encode()).hexdigest() for k in ("plan", "init")}
                for tag in study.TAGS}
        study.same_seed(fits)
        for key in ("plan", "init"):
            alternate = {k: v.copy() for k, v in fits.items()}
            alternate["repeat-1219"][key] = alternate["repeat-1218"][key]
            with self.assertRaises(ValueError):
                study.same_seed(alternate)
        del fits["repeat-1217"]
        with self.assertRaises(ValueError):
            study.same_seed(fits)

    def test_ordered_transfers(self):
        names = dict(weights="router.safetensors", training="training.json")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base/"run"
            root.mkdir()
            for name in names.values():
                (root/name).write_text(name)
            lines = [study.digest(root/n)+"  "+n+"\n" for n in names.values()]
            host = base/"run.hashes"
            host.write_text("".join(lines))
            self.assertEqual(study.verify(base, "run", names)["weights"], lines[0][:64])
            host.write_text("".join(reversed(lines)))
            with self.assertRaises(ValueError):
                study.verify(base, "run", names)
            host.write_text("".join(lines))
            (root/"training.json").write_text("changed")
            with self.assertRaises(ValueError):
                study.verify(base, "run", names)
