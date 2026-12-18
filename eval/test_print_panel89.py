"""Small invented designs and opaque lists for study 89. No archived inputs or models."""
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import print_panel89 as p
else:
    import print_panel89 as p


def synthetic_rows():
    """Exercise the count checks without drawing names or reading historical data."""
    for entry in p.design():
        face,size,paper,script = entry["cell"]
        lines = []
        for kind,bits in entry["factors"].items():
            roles = ["heading","modifier","item"]
            if bits[1] or kind == "target":
                roles.append("compound")
            if kind == "mixed" and bits[2]:
                roles.append("stock")
            if kind == "amount":
                roles.append(("number","price")[bits[2]])
            lines.append(dict(kind=kind,tokens=roles.copy(),roles=roles))
        lines[-1].update(slot=entry["slot"],script=p.t.SCRIPTS[script],
                         pair=["01" if entry["leading"] else "1","1" if entry["mirror"] else "2"])
        yield dict(lines=lines,face=p.t.cw.FACES[face],size=p.SIZES[size],paper=p.PAPER[paper],
                   ruled=bool((size ^ paper ^ (face >> 1)) & 1))


class Design(unittest.TestCase):
    def test_counterbalance(self):
        rows = p.design()
        self.assertEqual(rows,p.design())
        self.assertEqual({r["cell"] for r in rows},set(product(range(4),repeat=4)))
        for kind in (*p.k.KINDS,"target"):
            self.assertEqual(Counter(r["factors"][kind] for r in rows),
                             {bits:16 for bits in product(range(2),repeat=4)})
        pattern = Counter((*[r["factors"][k][1] for k in p.k.KINDS],r["factors"]["mixed"][2])
                          for r in rows)
        self.assertEqual(pattern,{bits:8 for bits in product(range(2),repeat=5)})
        slots = defaultdict(Counter)
        for row in rows:
            slots[row["cell"][3],row["leading"],row["mirror"]][row["slot"]] += 1
        self.assertEqual(len(slots),12)
        for values in slots.values():
            self.assertEqual(set(values),set(range(5)))
            self.assertLessEqual(max(values.values())-min(values.values()),1)

    def test_counts_and_omitted_occurrences(self):
        rows = list(synthetic_rows())
        stats = p.counts(rows)
        self.assertEqual(stats["ordinary_lengths"],dict(zip(map(str,range(13,19)),(8,40,80,80,40,8))))
        self.assertEqual([stats[f"slot_{i}"] for i in range(5)],[51,51,52,51,51])
        self.assertEqual(sum(stats[k] for k in ("stock","number","price"))*4,1536)
        self.assertRaises(ValueError,p.counts,rows[1:])
        target = rows[0]["lines"][-1]
        target["slot"] = (target["slot"]+1)%5
        self.assertRaises(ValueError,p.counts,rows)
        rows = list(synthetic_rows())
        rows[1]["lines"][0]["tokens"].pop()
        self.assertRaises(ValueError,p.counts,rows)


class Opaque(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        initial = {f"old-{i}":p.k.key(str(i)) for i in range(98)}
        self.pins = initial.copy()
        for directory,kinds in p.EXTRA.items():
            (self.root/directory).mkdir(mode=0o700)
            for kind in kinds:
                key = f"{directory}/{kind}.sha256"
                path = self.root/key
                p.t.sy.write(path,(p.k.key(key)+"\n").encode())
                self.pins[key] = p.ink.digest(path)
        self.enterContext(patch.object(p.prior,"history",
                            side_effect=lambda _: (defaultdict(set),{},initial.copy())))
        self.enterContext(patch.object(p,"GUARD",p.k.key(p.t.render.encode(self.pins))))

    def test_no_dependency_on_previous_examples_or_receipts(self):
        pool,_,pins = p.history(self.root)
        self.assertEqual(pins,self.pins)
        self.assertEqual(len(pins),137)
        self.assertEqual(len(pool["ink"]),4)
        self.assertEqual(len(pool["compact_ink"]),4)
        self.assertEqual(len(pool["groups"]),2)
        self.assertEqual(len(pool["crops"]),1)
        path = self.root/"amount86-train/aliases.sha256"
        path.write_bytes((p.k.key("different")+"\n").encode())
        self.assertRaisesRegex(ValueError,"roster",p.history,self.root)

    def test_previous_word_and_compound_safeguards(self):
        used = {kind:set() for kind in p.INVENTORY}
        key = p.k.key("panel78-dev/words.sha256")
        used["words"].add(key)
        self.assertEqual(p.exposure(self.root,used,self.pins)["panel78-dev"]["words"],1)
        for directory,kinds in p.EXTRA.items():
            for kind in kinds:
                if directory == "panel78-dev" and kind in ("words","families"):
                    continue
                with self.subTest(directory=directory,kind=kind):
                    altered = dict(used,**{kind:{p.k.key(f"{directory}/{kind}.sha256")}})
                    self.assertRaisesRegex(ValueError,"overlap",p.exposure,self.root,altered,self.pins)

    def test_private_direct_inputs(self):
        path = self.root/"amount86-dev/families.sha256"
        path.chmod(0o644)
        self.assertRaises(ValueError,p.history,self.root)
        path.chmod(0o600)
        link = self.root/"linked"
        link.hardlink_to(path)
        self.assertRaises(ValueError,p.history,self.root)
        link.unlink()
        path.rename(link)
        path.symlink_to(link)
        self.assertRaises(ValueError,p.history,self.root)

    def test_external_pin_required_before_parsing(self):
        (self.root/"inputs").mkdir(mode=0o700)
        p.t.sy.write(self.root/"summary.json",b"not json")
        self.assertRaisesRegex(ValueError,"pin",p.load,self.root,"0"*64)


class Comparisons(unittest.TestCase):
    def test_uncut_bytes(self):
        pixels = np.full((90,312),231,np.uint8)
        self.assertIsNone(p.uncut(pixels))
        pixels[21:49,8:54] = 12
        pixels[32:57,97:115] = 81
        line = p.ink.Line.observe(pixels)
        self.assertEqual(len(line.gaps),1)
        box, = line.regions([False]*len(line.gaps))
        crop,_ = line.word(box)
        self.assertEqual(p.uncut(pixels),p.sha256(crop.tobytes()).hexdigest())

    def test_no_screening_on_ink_estimator(self):
        used = {"ink":{"full"},"compact_ink":{"strip"}}
        pool = defaultdict(set)
        pixels = np.full((56,250),241,np.uint8)
        pixels[12:44,20:40] = 210  # below the original estimator's contrast requirement
        records = [(0,{"blank":False},{}),(1,{"blank":True},{})]
        with patch.object(p.prior,"characterize",return_value={"positive_empty":1}), \
             patch.object(p.prior,"aligned",return_value=records), \
             patch.object(p.ink,"load_image",return_value=pixels):
            self.assertEqual(p.characterize(Path("."),{},used,pool),
                             {"positive_empty":1,"uncut":{}})
            pixels[15:22,5:30] = 20
            pool["crops"].add(p.uncut(pixels))
            self.assertRaisesRegex(ValueError,"uncut",p.characterize,Path("."),{},used,pool)
            pool["crops"].clear()
            for name in ("ink","compact_ink"):
                with self.subTest(kind=name):
                    pool[name] = used[name]
                    self.assertRaisesRegex(ValueError,"ink support",p.characterize,Path("."),{},used,pool)
                    pool[name] = set()


if __name__ == "__main__":
    unittest.main()
