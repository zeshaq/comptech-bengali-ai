"""Run from the project root with python3 -B -m unittest discover -s eval -p print_tracking_test.py."""
from collections import defaultdict
from itertools import product
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import ImageChops

import print_tracking_keys as keys
import print_tracking as panel
import print_tracking_geometry as geo
from ink import Line


def oracle(line, refs, frames):
    """Exhaust all gap choices and sequence alignments on tiny masks."""
    def allowed(a, b):
        x, y, u, v = a
        l, t, r, d = b["box"]
        overlap = max(0, min(u,r)-max(x,l)) * max(0, min(v,d)-max(y,t))
        union = (u-x)*(v-y)+(r-l)*(d-t)-overlap
        text = b["text"]
        need = len(text) + sum(text[i] == text[i-1] for i in range(1,len(text)))
        return 2*overlap >= union and (not frames or need <= line.word(a)[1])

    best, full = 0, False
    for cuts in product((False, True), repeat=len(line.gaps)):
        boxes = line.regions(cuts)
        scores = [0]*(len(refs)+1)
        for a in boxes:
            old, scores = scores, [0]
            for j, b in enumerate(refs):
                scores.append(max(old[j+1], scores[-1], old[j]+int(allowed(a, b))))
        best = max(best, scores[-1])
        full |= len(boxes) == len(refs) == scores[-1]
    return best, int(full)


class Ceilings(unittest.TestCase):
    def test_all_gap_subsets(self):
        rng = Random(343)
        for n in range(7):
            for run in range(9):
                p = np.full((16,48), 250, dtype=np.uint8)
                for i in range(n):
                    p[rng.randrange(2,6):rng.randrange(10,15),i*7+1:i*7+6] = 22
                refs = [dict(box=[i*7,2,i*7+6,14], text="A"*(1+(i+run)%9))
                        for i in range(rng.randrange(7)) if rng.randrange(3)]
                line = Line.observe(p)
                self.assertEqual(geo.ceilings(line, refs), oracle(line,refs,False)+oracle(line,refs,True))

    def test_tie_extras_and_frame_limit(self):
        pixels = np.full((20,40), 255, dtype=np.uint8)
        pixels[3:13,2:6] = 0
        pixels[3:13,15:19] = 0
        line = Line.observe(pixels)
        self.assertEqual(geo.ceilings(line, [dict(box=[2,3,10,13], text="১১")]), (1,0,1,0))
        words = [dict(box=[a,3,a+4,13], text="AAAA") for a in (2,15)]
        self.assertEqual(geo.ceilings(line, words), (2,1,0,0))
        self.assertEqual(geo.budget([1,0,249,28]), (False,64))
        self.assertEqual(geo.budget([1,0,250,28]), (True,64))

    def test_detect_missing_and_shared_space(self):
        p = np.full((10,30), 255, dtype=np.uint8)
        p[1:9,2:6] = p[1:9,20:24] = 0
        ref = dict(view="ordinary", words=[dict(text="A",box=[x,1,x+4,9]) for x in (2,11,20)])
        scores, complete, _ = geo.measure(Line.observe(p), ref, p == 0)
        self.assertEqual((scores["word_ink"], scores["shared_gaps"], scores["max_words"], complete), (2,1,2,0))


class SourcePlan(unittest.TestCase):
    def test_keys(self):
        self.assertEqual(keys.values("০৭৭", "0১"), {keys.key(x) for x in ("077","01","07701","77","1","7701")})
        self.assertEqual(set().union(*keys.BANDS.values()), set(range(192)))
        self.assertEqual(sum(map(len, keys.BANDS.values())), 192)
        self.assertRaises(ValueError, keys.values, "11", "X")
        self.assertEqual(keys.key(keys.render.encode(keys.PINS)), panel.EXCLUSIONS)

    def test_boundaries_and_repetition(self):
        pool, seen = defaultdict(set), set()
        for script in keys.SCRIPTS:
            pair = keys.codes(Random(script), "dev", pool, seen, (6,6), False, True, False, script)
            self.assertEqual(pair[0], pair[1])
        self.assertEqual(len(seen), 8)
        self.assertTrue(all(int(k[:2],16) in keys.BANDS["dev"] for k in seen))

    def test_storage(self):
        with TemporaryDirectory() as d:
            t = Path(d)/"pack"
            panel.Storage(t, False).save("test", b"A")
            check = panel.Storage(t, True)
            self.assertRaises(ValueError, check.save, "test", b"B")
            self.assertRaises(FileExistsError, panel.Storage, t, False)
            (t/"link").symlink_to(t/"test")
            self.assertRaises(ValueError, check.save, "link", b"A")


class Typography(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row = dict(group="independent", size=24, dimensions=[1760,112], face="Serif", paper="noise",
                       pair=["৪৮9৩৫", "8৭8০৬"], script="block", ambiguous=False,
                       flank=["নীড়", "এলাকা:", "Oak"], anchors={}, ruled=False)
        cls.shaper = keys.sy.Shaper(cls.row["face"])

    def test_actual_pixels_and_control(self):
        for size in keys.SIZES:
            row = dict(self.row, size=size)
            paper, _ = panel.canvas(row, "target")
            rasters = list(panel.bands(row, "target", self.shaper))
            self.assertEqual(len({panel.png(im)[0]["id"] for im,_ in rasters}),4)
            signatures, bounds, centers = [], [], []
            for image, r in rasters:
                delta = ImageChops.difference(paper, image)
                glyphs = r["glyphs"]
                signatures.append(([delta.crop(b).tobytes() for b in glyphs],
                                   r["words"][:2],r["words"][-1],delta.getbbox()))
                bounds.append(panel.enclose(glyphs))
                centers.append(glyphs[r["pivot"]][0] - glyphs[r["pivot"]-1][2])
            self.assertTrue(all(s == signatures[0] for s in signatures))
            self.assertEqual((bounds[0],bounds[2]), (bounds[1],bounds[3]))
            self.assertEqual(centers[1], centers[2])
            self.assertLess(centers[0],centers[1])
            self.assertLess(centers[2],centers[3])

    def test_ambiguity(self):
        [(image,ref)] = panel.bands(dict(self.row, ambiguous=True), "target", self.shaper)
        self.assertNotIn("words",ref)
        self.assertNotIn("label",ref)
        first, second = ref["alternatives"]
        self.assertEqual(first["label"].replace(" ",""), second["label"].replace(" ",""))
        self.assertEqual((len(first["words"]),len(second["words"])),(4,5))
        self.assertEqual(image.size,tuple(self.row["dimensions"]))


if __name__ == "__main__":
    unittest.main()
