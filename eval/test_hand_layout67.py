"""Invented geometry only. No registration or access to any original case."""
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

if __package__:
    from . import hand_layout67 as m
else:
    import hand_layout67 as m


def box(x, y, u, v, ordinal=1):
    return dict(ordinal=ordinal, box=[x,y,u,v], quad=[[x,y], [u,y], [u,v], [x,v]])


class LayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
        cls.ops = m.detectors()

    def test_width_transitions(self):
        self.assertEqual(m.geometry(1, 200), (1, 512))
        self.assertEqual(m.geometry(5, 96), (2, 512))
        self.assertEqual(m.geometry(7, 96), (4, 512))
        for width, nxt in zip(m.BUCKETS, [768,1024,1280,1536,None], strict=True):
            self.assertEqual(m.geometry(width-16, 48), (width-16, width))
            self.assertEqual(m.geometry(width-15, 48), (width-15, nxt))
        with self.assertRaises(ValueError):
            m.geometry(0, 1)

    def test_direct_same_box_unsupported_and_redaction(self):
        gray = np.arange(50*1522, dtype=np.uint8).reshape(50,1522)
        pool = defaultdict(dict)
        first = dict(box(1,1,1521,49), strict=True, index=4)
        second = box(1,1,1522,49,2)
        a, b = m.direct(pool, gray, [first, second])["crops"]
        self.assertFalse({"index", "strict"} & (a.keys() | b.keys()))
        self.assertEqual(b["quad"], second["quad"])
        self.assertTrue(b["unsupported"])
        self.assertEqual([b[k] for k in ("raster_sha256", "slot", "bucket")], [None]*3)
        raster = np.frombuffer(pool[1536][a["raster_sha256"]], np.uint8).reshape(48,1536)
        np.testing.assert_array_equal(raster[:, 8:-8], gray[1:49,1:1521])
        self.assertTrue(np.all(raster[:, :8] == 255) and np.all(raster[:, -8:] == 255))
        with self.assertRaises(ValueError):
            m.direct(pool, gray, [second])

    def test_padding_and_physical_reuse_across_routes(self):
        pool = defaultdict(dict)
        gray = np.arange(90*32, dtype=np.uint8).reshape(32,90)
        lines = [box(1,0,65,32), box(10,4,20,9,2), box(1,0,65,32,3)]
        a = m.direct(pool, gray, lines)
        b = m.direct(pool, gray, lines[:1])
        files = m.archive([dict(routes=dict(direct=a, v3=b))], pool)
        self.assertEqual(set(files), {"images_512.npy"})
        array = np.load(BytesIO(files["images_512.npy"]), allow_pickle=False)
        self.assertEqual(array.shape, (2,48,512))
        self.assertEqual([m.digest(row.tobytes()) for row in array], sorted(pool[512]))
        first, other, again = a["crops"]
        self.assertEqual(first["slot"], again["slot"])
        self.assertEqual(first["slot"], b["crops"][0]["slot"])
        self.assertNotEqual(first["slot"], other["slot"])
        np.testing.assert_array_equal(array[first["slot"]], m.pages.raster(Image.fromarray(gray[:,1:65])))

    def test_mask_and_actual_unclipped_inverse(self):
        _, crop, rotate = self.ops["v5"]
        angle = 8.5
        gray = np.arange(1200, dtype=np.uint8).reshape(30,40)
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        matrix, w, h = rotate(40,30,angle)
        mask = np.zeros((4,4), np.uint8)
        mask[:, :2] = 255
        lines = [dict(box_r=[0,0,w+2,h+1], cell=[1,0], poly=[[0,0]]*4)]*2
        seg = dict(lines=lines, angle=angle, rules_mask=mask, dbg={"table":True})
        route = m.automatic(defaultdict(dict), bgr, lambda _:seg, crop, rotate)
        self.assertEqual(route["mask"], dict(shape=[4,4], sha256=m.digest(mask.tobytes())))
        self.assertEqual(route["dbg"], {"table":True})
        self.assertEqual([c["ordinal"] for c in route["crops"]], [1,2])
        c = route["crops"][0]
        self.assertEqual(c["actual_box_r"], [0,0,w,h])
        self.assertEqual(c["cell"], [1,0])
        self.assertEqual(c["poly"], lines[0]["poly"])
        self.assertTrue(np.min(c["quad"]) < 0)
        forward = (np.asarray(c["quad"])-.5) @ matrix[:,:2].T + matrix[:,2] + .5
        np.testing.assert_allclose(forward, [[0,0],[w,0],[w,h],[0,h]], atol=1e-12)
        pixels = cv2.warpAffine(gray, matrix, (w,h), flags=cv2.INTER_CUBIC, borderValue=255)
        pixels[:,:(w+1)//2] = 255
        self.assertEqual(c["pixel_sha256"], m.digest(pixels.tobytes()))

    def test_missing_changed_and_empty_regions(self):
        _, crop, rotate = self.ops["v3"]
        bgr = np.zeros((32,50,3), np.uint8)
        seg = dict(angle=0, lines=[dict(box_r=[1,1,30,20])])
        for altered in [lambda *_: [], lambda *_: [bgr[2:21,1:30]+1], lambda *_: [bgr[:0,:0]]]:
            with self.assertRaises(ValueError):
                m.automatic(defaultdict(dict), bgr, lambda _:seg, altered, rotate)
        seg["lines"][0]["box_r"] = [60,0,70,30]
        with self.assertRaises(ValueError):
            m.automatic(defaultdict(dict), bgr, lambda _:seg, crop, rotate)

    def test_real_detectors_blank_page(self):
        bgr = np.full((128,240,3), 255, np.uint8)
        bgr.flags.writeable = False
        for ops in self.ops.values():
            route = m.automatic(defaultdict(dict), bgr, *ops)
            self.assertEqual(route["crops"], [])

    def test_real_detectors_order_and_reported_boxes(self):
        bgr = np.full((560,1100,3), 255, np.uint8)
        for y in range(40,510,60):
            for x in range(100,950,40):
                cv2.rectangle(bgr, (x,y), (x+15,y+23), (16,16,16), 3)
        bgr.flags.writeable = False
        for detect, crop, rotate in self.ops.values():
            result = detect(bgr)
            route = m.automatic(defaultdict(dict), bgr, lambda _:result, crop, rotate)
            self.assertEqual(len(route["crops"]), 8)
            self.assertEqual([c["ordinal"] for c in route["crops"]], list(range(1,9)))
            for line, c in zip(result["lines"], route["crops"], strict=True):
                self.assertEqual({k:c[k] for k in line}, line)
            self.assertEqual(json.loads(m.packed(route)), route)

    def test_private_stage_replay_and_seal(self):
        with TemporaryDirectory() as temp:
            source = Path(temp)/"pages"
            blind = source/"inputs"
            blind.mkdir(parents=True)
            refs = []
            for i in range(33):
                png = BytesIO()
                Image.new("L", (5,24), i).save(png, format="PNG")
                key = m.digest(png.getvalue())
                (blind/(key+".png")).write_bytes(png.getvalue())
                (blind/(key+".png")).chmod(0o600)
                lines = [box(0,y,5,y+1,y+1) for y in range(21+(i < 13))]
                refs.append(dict(id=key, width=5, height=24, lines=lines, group=1))
            out = Path(temp)/"sealed"
            empty = {name:(lambda _: dict(angle=0, lines=[]), crop, rotate)
                     for name, (_,crop,rotate) in self.ops.items()}
            with patch.object(m.pages, "verify", return_value=refs) as checked, patch.object(m,"detectors",return_value=empty):
                pin = m.stage(source, out)
                checked.assert_called_once_with(source, m.SOURCE)
                self.assertEqual(m.stage(source, out, verify=pin), pin)
                with self.assertRaises(ValueError):
                    m.stage(source, out)
                with self.assertRaises(ValueError):
                    m.stage(source, source/"output")
            records = m.verify(out, pin)
            self.assertEqual([r["id"] for r in records], [r["id"] for r in refs])
            summary = json.loads((out/"summary.json").read_bytes())
            self.assertEqual(summary["unique"], {"512":33})
            self.assertEqual(summary["counts"]["direct"]["crops"], 706)
            self.assertEqual(summary["counts"]["v3"]["empty_pages"], 33)
            inputs = out/"inputs"
            self.assertEqual({p.name for p in inputs.iterdir()}, {"hashes.json", "images_512.npy"})
            for name in ["summary.json","routes.jsonl","inputs/hashes.json","inputs/images_512.npy"]:
                path = out/name
                data = path.read_bytes()
                path.write_bytes(data+b"x")
                with self.assertRaises(ValueError):
                    m.verify(out, pin)
                path.write_bytes(data)
            with self.assertRaises(ValueError):
                m.verify(out, "f"*64)
            (inputs/"unexpected").touch()
            with self.assertRaises(ValueError):
                m.verify(out, pin)
            (inputs/"unexpected").unlink()
            (inputs/"hashes.json").chmod(0o644)
            with self.assertRaises(ValueError):
                m.verify(out, pin)


if __name__ == "__main__":
    unittest.main()
