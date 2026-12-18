"""Synthetic blank and repeated uses of identical anonymous rasters."""
from collections import defaultdict
from io import BytesIO
import json
import unittest
import numpy as np
from eval import hand_margin_crops79 as c


class Inventory(unittest.TestCase):
    def test_unique_bytes_and_all_occurrences(self):
        gray=np.full((32,100),255,np.uint8)
        gray[4:20,2:26]=31
        box=[0,0,40,32]
        other=[60,0,100,32]
        pool=defaultdict(dict)
        routes={k:c.old.layout(pool,gray,[box,other,box]) for k in c.geometry.METHODS}
        files=c.inventory([dict(routes=routes)],pool)
        self.assertEqual(set(files),{"hashes.json","images_512.npy"})
        self.assertEqual(json.loads(files["hashes.json"])["n"],2)
        array=np.load(BytesIO(files["images_512.npy"]),allow_pickle=False)
        self.assertEqual(array.shape,(2,48,512))
        for group in routes.values():
            slots=[r["slot"] for r in group["crops"]]
            self.assertEqual(slots[0],slots[2])
            self.assertNotEqual(slots[0],slots[1])
            self.assertTrue((array[slots[1]]==255).all())
            self.assertTrue((array[slots[0]]<255).any())
            self.assertTrue((array[slots[0],:,:8]==255).all())

    def test_unsupported_kept(self):
        gray=np.zeros((4,400),np.uint8)
        pool=defaultdict(dict)
        route=c.old.layout(pool,gray,[[0,0,400,4],[0,0,4,4]])
        files=c.inventory([dict(routes=dict(test=route))],pool)
        self.assertEqual(json.loads(files["hashes.json"])["n"],1)
        self.assertTrue(route["crops"][0]["unsupported"])
        self.assertIsNone(route["crops"][0]["slot"])
        self.assertEqual(route["crops"][1]["slot"],0)
