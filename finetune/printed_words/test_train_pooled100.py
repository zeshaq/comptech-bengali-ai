"""Invented data only. Confirm the feature tap, fitting convention and readback checks."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

import train_pooled100 as t


class Pooled(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t.prior.cpu.isolate()
        t.prior.cpu.configure()

    def test_frozen_order_and_values(self):
        models = [t.prior.initial(k).eval().requires_grad_(False) for k in (9601,9602)]
        init = [t.prior.state(m,0) for m in models]
        bands = np.random.default_rng(45).integers(0,256,(128,80,512),dtype=np.uint8)
        matrix, times = t.features(models, bands)
        self.assertEqual(len(times),2)
        self.assertEqual(matrix.shape,(128,256))
        self.assertEqual(matrix.dtype,np.float64)
        for j,m in enumerate(models):
            self.assertEqual(t.prior.state(m,0), init[j])
            self.assertFalse(m.judge._forward_pre_hooks)
            with torch.inference_mode():
                for start in (0,64):
                    x = torch.from_numpy(bands[start:start+64]).float().unsqueeze(1)/255.
                    hidden = m.layers(m.stem(x).squeeze(2).contiguous())
                    expected = torch.cat((hidden.mean(2),hidden.amax(2)),1).numpy()
                    np.testing.assert_array_equal(expected, matrix[start:start+64,128*j:128*j+128])
        for changed in (models[:1],models[:1]*2):
            with self.assertRaises(ValueError):
                t.features(changed, bands)
        with self.assertRaises(ValueError):
            t.features(models, bands[:63])
        models[-1].train()
        with self.assertRaises(ValueError):
            t.features(models, bands)

    def test_regression_replays_unknown_and_constant_columns(self):
        rng = np.random.default_rng(120)
        features = rng.normal(size=(400,256))
        features[:,0] = 4.
        y = np.arange(400)%3 == 0
        features[:,1] = np.where(y, 5., -5.)
        model = t.fit(features,y)
        t.model_check(model)
        self.assertEqual(model["scale"][0], 1.)
        self.assertTrue(model["converged"])
        holdout = rng.normal(size=(100,256))
        reference = t.StandardScaler().fit(features)
        classifier = t.LogisticRegression(**t.PARAMS).fit(reference.transform(features), y)
        np.testing.assert_array_equal(t.predict(model,holdout),classifier.decision_function(reference.transform(holdout)))
        for key,value in (("iterations", True), ("coef", [0.]*256), ("intercept", np.inf),
                          ("mean", model["mean"][:-1]), ("scale", [0.]*256), ("params", {})):
            with self.subTest(field=key), self.assertRaises(ValueError):
                t.predict(dict(model, **{key:value}), holdout)
        with self.assertRaises(ValueError):
            t.fit(features, np.ones(400,dtype=bool))

    def test_arrays_cannot_borrow_training_supervision(self):
        with TemporaryDirectory() as f, patch.dict(t.store.COUNT, {"fit":3}):
            root = Path(f)
            arr = root/"bands.u8"
            arr.write_bytes(bytes(3*80*512))
            doc = dict(split="fit", n=3, inputs="8"*64, files={arr.name:t.data.digest(arr)})
            pin = t.data.write(root/"summary.json",doc)
            actual, image, labels = t.store.read(root,pin,"fit")
            self.assertEqual(doc,actual)
            self.assertIsNone(labels)
            self.assertFalse(image.any())
            with self.assertRaises(ValueError):
                t.store.read(root,pin,"dev")
            arr.write_bytes(bytes(3*80*512-1))
            with self.assertRaises(ValueError):
                t.store.read(root,pin,"fit")
            arr.write_bytes(bytes(3*80*512))
            (root/"targets.i16").write_bytes(bytes(6))
            with self.assertRaises(ValueError):
                t.store.read(root,pin,"fit")


if __name__ == "__main__":
    unittest.main()
