from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if find_spec("torch") and find_spec("safetensors"):
    from PIL import Image
    import read_hand as read


@unittest.skipUnless(find_spec("torch") and find_spec("safetensors"), "Requires training runtime")
class TestBlind(unittest.TestCase):
    def png(self, dimensions=(30, 24), mode="L"):
        io = BytesIO()
        Image.new(mode, dimensions, 0).save(io, format="PNG")
        raw = io.getvalue()
        key = sha256(raw).hexdigest()
        return dict(id=key, image_sha256=key, img=key+".png", width=dimensions[0],
                    height=dimensions[1]), raw

    def test_canvas(self):
        for dim, ink_area in (((30, 24), 60*48), ((576, 64), 288*32)):
            with Image.open(BytesIO(self.png(dim)[1])) as im:
                result = read.fit(im)
            self.assertEqual(result.shape, (48, 288))
            self.assertEqual(int((result == 0).sum()), ink_area)
            self.assertEqual(result[24, 144], 0)
        for raw in (self.png(mode="RGB")[1], self.png((1025, 20))[1]):
            with Image.open(BytesIO(raw)) as im, self.assertRaises(ValueError):
                read.fit(im)

    def test_blind(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            row, raw = self.png()
            image = base / row["img"]
            image.write_bytes(raw)
            def prepare(rows, sized=True):
                blob = b"".join((json.dumps(x)+"\n").encode() for x in rows)
                (base / "manifest.jsonl").write_bytes(blob)
                return read.prepare(base, len(rows), sha256(blob).hexdigest(), sized)
            self.assertEqual(prepare([row])[0], [row["id"]])
            compact = {k: row[k] for k in ("id", "img", "image_sha256")}
            self.assertEqual(prepare([compact], False)[0], [row["id"]])
            for rows in ([row, row], [dict(row, label="")], [compact], [dict(row, width=9)],
                         [dict(row, img="../x.png")], [dict(row, id="0"*64)]):
                with self.assertRaises(ValueError):
                    prepare(rows)
            image.write_bytes(b"x")
            with self.assertRaises(ValueError):
                prepare([row])


if __name__ == "__main__":
    unittest.main()
