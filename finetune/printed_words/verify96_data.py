"""Owner-only array format for uncut 80 by 512 number rectangles."""
from pathlib import Path

import numpy as np

import support91_data as storage
from ink import require

COUNT = {"train": 30720, "dev": 8064}
ALPHABET = "0123456789০১২৩৪৫৬৭৮৯.,৳"
LABEL_COUNTS = dict(amount=12288, digits=12288, code=2048, pair=2048, bn=768, en=768, blank=512)
PROTOCOL = "656740a0401912e663b75bc6b64da346a83cb3a0e31119b7c4a7249a0585f055"
ROOT = Path(__file__).resolve().parent
EVAL = ROOT.parents[1]/"eval"
digest, private, pin, read, write = storage.digest, storage.private, storage.pin, storage.read, storage.write
encoded = storage.encoded


def sources():
    files = [ROOT/n for n in ("VERIFY96.md", "ink.py", "support91_data.py", "verify96_data.py")]
    require(digest(files[0]) == PROTOCOL, "Changed field protocol")
    return {p.name: digest(p) for p in (*files, EVAL/"print_verify96_prepare.py", EVAL/"print_panel96.py")}


def normalize(pixels):
    """No crop or resize. Divide in integers with ties going to the even level."""
    require(pixels.dtype == np.uint8 and pixels.shape == (80, 512), "Expected one grayscale field")
    white = int(pixels.max())
    scale = max(16, white-int(pixels.min()))
    index = np.arange(256, dtype=np.int32)
    ink = 255*np.maximum(0, white-index)
    whole, remainder = divmod(ink, scale)
    step = (2*remainder > scale) | ((2*remainder == scale) & ((whole & 1) == 1))
    return (whole+step).clip(0, 255).astype(np.uint8)[pixels]


def target(ref):
    """Only positive fields teach the spelling head. All controls have length zero."""
    view = ref["view"]
    require(view in LABEL_COUNTS, "Unexpected training view")
    row = np.zeros(24, dtype=np.uint8)
    if view not in ("amount", "digits"):
        return row, 0
    require(ref["kind"] == "single" and len(ref["words"]) == 1, "Unsupported positive source")
    text = ref["words"][0]["text"]
    require(7 <= len(text) <= 24 and set(text) <= set(ALPHABET)
            and ((view == "amount") == ("." in text))
            and (view != "digits" or text.isdecimal()), "Invalid whole-number target")
    row[:len(text)] = [ALPHABET.index(c)+1 for c in text]
    return row, len(text)


def arrays(folder, receipt, split):
    private(folder)
    info = read(folder/"summary.json", receipt)
    n = COUNT[split]
    files = {"bands.u8": (n, 80, 512)}
    if split == "train":
        files.update({"targets.u8": (n, 24), "lengths.u8": (n,)})
    require(info["n"] == n and info["split"] == split and info["sources"] == sources()
            and pin(info["inputs"]) and files.keys() == info["files"].keys()
            and {p.name for p in folder.iterdir()} == {*files, "summary.json"}
            and info.keys() == {"n", "split", "inputs", "sources", "files", "numpy", "pillow", "seconds",
                               *(("panel", "counts", "symbols") if split == "train" else ())},
            "Wrong field-array roster")
    values = []
    for name, shape in files.items():
        file = folder/name
        private(file, False)
        require(file.stat().st_size == np.prod(shape) and digest(file) == info["files"][name],
                "Changed field arrays")
        values.append(np.memmap(file, mode="c", dtype=np.uint8, shape=shape))
    if split == "train":
        _, labels, lengths = values
        require(pin(info["panel"]) and info["counts"] == LABEL_COUNTS and info["symbols"] == ALPHABET
                and (lengths == 0).sum() == 6144 and (lengths >= 7).sum() == 24576 and lengths.max() <= 24
                and np.array_equal(labels > 0, lengths[:, None] > np.arange(24))
                and set(np.unique(labels).tolist()) == set(range(len(ALPHABET)+1)),
                "Unexpected training targets")
    return info, values
