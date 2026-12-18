"""Study 100's small blind array format. Only train has any target information."""
from pathlib import Path

import numpy as np

import verify96_data as data
from ink import require

COUNT = {"train":36864, "fit":6144, "dev":8064}
BATCH = 64
PROTOCOL = "1ef59ad1903c7e96901d2f7c8381cfe320e6da7a01f18c2c8a99aaaab2d8fde3"
FROZEN = "f7b6009d1c9e340e4dbda97c0208273acfc3673df2e9aecb0e7c07d960848a7c"
PINS = {
    "LETTER100.md":PROTOCOL,
    "verify96_data.py":"72e05f19f75e97fd96aa5a5eaba9a3eb2b8c1387071986c4cb91cee896f4b344",
    "support91_data.py":"2eb060f834867f8c06f95a359a3870cdc2186a6c6d95ddd7dbc190dc4b861f8c",
    "ink.py":"bcea3c1b5c6acabea6e82aeeaed614d453a53ada20fe34fd128f6eebb30ce172",
}


def sources():
    require(all(data.digest(data.ROOT/name) == pin for name,pin in PINS.items())
            and Path(data.__file__).resolve() == data.ROOT/"verify96_data.py", "Input code changed")
    return dict(PINS, **{"letter100_storage.py":data.digest(Path(__file__))})


def array(path, pin, n, dtype, extra=()):
    data.private(path, False)
    dtype = np.dtype(dtype)
    shape = (n, *extra)
    require(data.pin(pin) and path.stat().st_size == np.prod(shape)*dtype.itemsize
            and data.digest(path) == pin, "Array shape or digest changed")
    return np.memmap(path, dtype=dtype, shape=shape, mode="c")


def read(folder, pin, stage):
    sources()
    data.private(folder)
    doc = data.read(folder/"summary.json", pin)
    names = {"bands.u8", *(("targets.i16",) if stage == "train" else ())}
    require(stage in COUNT and doc.keys() == {"split", "n", "inputs", "files"}
            and doc["split"] == stage and type(doc["n"]) is int and doc["n"] == COUNT[stage]
            and data.pin(doc["inputs"]) and doc["files"].keys() == names
            and {p.name for p in folder.iterdir()} == names | {"summary.json"}, "Different field split")
    bands = array(folder/"bands.u8", doc["files"]["bands.u8"], doc["n"], "u1", (80,512))
    labels = None
    if stage == "train":
        labels = array(folder/"targets.i16", doc["files"]["targets.i16"], doc["n"], "<i2")
        require((labels == -1).sum() == 24576 and ((labels >= 1) & (labels <= 126)).sum() == 12288,
                "Incorrect center labels")
    return doc, bands, labels
