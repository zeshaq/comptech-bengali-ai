"""Pin the complete set of model files used by the offline benchmark."""

import hashlib
import json

# Hub repository, immutable revision, SHA-256 of the filename -> (size, digest)
# mapping from its model_info?blobs=true response. Excludes cards and licences.
CHECKPOINTS = {
    "base": ("google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475",
             "dde2d1b522f1598842a334bd0a57a17f4fb2ebae0d3ffad2bc3f34ed8c50c5f1"),
    "bangla": ("zeshaq/comptech-gemma-bangla", "85e877da0194d48041fcdf91292fa55c21cb1b30",
               "b7e97e4b771bc2ea3e1f0d545748d16527f57a9d16b683eac7d85d755afa9809"),
}


def check_file(path, size, digest):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"missing, unsafe or incomplete file: {path.name}")
    with path.open("rb") as stream:
        if len(digest) == 64:
            actual = hashlib.file_digest(stream, "sha256")
        else:
            git_blob = hashlib.sha1(f"blob {size}\0".encode())
            actual = hashlib.file_digest(stream, lambda: git_blob)
    if actual.hexdigest() != digest:
        raise ValueError(f"hash mismatch: {path.name}")


def verify(checkpoint, manifest, folder):
    repo, revision, pinned = CHECKPOINTS[checkpoint]
    metadata = json.loads(manifest.read_text("utf-8"))
    if metadata["id"] != repo or metadata["sha"] != revision:
        raise ValueError("unexpected model repository or revision")
    files = {
        a["rfilename"]: (a["size"], a.get("lfs", {}).get("sha256") or a["blobId"])
        for a in metadata["siblings"]
        if "/" not in a["rfilename"] and a["rfilename"].endswith((".json", ".safetensors", ".jinja"))
    }
    if hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() != pinned:
        raise ValueError("unexpected model manifest")
    if {p.name for p in folder.iterdir()} - files.keys() - {"README.md", "LICENSE", "NOTICE"}:
        raise ValueError("use a clean snapshot with only the pinned files")
    for name, (size, digest) in files.items():
        check_file(folder / name, size, digest)
