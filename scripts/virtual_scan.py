"""Create one private clean/virtual page pair from an approved PDF page."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageFilter, __version__ as PILLOW

RENDERER = "pdftoppm version 24.02.0"


def transform(points, size, degrees):
    """Convex quadrilaterals in rendered pixel-edge coordinates, origin top left."""
    w, h = size
    if (not isinstance(points, list) or len(points) != 4
            or any(not isinstance(p, list) or len(p) != 2 or
                   not all(type(v) in (float, int) and 0 <= v <= cap for v, cap in zip(p,size))
                   for p in points)):
        raise ValueError("Invalid reference coordinates")
    turns = [(b[0]-a[0])*(c[1]-b[1]) - (b[1]-a[1])*(c[0]-b[0])
             for a,b,c in zip(points, points[1:]+points[:1], points[2:]+points[:2])]
    if not (min(turns) > 0 or max(turns) < 0):
        raise ValueError("Expected a convex ordered quadrilateral")
    angle = math.radians(degrees)
    co, si = math.cos(angle), math.sin(angle)
    moved = [[w/2 + co*(x-w/2) + si*(y-h/2), h/2 - si*(x-w/2) + co*(y-h/2)]
             for x,y in points]
    return moved, any(not (0 <= x <= w and 0 <= y <= h) for x,y in moved)


def build(pdf, dest, page, dpi, seed, polygons):
    if (not isinstance(polygons, list) or page < 1 or not 72 <= dpi <= 600
            or any((p/".git").exists() for p in (dest.resolve(), *dest.resolve().parents))):
        raise ValueError("Check page, DPI, geometry and private output location")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    version = subprocess.check_output(["pdftoppm","-v"], stderr=subprocess.STDOUT,
                                      text=True, timeout=5).splitlines()[0]
    if version != RENDERER:
        raise ValueError("Unexpected PDF renderer version")
    digest = sha256(pdf.read_bytes()).hexdigest()
    angle = random.Random(seed).choice([-1,1]) * .75
    with TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp)
        cmd = ["pdftoppm", "-singlefile", "-gray", "-png", "-r", str(dpi),
               "-f", str(page), "-l", str(page), str(pdf.resolve()), str(path/"render")]
        rendered = subprocess.run(cmd, capture_output=True, timeout=60)
        if (rendered.returncode or not (path/"render.png").is_file()
                or sha256(pdf.read_bytes()).hexdigest() != digest):
            raise ValueError("Missing page, failed render or changed source")
        with Image.open(path/"render.png") as rendered_image:
            if rendered_image.width * rendered_image.height > 40_000_000:
                raise ValueError("Page exceeds pixel budget")
            image = rendered_image.convert("L")
        image.save(path/"clean.png")
        (path/"render.png").unlink()
        labels = []
        for points in polygons:
            moved, clipped = transform(points, image.size, angle)
            labels.append(dict(clean=points, scan=moved, clipped=clipped, review=True))
        small = image.resize(tuple(max(1,v//2) for v in image.size), Image.Resampling.LANCZOS)
        faded = small.resize(image.size, Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(.65))
        rotated = faded.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255)
        buffer = BytesIO()
        rotated.save(buffer, "JPEG", quality=72)
        buffer.seek(0)
        with Image.open(buffer) as scan:
            scan.save(path/"scan.png")
        receipt = dict(schema=1, source=digest, page=page, dpi=dpi, size=list(image.size),
                       renderer=version, pillow=PILLOW, seed=seed, calibrated=False, review=True,
                       recipe=dict(version=1, downsample=2, blur=.65, angle=angle, jpeg=72),
                       polygons=labels, clean=sha256((path/"clean.png").read_bytes()).hexdigest(),
                       scan=sha256((path/"scan.png").read_bytes()).hexdigest())
        (path/"receipt.json").write_text(json.dumps(receipt, sort_keys=True, allow_nan=False))
        dest.mkdir(mode=0o700)
        for name in ("clean.png", "scan.png", "receipt.json"):
            (path/name).rename(dest/name)
        return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--page", required=True, type=int)
    parser.add_argument("--dpi", default=300, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--polygons", type=Path, help="JSON array of clean quadrilaterals")
    args = parser.parse_args()
    os.umask(0o077)
    build(args.pdf, args.destination, args.page, args.dpi, args.seed,
          json.loads(args.polygons.read_text()) if args.polygons else [])
