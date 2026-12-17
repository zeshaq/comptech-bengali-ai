"""Render a new *development* set for offline Bengali text localization.

Six invented paragraphs of five lines, six mixed-script lists of five lines
(each has Bengali and Latin digits with leading zeros), six 3 x 2 grids
with a repeated multiword cell, and six four-line pages tilted by 3, 5 or
7 degrees in either direction. Four unwritten controls include a ruled
sheet and an empty grid. Grid rules are background, never transcription.
Only the bundled fonts and the new sentences below enter rendering.

Use Python 3.12, Pillow 10.2.0 with RAQM 0.10.1 and FreeType 2.13.2 for the
frozen build. Other rasterizer versions can change the pixels and hashes.
Each line is typeset on its own padded mask. The quad encloses
the occupied pixel cells including antialiasing after rotation, projected
onto the known baseline and its perpendicular. Coordinates are pixel edges,
clockwise TL, TR, BR, BL in image space (y down). Order is row-major.

Run python3 -B eval/spotting_pages.py /private/fresh-directory.
Keep refs.json local. Transfer only inputs/, whose shuffled manifest and
PNG names use content hashes without transcript, location or class.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFont, ImageOps, features

SIZE = (928, 704)
FONTS = {
    "HindSiliguri": "45071a7da902a74877f432722f525d00502d61aef71fca4cab3da8a23156c33d",
    "NotoSansBengali": "9bb35b3547829ecc42041b6017e87fd4c5f1da1edcd00f59171777050f346018",
}
PLAIN = (
    ("পলাশবনের পাশে মোমের কারখানা।", "তৃষা সেখানে শুকনো পাপড়ি বাছছে।", "চৌকো ছাঁচে সাজানো হলো লাল ফুল।",
     "গরম মোম ঢেলে বাতি গড়ল তৃষা।", "ঠান্ডা হলে ছাঁচ খুলে রং মিলিয়ে দেখল।"),
    ("চরের ধারে আজ ঘুড়ির হাট বসেছে।", "উত্তরের তাঁবুতে মিলছে রেশমি সুতা।", "হালকা কাগজে মেঘ এঁকেছে অর্ণব।",
     "তার বোন চাইল রুপালি লেজ।", "বাতাস পেলেই উড়বে দুই মেঘ।"),
    ("বিলের জলে ডুবে ছিল বাঁশের সাঁকো।", "ভোরে জল নামতেই কাঠ আনল সবাই।", "মাঝের খুঁটিতে ফাটল ধরেছে।",
     "সেই খুঁটির পাশে নতুন খুঁটি পুঁতল ওরা।", "বিকেলে সাঁকো পেরোল প্রথম যাত্রী।"),
    ("গ্রহণ দেখার জন্য ছাদে চাদর পাতা।", "মেঘ সরে গিয়ে ফুটল লালচে চাঁদ।", "পাশে রাখা দূরবিনে চোখ রাখল নীরা।",
     "পাতলা ছায়ার কিনারা স্পষ্ট হলো।", "ছোট খাতায় সে আঁকল চাঁদের দশা।"),
    ("পুরোনো তাঁতের চাকা ঘুরছে আবার।", "রেশমের বদলে এবার পাটের সুতা।", "গাঢ় বেগুনি পাড় বুনছেন দাদি।",
     "আঁচলে ফুটবে শাপলার নকশা।", "নমুনা দেখতে ঢুকলেন পাশের তাঁতি।"),
    ("শহরের গলিতে বীজ বদলের আসর।", "খামে ভরে আনা হয়েছে লাউয়ের বীজ।", "গন্ধরাজের চারা দিলেন এক ক্রেতা।",
     "বিনিময়ে নিলেন পুঁইশাকের ডগা।", "ছুটির দিন আবার বসবে এই আসর।"),
)
MIXED = (
    ("Dew 04 শিশির পাত্র ০১৭", "কুয়াশা Jar ০৬ সারি 013", "বৃষ্টি Tube 008 খোপ ০২",
     "Mist ০৩ নমুনা বাক্স 021", "তুষার Tray 09 পাত্র ০৪২"),
    ("তাল Track ০১২ পর্ব 08", "Echo 023 বাঁশির সুর ০৪", "ঢোল Beat 007 ছন্দ ০৩",
     "Tape ০১৪ ঘুঙুর খণ্ড 06", "সেতার Loop 05 রেকর্ড ০২৯"),
    ("বকুল Case 02 সংগ্রহ ০০৭", "Seed ০৮ শিমুল কৌটা 036", "জারুল Lot 054 ঝুড়ি ০৬",
     "Bloom 03 পলাশ খোপ ০২৫", "কদম Pack ০৯ দল 018"),
    ("Glaze 016 নীল পেয়ালা ০৮", "বাটি Rack ০২৩ সারি 04", "Clay ০৬ মাটির কলস 017",
     "টালি Batch 031 ছাঁচ ০২", "Kiln 05 প্রদীপ ধাপ ০৩৮"),
    ("ফড়িং Tag ০২ নথি 049", "Moth 008 পতঙ্গ ডালা ০১", "গুবরে Box 05 দাগ ০৬১",
     "Wing ০৩ প্রজাপতি কাচ 015", "পিঁপড়া Slide 024 স্তর ০৯"),
    ("তুলি Set 03 তাক ০২৬", "Ochre ০৭ হলুদ গুঁড়া 041", "কাগজ Roll 009 মাপ ০৫",
     "Ink 018 বেগুনি শিশি ০৪", "রং Blend ০১৬ নম্বর 02"),
)
# Place the repeated first string in another row, sometimes another column.
GRID = (
    ("বাদামি খোলস ১৭", "ফিকে খোলস ০৮", "মসৃণ খোলস ২১", "ছোপযুক্ত খোলস ০৩", "পাতলা খোলস ১৯"),
    ("কাঠের নাটাই ২৩", "টিনের বাক্স ৪১", "পাটের দড়ি ৩৭", "লোহার হুক ১৪", "কাঠের চাকা ৩২"),
    ("ঝিনুকের মালা ০৫", "পাথরের দুল ১২", "শাঁখের বালা ০২", "রুপার চুড়ি ০৯", "পুঁতির ফিতা ১৩"),
    ("গোলাপি পালক ৩৬", "নীল পালক ১৮", "হলুদ পালক ৪৭", "ধূসর পালক ২৬", "কালো পালক ৯১"),
    ("টক জলপাই ৩৮", "কাঁচা আমড়া ২৯", "পাকা ডুমুর ৪২", "বুনো কুল ০৪", "কচি তেঁতুল ১৫"),
    ("কাচের লাটিম ০৬", "কাগজের পাখা ২৬", "মাটির ঘোড়া ০১", "কাঠের নৌকা ০৭", "পাটের পুতুল ২৪"),
)
TILTED = (
    ("পিঠার গায়ে জালের ছাপ", "খেজুরের রসে ভেজা চাল", "মেঝেতে আলপনার বৃত্ত", "তামার পাতে তিলের নাড়ু"),
    ("কাঠঠোকরার শব্দ শুনি", "ডালে দোলে ছোট্ট বাসা", "খড়কুটো জুড়েছে পাখি", "নিচে পাতার নরম স্তর"),
    ("শালুকের ডাঁটা ভাসে", "দূরে সাদা পানকৌড়ি", "হেলে পড়া হিজলগাছ", "পাড়ঘেঁষা ডিঙি নৌকা"),
    ("শুকনো লঙ্কার গন্ধ", "রোদে রাখা তেজপাতা", "পিঁড়ির পাশে হামানদিস্তা", "শিলপাটায় ভাঙা ধনে"),
    ("ছাদের কিনারে টব", "মাটির নিচে নতুন শিকড়", "নরম পাতার সরু রেখা", "চারা ঢেকেছে নীল জাল"),
    ("লাল ফানুসের ছায়া", "নিভে গেল শেষ সলতে", "ঘাটে ফেরে জেলের দল", "কুপি হাতে পথের বাঁকে"),
)


def face(name, size):
    data = (Path(__file__).parent / "fonts" / f"{name}-Regular.ttf").read_bytes()
    if sha256(data).hexdigest() != FONTS[name] or not features.check("raqm"):
        raise ValueError("Use the bundled, pinned fonts and a RAQM-enabled Pillow")
    return ImageFont.truetype(BytesIO(data), size, layout_engine=ImageFont.Layout.RAQM)


def raster(text, font, angle):
    x0, y0, x1, y1 = font.getbbox(text)
    mask = Image.new("L", (x1 - x0 + 64, y1 - y0 + 64))
    ImageDraw.Draw(mask).text((32 - x0, 32 - y0), text, font=font, fill=255)
    if angle:
        mask = mask.rotate(angle, Image.Resampling.BICUBIC, expand=True)
    box = mask.getbbox()
    if not box or min(box[0], box[1], mask.width - box[2], mask.height - box[3]) < 8:
        raise ValueError("Empty or clipped ink")
    return mask.crop(box)


def quad(mask, left, top, angle):
    width, height = mask.size
    if not angle:
        return [[left, top], [left + width, top], [left + width, top + height], [left, top + height]]
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    pixels, projected = mask.tobytes(), []
    for y in range(height):
        row = pixels[y * width:(y + 1) * width]
        if not row.strip(b"\0"):
            continue
        # Each nonempty row's extreme pixel edges suffice for both projections.
        for x in (width - len(row.lstrip(b"\0")), len(row.rstrip(b"\0"))):
            for edge in (y, y + 1):
                projected.append((c * x - s * edge, s * x + c * edge))
    us, vs = zip(*projected)
    # Round outwards by a tiny fraction of a pixel before serializing.
    u0, u1 = min(us) - 1e-5, max(us) + 1e-5
    v0, v1 = min(vs) - 1e-5, max(vs) + 1e-5
    return [[round(left + c * u + s * v, 6), round(top - s * u + c * v, 6)]
            for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]


def paper(kind, index):
    page = Image.new("L", SIZE, 232 if (kind, index) == ("blank", 1) else 255)
    pen = ImageDraw.Draw(page)
    if kind == "grid" or (kind, index) == ("blank", 2):
        for x in (36, 464, 892):
            pen.line((x, 46, x, 658), fill=150, width=2)
        for y in (46, 250, 454, 658):
            pen.line((36, y, 892, y), fill=150, width=2)
    if (kind, index) == ("blank", 3):
        for y in range(100, 660, 80):
            pen.line((35, y, 893, y), fill=196, width=2)
    return page


def render(kind, index, labels):
    page = paper(kind, index)
    name = "HindSiliguri" if kind == "mixed" or index % 2 else "NotoSansBengali"
    font = face(name, (34 if kind == "grid" else 38) + index % 3)
    angle = (3, -3, 5, -5, 7, -7)[index] if kind == "tilted" else 0
    lines = []
    for n, text in enumerate(labels):
        if kind == "grid":
            left, top, width, height = 36 + 428 * (n % 2), 46 + 204 * (n // 2), 428, 204
        else:
            width, height = SIZE[0] - 72, (SIZE[1] - 104) // len(labels)
            left, top = 36, 52 + n * height
        ink = raster(text, font, angle)
        x = left + ((width - ink.width) // 2 if kind in ("grid", "tilted") else 18)
        y = top + (height - ink.height) // 2
        corners = quad(ink, x, y, angle)
        if not all(left + 6 <= a <= left + width - 6 and top + 6 <= b <= top + height - 6
                   for a, b in corners):
            raise ValueError(f"Ink outside its disjoint cell: {kind} {index} {n}")
        if page.crop((x, y, x + ink.width, y + ink.height)).getextrema() != (255, 255):
            raise ValueError("Ink would touch another line or a grid rule")
        page.paste(ImageOps.invert(ink), (x, y))
        lines.append(dict(ref=text, quad=corners))
    return page, lines


def build():
    cases = []
    for kind, groups in (("plain", PLAIN), ("mixed", MIXED), ("grid", GRID),
                         ("tilted", TILTED), ("blank", [()] * 4)):
        for index, labels in enumerate(groups):
            if kind == "grid":
                labels = list(labels)
                labels.insert((3, 4, 5)[index % 3], labels[0])
            page, lines = render(kind, index, labels)
            stream = BytesIO()
            page.save(stream, format="PNG")
            raw = stream.getvalue()
            key = sha256(raw).hexdigest()
            refs = dict(id=key, kind=kind, width=page.width, height=page.height, lines=lines)
            cases.append((dict(id=key, img=key + ".png", image_sha256=key), raw, refs))
    if len({item["id"] for item, _, _ in cases}) != len(cases):
        raise ValueError("Duplicate page")
    random.Random(170982).shuffle(cases)
    return cases


def write(path, data):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as target:
        target.write(data)
    return sha256(data).hexdigest()


def prepare(root):
    if any((folder / ".git").exists() for folder in (root.resolve(), *root.resolve().parents)):
        raise ValueError("Choose private storage outside Git")
    cases = build()
    root.mkdir(mode=0o700)
    folder = root / "inputs"
    folder.mkdir(mode=0o700)
    for item, raw, _ in cases:
        write(folder / item["img"], raw)
    rows = "".join(json.dumps(item) + "\n" for item, _, _ in cases).encode()
    refs = (json.dumps([ref for _, _, ref in cases], ensure_ascii=False) + "\n").encode()
    return dict(manifest=write(folder / "manifest.jsonl", rows), refs=write(root / "refs.json", refs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(json.dumps(prepare(parser.parse_args().output)))
