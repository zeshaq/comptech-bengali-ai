#!/usr/bin/env python3
"""Render invented development, printed test and text-free control lines for bench_ocr."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

FONTS = Path(__file__).with_name("fonts")
BENGALI = (
    "বৃষ্টির পরে উঠোনে জল জমে আছে।",
    "চাঁদপুরগামী লঞ্চটি ভোর ছয়টায় ছেড়েছে।",
    "প্রতিবেশীর খোঁজ নিতে ভুলবেন না।",
    "পূর্বাঞ্চলের কৃষকেরা বীজ সংরক্ষণ করেন।",
    "মঙ্গলবার বিকেলে বিজ্ঞান প্রদর্শনী শুরু হবে।",
    "ক্ষুদ্র যন্ত্রাংশের মূল্যতালিকা সংশোধিত হয়েছে।",
    "বাঁশের সাঁকো পেরিয়ে ডান দিকে ঘুরুন।",
    "স্বাস্থ্যকেন্দ্রে শিশুর ওজন মাপা হয়।",
    "উত্তরপত্রের প্রথম পৃষ্ঠায় স্বাক্ষর দিন।",
    "প্রত্যেক শিক্ষার্থীকে একটি করে খাতা দেওয়া হলো।",
    "স্টেশনের দক্ষিণ প্রান্তে বিশ্রামাগার রয়েছে।",
    "খরার সময় ভূগর্ভস্থ পানির স্তর নেমে যায়।",
    "গ্রামটির নাম কৃষ্ণচূড়া।",
    "স্বচ্ছ কাচের পাত্রটি শূন্য।",
    "নির্মাণকাজ শেষ হওয়া পর্যন্ত রাস্তা বন্ধ।",
    "আজও কি নদীর পাড়ে কুয়াশা আছে?",
    "ভেঙে যাওয়া সিঁড়িটি মেরামত করা প্রয়োজন।",
    "অসুস্থ বন্ধুর জন্য চিঠি লিখেছি।",
    "ঋণগ্রহীতার অনুলিপি",
    "সংশোধনের কারণ উল্লেখ করুন।",
    "অর্থপ্রাপ্তির তারিখ ০৬/১১/২০২৪",
    "সর্বমোট ১,২৫০.৫০ টাকা",
    "প্রদানকৃত অর্থ ৮০০ টাকা, বাকি ৮০ টাকা।",
    "জমার রসিদ নং ক-০০৮৩",
    "পণ্য ০৩, পরিমাণ ৩০, মূল্য ৩০০",
    "প্রথম কিস্তি ৭৫০০ টাকা",
    "দৈর্ঘ্য ১২.৫ মিটার ও প্রস্থ ৩.২৫ মিটার।",
    "শাখা ০০১৭, হিসাব ৭১০০",
    "ছাড় ১৫% প্রযোজ্য",
    "ঘর ৯৯ থেকে ১০১ পর্যন্ত",
    "পাঠাগার খোলা ১০টা থেকে ৪টা।",
    "ক্রমিক ৪৪৪০, পৃষ্ঠা ০৪",
    "গ্রহণের শেষ দিন ২৯ ফেব্রুয়ারি ২০২৮।",
    "সংগ্রহ কেন্দ্র ৭ (পূর্ব)",
    "নির্ধারিত ফি ৯৯৯.০০ টাকা",
    "চুক্তির মেয়াদ ২০২৬-২০২৭",
    "নিবন্ধন নম্বর ০৮-১৭-০০৯",
    "২টি নীল ও ১২টি সবুজ পতাকা",
    "চালান ৪৭৬২, ফেরত ০",
    "ব্যাগের ওজন ৫ কেজি ৫০ গ্রাম।",
)
MIXED = (
    "গুদাম B-05 থেকে বাক্স নিন।",
    "পরিচিতি নম্বর TX-৯০৬",
    "পরিশোধ 250 টাকা",
    "সকাল ০৭:৪৫ AM",
    "পণ্যের কোড P09A",
    "ব্লক D, আসন ০৪",
    "চালান 42/ক, মোট ৪২০ টাকা",
    "পরিমাণ ১০ kg",
    "রসিদ BD-0087",
    "পরীক্ষার কক্ষ 12B",
    "শাখা নং 2 (দক্ষিণ)",
    "বইয়ের দাম ৩৫০ BDT",
    "লট AX04, প্যাকেট ৬",
    "খাতা 8টি, কলম ৮টি",
    "জমা ১২০০ টাকা / Paid",
    "নমুনা 0০1১",
)
ENGLISH = (
    "Collect your copy at the east counter.",
    "No signature is required for this sample.",
    "Bring the original form on Thursday.",
    "A single parcel contains two blue folders.",
    "Dispatch reference: TT-0193",
    "Unpaid balance 1,024.75",
    "Quantity 12, unit price 99.50",
    "Ticket 0008 expires on 03/11/2028.",
)


def texts(split):
    if split == "test":
        for language, lines in [("bn", BENGALI), ("mixed", MIXED), ("en", ENGLISH)]:
            for line in lines:
                yield language, line
    elif split == "dev":
        for i in range(8):
            n = str(379 + 17 * i).translate(str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯"))
            yield "bn", f"চাবি {n} নম্বর বাক্সে রাখুন।"
            yield "bn", f"শিল্পকর্ম প্রদর্শনীর প্রবেশপত্র {n} এখন সংগ্রহ করা যাবে।"
            yield "mixed", f"প্রতীক T{i + 3} চিহ্নিত আছে।"
            yield "en", f"Trial case {i + 27}."
    else:
        raise ValueError(split)


def print_line(text, font, size, degraded, language):
    face = ImageFont.truetype(FONTS / f"{font}.ttf", size, layout_engine=ImageFont.Layout.RAQM)
    lang = "en" if language == "en" else "bn"
    left, top, right, bottom = face.getbbox(text, language=lang)
    image = Image.new("L", (right - left + 40, bottom - top + 32), 255)
    ImageDraw.Draw(image).text((20 - left, 16 - top), text, font=face, language=lang, fill=0)
    if degraded:
        image = image.rotate(1.2, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=255)
        image = image.filter(ImageFilter.GaussianBlur(1.0))
        image = image.resize((image.width // 2, image.height // 2), Image.Resampling.LANCZOS)
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=43)
        with Image.open(buffer) as jpeg:
            image = jpeg.copy()
    return image


def samples(split):
    if split == "stress":
        # Exercise cache replacement with larger prompts and a partial last batch.
        dev = list(samples("dev"))
        for i in range(35):
            image, fields = dev[(47 * i) % len(dev)]
            if i in (8, 21):
                factor = 3 if i == 8 else 4
                image = image.resize((image.width * factor, image.height * factor), Image.Resampling.LANCZOS)
            yield image, dict(fields, id=f"w-{i:02d}")
        return
    if split == "negative":
        for kind in ("blank", "rule", "border", "marks"):
            for i in range(4):
                w, h = 480 + i * 144, 64 + i * 4
                image = Image.new("L", (w, h), 255 - i * 4)
                draw = ImageDraw.Draw(image)
                if kind == "rule":
                    draw.line((0, h - 12, w, h - 12), fill=160, width=2)
                if kind == "border":
                    draw.rectangle((0, 0, i + 5, h), fill=12)
                if kind == "marks":
                    draw.line([(w // 4, 26), (w // 2, 42), (w // 3, 31), (w - 54, 20)], fill=75, width=2)
                yield image, dict(id=f"{kind}-{i}", language="none", ref="", condition=kind)
        return

    if not features.check("raqm"):
        raise RuntimeError("Bengali rendering requires Pillow with libraqm")
    for i, (lang, text) in enumerate(texts(split)):
        fonts = (("NotoSansBengali-Regular", "NotoSerifBengali-Regular") if lang == "bn"
                 else ("HindSiliguri-Regular", "Kalpurush"))
        for font in fonts:
            for degraded in [False, True]:
                condition = "degraded" if degraded else "clean"
                key = f"{split}-{i:02d}-{font}-{condition}"
                image = print_line(text, font, 44, degraded, lang)
                yield image, dict(id=key, language=lang, ref=text, font=font, condition=condition)


def render(split, directory):
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (directory / "manifest.jsonl").open("x", encoding="utf-8") as manifest:
        for image, fields in samples(split):
            path = directory / (fields["id"] + ".png")
            image.save(path)
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            row = dict(fields, img=path.name, image_sha256=sha, kind="line", split=split)
            print(json.dumps(row, ensure_ascii=False), file=manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "test", "negative", "stress"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    render(args.split, args.directory)
