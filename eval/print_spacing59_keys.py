"""Fresh receipt-line source plans. The only historical data reads are opaque checksums."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random

if __package__:
    from . import alpha2_guards as prior
else:
    import alpha2_guards as prior

t = prior.fields.tracking
check, key = t.check, t.key
VERSION = "receipt-spacing-59.1"
BANDS = {"train": range(96), "dev": range(128, 160)}
KINDS = ("bn", "en", "mixed", "amount")
VIEWS = ("compact", "middle", "narrow", "uneven")
CODES = ("compact_one", "compact_two", "tracked_one", "tracked_two")
PINS = dict(prior.PINS)
for split, pins in {
    "train": (
        "451aed8a43d9f538931d502365b71861eaaf226f0ea23af8779a29c6c8f63b7a",
        "4bfb8ff7690e12e511d3a5348a1e5673bbd762d25d4e260db50665185bdba684",
        "7440defd03f32bdbe302e4629d2bafcb611da35744a4e33f7702ba6038fbbb5b",
        "c039f8d94aa833a06d5479fad6cd17d9430cde351a937360091b0ee241c91949"),
    "dev": (
        "8fa4f84c80b9da7378ae1f58c436a1f37c1a4beea37dbf872de2a71ec3284961",
        "7c5401a1ee73a5df0501c87fed1a002954183ccd69e13ec92cd6c63adab56d1a",
        "e4716e7739b7ec7f1f323c92ce158bfaa7b3f5ed85907f748ccbc566e2c26861",
        "6cc09af3c1fb8e42a317b4e6740f5308bf92c970af52ae55a1399e3529fff65a"),
}.items():
    for kind, pin in zip(("values", "families", "labels", "images"), pins, strict=True):
        PINS[f"alpha54b-{split}/{kind}.sha256"] = pin
GUARD = key(t.render.encode(PINS))


def guards(lab):
    check(GUARD == "514414b256ee7fdba9cb9b75fb1b3a7ee0c517a5f4a7b5553e5988bb5df1a0ad",
          "Historical inventory list changed")
    pool = defaultdict(set)
    for name, pin in PINS.items():
        pool[Path(name).stem.split("-")[-1]].update(t.sy.exclusions([lab/name], pin)[0])
    return pool


# Original register and supply terms. Reusable components are split by the
# entire orthographic family. No private examples or vocabulary file needed.
BANK = {
    "heading": {
        "en": """Purchases Merchandise Contents Supplies Orderlines Deliveries Parcels
        Packages Pickup Dispatches Quote Refill Rentals Clearance Collections Goods
        Arrivals Shipments Orders Purchaser Vendor Sold Purchase Invoice Return
        Refund Reorder Stock Listings Catalogue Counter Desk Products Restock Batch
        Receipt Subtotal Quotation Offer Items Seller Provision Delivery Payment
        Issued Receiving Balance Due Total Cart Checkout Consignment Charges Client
        Deposits Details Retail Wholesale Received Commodity Statement Customer
        Inventory Seller Recipients Series Issue Dispatch Billing Register Reserved
        Bundles Entries Distribution Rates Price Quantity Cost Bookings Packing
        Services Section Outlet Tax Dues Cashier Storehouse Sales Remittance Credits
        Suppliers Fees Exports Imports Manifest Description Account Amount Transfer""",
        "bn": """কেনাকাটা সরবরাহ তালিকাভুক্তি দরপত্র ছাড়পত্র বিক্রয়মূল্য জমারাশি
        পাওনা লেনদেন হিসাবপত্র প্রাপ্তি চাহিদা বিক্রেতা রসিদপত্র চালানপত্র
        পরিশোধ ক্রেতা গুদামজাত মালপত্র নগদ বাকিমূল্য হিসাববহি ফেরত বরাদ্দ
        সংগ্রহ ভাণ্ডার ক্রয় আদেশ ভাড়া দোকানদার মূল্যমান পরিবহন দাবিপত্র
        সংরক্ষণ আমদানি রপ্তানি দরতালিকা মূল্যতালিকা কর পছন্দ সরবরাহকারী
        বরাত প্রদত্ত খুচরা পাইকারি মজুত মোড়ক চালান রসিদ গন্তব্য বিক্রি
        বুকিং বিনিময় পণ্যতালিকা বরাদ্দপত্র সরবরাহকৃত অগ্রিম প্রাপক পণ্যমূল্য
        ক্রয়মূল্য বরাদ্দকৃত ক্রয়াদেশ বিলি মাশুল ক্রয়পত্র বিক্রিত লিপিবদ্ধ
        প্রেরণপত্র আগমন বুকিংপত্র বিতরণপ্রাপ্ত পণ্যসমূহ প্রেরিত গ্রহণপত্র
        আমদানিকারক প্রাপ্য জমাকৃত মোটমূল্য বিলপত্র পাওনাদার অঙ্কিতমূল্য""",
    },
    "modifier": {
        "en": """spare assorted premium local polished sealed bundled boxed classic
        compact export wholesale standard woven deluxe custom fresh printed folded
        selected economy refined artisan plain recycled finished imported graded
        lightweight fitted durable packaged regular bright miniature reinforced spare
        travel indoor outdoor polished matching coated premium refillable crafted
        factory reusable retail wrapped recycled surplus extra portable special
        natural medium laminated bulk ordered discounted taxable prepaid inspected
        assorted covered detailed original domestic quality sample replacement
        manual basic small washable engraved branded handwoven handmade everyday""",
        "bn": """নির্বাচিত প্রক্রিয়াজাত প্রিমিয়াম মোড়কজাত পাইকারি বাছাই
        সাশ্রয়ী খুচরা পরিশোধিত মুদ্রিত বড়ো আমদানিকৃত রপ্তানিযোগ্য ছাপানো
        পুনর্ব্যবহারযোগ্য সাধারণ দেশীয় পাতলা বাড়তি পুনর্নির্মিত প্রস্তুতকৃত
        সযত্নে সজ্জিত নকশাযুক্ত পরিমার্জিত ব্যবহৃত নতুন মজুতকৃত সংগৃহীত
        ভাঁজকরা প্যাকেটজাত খোদাইকরা রঙকরা মসৃণ হাতে-বোনা আবৃত গৃহস্থালি
        পরীক্ষিত সংস্কারকৃত প্রস্তুত বিক্রয়যোগ্য সুলভ গুণগত স্থানীয় তৈরি
        সরু বাক্সবন্দী কারুকার্যখচিত ছাড়কৃত সাশ্রয়মূল্যের উন্নতমানের উন্নত
        দৈনন্দিন দীর্ঘস্থায়ী হালকা সুদৃশ্য ছাঁটকরা ঘরোয়া রপ্তানিকৃত প্রচলিত
        মাঝারি ওজনদার রঙিন আসল ছোটো অতিরিক্ত সেরা করযোগ্য অর্ডারকৃত
        আলংকারিক হস্তনির্মিত আধুনিক মানসম্মত বিদেশি মিলানো প্যাকেটবদ্ধ""",
    },
    "item": {
        "en": """candles supplies binders napkins pencils envelopes baskets notebooks
        erasers towels brushes markers tags folders packets utensils seals dividers
        booklets labels ribbons handles clasps clasps badges samples sheets prints
        cases napkins spacers masks carts cushion covers cups trays blankets
        uniforms buttons sleeves fasteners plates mugs files fabrics stickers
        pouches clips paperweights inserts containers gaskets sandals scarves
        folders curtains textiles lamps bags pens rulers cutters bolts hinges screws
        chargers cables gloves collars mats filters stamps boards cords towels
        straps crates wallets pads folders buckets cards fittings rails hangers
        cushions tubes spools stands canisters soaps sponges kettles sieves
        bulbs tubes sockets adapters mirrors pitchers straps rollers stencils
        garments placemats screws planks magnets kettles cups cloths shelves""",
        "bn": """মোমবাতি লেখনী মশারি গামছা তোয়ালে খাতাপত্র খামপত্র কাগজপত্র
        লেখারখাতা নোটবই ছাপারকাগজ কাপড়চোপড় ঝুড়ি কলমদানি মলাট
        চাবিরিং কাগজপট্টি প্রদীপদানি লেবেল ছাপারফলক আসবাবপত্র পর্দা কবজা
        কাঁধব্যাগ বালিশকভার পর্দাদণ্ড পর্দারিং গৃহসামগ্রী জুতারফিতা
        কুশন শালচাদর তারকাঁটা রুমাল মশলারবাটি কৌটা টেপ বাঁধাইখাতা
        উপহারবাক্স খেলনাগাড়ি হাতঘড়ি চামচ ছাতারকাপড় রংতুলি কাঁথা
        পোশাকপত্র মাদুর পাপোশ সেলাইসুতা হাতপাখা টিফিনবাটি বেতঝুড়ি গ্লাভস
        ঢাকনা জলপাত্র আঁকারখাতা জামাকাপড় শোভাবর্ধক টেবিলবাতি বাতিদানি
        পেনসিল কালি দড়িবাণ্ডিল ফাইলবাক্স মুদ্রণফলক ডায়েরি কম্বল তোষক
        বিছানাপত্র বাঁধাইবই নকশাপত্র পাটেরব্যাগ চাবিগুচ্ছ কাচপাত্র কাঠপাত্র
        খেলারসামগ্রী কলমেরনিব কাচেরবাটি ঝাড়বাতি প্যাকেট লণ্ঠন সুতারিল
        ফিতাকাটা রঙপেনসিল আলমারি প্লাস্টিক সামগ্রী কাগজব্যাগ""",
    },
}


def decks(split, pool, rng):
    """Unseen lexical families, with and without an invented merchant name."""
    words = {}
    for lang in ("bn", "en"):
        for role in (*BANK, "compound"):
            items = (BANK[role][lang].split() if role in BANK else
                     (x+y for x in t.cw.FIRST[lang].split() for y in t.cw.LAST[lang].split()))
            tokens = sorted({t.vocab.nfc(x) for x in items})
            selected = [x for x in tokens if len(x) <= 14 and set(x) <= set(t.vocab.ALPHABET)
                        and t.allowed(x, pool, BANDS[split])]
            check(len(selected) >= (384 if role == "compound" else 3), "Insufficient lexical coverage")
            rng.shuffle(selected)
            words[role, lang] = selected
    return words


def digits(text):
    return "".join(c for c in text.translate(t.cw.TO_ASCII) if c.isdecimal())


def aliases(raw):
    check(raw.isascii() and raw.isdigit() and len(raw) <= 24, "Expected decimal value")
    base = raw.lstrip("0") or "0"
    for n in range(len(base), 25):
        yield base.zfill(n)


def numeric_ok(label, pool, used, band):
    raw = digits(label)
    keys = {key(raw), key(raw.lstrip("0") or "0")}
    if any(int(k[:2], 16) not in band for k in keys) or used & keys:
        return False
    if t.spacing.family(label) in pool["families"]:
        return False
    for variant in aliases(raw):
        code = key(variant)
        if code in pool["values"] or any(k in pool["words"] or k in pool["labels"]
                                         for k in (code, key(variant.translate(t.cw.TO_BN)))):
            return False
    return all(key(x) not in pool["words"] and key(x) not in pool["labels"]
               for x in t.cw.variants(label))


def draw_number(rng, band, used, pool, role, script, leading=False, mirror=False):
    """The union and both halves of a code are protected even if printed as one."""
    def raw(zero):
        return ("0" if zero else "") + str(rng.randrange(100000, 1000000))

    def valid(label):
        return numeric_ok(label, pool, used, band)

    def ordinary(value):
        text = t.spell(value, script)
        if role == "price":
            return text[:-2]+"."+text[-2:]
        if role == "stock":
            return rng.choice(("BX", "PK", "CT", "GL"))+"-"+text
        return text

    for _ in range(50000):
        a = raw(leading)
        if role != "code":
            number = ordinary(a)
            if valid(number):
                return [number]
            continue
        if not valid(a):
            continue
        # Reject the whole pair if either end or their union has an alias.
        for _ in range(1 if mirror else 4096):
            b = a if mirror else raw(False)
            if (not mirror and int(a) == int(b)) or not valid(b) or not valid(a+b):
                continue
            pair = (t.spell(a, "bengali")+b if script == "block" else t.spell(a+b, script))
            parts = [pair[:len(a)], pair[len(a):]]
            if all(valid(x) for x in [pair, *parts]):
                return parts
    raise ValueError("Numeric sampling exhausted")


def inventories():
    return {k: set() for k in ("labels", "words", "families", "values", "aliases", "images", "pixels")}


def labels(row):
    if row["kind"] == "target":
        slot = row["slot"]
        for code in (["".join(row["pair"])], row["pair"]):
            yield row["tokens"][:slot] + code + row["tokens"][slot:]
    else:
        yield row["tokens"]


def reserve(row, split, pool, used):
    """Revalidate source ownership. A whole group is charged once, before rendering."""
    found = inventories()
    for tokens in labels(row):
        label = " ".join(tokens)
        check(set(label) <= set(t.vocab.ALPHABET) and label == t.vocab.nfc(label), "Invalid label")
        check(key(label) not in pool["labels"] and key(label) not in used["labels"], "Duplicate label")
        found["labels"].add(key(label))
        for token in tokens:
            if digits(token):
                check(numeric_ok(token, pool, used["values"], BANDS[split]), "Numeric collision")
                raw = digits(token)
                found["values"].update((key(raw), key(raw.lstrip("0") or "0")))
                found["aliases"].update(map(key, aliases(raw)))
            else:
                check(t.allowed(token, pool, BANDS[split]), "Lexical collision")
            found["words"].update(key(w) for w in t.cw.variants(token))
            found["families"].add(t.spacing.family(token))
    check(not used["aliases"] & found["aliases"], "Cross-group padded alias")
    for name, values in found.items():
        used[name].update(values)


def phrase(kind, factors, split, pool, used, bank, rng):
    """Template positions are independent of which space becomes narrowest."""
    language, compound, numeric, other = factors
    left = kind if kind in ("bn", "en") else ("bn", "en")[language]
    right = ("en" if left == "bn" else "bn") if kind in ("mixed", "target") else left

    def pick(role, lang):
        options = bank[role, lang]
        word = options.pop() if role == "compound" else rng.choice(options)
        if role == "heading":
            word += ":"
        if lang == "en" and role == "compound":
            word = word.title()
        return role, word

    number = None
    if kind == "amount" or (kind == "mixed" and numeric):
        role = ("number", "price")[numeric] if kind == "amount" else "stock"
        script = "bengali" if role != "stock" and other else "ascii"
        number = (role, draw_number(rng, BANDS[split], used["values"], pool, role, script,
                                    leading=bool(rng.getrandbits(1)) and role != "price")[0])
    for _ in range(250):
        chunks = [[pick("modifier", right), pick("item", right)], [pick("heading", left)]]
        if compound or kind == "target":
            chunks.append([pick("compound", left)])
        if number:
            chunks.append([number])
        rng.shuffle(chunks)
        pieces = [p for chunk in chunks for p in chunk]
        if pieces[-1][0] == "heading":
            pieces[-1] = ("heading", pieces[-1][1].removesuffix(":"))
        roles, words = zip(*pieces)
        row = dict(kind=kind, tokens=list(words), roles=list(roles))
        if kind == "target":
            return row
        digest = key(" ".join(words))
        if digest not in used["labels"] and digest not in pool["labels"]:
            reserve(row, split, pool, used)
            return row
    raise ValueError("Ordinary phrase exhausted")


def plan(pool, split):
    """Draw the complete source grid without reading or rendering any images."""
    rng = Random(VERSION+"/"+split)
    bank = decks(split, pool, rng)
    used = inventories()
    rows = []
    train = split == "train"
    names = KINDS if train else ("group",)
    grid = list(product(range(4), range(4), range(4), range(4), names))
    rng.shuffle(grid)
    factors = {}
    for band in (*KINDS, "target"):
        factors[band] = list(product(range(2), repeat=4))*16
        rng.shuffle(factors[band])
    dims = [(w, h) for w in range(1952, 2049) for h in range(108, 123)]
    rng.shuffle(dims)
    for i, (f, s, p, d, kind) in enumerate(grid):
        g = key(f"{VERSION}/{split}/{i}")
        paper = ("strong", "faint", "soft" if train else "noise", "rule")[p]
        size = ((22, 27, 33, 39) if train else (23, 29, 35, 41))[s]
        base = dict(group=g, face=t.cw.FACES[f], size=size, paper=paper)
        if train:
            row = phrase(kind, factors[kind].pop(), split, pool, used, bank, rng)
            rows.append(dict(base, **row))
            continue
        lines = [phrase(k, factors[k].pop(), split, pool, used, bank, rng) for k in KINDS]
        target = phrase("target", factors["target"].pop(), split, pool, used, bank, rng)
        lead = bool((f ^ s ^ d ^ p) & 1)
        mirror = not lead and (s ^ p) == 0
        pair = draw_number(rng, BANDS[split], used["values"], pool, "code", t.SCRIPTS[d], lead, mirror)
        target.update(slot=rng.randrange(len(target["tokens"])+1), pair=pair, script=t.SCRIPTS[d])
        reserve(target, split, pool, used)
        order = [*KINDS, "target", "negative"]
        rng.shuffle(order)
        rows.append(dict(base, lines=[*lines, target], order=order, dimensions=dims.pop(),
                         ruled=bool((s ^ p ^ (f >> 1)) & 1)))
    check(len(used["labels"]) == (1024 if train else 1536), "Missing source labels")
    check(len({r["group"] for r in rows}) == len(grid), "Repeated groups")
    return rows, used


def totals(rows):
    counts = Counter(sources=len(rows))
    for row in rows:
        counts[row["face"]] += 1
        counts[row["paper"]] += 1
        if "lines" in row:
            counts["ruled_negatives" if row["ruled"] else "plain_negatives"] += 1
        for piece in row.get("lines", [row]):
            counts[piece["kind"]] += 1
            counts.update(piece["roles"])
            if "pair" in piece:
                a, b = map(digits, piece["pair"])
                counts.update(leading=int(a.startswith("0")), mirrored=int(a == b))
                counts[piece["script"]] += 1
                counts["slot_"+str(piece["slot"])] += 1
    return dict(counts)


def redraw(row, attempts, bank, blocked, pool):
    """Preserve slot order, numeric content, languages, punctuation and presentation factors."""
    rng = Random(row["group"]+"/replacement/"+str(attempts))
    updated = []
    for token, role in zip(row["tokens"], row["roles"], strict=True):
        if digits(token):
            updated.append(token)
            continue
        lang = t.render.language(token)
        candidate = rng.choice(bank[role, lang])
        if role == "compound":
            if t.spacing.family(candidate) in blocked["families"]:
                return None
            candidate = candidate.title() if lang == "en" else candidate
        if token.endswith(":"):
            candidate += ":"
        updated.append(candidate)
    label = key(" ".join(updated))
    if label in blocked["labels"] or label in pool["labels"]:
        return None
    return dict(row, tokens=updated)


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab", type=Path)
    cli.add_argument("split", choices=BANDS)
    opts = cli.parse_args()
    sources, opaque = plan(guards(opts.lab), opts.split)
    print(t.render.encode(dict(plan_sha256=sha256(t.encoded(sources)).hexdigest(), guard=GUARD,
                               counts=totals(sources), keys={n: len(v) for n, v in opaque.items()})))
