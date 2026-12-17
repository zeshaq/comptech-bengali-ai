"""Matched synthetic study 86 development sources. No model or detection step.

history(lab) returns shared opaque exclusions and their pins. stage(lab,out)
creates a private panel, or verifies every byte with verify=True. Only the
five-key manifest and PNGs in inputs/ are blind. load(root,pin) maps sorted
source digests to (manifest index, local reference, blind item) triples.
Singles have amount then digits, each original then jpeg65. The same format
factor describes both views. Pair factors describe the first amount. Code
length includes the two Latin letters, which consume no digit slots.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from itertools import combinations, product
import json
import os
from pathlib import Path
from random import Random
from string import ascii_letters, ascii_lowercase

import numpy as np
from PIL import Image

if __package__:
    from . import print_captures83 as prior
else:
    import print_captures83 as prior

panel, check, key, ink, t = prior.panel, prior.check, prior.key, prior.ink, prior.t
VERSION = "printed-amounts86.dev.1"
GUARD = "4830d327fc5b2d4209ab1719ec3df2ec96e2015d44e65540521f7c6479dbc147"
PLAN = "f41423dc2b8c71bfd1c0ae17879a014741967e1957c9a14bae6eb7d2327cf67c"
CAPTURES = ("original", "jpeg65")
SCRIPTS = ("ascii", "bengali", "alternating", "block")
FACES, FORMATS, FACTORS = prior.FACES, prior.FORMATS, prior.FACTORS
SIZES, CONTRASTS, LENGTHS = (17, 23, 29, 35), (96, 182), (8, 10, 12)
INVENTORY = (*prior.INVENTORY, "groups")


def history(lab):
    """The 107 inherited guards plus nine #83 lists. No earlier source plans."""
    lab = Path(lab)
    pool, pins = prior.history(lab)
    root = lab/"captures83-dev"
    panel.private(root, True)
    for name in prior.INVENTORY:
        path = root/(name+".sha256")
        panel.private(path)
        pins[str(path.relative_to(lab))] = ink.digest(path)
    check(len(pins) == 116 and key(t.render.encode(pins)) == GUARD, "Changed exclusion roster")
    for name in prior.INVENTORY:
        path = root/(name+".sha256")
        pool[name].update(t.sy.exclusions([path], pins[str(path.relative_to(lab))])[0])
    return pool, pins


def design():
    """Each style gets 48 single sources, 12 codes, 4 pairs and 12 ordinary words."""
    rows, rng = [], Random(VERSION+"/design")
    for f,s,c in product(range(4),range(4),range(2)):
        style = dict(face=FACES[f], size=SIZES[s], contrast=CONTRASTS[c])
        # These three bits run through all eight combinations within every
        # face and within every size. Rotate length, zero and first script.
        a,b,d = (f^s)&1, (f^s)>>1, (f^(s>>1)^c)&1
        for script in SCRIPTS:
            def first(bit):
                return script if script in SCRIPTS[:2] else SCRIPTS[bit]

            base = dict(style, script=script)
            for fmt,i,z in product(range(2),range(3),range(2)):
                rows.append(dict(base, kind="single", format=FORMATS[fmt], length=LENGTHS[i],
                                 leading=bool(z), first=first(d^fmt^(i&1)^z)))
            rows.append(dict(base,kind="pair",format="bare",length=8+2*a,leading=bool(b),first=first(d)))
            for i in range(3):
                n = 10+2*(a^(i==1))
                # Leave two visible leading digits and at least one trailing digit.
                slots = rng.choice([(x,y) for x,y in combinations(range(2,n-1),2) if (y==x+1)==(i==0)])
                case = (f+s+c+i)%4
                letters = "".join(ch.upper() if case & (1<<j) else ch
                                  for j,ch in enumerate(rng.sample(ascii_lowercase,2)))
                rows.append(dict(base,kind="code",format=None,length=n,leading=bool(b^(i==2)),
                                 first=first(d^(i==1)),slots=list(slots),letters=letters))
        for lang in ("bn","en"):
            for _ in range(6):
                rows.append(dict(style, kind=lang, **dict.fromkeys(FACTORS[3:])))
    rows.extend(dict(kind="blank", **dict.fromkeys(FACTORS)) for _ in range(64))
    rng.shuffle(rows)
    return [dict(r,group=key(f"{VERSION}/group/{j}")) for j,r in enumerate(rows)]


def spell(raw, script, first):
    """Choose the digit scripts before inserting any letters or separators."""
    check(raw.isascii() and raw.isdecimal() and script in SCRIPTS and first in SCRIPTS[:2]
          and (script==first or script in SCRIPTS[2:]), "Unknown digit pattern")
    def switch(i):
        return script=="alternating" and i%2==1 or script=="block" and i>=len(raw)//2
    return "".join(c.translate(t.cw.TO_BN) if (first=="bengali") ^ switch(i) else c
                   for i,c in enumerate(raw))


def amount(digits, form):
    check(len(digits) in LENGTHS and form in FORMATS
          and set(digits) <= set("0123456789০১২৩৪৫৬৭৮৯"), "Invalid field")
    whole = digits[:-2]
    if form == "grouped":
        prefix, tail = whole[:-3], whole[-3:]
        while prefix:
            prefix, tail = prefix[:-2], prefix[-2:]+","+tail
        whole = "৳"+tail
    return whole+"."+digits[-2:]


def specs(row):
    n, z, first = row["length"], row["leading"], row["first"]
    if row["kind"] in ("single","pair","code"):
        yield n-2 if row["kind"]=="code" else n, z, first
    if row["kind"]=="pair":
        other = "ascii" if first=="bengali" else "bengali"
        yield 18-n, not z, other if row["script"] in SCRIPTS[2:] else first


def token(row, digits):
    if row["kind"] != "code":
        return amount(digits, row["format"])
    out = list(digits)
    for i,ch in zip(row["slots"], row["letters"], strict=True):
        out.insert(i,ch)
    return "".join(out)


def propose(row, rng):
    for n,z,first in specs(row):
        value = str(rng.randrange(10**(n-1-z),10**(n-z))).zfill(n)
        yield token(row,spell(value,row["script"],first))


def views(row):
    if row["kind"] == "single":
        yield "amount", row["texts"]
        yield "digits", ["".join(c for c in row["texts"][0] if c.isdecimal())]
    else:
        yield row["kind"], row["texts"]


def compounds(pool, lang):
    """Recreate just #78's eligible compound deck, filtering against all 116 lists."""
    words = {t.vocab.nfc(a+b) for a in t.cw.FIRST[lang].split() for b in t.cw.LAST[lang].split()}
    allowed = sorted(w for w in words if len(w)<=14 and set(w)<=set(t.vocab.ALPHABET)
                     and t.allowed(w,pool,panel.BAND))
    check(len(allowed) >= 192 and len({t.spacing.family(w) for w in allowed})==len(allowed),
          "Insufficient fresh lexical families")
    Random(VERSION+"/compounds/"+lang).shuffle(allowed)
    return allowed


def reserve(row, pool, used):
    """Commit every view of a group together. Preserve the union of pair values."""
    kind, texts = row["kind"], row["texts"]
    if kind=="blank":
        return not texts
    if kind in ("bn","en"):
        word, = texts
        family = t.spacing.family(word)
        if family in used["families"] or not t.allowed(word,pool,panel.BAND):
            return False
        used["words"].update(map(key,t.cw.variants(word)))
        used["labels"].add(key(word))
        used["families"].add(family)
        return True

    extra = set()
    if kind=="code":
        code, = texts
        if not panel.fields.admissible(code,pool,"dev"):
            return False
        # Reserve all four case pairs, including the two mixed-case directions.
        for cases in product((str.lower,str.upper),repeat=2):
            parts = list(code)
            for i,case in zip(row["slots"],cases,strict=True):
                parts[i] = case(parts[i])
            extra.update(panel.fields.keys("".join(parts))["words"])
        if extra & pool["words"] or extra & pool["labels"]:
            return False
    # This also reserves the pure digits, both decimal bands, 24-digit
    # aliases, script variants and joined and separated pair spellings.
    if not prior.reserve(texts,pool,used):
        return False
    used["words"].update(extra)
    if kind=="single":
        used["labels"].add(key(dict(views(row))["digits"][0]))
    return True


def plan(pool):
    used, sources = {k:set() for k in INVENTORY}, []
    deck = {lang:compounds(pool,lang) for lang in ("bn","en")}
    for row in design():
        prior.remember("groups",row["group"],pool,used)
        rng = Random(row["group"]+"/digits")
        for attempt in range(1,100001):
            words = [deck[row["kind"]].pop()] if row["kind"] in deck else list(propose(row,rng))
            source = dict(row, texts=words, attempts=attempt)
            if reserve(source,pool,used):
                sources.append(source)
                break
        else:
            raise ValueError("Development sampling exhausted")
    expected = dict(groups=2496,labels=3968,families=2688,values=3456,aliases=35328)
    check(all(len(used[k])==n for k,n in expected.items()), "Unexpected development inventories")
    return sources, used


def coverage(sources):
    """Audit factors and content separately from the pinned plan and the blind captures."""
    counts, cells, starts = Counter(), Counter(), Counter()
    for row, expected in zip(sources,design(),strict=True):
        check(row.keys() == expected.keys() | {"texts","attempts"} and all(row[k]==v for k,v in expected.items())
              and type(row["attempts"]) is int and row["attempts"] > 0, "Changed group assignment")
        kind, texts = row["kind"], row["texts"]
        counts[kind] += 1
        counts["proposals"] += row["attempts"]
        check(all(w and t.vocab.nfc(w)==w and set(w)<=set(t.vocab.ALPHABET) for w in texts),
              "Unrepresentable spelling")
        if kind in ("bn","en"):
            check(len(texts)==1 and not panel.k.digits(texts[0]) and
                  all(ch.isascii()==(kind=="en") for ch in texts[0]), "Wrong compound script")
            continue
        for text, (n,z,first) in zip(texts,specs(row),strict=True):
            raw = panel.k.digits(text)
            check(len(raw)==n and raw.startswith("0")==z and raw[int(z)]!="0" and
                  text==token(row,spell(raw,row["script"],first)), "Changed length, zero, script or marks")
            counts["numeric_words"] += 1
        if kind=="single":
            cell = tuple(row[k] for k in FACTORS[:5])
            cells[cell] += 1
            counts["leading"] += int(row["leading"])
            if row["script"] in SCRIPTS[2:]:
                starts[cell,row["first"]] += 1
    check(cells == {k:6 for k in product(FACES,SIZES,CONTRASTS,SCRIPTS,FORMATS)}
          and len(starts)==256 and set(starts.values())=={3}, "Unbalanced amount sources")
    check([counts[k] for k in ("single","code","bn","en","pair","blank","numeric_words","leading")]
          == [1536,384,192,192,128,64,2176,768], "Missing development groups")
    views_n = len(sources)+counts["single"]
    return dict(counts, groups=len(sources), cells=len(cells), per_cell=6, views=views_n, captures=views_n*2)


def fonts(sources):
    """Inherit the paired Noto hashes and check the additional lettered controls."""
    pins = prior.fonts()
    for face in FACES:
        shaper = panel.old.shaper(face)
        hb = shaper.hb
        path = prior.cr.FONTS["en",face][0]
        font = hb.font_create(hb.face_create(hb.blob_create_from_file_or_fail(str(path)),0))
        hb.ot_font_set_funcs(font)
        check(all(hb.font_get_nominal_glyph(font,ord(c))[1] for c in ascii_letters), "Missing Latin glyph")
    for r in sources:
        if r["kind"]=="bn":
            panel.old.shaper(r["face"]).glyphs(r["texts"][0])
    return pins


def captures(original):
    """A single quality-65 round trip from the same grayscale pixels, preserving the canvas."""
    yield "original", original, None
    buf = BytesIO()
    original.save(buf, format="JPEG", quality=65, optimize=False, progressive=False)
    raw = buf.getvalue()
    with Image.open(BytesIO(raw)) as image:
        check(image.format=="JPEG" and image.mode=="L" and image.size==original.size, "Changed geometry")
        yield "jpeg65", Image.frombytes("L",image.size,image.tobytes()), sha256(raw).hexdigest()


def draw(store, sources, pool, used):
    refs, ledger = [], []
    for row in sources:
        factors = {k:row[k] for k in ("kind","group",*FACTORS)}
        for view,texts in views(row):
            # Both views derive paper and jitter solely from the source group.
            bg, original, words = prior.render(dict(row,texts=texts))
            fingerprints = panel.ink_keys(np.asarray(bg),np.asarray(original))
            check(bool(fingerprints)==bool(words), "Unexpected source ink")
            if fingerprints:
                for name,h in zip(("ink","compact_ink"),fingerprints,strict=True):
                    prior.remember(name,h,pool,used)
            records = {}
            for capture,image,jpeg in captures(original):
                item, raw = panel.old.previous.png(image)
                pixel = panel.digest_pixels(np.asarray(image))
                prior.remember("images",item["id"],pool,used)
                prior.remember("pixels",pixel,pool,used)
                check(store.save("inputs/"+item["img"],raw)==item["id"], "Changed image bytes")
                refs.append(dict(item,**factors,view=view,capture=capture,words=words))
                records[capture] = dict(png=item["id"],pixels=pixel,jpeg=jpeg)
            ledger.append(dict(group=row["group"],view=view,ink=fingerprints,captures=records))
    return sorted(refs,key=lambda r:r["id"]), ledger


def scripts():
    return {**prior.scripts(), Path(__file__).name:ink.digest(Path(__file__))}


def stage(lab, out, verify=False):
    """Create a new private tree or compare all regenerated bytes without changing it."""
    out = Path(out)
    pool, pins = history(lab)
    sources, used = plan(pool)
    counts = coverage(sources)
    font_pins = fonts(sources)
    raw = t.encoded(sources)
    check(sha256(raw).hexdigest()==PLAN, "Changed development roster")
    store = panel.old.Storage(out,"inputs",verify)
    files = {"sources.jsonl":store.save("sources.jsonl",raw)}
    refs, ledger = draw(store,sources,pool,used)
    check(len(ledger)==4032 and len(refs)==len(used["images"])==len(used["pixels"])==8064
          and len(used["ink"])==len(used["compact_ink"])==3968 and
          all(not values & pool[k] for k,values in used.items()), "Duplicate or missing development evidence")
    blind = [{k:r[k] for k in ink.KEYS} for r in refs]
    for name,rows in (("manifest.jsonl",refs),("hashes.jsonl",ledger),("inputs/manifest.jsonl",blind)):
        files[name] = store.save(name,t.encoded(rows))
    for name,values in used.items():
        file = name+".sha256"
        files[file] = store.save(file,"".join(v+"\n" for v in sorted(values)).encode())
    doc = dict(version=VERSION, plan=PLAN, guard=GUARD, inherited_guard=prior.GUARD, exclusions=pins,
               files=files, scripts=scripts(), runtime=prior.runtime(), fonts=font_pins, counts=counts,
               keys={k:len(v) for k,v in used.items()}, inputs_sha256=files["inputs/manifest.jsonl"],
               manifest_sha256=files["manifest.jsonl"])
    pin = store.save("summary.json",t.encoded([doc]))
    store.finish()
    prior.check_tree(out,files)
    check(ink.manifest(out/"inputs",doc["inputs_sha256"])==blind, "Invalid blind inventory")
    return dict(summary_sha256=pin, inputs_sha256=doc["inputs_sha256"], manifest_sha256=doc["manifest_sha256"],
                counts=counts, keys=doc["keys"])


def load(root, pin):
    """Verify identities, sources, ink, labels and alignment using a pinned private receipt."""
    root = Path(root)
    panel.private(root,True)
    panel.private(root/"inputs",True)
    panel.private(root/"summary.json")
    raw = (root/"summary.json").read_bytes()
    check(sha256(raw).hexdigest()==pin, "Wrong development receipt")
    doc = json.loads(raw)
    files = doc["files"]
    names = {"sources.jsonl","manifest.jsonl","hashes.jsonl","inputs/manifest.jsonl",
             *(k+".sha256" for k in INVENTORY)}
    check(doc["version"]==VERSION and doc["plan"]==PLAN==files["sources.jsonl"]
          and doc["guard"]==GUARD==key(t.render.encode(doc["exclusions"])) and doc["inherited_guard"]==prior.GUARD
          and doc["scripts"]==scripts() and files.keys()==names
          and doc["inputs_sha256"]==files["inputs/manifest.jsonl"]
          and doc["manifest_sha256"]==files["manifest.jsonl"], "Changed amount protocol")
    prior.check_tree(root,names)
    for name,digest in files.items():
        panel.private(root/name)
        check(ink.digest(root/name)==digest, "Changed private metadata")
    sources, ledger, refs = ([json.loads(x) for x in (root/name).read_bytes().splitlines()]
                             for name in ("sources.jsonl","hashes.jsonl","manifest.jsonl"))
    check(coverage(sources)==doc["counts"], "Unexpected source counts")
    evidence = {(r["group"],r["view"]):r for r in ledger}
    check(list(evidence)==[(s["group"],v) for s in sources for v,_ in views(s)]
          and len(evidence)==len(ledger)==4032, "Incomplete source ledger")
    blind = ink.manifest(root/"inputs",doc["inputs_sha256"])
    ids = [item["id"] for item in blind]
    check(len(ids)==8064 and ids==sorted(ids), "Wrong anonymous inventory")
    slots = defaultdict(dict)
    for j,(item,ref) in enumerate(zip(blind,refs,strict=True)):
        g,v,c = ref["group"],ref["view"],ref["capture"]
        check(ref.keys()=={*ink.KEYS,*FACTORS,"kind","group","view","capture","words"}
              and {k:ref[k] for k in ink.KEYS}==item and (g,v) in evidence
              and c in CAPTURES and (v,c) not in slots[g], "Misaligned reference")
        pixels = ink.load_image(root/"inputs",item)
        panel.private(root/"inputs"/item["img"])
        proof = evidence[g,v]["captures"][c]
        check(pixels.shape[::-1]==prior.DIMENSIONS and proof["png"]==item["id"]
              and proof["pixels"]==panel.digest_pixels(pixels), "Changed capture")
        if c=="original":
            paper = prior.paper(g)
            t.boundary.verify(Image.fromarray(pixels),ref["words"],paper)
            fingers = panel.ink_keys(np.asarray(paper),pixels)
            check(evidence[g,v]["ink"]==(list(fingers) if fingers else None), "Changed source ink")
        slots[g][v,c] = j,ref,item

    groups = {}
    for source in sorted(sources,key=lambda r:r["group"]):
        g = source["group"]
        ordered = groups[g] = []
        for view,texts in views(source):
            check(all((view,c) in slots[g] for c in CAPTURES), "Missing view or capture")
            group = [slots[g][view,c] for c in CAPTURES]
            words = group[0][1]["words"]
            check(all(w.keys()=={"box","text"} for w in words) and [w["text"] for w in words]==texts
                  and all(ref["words"]==words and all(ref[k]==source[k] for k in ("kind",*FACTORS))
                          for _,ref,_ in group), "Changed factors, coordinates or text")
            ordered.extend(group)
    return groups


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("lab",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--verify",action="store_true")
    print(t.render.encode(stage(**vars(cli.parse_args()))))
