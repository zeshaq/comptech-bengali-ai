"""Private paired training supplement for study 86. No model or development inputs.

stage(lab, out, verify=False) either creates a fresh, owner-only directory or
reconstructs its bytes without changing them. The isolated loader receives
only summary.json and the 16 arrays named {arm}.{column}.npy. Keep pairs.jsonl
and all .sha256 inventories local. One rejection invalidates every arm of a
source. Never redraw or retain arms separately.

The original draft failed during CPU construction. Its factor roster is
retained. Version 2 draws fresh values, paper and placement and uses the
original ink.Line estimator for both clean and JPEG training views. The
first proposal satisfying the fixed guards is retained without inspecting
any recognition results. The input inventory is case- and script-aware.
"""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
import os
from pathlib import Path
from random import Random
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"eval"))
import print_captures83 as earlier

panel, fields, t = earlier.panel, earlier.panel.fields, earlier.t
check, key, ink = earlier.check, earlier.key, earlier.ink
VERSION = "amount86-train-2"
ASSIGNMENT = "amount86-train-1"  # Preserve every factor and JPEG slot from the original plan.
DRAFT = "d53e126ae8baea2ee3a93fd8625ca7462b07c0f0e34ee7dcdca2964a081b39eb"
PREVIOUS = "a27a556863cabe859745030236a773bbfe3c11c4beea616bd40b7975ab72a21c"
GUARD = "4830d327fc5b2d4209ab1719ec3df2ec96e2015d44e65540521f7c6479dbc147"
DESIGN_SHA256 = "0b784be808d57ff8b7d73f10738197718729d012fdd4c927850b5f784f854610"
ARMS = ("digits", "marks", "jpeg", "joint")
CONTRASTS = (("marks","digits"), ("jpeg","digits"), ("joint","marks"), ("joint","jpeg"))
COUNT = 12288
PATTERNS = ("ascii", "bengali", "alternating", "block")
DESIGN = dict(face=earlier.FACES, size=(18, 20, 22, 24, 26, 28, 32, 36),
              contrast=(110, 195), script=PATTERNS, format=("bare", "grouped"))
QUALITY = (None, 52, 82)
INVENTORY = (*earlier.INVENTORY, "groups", "crops")
ALPHABET = t.vocab.ALPHABET.replace(" ", "")
LOOKUP = {c:i+1 for i,c in enumerate(ALPHABET)}
SCHEMA = {"word_images": ("uint8", (32,256)), "targets": ("int32", (24,)),
          "frames": ("int64", ()), "sizes": ("int64", ())}


def history(lab):
    """Use only the approved inventory chain and its receipts."""
    pool,pins = earlier.history(lab)
    root = lab/"captures83-dev"
    panel.private(root, True)
    panel.private(root/"summary.json")
    raw = (root/"summary.json").read_bytes()
    check(sha256(raw).hexdigest() == PREVIOUS, "Wrong history receipt")
    old = json.loads(raw)
    check(old["exclusions"] == pins and old["guard"] == earlier.GUARD, "Changed prior inventories")
    for name in earlier.INVENTORY:
        path = root/(name+".sha256")
        panel.private(path)
        digest = pins[root.name+"/"+path.name] = old["files"][path.name]
        blocked = t.sy.exclusions([path], digest)[0]
        check(len(blocked) == old["keys"][name], "Inventory count mismatch")
        pool[name].update(blocked)
    check(len(pins) == 116 and key(t.render.encode(pins)) == GUARD, "Changed guard set")
    return pool


def fonts():
    pins = earlier.fonts()
    for lang,face in earlier.cr.FONTS:
        symbols = "০১২৩৪৫৬৭৮৯৳" if lang == "bn" else "0123456789.,"
        for size in DESIGN["size"]:
            f = earlier.cr.font(lang,face,size)
            check(all(f.getmask(c,mode="L",language=lang).getbbox() for c in symbols),
                  "Required glyph disappeared at training size")
    return pins


def design():
    """A three-row block covers each (length, leading zero) in a cell.

    The first row stays clean, the second gets a JPEG copy, and the third
    alternates clean and complementary JPEG. The deck balances the extra
    copy, its quality and mixed first digit across cells of the same script.
    """
    tasks = []
    for script in PATTERNS:
        rng = Random(ASSIGNMENT+"/balance/"+script)
        deck = list(product((0,1), repeat=3))*16
        rng.shuffle(deck)
        for face,size,contrast,form in product(DESIGN["face"],DESIGN["size"],DESIGN["contrast"],DESIGN["format"]):
            qa,jp,flip = deck.pop()
            for i,z in product(range(4),(0,1)):
                high,low = (i//2)^qa, (i%2)^jp
                q = (52,82)[high^z]
                schedule = (None,q,(82 if q == 52 else 52) if low^z else None)
                for j,quality in enumerate(schedule):
                    # In mixed cells the first script is balanced within each JPEG stratum.
                    reverse = high ^ low ^ z ^ flip ^ (j == 0)
                    first = script if script in PATTERNS[:2] else PATTERNS[reverse]
                    tasks.append(dict(face=face,size=size,contrast=contrast,script=script,format=form,
                                      length=i+7,leading=bool(z),quality=quality,first=first))
        check(not deck, "Incomplete exposure deck")
    Random(ASSIGNMENT+"/order").shuffle(tasks)
    return [dict(row,group=key(f"{ASSIGNMENT}/group/{i}")) for i,row in enumerate(tasks)]


def coverage(rows):
    cells, treatment, mixed, cross = Counter(), Counter(), Counter(), Counter()
    for r in rows:
        cell = tuple(r[k] for k in DESIGN)
        q,n,z = r["quality"],r["length"],r["leading"]
        check(type(z) is bool and n in range(7,11) and q in QUALITY, "Invalid assignment")
        cells[cell,n,z] += 1
        treatment[cell,q] += 1
        if r["script"] in PATTERNS[2:]:
            check(r["first"] in PATTERNS[:2], "Invalid first script")
            mixed[cell,r["first"],q] += 1
            cross[r["script"],r["first"],q,n,z] += 1
        else:
            check(r["script"] == r["first"], "Switched single script")
    expected = tuple(product(*DESIGN.values()))
    check(len(rows) == len({r["group"] for r in rows}) == COUNT and
          cells == {k:3 for k in product(expected,range(7,11),(False,True))}, "Incomplete design")
    for cell,q in product(expected,QUALITY):
        check(treatment[cell,q] == (12 if q is None else 6), "Wrong compression exposure")
        if cell[3] in PATTERNS[2:]:
            check(all(mixed[cell,f,q] == treatment[cell,q]//2 for f in PATTERNS[:2]),
                  "Unbalanced initial script")
    check(len(cross) == 2*2*3*4*2 and all(v == (96 if k[2] is None else 48) for k,v in cross.items()),
          "Mixed-script balance changed within length and prefix")
    return dict(count=len(rows),cells=len(expected),per_cell=24,leading=sum(r["leading"] for r in rows),
                qualities=dict(clean=6144,jpeg52=3072,jpeg82=3072))


def spell(raw, script, first):
    check(raw.isascii() and raw.isdecimal() and len(raw) in range(7,11) and script in PATTERNS
          and first in PATTERNS[:2] and (script in PATTERNS[2:] or first == script), "Invalid digits or script")
    def bengali(i):
        change = (script == "alternating" and i%2 == 1) or (script == "block" and i >= len(raw)//2)
        return (first == "bengali") != change
    return "".join(c.translate(t.cw.TO_BN) if bengali(i) else c for i,c in enumerate(raw))


def amount(digits, form):
    """Only marks are inserted. The last three integral digits share one group."""
    check(form in DESIGN["format"] and digits.isdecimal() and len(digits) in range(7,11)
          and set(digits) <= set("0123456789০১২৩৪৫৬৭৮৯"), "Unexpected amount input")
    integer = digits[:-2]
    if form == "grouped":
        stop = len(integer)-3
        split = range(stop,0,-2)
        integer = "৳"+"".join(("," if i in split else "")+c for i,c in enumerate(integer))
    return integer+"."+digits[-2:]


def fresh():
    return {name:set() for name in INVENTORY}


def reserve(row, raw, pool, used):
    """Apply both numeric and literal exclusions before any rendering.

    The two views intentionally share the complete family, including the
    zero-stripped key. Only within this source are such aliases allowed.
    """
    digits = spell(raw,row["script"],row["first"])
    check(len(digits) == row["length"] and len(raw)-len(raw.lstrip("0")) == int(row["leading"]),
          "Wrong decimal length or prefix")
    if not fields.admissible(digits,pool,"train") or not fields.admissible(digits,used,"train"):
        return None
    labels = (digits,amount(digits,row["format"]))
    seen = fresh()
    fields.merge(seen,fields.keys(digits))
    seen["groups"].add(row["group"])
    for label in labels:
        check(panel.k.digits(label) == raw and t.spacing.family(label) in seen["families"]
              and t.vocab.nfc(label) == label and set(label) <= LOOKUP.keys(), "Invalid paired spelling")
        seen["labels"].add(key(label))
        forms = t.cw.variants(label)
        seen["words"].update(key(v.translate(table)) for v in forms for table in (t.cw.TO_ASCII,t.cw.TO_BN))
        seen["words"].update(map(key,forms))
    if any(seen["words"] & source[k] for source in (pool,used) for k in ("words","labels")):
        return None
    check(all(not (values & pool[k] or values & used[k]) for k,values in seen.items()),
          "Unanticipated key collision")
    return labels,seen


class Redraw(Exception):
    """A recognized source-level failure. Any programming error aborts the run."""


def compressed(image, quality):
    check(image.mode == "L" and image.size == earlier.DIMENSIONS and quality in QUALITY[1:],
          "Wrong compression input")
    buf = BytesIO()
    image.save(buf, format="JPEG",quality=quality,optimize=False,progressive=False)
    data = buf.getvalue()
    with Image.open(BytesIO(data)) as decoded:
        check(decoded.format == "JPEG" and decoded.mode == "L" and decoded.size == image.size,
              "Changed image geometry")
        return Image.frombytes("L",image.size,decoded.tobytes()),sha256(data).hexdigest()


def min_steps(text):
    return len(text)+sum(a == b for a,b in zip(text,text[1:]))


def measure(image, truth, label, jpeg_sha256):
    """Use source ink only to check location, never to set classifier pixels."""
    pixels = np.asarray(image)
    line = ink.Line.observe(pixels)
    if not line.extent or not fields.old.located(truth,line.extent):
        raise Redraw("unlocated")
    box, = line.regions([False]*len(line.gaps))
    check(tuple(box) == line.extent, "Changed field region")
    x,y,u,v = box
    crop,frames = line.word(box)
    natural = round(28*(u-x)/(v-y))
    width = max(16,min(natural,248))
    required = min_steps(label)
    slack = (25*frames+27)//28-required  # ceil(frames/1.12) after the strongest shrink
    check(frames == (width+11)//4 and crop.dtype == np.uint8 and crop.shape == (32,256),
          "Changed classifier crop")
    if not crop.any():
        raise Redraw("no_crop_ink")
    if slack < 0:
        raise Redraw("shrink")
    info,_ = panel.old.previous.png(image)
    return crop,dict(box=truth,extent=box,natural_width=natural,normalized_width=width,
                     frames=frames,required=required,slack=slack,
                     image_sha256=info["id"],pixel_sha256=panel.digest_pixels(pixels),
                     jpeg_sha256=jpeg_sha256,crop_sha256=sha256(crop.tobytes()).hexdigest())


def remember(name,digest,pool,used,seen):
    if digest in pool[name] or digest in used[name] or digest in seen[name]:
        raise Redraw("duplicate_"+name)
    seen[name].add(digest)


def render(row, labels, pool, used, seen):
    """The same seeded placement jitter, shade and paper under both centered words."""
    quality = row["quality"]
    records, crops = {}, {}
    paper = None
    for simple,treatment,label in zip(ARMS[:2],ARMS[2:],labels,strict=True):
        try:
            bg,original,words = earlier.render(dict(row,texts=[label]))
        except ValueError as exc:
            if str(exc) in {"Invisible font run", "Missing source ink", "Clipped source",
                            "Clipped contrast", "Inexact word ink"}:
                raise Redraw("missing_or_clipped") from exc
            raise
        paper_key = panel.digest_pixels(np.asarray(bg))
        check(paper is None or paper == paper_key, "Unpaired paper")
        paper = paper_key
        support = panel.ink_keys(np.asarray(bg),np.asarray(original))
        if support is None:
            raise Redraw("missing_or_clipped")
        for name,value in zip(("ink","compact_ink"),support,strict=True):
            remember(name,value,pool,used,seen)
        for arm in (simple,treatment):
            if arm == treatment and quality is None:
                records[arm],crops[arm] = records[simple],crops[simple]
                continue
            image,jpeg = compressed(original,quality) if arm == treatment else (original,None)
            crop,info = measure(image,words[0]["box"],label,jpeg)
            for k,v in (("images","image_sha256"), ("pixels","pixel_sha256"), ("crops","crop_sha256")):
                remember(k,info[v],pool,used,seen)
            records[arm] = dict(info,ink=support[0],compact_ink=support[1])
            crops[arm] = crop
    return dict(digits=labels[0],marks=labels[1],paper_sha256=paper,arms=records),crops


def accept(row, pool, used, rejected):
    check(row["group"] not in pool["groups"] and row["group"] not in used["groups"], "Repeated source")
    rng = Random(VERSION+"/digits/"+row["group"])
    length = row["length"]-int(row["leading"])
    for trial in range(1,257):
        raw = str(rng.randrange(10**(length-1),10**length)).zfill(row["length"])
        candidate = reserve(row,raw,pool,used)
        if candidate is None:
            rejected["decimal_or_spelling"] += 1
            continue
        labels,seen = candidate
        scene = key(f"{VERSION}/scene/{row['group']}/{trial}")
        try:
            measured,pixels = render(dict(row,group=scene),labels,pool,used,seen)
        except Redraw as exc:
            rejected[str(exc)] += 1
            continue
        fields.merge(used,seen)
        return dict(row,scene=scene,attempts=trial,rejections=dict(rejected),**measured),pixels
    raise ValueError("A slot exhausted 256 raw draws")


def arrays(count):
    return {arm:{name:np.zeros((count,*shape),dtype) for name,(dtype,shape) in SCHEMA.items()} for arm in ARMS}


def note(values, key, x):
    values["min_"+key] = min(values.get("min_"+key,x),x)
    values["max_"+key] = max(values.get("max_"+key,x),x)
    values["sum_"+key] += x


def record(index,row,crops,data,stats,changes):
    for arm in ARMS:
        text = row["digits" if arm in ("digits","jpeg") else "marks"]
        a,obs = data[arm],row["arms"][arm]
        check(7 <= len(text) <= 24 and obs["required"] == min_steps(text), "Target drift")
        a["word_images"][index] = crops[arm]
        a["frames"][index],a["sizes"][index] = obs["frames"],len(text)
        a["targets"][index,:len(text)] = [LOOKUP[c] for c in text]
        s = stats[arm]
        s.update(rows=1,encoded=int(obs["jpeg_sha256"] is not None),characters=len(text),
                 adjacent_repeat=int(min_steps(text)>len(text)),above_cap=int(obs["natural_width"]>248),
                 full_frames=int(obs["frames"]==64))
        for name in ("frames","slack","natural_width","normalized_width"):
            note(s,name,obs[name])
    for later,before in CONTRASTS:
        left,right = row["arms"][before],row["arms"][later]
        diff = changes[later+"-"+before]
        diff.update(rows=1,changed_crops=int(left["crop_sha256"] != right["crop_sha256"]),
                    changed_location=int(left["extent"] != right["extent"]))
        for key in ("frames","natural_width","normalized_width"):
            value = right[key]-left[key]
            note(diff,key,value)
            diff["absolute_"+key] += abs(value)
            diff["different_"+key] += int(value != 0)


def order_item(row, digits, marks):
    return t.encoded([dict(group=row["group"],digits=digits,marks=marks,quality=row["quality"])])


def validate(data, tasks, order):
    """Check actual in-memory columns including every paired target, zero and CTC repeat."""
    n = len(tasks)
    check(data.keys() == set(ARMS), "Wrong arms")
    alphabet = " "+ALPHABET
    for arm,a in data.items():
        check(a.keys() == SCHEMA.keys() and all(x.shape == (n,*SCHEMA[k][1]) and
              x.dtype == SCHEMA[k][0] and x.flags.c_contiguous for k,x in a.items()), "Changed training schema")
        y,frames,sizes = a["targets"],a["frames"],a["sizes"]
        check(y.min() >= 0 and y.max() < len(alphabet) and sizes.min() >= 7 and sizes.max() <= 24
              and np.array_equal(y>0,np.arange(24)<sizes[:,None]) and frames.max() <= 64,
              "Invalid label or frame range")
        repeats = ((y[:,1:] != 0) & (y[:,1:] == y[:,:-1])).sum(1)
        check(((25*frames+27)//28 >= sizes+repeats).all(), "Impossible shrunken CTC target")
    for a,b in zip(ARMS[:2],ARMS[2:],strict=True):
        check(all(np.array_equal(data[a][k],data[b][k]) for k in ("targets","sizes")), "JPEG label changed")
        same = np.equal(data[a]["word_images"],data[b]["word_images"]).all(axis=(1,2))
        check(np.array_equal(same,[r["quality"] is None for r in tasks])
              and ((data[a]["frames"] == data[b]["frames"]) | ~same).all(), "JPEG pair mismatch")
    digest = sha256()
    for i,row in enumerate(tasks):
        digits,marks = ("".join(alphabet[j] for j in data[arm]["targets"][i] if j) for arm in ARMS[:2])
        raw = panel.k.digits(digits)
        check(row["length"] == len(raw) and len(raw)-len(raw.lstrip("0")) == int(row["leading"])
              and digits == spell(raw,row["script"],row["first"]) and marks == amount(digits,row["format"]),
              "Unpaired amount or prefix")
        digest.update(order_item(row,digits,marks))
    check(digest.hexdigest() == order, "Training order changed")


def check_ledger(data, tasks, ledger):
    """Rejoin the private labels to every raw training crop and frame count."""
    for i,(task,line) in enumerate(zip(tasks,BytesIO(ledger),strict=True)):
        row = json.loads(line)
        check(row["index"] == i and all(row[k] == v for k,v in task.items())
              and row["scene"] == key(f"{VERSION}/scene/{row['group']}/{row['attempts']}"),
              "Lost source alignment")
        for arm,block in data.items():
            info = row["arms"][arm]
            text = row["digits" if arm in ("digits","jpeg") else "marks"]
            label = [LOOKUP[c] for c in text]
            changed = arm in ("jpeg","joint") and row["quality"] is not None
            check((info["jpeg_sha256"] is not None) == changed
                  and info["frames"] == block["frames"][i] and block["sizes"][i] == len(label)
                  and info["crop_sha256"] == sha256(block["word_images"][i].tobytes()).hexdigest()
                  and label == block["targets"][i,:len(label)].tolist(), "Crop or target ledger mismatch")


def rejections(profile, row):
    """All changes are counted at the source level, charging the first failed check."""
    reasons = row["rejections"]
    check(sum(reasons.values())+1 == row["attempts"], "Lost a draw")
    for k in ("all", "format/"+row["format"], f"contrast/{row['contrast']}",
              f"format/{row['format']}/contrast/{row['contrast']}", f"size/{row['size']}",
              "script/"+row["script"], "quality/"+str(row["quality"] or "clean"),
              "face/"+row["face"], f"length/{row['length']}", f"leading/{int(row['leading'])}"):
        c = profile.setdefault(k,Counter())
        c.update(reasons)
        c.update(accepted=1,proposals=row["attempts"],redraws=row["attempts"]-1,
                 rejected_after_rendering=row["attempts"]-1-reasons.get("decimal_or_spelling",0))
        c["max_attempts"] = max(c["max_attempts"],row["attempts"])


def integrity(used, pool):
    expected = dict(labels=24576, words=76800, families=12288, values=18432, aliases=208896,
                    groups=12288, ink=24576, compact_ink=24576, images=36864, pixels=36864, crops=36864)
    check({k:len(v) for k,v in used.items()} == expected and
          all(used[k].isdisjoint(pool[k]) for k in used), "Incomplete or overlapping inventory")
    check(used["labels"] <= used["words"] and used["values"] <= used["aliases"]
          and used["words"].isdisjoint(pool["labels"]) and used["aliases"].isdisjoint(pool["values"]),
          "Unprotected literal or decimal key")
    return expected


def collect(tasks, pool):
    used, data, order = fresh(), arrays(len(tasks)), sha256()
    stats, shifts = {k:Counter() for k in ARMS}, {x+"-"+y:Counter() for x,y in CONTRASTS}
    profile, ledger = {},BytesIO()
    for i,task in enumerate(tasks):
        row,crops = accept(task,pool,used,Counter())
        rejections(profile,row)
        order.update(order_item(row,row["digits"],row["marks"]))
        record(i,row,crops,data,stats,shifts)
        ledger.write(t.encoded([dict(row,index=i)]))
    pin = order.hexdigest()
    validate(data,tasks,pin)
    check_ledger(data,tasks,ledger.getvalue())
    return data, ledger.getvalue(), used, dict(order_sha256=pin,arms=stats,shifts=shifts,rejections=profile)


NAMES = {*(f"{a}.{k}.npy" for a in ARMS for k in SCHEMA), "pairs.jsonl", *(k+".sha256" for k in INVENTORY)}


class Store:
    """Exclusive writes. During verification recreate bytes in memory and only read the stage."""

    def __init__(self, root, verify):
        root = Path(root)
        check(root.absolute() == root.resolve() and
              not any((p/".git").exists() for p in (root,*root.resolve().parents)), "Indirect or Git location")
        panel.private(root.parent,True)
        self.root,self.verify,self.files = root,verify,{}
        if verify:
            self.check_tree()
        else:
            check(not os.path.lexists(root), "Use a new destination")
            root.mkdir(mode=0o700)

    def check_tree(self):
        panel.private(self.root,True)
        check({p.name for p in self.root.iterdir()} == {*NAMES,"summary.json"}, "Unexpected file roster")
        for path in self.root.iterdir():
            panel.private(path)

    def write(self, name, raw):
        check(name in NAMES | {"summary.json"} and name not in self.files, "Unexpected artifact")
        path = self.root/name
        if not self.verify:
            t.sy.write(path,raw)
        panel.private(path)
        pin = sha256(raw).hexdigest()
        check(ink.digest(path) == pin, "Changed artifact")
        self.files[name] = pin
        return pin

    def array(self, name, value):
        stream = BytesIO()
        np.save(stream,value,allow_pickle=False)
        self.write(name,stream.getvalue())
        stored = np.load(self.root/name,mmap_mode="r",allow_pickle=False)
        check(stored.dtype == value.dtype and stored.flags.c_contiguous and np.array_equal(stored,value),
              "Changed stored training array")


def scripts():
    return {**earlier.scripts(),Path(__file__).name:ink.digest(Path(__file__))}


def stage(lab, out, verify=False):
    """Create or replay all private artifacts and return only aggregate counts and hashes."""
    store = Store(out,verify)
    pins,versions,font_pins = scripts(),earlier.runtime(),fonts()
    pool = history(Path(lab))
    tasks = design()
    counts = coverage(tasks)
    check(sha256(t.encoded(tasks)).hexdigest() == DESIGN_SHA256 and len(ALPHABET) == 145,
          "Changed assignment or recognizer alphabet")
    data,ledger,used,metrics = collect(tasks,pool)
    keys = integrity(used,pool)
    store.write("pairs.jsonl",ledger)
    for name,entries in used.items():
        store.write(name+".sha256","".join(v+"\n" for v in sorted(entries)).encode("ascii"))
    for arm,values in data.items():
        for k,value in values.items():
            store.array(f"{arm}.{k}.npy",value)
    check(store.files.keys() == NAMES and scripts() == pins, "Changed supplement source or files")
    summary = dict(version=VERSION, count=COUNT, alphabet=ALPHABET, guard=GUARD, alias_limit=24,
                   previous=PREVIOUS, draft=DRAFT, design_sha256=DESIGN_SHA256,
                   files=dict(store.files), counts=counts, keys=keys, scripts=pins, runtime=versions, fonts=font_pins,
                   estimator="ink.Line.observe", min_iou=.5, cuts=False, **metrics)
    digest = store.write("summary.json", t.encoded([summary]))
    store.check_tree()
    return dict(summary_sha256=digest, order_sha256=metrics["order_sha256"],
                pairs_sha256=store.files["pairs.jsonl"], guard=GUARD, counts=counts,
                keys=keys, attempts=metrics["rejections"]["all"])


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("lab",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--verify",action="store_true")
    print(t.render.encode(stage(**vars(cli.parse_args()))))
