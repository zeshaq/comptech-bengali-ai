"""Loss-checked projections for the pinned invented Reader fixture only.

The Reader scorer can represent more kinds of transcript and warning than
the Bengali AI ledger. Always score the Reader record intact. Return a
separate refusal to translate an unsupported shape, never a repaired row.
"""
from base64 import b64decode
from hashlib import sha256
import json
import unicodedata

if __package__:
    from . import pilot_score
else:
    import pilot_score


SHEET = "ed8770c60599ec41f46939296ae2f9d8b7d1a8fd14f3806dcc4617ca562476c5"
TURNS = (0,90,180,270)
VERSION = "pilot-v1"
check = pilot_score.require


class Unsupported(ValueError):
    """The second ledger would erase visible evidence."""


def page(raw):
    check(type(raw) is bytes and sha256(raw).hexdigest() == SHEET,"Expected the frozen test sheet")
    data = json.loads(raw)
    w,h = data["width"],data["height"]
    pixels = b64decode(data["pixels"],validate=True)
    check(len(pixels) == w*h and len(data["lines"]) == 4,"Wrong raster")
    for row in data["lines"]:
        # Compare tight ink extents independently of the original drawing code.
        top,bottom = row["top"],row["bottom"]
        ink = {(i%w,i//w) for i,c in enumerate(pixels[w*top:w*bottom]) if c < 255}
        remaining = set(ink)
        for block in [row,*row["words"]]:
            a,b,c,d = block["bounds"]
            support = {(x,y) for x,y in ink if a <= x < c and b <= y < d}
            check(bool(support),"No ink")
            xs,ys = zip(*support)
            check([min(xs),min(ys),max(xs)+1,max(ys)+1] == block["bounds"],"Changed support")
            if block is not row:
                check(support <= remaining,"Double-counted ink")
                remaining.difference_update(support)
        check(not remaining,"Missing reference ink")
    return data


def original(bounds, top, width, height, turn):
    """Inverse quarter-turn on the four rectangle edges in half-open coordinates."""
    check(type(turn) is int and turn in TURNS and type(top) is int and type(bounds) is list
          and len(bounds) == 4 and all(type(x) is int for x in bounds),"Unexpected coordinates")
    a,b,c,d = bounds
    check(0 <= a < c <= width and 0 <= top <= top+b < top+d <= height,"Out of frame")
    pts = [(x,y+top) for x in (a,c) for y in (b,d)]
    for _ in range(turn//90):
        pts = [(y,width-x) for x,y in pts]
        width,height = height,width
    xs,ys = zip(*pts)
    return [min(xs),min(ys),max(xs),max(ys)]


def roster(data, turn):
    """Construct the actual original grayscale grid and freeze its PNG before any simulated calls."""
    from reader import png
    from bench.pilot import roster_digest

    w,h = data["width"],data["height"]
    pixels = b64decode(data["pixels"],validate=True)
    ow,oh = w,h
    for _ in range(turn//90):
        pixels = b"".join(pixels[x::ow] for x in reversed(range(ow)))
        ow,oh = oh,ow
    digest = sha256(b64decode(png.encode(ow,oh,pixels),validate=True)).hexdigest()
    lines = []
    for row in data["lines"]:
        def convert(entry):
            return dict(text=entry["text"],box=original(entry["bounds"],row["top"],w,h,turn))
        line = dict(convert(row),words=[convert(v) for v in row["words"]])
        for entry in [line,*line["words"]]:
            a,b,c,d = entry["box"]
            check(any(min(pixels[y*ow+a:y*ow+c]) < 255 for y in range(b,d)),"Original ink missing")
        lines.append(line)
    ref = dict(id="sheet-"+str(turn),sha256=digest,document="invented",language="mixed",format="png",
               layout="bands",width=ow,height=oh,fields=data["fields"],lines=lines)
    document = dict(version=VERSION,pages=[ref])
    return document,roster_digest(document)


def observation(result, crops, data, turn):
    """Independently bind every response field to its scripted source and both pixel frames."""
    status = result["status"]
    check(status in ("ok","rejected","overflow") and type(result["lines"]) is list,"Unknown outcome")
    if status != "ok":
        check(not result["lines"],"Partial page survived a failed call")
        return []
    width,height = data["width"],data["height"]
    version = "contrast-v1"+(f"-cw{turn}" if turn else "")
    lines = []
    for line,crop in zip(result["lines"],crops,strict=True):
        def convert(entry,model):
            check(entry.keys() == (model.keys()-{"bounds"}) | {"box","original_box"}
                  and all(type(entry[k]) is type(model[k]) and entry[k] == model[k]
                          for k in ("text","script","confidence")),"Changed evidence")
            for frame,angle,v in (("box",0,version),("original_box",turn,"original-v1")):
                box = entry[frame]
                expected = dict(bounds=original(model["bounds"],crop.top,width,height,angle),
                                copy_version=v,page=1,coordinates="pixels-top-left")
                check(type(box) is dict and box == expected and type(box["page"]) is int
                      and all(type(x) is int for x in box["bounds"]),"Unbound transform or copy")
            return dict(text=entry["text"],box=entry["original_box"]["bounds"])
        words = [convert(w,m) for w,m in zip(line["words"],crop.line["words"],strict=True)]
        lines.append(dict(convert(line,crop.line),words=words))
    return lines


def poly(box):
    a,b,c,d = box
    return [[a,b],[c,b],[c,d],[a,d]]


def line_record(line):
    """Keep the actual Unicode separators. Never invent whitespace to reconstruct a transcript."""
    text = line["text"]
    pos,words = 0,[]
    for item in line["words"]:
        word = item["text"]
        if not word or any(c.isspace() for c in word):
            raise Unsupported("word_boundary")
        start = pos
        while pos < len(text) and unicodedata.category(text[pos]) == "Zs":
            pos += 1
        before = text[start:pos]
        if not text.startswith(word,pos) or not words and before:
            raise Unsupported("line_text")
        words.append(dict(text=word,before=before,poly=poly(item["box"])))
        pos += len(word)
    if pos != len(text):
        raise Unsupported("line_text")
    return dict(poly=poly(line["box"]),words=words)


def notices(flags, ref, obs):
    """Represent only full, one-to-one, equal-box word notices in the scripted subset."""
    if not flags:
        return {}
    observed = [w["box"] for line in obs for w in line["words"]]
    gold = [w["box"] for line in ref for w in line["words"]]
    if observed != gold or len({tuple(x) for x in gold}) != len(gold):
        raise Unsupported("scope_assignment")
    indices = {}
    for a,b,c,d in flags:
        hit = False
        for i,(x,y,u,v) in enumerate(observed):
            if x < c and a < u and y < d and b < v:
                if not (a <= x < u <= c and b <= y < v <= d):
                    raise Unsupported("partial_area")
                indices[i] = "review"
                hit = True
        if not hit:
            raise Unsupported("unassigned_area")
    return indices


def project(ref, obs):
    """Convert only lossless scripted cases. Transport status is retained by the separate ledger."""
    check(ref["id"] == obs["id"] and ref["sha256"] == obs["sha256"]
          and obs["status"] in ("ok","rejected","overflow")
          and (obs["status"] == "ok" or not obs["lines"])
          and type(obs["page_flag"]) is bool,"Wrong page or status")
    fields = []
    for i,start,end in ref["fields"]:
        offset = sum(len(line["words"]) for line in ref["lines"][:i])
        fields.append(list(range(offset+start,offset+end)))
    gold = dict(id=ref["id"],document=ref["document"],width=ref["width"],height=ref["height"],
                kind="printed",lines=list(map(line_record,ref["lines"])),fields=fields)
    # "auto" is the absence of a visible warning. A rejected response
    # with no such warning leaves an empty, uncovered observation.
    state = "auto"
    if obs["page_flag"]:
        state = "review" if obs["status"] == "ok" else "failure"
    rows = list(map(line_record,obs["lines"]))
    scopes = notices(obs["flags"],ref["lines"],obs["lines"])
    predicted = dict(id=ref["id"],lines=rows,page_state=state,field_states={},output_states=scopes)
    return gold,predicted
