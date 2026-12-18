"""CPU-only tests on invented numbers, words and synthetic opaque histories."""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
from random import Random
from string import ascii_letters
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, ImageChops

if __package__:
    from . import print_amounts86 as m
else:
    import print_amounts86 as m


def synthetic(row):
    words = {"bn":["মাঠ"], "en":["ridge"]}
    texts = words.get(row["kind"],list(m.propose(row,Random("synthetic/"+row["group"]))))
    return dict(row,texts=texts,attempts=1)


def find(kind, **factors):
    return next(r for r in m.design() if r["kind"]==kind and all(r[k]==v for k,v in factors.items()))


def eligible(kind):
    row = find(kind,script="alternating",leading=True)
    rng = Random(8317)
    for _ in range(5000):
        source = dict(row,texts=list(m.propose(row,rng)))
        if m.reserve(source,defaultdict(set),defaultdict(set)):
            return source
    raise AssertionError("Synthetic sampling failed")


class Design(unittest.TestCase):
    def test_source_balance_and_coverage(self):
        rows = m.design()
        self.assertEqual(rows,m.design())
        self.assertEqual(len({r["group"] for r in rows}),2496)
        singles = defaultdict(list)
        for r in rows:
            if r["kind"]=="single":
                singles[tuple(r[k] for k in m.FACTORS[:5])].append(r)
        self.assertEqual(set(singles),set(product(m.FACES,m.SIZES,m.CONTRASTS,m.SCRIPTS,m.FORMATS)))
        for cell,values in singles.items():
            self.assertEqual(Counter((r["length"],r["leading"]) for r in values),
                             {k:1 for k in product((8,10,12),(False,True))})
            if cell[3] in ("alternating","block"):
                self.assertEqual(Counter(r["first"] for r in values),{"ascii":3,"bengali":3})
        fake = [synthetic(r) for r in rows]
        counts = m.coverage(fake)
        self.assertEqual((counts["captures"],counts["views"],counts["leading"]),(8064,4032,768))
        self.assertRaises(ValueError,m.coverage,fake[:-1])
        original = next(r for r in fake if r["kind"]=="single" and r["format"]=="grouped")
        original["texts"][0] = original["texts"][0].replace(",","",1)
        self.assertRaises(ValueError,m.coverage,fake)

    def test_script_slots_grouping_zeros_and_controls(self):
        self.assertEqual(m.amount("01704621","grouped"),"৳0,17,046.21")
        self.assertEqual(m.amount("০১৭০৪৬২১৯৩","grouped"),"৳০,১৭,০৪,৬২১.৯৩")
        self.assertEqual(m.amount("017046219345","grouped"),"৳0,17,04,62,193.45")
        self.assertEqual(m.spell("32071546","block","ascii"),"3207১৫৪৬")
        self.assertEqual(m.spell("32071546","block","bengali"),"৩২০৭1546")
        self.assertEqual(m.amount(m.spell("32071546","alternating","bengali"),"bare"),"৩2০7১5.৪6")
        self.assertRaises(ValueError,m.spell,"31","ascii","bengali")
        self.assertRaises(ValueError,m.amount,"01,134.93","bare")
        for r in m.design():
            texts = synthetic(r)["texts"]
            for j,text in enumerate(texts):
                digits = [c for c in text if c.isdecimal()]
                if not digits:
                    continue
                n = len(digits)
                first = r["first"]=="bengali"
                if j==1:
                    self.assertEqual(n,18-r["length"])
                    first ^= r["script"] in ("alternating","block")
                mask = [not c.isascii() for c in digits]
                self.assertEqual(mask,[first ^ (i%2==1 if r["script"]=="alternating" else
                                                r["script"]=="block" and i>=n//2) for i in range(n)])
                leading = r["leading"] ^ (j==1)
                self.assertEqual(int(digits[0])==0,leading)
                self.assertNotEqual(int(digits[int(leading)]),0)

    def test_lettered_and_pair_balance(self):
        rows = m.design()
        codes = [r for r in rows if r["kind"]=="code"]
        self.assertEqual({c for r in codes for c in r["letters"]},set(ascii_letters))
        self.assertEqual(sum(r["slots"][1]==r["slots"][0]+1 for r in codes),128)
        self.assertEqual(Counter(tuple(c.isupper() for c in r["letters"]) for r in codes),
                         {k:96 for k in product((False,True),repeat=2)})
        for row in codes:
            x,y = row["slots"]
            text, = synthetic(row)["texts"]
            self.assertTrue(2<=x<y<len(text)-1)
            self.assertEqual((len(text),text[x]+text[y]),(row["length"],row["letters"]))
        for role,n,lengths in (("code",96,(10,12)),("pair",32,(8,10))):
            for script in m.SCRIPTS:
                subset = [r for r in rows if r["kind"]==role and r["script"]==script]
                self.assertEqual(Counter((r["length"],r["leading"]) for r in subset),
                                 {k:n//4 for k in product(lengths,(False,True))})
                if script in m.SCRIPTS[2:]:
                    self.assertEqual(Counter(r["first"] for r in subset),{"ascii":n//2,"bengali":n//2})


class Guard(unittest.TestCase):
    def test_nine_added_lists_and_pins(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"captures83-dev"
            root.mkdir(mode=0o700)
            pins = {str(i):m.key(str(i)) for i in range(107)}
            all_pins = dict(pins)
            for name in m.prior.INVENTORY:
                p = root/(name+".sha256")
                p.write_text(m.key(name)+"\n")
                p.chmod(0o600)
                all_pins[str(p.relative_to(tmp))] = m.ink.digest(p)
            with patch.object(m.prior,"history",side_effect=lambda lab:(defaultdict(set),dict(pins))), \
                    patch.object(m,"GUARD",m.key(m.t.render.encode(all_pins))):
                pool,actual = m.history(tmp)
                self.assertEqual(actual,all_pins)
                self.assertEqual(len(actual),116)
                self.assertTrue(all(pool[n]=={m.key(n)} for n in m.prior.INVENTORY))
                p.write_text(m.key("changed")+"\n")
                self.assertRaisesRegex(ValueError,"roster",m.history,tmp)

    def test_all_spellings_and_pair_union_are_atomic(self):
        for kind in ("single","code","pair"):
            row = eligible(kind)
            used = defaultdict(set)
            self.assertTrue(m.reserve(row,defaultdict(set),used))
            self.assertFalse(m.reserve(row,defaultdict(set),used))
            values = [m.panel.k.digits(t) for t in row["texts"]]
            if kind=="pair":
                values.append("".join(values))
            self.assertEqual(used["values"],{m.key(v) for raw in values for v in (raw,raw.lstrip("0"))})
            self.assertTrue(all(128<=int(k[:2],16)<240 for k in used["values"]))
            self.assertEqual(used["aliases"],{m.key(v.lstrip("0").zfill(n)) for v in values
                                              for n in range(len(v.lstrip("0")),25)})
            self.assertEqual(used["labels"],{m.key(" ".join(texts)) for _,texts in m.views(row)})
            for name in ("families","values","labels","words","aliases"):
                for digest in used[name]:
                    pool, fresh = defaultdict(set), defaultdict(set)
                    pool[name].add(digest)
                    self.assertFalse(m.reserve(row,pool,fresh))
                    self.assertFalse(any(fresh.values()))
            if kind=="code":
                code, = row["texts"]
                for i in row["slots"]:
                    changed = code[:i]+code[i].swapcase()+code[i+1:]
                    self.assertIn(m.key(changed.translate(m.t.cw.TO_BN)),used["words"])

    def test_fresh_compounds_and_case_guards(self):
        for lang in ("bn","en"):
            pool,used = defaultdict(set),defaultdict(set)
            word = m.compounds(pool,lang)[0]
            item = dict(kind=lang,texts=[word])
            self.assertTrue(m.reserve(item,pool,used))
            self.assertFalse(m.reserve(item,pool,used))
            pool["labels"].add(m.key(word.upper()))
            self.assertFalse(m.reserve(item,pool,defaultdict(set)))
            self.assertNotIn(word,m.compounds(pool,lang))

    def test_literal_and_stripped_bands_checked_separately(self):
        both = {}
        for n in range(1200000,1200200):
            raw = "0"+str(n)
            bits = tuple(128 <= sha256(x.encode()).digest()[0] < 240 for x in (raw,str(n)))
            both[bits] = raw
        self.assertEqual(len(both),4)
        for bits,raw in both.items():
            record = dict(kind="single",texts=[m.amount(m.spell(raw,"block","bengali"),"grouped")])
            self.assertEqual(m.reserve(record,defaultdict(set),defaultdict(set)),all(bits))


class Pixels(unittest.TestCase):
    def test_recentered_pair_with_unchanged_paper_and_script(self):
        row = find("single",format="grouped",leading=True,script="alternating",length=12)
        self.assertEqual(len(m.fonts([synthetic(find("bn"))])),8)
        for face,size,contrast in product(m.FACES,m.SIZES,m.CONTRASTS):
            source = synthetic(dict(row,face=face,size=size,contrast=contrast))
            fields = dict(m.views(source))
            self.assertEqual(fields["digits"][0],"".join(c for c in fields["amount"][0] if c.isdecimal()))
            rendered = [m.prior.render(dict(source,texts=texts)) for texts in fields.values()]
            self.assertEqual(rendered[0][0].tobytes(),rendered[1][0].tobytes())
            centers = []
            for paper,image,words in rendered:
                delta = ImageChops.difference(paper,image)
                self.assertEqual(delta.getextrema(),(0,contrast))
                self.assertEqual(list(delta.getbbox()),words[0]["box"])
                x,y,u,v = words[0]["box"]
                self.assertGreaterEqual(min(x,y,512-u,80-v),10)
                centers.append((x+u,y+v))
            self.assertTrue(all(abs(a-b)<=1 for a,b in zip(*centers)))

    def test_jpeg_from_each_original_with_no_metadata(self):
        for kind in ("single","pair","code","bn","en","blank"):
            row = synthetic(find(kind))
            for _,texts in m.views(row):
                paper,image,words = m.prior.render(dict(row,texts=texts))
                self.assertEqual(image.tobytes()==paper.tobytes(),kind=="blank")
                if kind=="pair":
                    self.assertIn(words[1]["box"][0]-words[0]["box"][2],range(26,39))
                original,compressed = m.captures(image)
                self.assertEqual(original,("original",image,None))
                name,decoded,digest = compressed
                buf = BytesIO()
                image.save(buf,format="JPEG",quality=65)
                self.assertEqual(digest,sha256(buf.getvalue()).hexdigest())
                self.assertEqual((name,decoded.mode,decoded.size,decoded.info),("jpeg65","L",(512,80),{}))
                self.assertEqual(decoded.tobytes(),Image.open(buf).tobytes())
                self.assertNotEqual(decoded.tobytes(),image.tobytes())

    def test_anonymous_bytes_word_proofs_and_duplicate_guards(self):
        class Memory:
            def save(self,name,raw):
                h = sha256(raw).hexdigest()
                if name != "inputs/"+h+".png":
                    raise AssertionError("Non-anonymous filename")
                return h

        sources = [synthetic(find(k)) for k in ("single","pair","code","bn","en","blank")]
        used = defaultdict(set)
        refs,proof = m.draw(Memory(),sources,defaultdict(set),used)
        self.assertEqual((len(proof),len(refs)),(7,14))
        self.assertEqual([ref["id"] for ref in refs],sorted(used["images"]))
        self.assertEqual((len(used["ink"]),len(used["compact_ink"]),len(used["pixels"])),(6,6,14))
        for record in proof:
            matched = [r for r in refs if (r["group"],r["view"])==(record["group"],record["view"])]
            self.assertEqual({r["capture"] for r in matched},set(m.CAPTURES))
            self.assertEqual(matched[0]["words"],matched[1]["words"])
            for ref in matched:
                self.assertEqual(ref.keys(),{*m.ink.KEYS,*m.FACTORS,"group","capture","view","words","kind"})
                self.assertTrue(all(w.keys()=={"box","text"} for w in ref["words"]))
                self.assertEqual(ref["image_sha256"],record["captures"][ref["capture"]]["png"])
                self.assertEqual(ref["img"],ref["id"]+".png")
        for name in ("ink","compact_ink","pixels","images"):
            blocked = defaultdict(set,{name:deepcopy(used[name])})
            self.assertRaises(ValueError,m.draw,Memory(),sources,blocked,defaultdict(set))

    def test_private_fresh_storage_and_external_pin(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"new"
            store = m.panel.old.Storage(root,"inputs",False)
            pin = store.save("summary.json",b"unreviewed")
            self.assertRaises(FileExistsError,m.panel.old.Storage,root,"inputs",False)
            self.assertRaisesRegex(ValueError,"receipt",m.load,root,"0"*64)
            (root/"summary.json").chmod(0o644)
            self.assertRaisesRegex(ValueError,"owner-only",m.load,root,pin)


if __name__=="__main__":
    unittest.main()
