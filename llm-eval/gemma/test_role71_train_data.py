"""Exercise the invented grammar, public syntax compatibility and private inventory."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if __package__:
    from . import role71_train_data as data
else:
    import role71_train_data as data


class TrainingTests(unittest.TestCase):
    def test_all_layouts(self):
        orders = set()
        for base in data.orbits():
            for head in range(8):
                slots = tuple(tuple(sorted((x+head)%8 for x in pair)) for pair in base[:3])
                note = (base[3]+head)%8
                self.assertEqual({x for pair in slots for x in pair} | {note,head},set(range(8)))
                orders.add((*slots,head,note))
        self.assertEqual(len(orders),5040)
        for field in range(3):
            counts = Counter(o[field] for o in orders)
            self.assertEqual((len(counts),set(counts.values())),(28,{180}))

    def test_distinct_grammar(self):
        inventories = []
        for split,bank in (("train",data.FIT),("dev",data.CHECK)):
            nouns,patterns = set(),set()
            for field in data.FIELDS:
                for role in bank[field]:
                    for choices in data.patterns(split,field,role).values():
                        for noun,before,after in choices:
                            nouns.add(data.nfc(noun))
                            patterns.add((before,after))
                            self.assertTrue((before+after).isprintable())
                self.assertTrue(all(data.common(split,field,tuple(bank[field]))))
            inventories.append((nouns,patterns))
        for first,second in zip(*inventories,strict=True):
            self.assertTrue(first.isdisjoint(second))

    def test_unique_contradiction_withdrawal_and_repetition(self):
        lines = ["A","A"] + ["B"]*6
        entries = [dict(line=i,start=0,end=1,current=True) for i in [1,2]]
        self.assertEqual(data.target(lines,entries),(None,"duplicate"))
        lines[1] = "B"
        self.assertEqual(data.target(lines,entries),(None,"conflict"))
        entries[0]["current"] = False
        self.assertEqual(data.target(lines,entries),(2,"unique"))
        lines[0] = lines[1]
        self.assertEqual(data.target(lines,entries),(2,"unique"))
        entries[1]["current"] = False
        self.assertEqual(data.target(lines,entries),(None,"absent"))

    def test_value_roundtrip_and_disjoint_keys(self):
        inventories = []
        for split in data.SPLITS:
            keys = set()
            rng = data.Random("unit")
            for field in data.FIELDS:
                for profile in range(3):
                    for _ in range(75):
                        draw = data.value_source(rng,split,field,profile)
                        for _ in range(8):
                            value,s = draw()
                            comparable = value.isoformat() if field=="date" else value
                            self.assertEqual(data.semantic(field,s),comparable)
                            self.assertEqual(data.script(s),profile)
                            self.assertTrue(data.belongs(split,field,comparable))
                            keys.add((field,comparable))
            inventories.append(keys)
        self.assertTrue(inventories[0].isdisjoint(inventories[1]))

    def test_public_spans_and_no_layout_or_length_shortcut(self):
        for split in data.SPLITS:
            for block in islice(data.layouts(split),48):
                slots,shapes = Counter(),Counter()
                for row,ann in block:
                    text = "\n".join(row["lines"])
                    self.assertEqual(sha256(text.encode()).hexdigest(),ann["id"])
                    public = data.syntax.scan(text)
                    self.assertEqual(sum(map(len,public.values())),6)
                    for j,(field,key) in enumerate(zip(data.FIELDS,data.syntax.FIELDS,strict=True)):
                        pair = [o for o in ann["occurrences"] if o["field"]==field]
                        hits = [o["line"] for o in pair if o["current"]]
                        self.assertEqual(hits[0] if len(hits)==1 else None,row["targets"][j])
                        slots[field,row["targets"][j]]+=1
                        for o,span in zip(pair,public[key],strict=True):
                            self.assertEqual({k:o[k] for k in span},span)
                            line = row["lines"][o["line"]-1]
                            code = line[o["start"]:o["end"]]
                            shape = (field,len(line),o["line"],o["start"],o["end"],data.script(code))
                            shapes[shape]+=1 if o["current"] else -1
                self.assertEqual(set(shapes.values()),{0})
                for field in data.FIELDS:
                    self.assertEqual(slots[field,None],4)
                    self.assertEqual(sorted(n for (f,k),n in slots.items() if f==field and k),[2,2])

    def test_reject_bad_alignment_and_supervision(self):
        block = next(data.layouts("dev"))
        for key in ("start","field","current","targets","states"):
            copy = deepcopy(block)
            row,ann = copy[0]
            o = ann["occurrences"][0]
            if key=="start":
                o[key]+=1
            elif key=="field":
                o[key]="other"
            elif key=="current":
                o[key]=not o[key]
            elif key=="targets":
                row[key][0]=False
            else:
                ann[key][0]="invalid"
            with self.assertRaises(ValueError):
                data.audit("dev",copy,{f:Counter() for f in data.FIELDS})

    def test_small_private_stage_and_replay(self):
        with TemporaryDirectory() as temp, patch.object(data,"SPLITS", {"train":3,"dev":3}):
            root = Path(temp)/"tiny"
            pin = data.stage(root)
            first = data.verify(root,pin)
            aligned = data.load(root,pin)
            for split,pairs in aligned.items():
                self.assertEqual(len(pairs),192)
                self.assertEqual(first[split],[r for r,_ in pairs])
                ids = [r["id"] for r,_ in pairs]
                self.assertEqual(ids,sorted(set(ids)))
                for row,ann in pairs:
                    self.assertEqual(set(row),{"lines","targets","id"})
                    self.assertEqual(set(ann),{"id","states","occurrences"})
                    self.assertEqual(row["id"],ann["id"])
                for i in range(3):
                    states = Counter(ann["states"][i] for _,ann in pairs)
                    self.assertEqual(states,dict(unique=96,absent=48,conflict=24,duplicate=24))
            self.assertEqual(pin,data.stage(Path(temp)/"second"))
            self.assertTrue(all(not f.stat().st_mode & 0o077 for f in root.iterdir()))
            with self.assertRaises(ValueError):
                data.stage(root)
            with self.assertRaises(ValueError):
                data.load(root,"0"*64)
            with patch.object(data,"SYNTAX","0"*64), self.assertRaises(ValueError):
                data.load(root,pin)
            with self.assertRaises(ValueError):
                (root/"extra").touch()
                data.load(root,pin)
            (root/"extra").unlink()
            file = root/"dev.annotations.jsonl"
            file.chmod(0o644)
            with self.assertRaises(ValueError):
                data.load(root,pin)
            file.chmod(0o600)
            file.write_bytes(file.read_bytes()+b"\n")
            with self.assertRaises(ValueError):
                data.load(root,pin)


if __name__=="__main__":
    unittest.main()
