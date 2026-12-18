"""Post hoc aggregate influence and crop-count breakdown of the fixed page contrast.

No thresholds, observations, reader selection or training. Readings, references and
per-page scores remain private. There are no annotated crop boxes on these pages.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from statistics import median

from . import bong_score76 as score

check = score.check
RESULT = "5c21515544c3de660f5c1a86804deb3ce42fec70de116d05a95b734db8a6f9dd"
SCORER = "12a5bd0a4a85a95c9411421c808ff597aa89d77ef72de13c93d919e53edbe77d"


def counts(rows):
    result = Counter()
    for n,d,_,_ in rows:
        result.update(pages=1,graphemes=n,better=int(d<0),tied=int(d==0),worse=int(d>0),
                      edits_added=max(d,0),edits_saved=max(-d,0),delta=d)
    return dict(result)


def influence(rows):
    by_writer = defaultdict(lambda:[0,0])
    shifts = defaultdict(list)
    for row in rows:
        n,d,change,group = row
        check(n>0,"Empty reference")
        by_writer[group][0] += n
        by_writer[group][1] += d
        shifts["fewer" if change<0 else "equal" if not change else "more"].append(row)
    total = counts(rows)
    n,d = total["graphemes"], total["delta"]
    omit = [100*(d-x)/(n-m) for m,x in by_writer.values()]
    edits = sorted([-v for _,v,_,_ in rows if v<0],reverse=True)
    return dict(overall=total,groups=dict(fewer=sum(b<0 for _,b in by_writer.values()),
                    tied=sum(b==0 for _,b in by_writer.values()),more=sum(b>0 for _,b in by_writer.values())),
                median_page_change_pp=median(100*v/m for m,v,_,_ in rows),
                median_page_edits=median(v for _,v,_,_ in rows),
                best_five_saved=sum(edits[:5]),best_ten_saved=sum(edits[:10]),
                omit_one_group_pp=[min(omit),max(omit)],
                by_number_of_crops={k:counts(x) for k,x in shifts.items()})


def compute(lab):
    score.read(Path(score.__file__),SCORER)
    result = json.loads(score.read(lab/"scores/bong76.json",RESULT,restricted=True))
    old = score.read(lab/"bong76/readings.lock",result["frozen"],restricted=True)
    pins = json.loads(old)
    proof,(seven,records,readers,_) = score.predictions(lab,pins["prepared"],pins["emissions"],pins["decoded"],
                                                   pins["stock"],recheck=False)
    check(score.obs.seal.encode(proof)==old,"Changed inputs or sealed observations")
    entries = seven.pages.pages(score.crops.data.SOURCE)
    check(score.digest(score.packed([seven.pages.digest(p) for p,_,_ in entries]))==score.crops.data.ORDER,
          "Changed corpus or order")
    # Use the original code to reconstruct readings and compare all aggregate
    # counts (including cap/blank bookkeeping) before any descriptive summaries.
    totals = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for name in ("prior","v1","beam"):
            outputs = []
            for route in ("v5","learnt"):
                pairs,stats = [],[]
                for (_,_,ref),page in zip(entries,records,strict=True):
                    hyp,detail = score.combine(seven.pages,page["routes"][route]["crops"],readers[name])
                    pairs.append((ref,hyp))
                    stats.append(detail)
                data = []
                for (_,writer,_),r,s in zip(entries,pool.map(seven.pages.measure,pairs),stats,strict=True):
                    r.update(s)
                    data.append((writer,r))
                ref = result["totals"][name+"/"+route]
                check(all(sum(r[k] for _,r in data)==v for k,v in ref.items() if k not in ("cer","ger","wer")),
                      "Unreproduced totals")
                outputs.append(data)
            check(seven.difference(*outputs)==result["changes"][f"{name}/learnt minus {name}/v5"],
                  "Unreproduced paired results")
            rows = []
            for (a,x),(b,y) in zip(*outputs,strict=True):
                check(a==b and x["g_ref"]==y["g_ref"],"Different page")
                rows.append((x["g_ref"],y["g_err"]-x["g_err"],y["crops"]-x["crops"],a))
            totals[name]=influence(rows)
    return dict(scores=RESULT,program=score.digest(score.read(Path(__file__))),estimates=totals)


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("lab",type=Path)
    path=parser.parse_args().lab
    print(score.obs.save(path/"scores/bong76-distribution.json",score.obs.seal.encode(compute(path))))
