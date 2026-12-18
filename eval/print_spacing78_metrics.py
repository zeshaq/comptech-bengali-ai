"""Matched study 78 word boundaries and recognition. Only the workstation sees the labeled groups."""
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

if __package__:
    from . import print_panel78 as panel, print_spacing59_metrics as metric
else:
    import print_panel78 as panel
    import print_spacing59_metrics as metric

check, ink, m, SEEDS = metric.check, metric.ink, metric.m, metric.SEEDS
ARMS = ("varied","relative","focus","both")
PAIRS = (("relative","varied"),("focus","varied"),("both","varied"),("both","relative"),("both","focus"))
PLAN = {new+"-"+old:tuple(int(a==new)-int(a==old) for a in ARMS) for new,old in PAIRS}
PLAN["interaction"] = (1,-1,-1,1)
PINS = {panel:"73ffcfd7c4004802775516a83a2210dc8f3789e9b1f4727a1bebce5a39b08983",
        metric:"504840dcb2a87d5806d35bcab9b98b052ec434e8bfefad8ccca729981d41b85e",
        m:"e073482c8cf9b8e7e97087fd9729494d54495d43bac1a81e9c261fbf786e2522"}
PACK = "24f9c73c60e0dfa7c62a1fe62e000f1828ac65195433eb45bed9801a283e324b"
GAPS = 103773
RATES = dict(metric.RATES, numeric=("pooled","ordinary/numeric","correct","gold"),
             numeric_value=("pooled","ordinary/numeric","digit_value","digit_words"),
             numeric_script=("pooled","ordinary/numeric","digit_exact","digit_words"),
             code_value=("pooled","role/code","digit_value","digit_words"),
             code_script=("pooled","role/code","digit_exact","digit_words"))
DRAWS = 2000


def files(paths, pins):
    streams = {}
    for items in (paths,pins):
        check(items.keys() == set(ARMS) and all(s.keys() == set(SEEDS) and all(type(k) is int for k in s)
              for s in items.values()), "Expected four arms and the same three readers")
    for arm in ARMS:
        streams[arm] = {}
        for seed,path in paths[arm].items():
            path = Path(path)
            panel.private(path)
            raw = path.read_bytes()
            rows = raw.splitlines()
            check(sha256(raw).hexdigest() == pins[arm][seed] and len(rows) == 5376, "Changed predictions")
            streams[arm][seed] = rows
    return streams


def page_change(previous, current):
    base, old = previous
    candidate, new = current

    def change(a,b):
        return Counter(metric.shifts(a,b,("exact",)),pages=1)

    return change(base,candidate), {s:change(old[s], new[s]) for s in SEEDS}


def group(root, rows, pages, streams, differences):
    """Observe each distinct band once per arm. Reuse it in all sixteen page placements."""
    refs, pixels = {}, {}
    tables = {a:metric.Tables() for a in ARMS}
    readings = {a:{} for a in ARMS}
    for j,ref,item in rows:
        i = ref["id"]
        check(i not in refs, "Repeated band")
        refs[i] = ref
        array = ink.load_image(root/"inputs",item)
        pixels[i] = array.tobytes()
        line = m.robust_ink.RobustLine.observe(array)
        config = dict(ref,dimensions=array.shape[::-1],ruled=ref["paper"]=="rule")
        bg,_ = panel.old.canvas(config,ref["kind"])
        delta = array != np.asarray(bg)
        for a in ARMS:
            words = {s:m.decode(streams[a][s][j],item) for s in SEEDS}
            value = metric.observe(ref,words,line,delta)
            readings[a][i] = value
            tables[a].line(ref,value)
        for new,old in PAIRS:
            differences[new+"-"+old].line(ref,metric.compare(readings[old][i],readings[new][i]))
    for page,ids in metric.page_ids(pages,refs,pixels):
        sp,code = page["spacing"],page["view"]
        scopes = [(s,1) for s in ("pages","pages/"+sp,"pages/"+code,"pages/"+sp+"/"+code)]
        correct = {a:metric.page_counts(refs,ids,readings[a]) for a in ARMS}
        for a in ARMS:
            tables[a].add(scopes,*correct[a])
        for new,old in PAIRS:
            differences[new+"-"+old].add(scopes,*page_change(correct[old],correct[new]))
    return {a:v.result() for a,v in tables.items()}


def rate_data(result):
    rows = []
    for level,scope,key,total in RATES.values():
        v = [result[a][level].get(scope, Counter()) for a in ARMS]
        n = v[0][total]
        check(all(x[total] == n and 0 <= x[key] <= n for x in v), "Unpaired denominator")
        rows.append([*(x[key] for x in v),n])
    return rows


def estimate(groups, *, draws=DRAWS):
    """Return every contrast on the joint group draws, including the factorial interaction."""
    n = len(groups)
    data = np.asarray([groups[g] for g in sorted(groups)],dtype=np.int64)
    check(data.shape == (n,len(RATES),len(ARMS)+1) and n > 0 and draws >= 2, "Invalid population")
    rng = np.random.Generator(np.random.PCG64(7801))
    indices = rng.integers(0,n,(draws,n))
    weights = np.asarray([np.bincount(ids,minlength=n) for ids in indices])
    sampled = (weights @ data.reshape(n,-1)).reshape(draws,*data.shape[1:])
    check((sampled[:,:,-1] > 0).all(), "Empty resample")
    output = {}
    for name, contrast in PLAN.items():
        hits = data[:,:,:-1] @ contrast
        rates = 100*(sampled[:,:,:-1] @ contrast)/sampled[:,:,-1]
        limits = np.percentile(rates,[2.5,97.5],axis=0)
        output[name] = {}
        for j,rate in enumerate(RATES):
            diff = hits[:,j]
            den = int(data[:,j,-1].sum())
            output[name][rate] = dict(n=den, delta=int(diff.sum()), delta_pp=100*int(diff.sum())/den,
                interval_pp=limits[:,j].tolist(), up=int((diff>0).sum()), down=int((diff<0).sum()),
                tied=int((diff==0).sum()))
    return output


def reconcile(tables, differences, estimates):
    for item in tables.values():
        g = item["geometry"]
        check(g["unique"]["candidates"] == GAPS and g["unique"]["spaces"] == 16384 and
              g["unique"]["unassigned_false_cuts"] == 0 and g["ordinary"]["bands"] == g["pages"]["pages"] == 4096
              and g["target"]["pairs"] == g["target"]["singles"] == 512
              and g["ordinary/numeric"]["gold"] == g["role/code"]["gold"] == 1536
              and g["amount/ascii"]["gold"] == g["amount/bengali"]["gold"] == 512
              and g["negative/plain"]["bands"] == g["negative/rule"]["bands"] == 128, "Changed source population")
        for values in item["seeds"].values():
            for name,n in (("unique",21504),("placed",86016)):
                c = values[name]
                check(c["gold"] == n == c["correct"]+c["wrong_matched"]+c["missed"]
                      and c["emitted"] == n-c["missed"]+c["extras"], "Unbalanced regions")
    for new,old in PAIRS:
        name = new+"-"+old
        change = differences[name]
        before,after = tables[old],tables[new]
        cuts = change["geometry"]["unique"]
        left,right = before["geometry"]["unique"],after["geometry"]["unique"]
        check(right["false_cuts"]-left["false_cuts"] == cuts["new_false"]-cuts["fixed_false"]
              and right["missed_cuts"]-left["missed_cuts"] == cuts["new_miss"]-cuts["fixed_miss"],
              "Cut movement mismatch")
        for rate,(level,scope,field,total) in RATES.items():
            point = estimates[name][rate]
            c = change[level][scope]
            delta = after[level][scope][field]-before[level][scope][field]
            check(point["n"] == before[level][scope][total] == after[level][scope][total]
                  and delta == point["delta"] and point["up"]+point["down"]+point["tied"] == 256,
                  "Rate disagreement")
            if field+"_gained" in c:
                check(c[field+"_gained"]-c[field+"_lost"] == delta, "Unbalanced paired transitions")
    for rate in RATES:
        get = lambda key:estimates[key][rate]["delta"]
        check(get("interaction") == get("both-focus")-get("relative-varied")
              == get("both-relative")-get("focus-varied"), "Inconsistent factorial comparison")


def decision(estimates):
    candidate = estimates["relative-varied"]
    supported = candidate["ordinary_partition"]["interval_pp"][0] > 0
    protections = {k:candidate[k]["delta"] >= 0 for k in ("partition_compact","placed","pages")}
    protections.update({k:candidate[k]["delta"] <= 0 for k in ("single_split","pair_join")})
    return dict(primary_supported=supported, safeguards=protections, advance=supported and all(protections.values()))


def score(root, paths, pins):
    check(all(ink.digest(Path(mod.__file__)) == sha for mod,sha in PINS.items()), "Changed scoring code")
    groups,pages = panel.load(root,PACK)
    streams = files(paths,pins)
    distinct = {a:metric.Tables() for a in ARMS}
    differences = {a+"-"+b:metric.Tables() for a,b in PAIRS}
    rates = {}
    for key in sorted(groups):
        result = group(root,groups[key],pages[key],streams,differences)
        rates[key] = rate_data(result)
        for a in ARMS:
            distinct[a].merge(result[a])
    estimates = estimate(rates)
    totals = {a:v.result() for a,v in distinct.items()}
    shifts = {a:v.result() for a,v in differences.items()}
    reconcile(totals,shifts,estimates)
    return dict(stage=PACK,predictions=pins,sources=len(groups),draws=DRAWS,methods=totals,
                paired=shifts,estimates=estimates,decision=decision(estimates))
