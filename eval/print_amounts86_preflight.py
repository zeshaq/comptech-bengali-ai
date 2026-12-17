"""Reproduce the pre-fit feasibility check. No training sources, labels, model or evaluation inputs."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from random import Random

from PIL import Image
import numpy as np

if __package__:
    from . import print_captures83 as panel
else:
    import print_captures83 as panel
from robust_ink import RobustLine
from ink import Line


def boxes_match(reference, observed):
    if not observed:
        return False
    l,t,r,b = reference
    x1,y1,x2,y2 = observed
    overlap = max(0,min(r,x2)-max(l,x1))*max(0,min(b,y2)-max(t,y1))
    return overlap*3 >= (r-l)*(b-t)+(x2-x1)*(y2-y1)


def invented():
    for i,(size,face,contrast,style) in enumerate(product(
            (18,20,22,24,26,28,32,36),panel.FACES,(110,195),range(4))):
        seed = "training-invented-only/86checks/"+str(i)
        group = sha256(seed.encode()).hexdigest()
        rng = Random(seed)
        digits = "".join(str(rng.randrange(10)) for _ in range(8))
        text = "".join(a.translate(panel.t.cw.TO_BN) if style==1 or style==2 and i%2==0 or style==3 and i<4
                       else a for i,a in enumerate(digits))
        marked = "৳"+text[:1]+","+text[1:3]+","+text[3:6]+"."+text[6:]
        for literal in (text,marked):
            _,image,words = panel.render(dict(group=group,face=face,size=size,contrast=contrast,texts=[literal]))
            for q in (0,52,82):
                if not q:
                    sample = np.asarray(image)
                else:
                    buf = BytesIO()
                    image.save(buf,format="JPEG",quality=q)
                    with Image.open(BytesIO(buf.getvalue())) as im:
                        sample = np.asarray(im)
                yield contrast,q,words[0]["box"],sample


def measure():
    panel.fonts()
    counts = {k:Counter() for k in ("n","original","robust")}
    for contrast,quality,box,img in invented():
        key = f"{contrast}/{quality}"
        counts["n"][key] += 1
        for method,model in (("original",Line),("robust",RobustLine)):
            counts[method][key] += int(boxes_match(box,model.observe(img).extent))
    return counts


if __name__ == "__main__":
    print(json.dumps(measure(),sort_keys=True))
