"""Integer edge corrections and full-resolution pixel neighborhoods for study 79."""
import math
import numpy as np

CAP = (.5, .25, .5, .25)
SHAPE = (4, 48, 128)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def check_box(box, width, height):
    require(len(box) == 4 and all(type(v) is int for v in (*box,width,height))
            and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height,
            "Expected a half-open rectangle in page coordinates")


def residual(box, target):
    height = box[3]-box[1]
    require(height > 0 and len(box) == len(target) == 4, "Missing edge or invalid height")
    return [(v-u)/height for u,v in zip(box,target,strict=True)]


def correct(box, delta, width, height):
    """Round absolute pixel edges once. Always retain the original row identity."""
    check_box(box,width,height)
    require(len(delta) == 4 and all(math.isfinite(v) for v in delta), "Invalid adjustment")
    h = box[3]-box[1]
    moved = [u+h*min(c,max(-c,float(d))) for u,d,c in zip(box,delta,CAP,strict=True)]
    clipped = [min(limit,max(0,round(v))) for limit,v in zip((width,height)*2,moved,strict=True)]
    if clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
        return list(box), True
    return clipped, False


def edges(gray, box):
    """Look both ways across every edge, with the inside always below the middle.

    The outer white canvas covers only missing page context for the edge model.
    No white canvas from this function is passed to the handwriting recognizer.
    """
    import cv2
    require(gray.dtype == np.uint8 and gray.ndim == 2, "Expected a grayscale page")
    height,width = gray.shape
    check_box(box,width,height)
    x,y,u,v = box
    h = v-y

    def take(a,b,r,s,transpose,reverse):
        region = gray[max(0,b):min(height,s), max(0,a):min(width,r)]
        outer = np.full((s-b,r-a),255,np.uint8)
        left,top = max(0,-a),max(0,-b)
        outer[top:top+region.shape[0],left:left+region.shape[1]] = region
        if transpose:
            outer = outer.T
        if reverse:
            outer = outer[::-1]
        return cv2.resize(outer,(SHAPE[2],SHAPE[1]),interpolation=cv2.INTER_AREA)

    d = max(1,round(h*.75))
    e = max(1,round(h*.5))
    return np.stack([take(x-d,y,x+d,v,True,False),take(x,y-e,u,y+e,False,False),
                     take(u-d,y,u+d,v,True,True),take(x,v-e,u,v+e,False,True)])
