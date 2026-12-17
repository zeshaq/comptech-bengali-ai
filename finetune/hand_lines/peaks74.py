"""A second, development-only decoder for row74. Separate votes by nearest surviving center."""
import numpy as np

if __package__:
    from .row74 import H, DIMS, check
else:
    from row74 import H, DIMS, check


def overlap(a, b):
    l, t, r, d = a
    x, y, u, v = b
    ix = max(0, min(r,u)-max(l,x))*max(0,min(d,v)-max(t,y))
    return ix/((r-l)*(d-t)+(u-x)*(v-y)-ix)


def edges(mid, h, a, b, w, z):
    def edge(x,size):
        return max(0,min(size,round(x*size)))
    x,y,u,v = edge(a,w),edge((mid-h/2)/H,z),edge(b,w),edge((mid+h/2)/H,z)
    if x < u and y < v:
        return [x,y,u,v]
    return None


def candidates(row, width, height):
    """Return (vote mass, box) in vertical order. Keep the absolute vote scale."""
    check(row.shape == (H,DIMS) and np.isfinite(row).all() and type(width) is type(height) is int
          and min(width,height)>0, "Expected a finite line map and positive source size")
    y = np.flatnonzero(row[:,0] > -3.)
    if not len(y):
        return []
    a = row[y].astype(np.float64)
    cy = y+.5+16*a[:,1]
    h = 40*np.exp(np.clip(a[:,2]/2,-1.65,1.65))
    prob = 1/(1+np.exp(-np.clip(a[:,0],-30,30)))
    weight = prob**2/(.37*h)
    ok = (cy > -1.) & (cy < H+1.)
    if not np.any(ok):
        return []
    cy,h,a,weight = cy[ok],h[ok],a[ok],weight[ok]
    base = np.floor(cy-.5).astype(int)
    dt = cy-.5-base
    votes = np.zeros(H,dtype=np.float64)
    for ix,wt in ((base,weight*(1-dt)),(base+1,weight*dt)):
        fits = (ix >= 0) & (ix < H)
        votes += np.bincount(ix[fits], weights=wt[fits],minlength=H)
    smooth = np.convolve(votes,np.exp(-.5*(np.arange(-8,9)/1.7)**2),"same")
    peaks = np.flatnonzero((smooth>.035) & (smooth>np.r_[-1.,smooth[:-1]]) &
                           (smooth>=np.r_[smooth[1:],-1.]))
    if not len(peaks):
        return []
    # A local peak on the same broad ridge should not split it into fragments.
    selected = []
    for i in sorted(peaks,key=lambda j:-smooth[j]):
        if all(abs(j-i) > 12 or smooth[min(i,j):max(i,j)+1].min() < .68*smooth[i] for j in selected):
            selected.append(i)
    centers = np.asarray(sorted(selected))+.5
    closest = np.searchsorted((centers[:-1]+centers[1:])/2,cy)
    proposals = []
    left,right = (a[:,3]+.5)/6, 1-(a[:,4]+.5)/4
    for j,c in enumerate(centers):
        delta = cy-c
        mask = (closest == j) & (np.abs(delta) < .25*h)
        wt = weight[mask]*np.exp(-.5*(delta[mask]/(.14*h[mask]))**2)
        mass = wt.sum()
        if mass < .04:
            continue
        wt /= mass
        mid, size, lo, hi = [wt @ z[mask] for z in (cy,h,left,right)]
        box = edges(mid,size,lo,hi,width,height)
        if box:
            proposals.append((float(mass),float(mid),box))
    kept = []
    for mass,mid,box in sorted(proposals,key=lambda z:-z[0]):
        if all(overlap(box,old) < .72 for _,_,old in kept):
            kept.append((mass,mid,box))
    return [(v,box) for v,_,box in sorted(kept,key=lambda z:z[1])]


def boxes(entries,cut):
    check(.04 <= cut < 2,"Unsupported threshold")
    return [box for score,box in entries if score >= cut]
