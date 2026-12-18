"""Page -> text-line boxes for Bengali handwriting and print.

No Paddle/ONNX dependency: OpenCV only. Steps:
  1. grayscale, background normalisation, Sauvola-like adaptive binarisation
  2. global deskew (projection-variance search, +-6 deg)
  3. remove specks / scanner watermarks near borders
  4. horizontal smearing -> blobs (words merge along the matra), tall blobs split at
     projection minima, blobs grouped into lines by vertical overlap
Returns lines in reading order (top->bottom) with boxes in the ORIGINAL image coordinates
(axis-aligned in the deskewed frame, mapped back as 4-point polygons).
"""
from __future__ import annotations
import math
import cv2
import numpy as np

def _binarize(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    k = max(15, (min(h, w) // 30) | 1)
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    normd = cv2.divide(gray, bg, scale=255)
    blk = max(25, (min(h, w) // 40) | 1)
    th = cv2.adaptiveThreshold(normd, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, blk, 15)
    # also require darker than global Otsu-ish level on normalised image to drop paper texture
    _, otsu = cv2.threshold(normd, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = cv2.bitwise_and(th, otsu)
    # ruled lines / margins / page edges: long thin horizontal or vertical strokes
    hk = cv2.morphologyEx(cv2.dilate(ink, np.ones((3, 1), np.uint8)), cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 6), 1)))
    vk = cv2.morphologyEx(cv2.dilate(ink, np.ones((1, 3), np.uint8)), cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, h // 8))))
    rules = cv2.dilate(cv2.bitwise_or(hk, vk), np.ones((3, 3), np.uint8))
    ink = cv2.bitwise_and(ink, cv2.bitwise_not(rules))
    return ink, gray

def _clean(ink: np.ndarray, gray: np.ndarray) -> np.ndarray:
    h, w = ink.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    keep = np.zeros(n, bool)
    # faint components (show-through from the back of the page, pencil ghosts): mean grey per component
    lab_f = lab.ravel(); vals = gray.ravel().astype(np.float64)
    m = lab_f > 0
    sums = np.bincount(lab_f[m], weights=vals[m], minlength=n); cnt = np.bincount(lab_f[m], minlength=n)
    mean = np.where(cnt > 0, sums / np.maximum(cnt, 1), 255)
    big = (st[:, 4] > 30); big[0] = False
    if big.sum() > 5:
        dark = np.percentile(mean[big], 15)
        faint_cut = max(2.0 * dark, dark + 35)
    else:
        faint_cut = 256
    min_area = max(6, int(h * w * 2e-6))
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if a < min_area or mean[i] > faint_cut:
            continue
        # long thin rules / page borders / shadows touching edges
        if (bw > 0.6 * w and bh < 0.02 * h) or (bh > 0.5 * h and bw < 0.02 * w):
            continue
        if (x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1) and a > 0.002 * h * w:
            continue
        keep[i] = True
    return np.where(keep[lab], 255, 0).astype(np.uint8)

def _skew(ink: np.ndarray) -> float:
    h, w = ink.shape
    s = 1000.0 / max(h, w)
    small = cv2.resize(ink, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    best, best_a = -1.0, 0.0
    c = (small.shape[1] / 2, small.shape[0] / 2)
    for a in np.arange(-6, 6.01, 0.25):
        M = cv2.getRotationMatrix2D(c, a, 1.0)
        r = cv2.warpAffine(small, M, (small.shape[1], small.shape[0]), flags=cv2.INTER_NEAREST)
        p = r.sum(1).astype(np.float64)
        v = float(((p[1:] - p[:-1]) ** 2).sum())
        if v > best:
            best, best_a = v, float(a)
    return best_a

def _rot_matrix(w, h, angle):
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    c, si = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * si + w * c + 0.5), int(h * c + w * si + 0.5)
    M[0, 2] += nw / 2 - w / 2; M[1, 2] += nh / 2 - h / 2
    return M, nw, nh

def _char_height(ink: np.ndarray) -> float:
    n, _, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    hs = st[1:, 3][(st[1:, 4] > 20)]
    if len(hs) == 0:
        return 20.0
    hs = hs[(hs > np.percentile(hs, 30)) & (hs < np.percentile(hs, 95))] if len(hs) > 10 else hs
    return float(np.median(hs)) if len(hs) else 20.0

def _split_tall(box, ink, line_h):
    x, y, w, h = box
    if h < 1.7 * line_h:
        return [box]
    sub = ink[y:y + h, x:x + w]
    p = sub.sum(1).astype(np.float64) / 255.0
    k = max(3, int(line_h * 0.3)) | 1
    ps = np.convolve(p, np.ones(k) / k, mode="same")
    nparts = max(2, int(round(h / line_h)))
    cuts = []
    # choose minima near expected boundaries
    for j in range(1, nparts):
        c = int(j * h / nparts)
        lo, hi = max(1, c - int(line_h * 0.45)), min(h - 1, c + int(line_h * 0.45))
        if hi <= lo:
            continue
        cuts.append(lo + int(np.argmin(ps[lo:hi])))
    edges = [0] + sorted(set(cuts)) + [h]
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        seg = sub[a:b]
        ys, xs = np.nonzero(seg)
        if len(ys) < 10:
            continue
        out.append((x + int(xs.min()), y + a + int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)))
    return out or [box]

def segment_lines(img_bgr: np.ndarray, pad_frac: float = 0.25):
    """Return dict(angle, lines=[{box:[x0,y0,x1,y1] in deskewed frame, poly:[[x,y]*4] original frame}], deskewed)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    H0, W0 = gray.shape
    # work at ~2000 px long side for speed, map back by scale
    scale = 2000.0 / max(H0, W0)   # analyse at ~2000 px long side (down- or up-scale)
    g = cv2.resize(gray, (int(W0 * scale), int(H0 * scale)), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    ink = _clean(*_binarize(g))
    angle = _skew(ink)
    h, w = ink.shape
    M, w, h = _rot_matrix(w, h, angle)
    ink_r = cv2.warpAffine(ink, M, (w, h), flags=cv2.INTER_NEAREST)
    ch = _char_height(ink_r)
    # smear horizontally: gap tolerance ~ 1.8 char heights, small vertical close
    kx = max(9, int(ch * 1.8)); ky = max(1, int(ch * 0.12))
    smear = cv2.morphologyEx(ink_r, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(smear, 8)
    blobs = []
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if bh < 0.35 * ch and bw < 2 * ch:
            continue  # dots / punctuation fragments, absorbed later by line boxes
        if bw * bh < ch * ch * 0.4:
            continue
        blobs.append((int(x), int(y), int(bw), int(bh)))
    if not blobs:
        return {"angle": angle, "lines": [], "char_h": ch}
    hs = sorted(b[3] for b in blobs if b[2] > 3 * ch)
    line_h = float(np.median(hs)) if hs else ch * 1.6
    pieces = []
    for b in blobs:
        pieces.extend(_split_tall(b, ink_r, line_h))
    # group by vertical overlap, scanning by centre y
    pieces.sort(key=lambda b: (b[1] + b[3] / 2, b[0]))
    lines = []  # each: [x0,y0,x1,y1, list]
    for b in pieces:
        x, y, bw, bh = b
        cy = y + bh / 2
        best, best_ov = None, 0.0
        for L in lines:
            ov = min(L[3], y + bh) - max(L[1], y)
            core = (L[1] + L[3]) / 2
            if ov > 0:
                r = ov / min(bh, L[3] - L[1])
                if r > best_ov and abs(cy - core) < 0.75 * line_h:
                    best, best_ov = L, r
        if best is not None and best_ov > 0.45:
            best[0] = min(best[0], x); best[1] = min(best[1], y)
            best[2] = max(best[2], x + bw); best[3] = max(best[3], y + bh); best[4].append(b)
        else:
            lines.append([x, y, x + bw, y + bh, [b]])
    # drop tiny isolated lines (noise), keep short real lines (e.g. one word)
    lines = [L for L in lines if (L[2] - L[0]) > 1.2 * ch and (L[3] - L[1]) > max(0.5 * ch, 0.4 * line_h)
             and int(ink_r[L[1]:L[3], L[0]:L[2]].sum() // 255) > 0.25 * ch * ch]
    lines.sort(key=lambda L: ((L[1] + L[3]) / 2))
    Minv = cv2.invertAffineTransform(M)
    out = []
    pad_y = int(line_h * pad_frac); pad_x = int(ch * 0.6)
    for L in lines:
        x0, y0, x1, y1 = max(0, L[0] - pad_x), max(0, L[1] - pad_y), min(w, L[2] + pad_x), min(h, L[3] + pad_y)
        pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)
        orig = (np.hstack([pts, np.ones((4, 1))]) @ Minv.T) / scale
        out.append({"box_r": [int(x0 / scale), int(y0 / scale), int(x1 / scale), int(y1 / scale)],
                    "poly": [[round(float(px), 1), round(float(py), 1)] for px, py in orig]})
    return {"angle": angle, "lines": out, "char_h": ch / scale, "line_h": line_h / scale}

def deskew_full(img_bgr: np.ndarray, angle: float) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    M, nw, nh = _rot_matrix(w, h, angle)
    return cv2.warpAffine(img_bgr, M, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))

def crops(img_bgr: np.ndarray, seg: dict):
    """Line crops from the deskewed full-resolution image."""
    rot = deskew_full(img_bgr, seg["angle"])
    res = []
    for L in seg["lines"]:
        x0, y0, x1, y1 = L["box_r"]
        res.append(rot[y0:y1, x0:x1])
    return res

# ======================= v5 additions =======================
def _binarize_raw(gray):
    """Like _binarize but WITHOUT rule removal (needed to see table grids)."""
    h, w = gray.shape
    k = max(15, (min(h, w) // 30) | 1)
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    normd = cv2.divide(gray, bg, scale=255)
    blk = max(25, (min(h, w) // 40) | 1)
    th = cv2.adaptiveThreshold(normd, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, blk, 15)
    _, otsu = cv2.threshold(normd, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return cv2.bitwise_and(th, otsu)

def _dark_mask(g, thr=0.5):
    """Dark page borders / shadows / binding: blocks much darker than the paper."""
    h, w = g.shape
    b = max(16, min(h, w) // 50)
    paper = float(np.percentile(g, 70))
    small = cv2.resize(g, (max(1, w // b), max(1, h // b)), interpolation=cv2.INTER_AREA).astype(np.float32) / max(paper, 1.0)
    m = (small < thr).astype(np.uint8)
    # keep only dark regions connected to the page border (shadows / binding / table background); interior dense ink is text
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    hh, ww = m.shape
    keep = np.zeros(n, np.uint8)
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if x <= 0 or y <= 0 or x + bw >= ww or y + bh >= hh:
            keep[i] = 1
    m = keep[lab].astype(np.uint8)
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)

def _cluster_1d(idx, gap):
    idx = sorted(int(i) for i in idx)
    out, cur = [], []
    for i in idx:
        if cur and i - cur[-1] > gap:
            out.append(cur); cur = []
        cur.append(i)
    if cur: out.append(cur)
    return [int(round(sum(c) / len(c))) for c in out]

def _find_table(raw, dark):
    """Detect a ruled table grid. Returns rule angle (deg, deskew sense) or None."""
    h, w = raw.shape
    m = cv2.bitwise_and(raw, cv2.bitwise_not(dark * 255))
    segs = cv2.HoughLinesP(m, 1, np.pi / 720, int(0.10 * w), minLineLength=int(0.22 * w), maxLineGap=int(0.03 * w))
    if segs is None:
        return None
    Hs, Vs = [], []
    for x1, y1, x2, y2 in segs.reshape(-1, 4):
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
        ln = math.hypot(x2 - x1, y2 - y1)
        if abs(ang) < 7 and ln > 0.4 * w:
            Hs.append((ang, (y1 + y2) / 2, ln))
        elif abs(abs(ang) - 90) < 7 and ln > 0.3 * h:
            Vs.append((ang, (x1 + x2) / 2, ln))
    if not Hs or not Vs:
        return None
    ny = len(_cluster_1d([int(s[1]) for s in Hs], max(6, int(0.01 * h))))
    nx = len(_cluster_1d([int(s[1]) for s in Vs], max(6, int(0.01 * w))))
    if ny < 5 or nx < 3:
        return None
    angs = sorted(s[0] for s in Hs)
    return float(angs[len(angs) // 2])

def _hk(raw_r):
    h, w = raw_r.shape
    d = cv2.dilate(raw_r, np.ones((5, 1), np.uint8))
    return cv2.morphologyEx(d, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, w // 18), 1)))

def _vk(raw_r):
    h, w = raw_r.shape
    d = cv2.dilate(raw_r, np.ones((1, 5), np.uint8))
    return cv2.morphologyEx(d, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(30, h // 22))))

def _hough_rules(raw_r):
    """Axis-aligned long-ish straight segments (curved page rules break into several) -> mask, H-segment extents."""
    h, w = raw_r.shape
    segs = cv2.HoughLinesP(raw_r, 1, np.pi / 720, int(0.06 * w), minLineLength=int(0.09 * w), maxLineGap=int(0.02 * w))
    mask = np.zeros_like(raw_r); hy = []; hx = []; vs = []
    if segs is not None:
        for x1, y1, x2, y2 in segs.reshape(-1, 4):
            ang = math.degrees(math.atan2(y2 - y1, x2 - x1)); ln = math.hypot(x2 - x1, y2 - y1)
            if (abs(ang) < 9 and ln > 0.2 * w) or abs(abs(ang) - 90) < 9:
                cv2.line(mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, 5)
                if abs(ang) < 9 and ln > 0.15 * w:
                    hy += [y1, y2]; hx += [x1, x2]
                if abs(abs(ang) - 90) < 9 and ln > 0.06 * h:
                    vs.append((int(x1), int(y1), int(x2), int(y2)))
    return mask, hy, hx, vs

def _table_rules(raw_r, ch):
    """raw_r: ink in the rule-aligned frame. Returns (rule_mask, row_edges, col_edges)."""
    h, w = raw_r.shape
    hk = _hk(raw_r); vk = _vk(raw_r)
    # A Bangla matra can survive the horizontal opening. Masking it can
    # split a word in two. As in _hough_rules, accept long strokes outright,
    # but require short ones to meet a vertical rule.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(hk)
    keep = stats[:, cv2.CC_STAT_WIDTH] > 0.2 * w
    keep[labels[vk != 0]] = True
    keep[0] = False
    hk[~keep[labels]] = 0
    hm, _, _, _ = _hough_rules(raw_r)
    mask = cv2.bitwise_or(cv2.dilate(cv2.bitwise_or(hk, vk), np.ones((3, 3), np.uint8)), hm)
    rs = (hk > 0).sum(1); cs = (vk > 0).sum(0)
    ys = _cluster_1d(np.nonzero(rs > 0.22 * w)[0], max(4, int(0.5 * ch)))
    xs = _cluster_1d(np.nonzero(cs > 0.12 * h)[0], max(4, int(0.8 * ch)))
    return mask, ys, xs

def _drop_sparse_structures(ink, ch=None):
    """Remove big, sparse connected structures (stamp outlines, diagram frames, long slanted strokes): not text."""
    if ch is None:
        ch = _char_height(ink)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    kill = np.zeros(n, bool)
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if bh > 6 * ch and bw > 6 * ch and a < 0.12 * bw * bh:
            kill[i] = True
        elif (bw > 12 * ch or bh > 8 * ch) and a < 0.06 * bw * bh:
            kill[i] = True
    if not kill.any():
        return ink
    return np.where(kill[lab], 0, ink).astype(np.uint8)

def _group_lines(ink_r, ch, line_h, barrier=None):
    """v3 line grouping on a (cleaned, deskewed) ink image -> [[x0,y0,x1,y1,pieces]...] (no filtering)."""
    kx = max(9, int(ch * 1.8)); ky = max(1, int(ch * 0.12))
    smear = cv2.morphologyEx(ink_r, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky)))
    if barrier is not None:
        smear = cv2.bitwise_and(smear, cv2.bitwise_not(barrier))
    n, lab, st, _ = cv2.connectedComponentsWithStats(smear, 8)
    blobs = []
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if bh < 0.35 * ch and bw < 2 * ch: continue
        if bw * bh < ch * ch * 0.4: continue
        blobs.append((int(x), int(y), int(bw), int(bh)))
    pieces = []
    for b in blobs:
        pieces.extend(_split_tall(b, ink_r, line_h))
    pieces.sort(key=lambda b: (b[1] + b[3] / 2, b[0]))
    lines = []
    for b in pieces:
        x, y, bw, bh = b
        cy = y + bh / 2
        best, best_ov = None, 0.0
        for L in lines:
            ov = min(L[3], y + bh) - max(L[1], y)
            core = (L[1] + L[3]) / 2
            if ov > 0:
                r = ov / min(bh, L[3] - L[1])
                if r > best_ov and abs(cy - core) < 0.75 * line_h:
                    best, best_ov = L, r
        if best is not None and best_ov > 0.45:
            best[0] = min(best[0], x); best[1] = min(best[1], y)
            best[2] = max(best[2], x + bw); best[3] = max(best[3], y + bh); best[4].append(b)
        else:
            lines.append([x, y, x + bw, y + bh, [b]])
    lines = [L for L in lines if (L[2] - L[0]) > 1.2 * ch and (L[3] - L[1]) > max(0.5 * ch, 0.4 * line_h)
             and int(ink_r[L[1]:L[3], L[0]:L[2]].sum() // 255) > 0.25 * ch * ch]
    return lines

def _split_merged(L, ink_r, ch, line_h):
    """Split a grouped line [x0,y0,x1,y1,pieces] whose height is ~2 lines at the row-projection valley."""
    x0, y0, x1, y1 = L[:4]
    hh = y1 - y0
    if hh < 1.45 * line_h or hh < 2.4 * ch:
        return [L]
    sub = ink_r[y0:y1, x0:x1]
    p = (sub > 0).sum(1).astype(np.float64)
    k = max(3, int(ch * 0.35)) | 1
    ps = np.convolve(p, np.ones(k) / k, mode="same")
    lo, hi = int(0.28 * hh), int(0.72 * hh)
    if hi <= lo + 2: return [L]
    j = lo + int(np.argmin(ps[lo:hi]))
    side_max = min(ps[:j].max(), ps[j:].max()) if j > 2 and j < hh - 2 else 0
    if side_max <= 0 or ps[j] > 0.45 * side_max:
        return [L]
    out = []
    for a, b in ((0, j), (j, hh)):
        seg = sub[a:b]
        ys, xs = np.nonzero(seg)
        if len(ys) < 0.25 * ch * ch: continue
        out.append([x0 + int(xs.min()), y0 + a + int(ys.min()), x0 + int(xs.max()) + 1, y0 + a + int(ys.max()) + 1, []])
    return out or [L]

def _post_lines(lines, ink_r, ch, line_h, o):
    """Splitter + edge/sliver filter on grouped lines in the deskewed frame."""
    h, w = ink_r.shape
    res = []
    for L in lines:
        parts = _split_merged(L, ink_r, ch, line_h) if o.get("split") else [L]
        for P in parts:
            bw = P[2] - P[0]; cx = (P[0] + P[2]) / 2
            if o.get("edge"):
                if bw < 0.035 * w and (P[3] - P[1]) >= 1.6 * bw: continue
                if bw < 0.12 * w and (P[2] < 0.10 * w or P[0] > 0.90 * w) and (P[3] - P[1]) >= 1.6 * bw: continue
            res.append(P)
    return res

def _boxes_to_out(boxes, M, scale, w, h, pad_x, pad_y, cells=None, clamp=None):
    Minv = cv2.invertAffineTransform(M)
    out = []
    for k, (bx0, by0, bx1, by1) in enumerate(boxes):
        x0, y0, x1, y1 = max(0, bx0 - pad_x), max(0, by0 - pad_y), min(w, bx1 + pad_x), min(h, by1 + pad_y)
        if clamp is not None and clamp[k] is not None:
            cx0, cy0, cx1, cy1 = clamp[k]
            x0, y0, x1, y1 = max(x0, cx0), max(y0, cy0), min(x1, cx1), min(y1, cy1)
        pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)
        orig = (np.hstack([pts, np.ones((4, 1))]) @ Minv.T) / scale
        d = {"box_r": [int(x0 / scale), int(y0 / scale), int(x1 / scale), int(y1 / scale)],
             "poly": [[round(float(px), 1), round(float(py), 1)] for px, py in orig]}
        if cells is not None and cells[k] is not None:
            d["cell"] = list(cells[k])
        out.append(d)
    return out

def _segment_v5(img_bgr: np.ndarray, pad_frac: float = 0.25, opts=None):
    """v5: v3 + dark-border mask, tilt-tolerant table grids -> per-cell lines, non-text rejection, merged-line split,
    sliver/edge filter. Returns same dict as segment_lines (+ optional 'rules_mask', per-line 'cell')."""
    o = {"table": True, "dark": True, "edge": True, "stamp": True, "split": True}
    o.update(opts or {})
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    H0, W0 = gray.shape
    scale = 2000.0 / max(H0, W0)
    g = cv2.resize(gray, (int(W0 * scale), int(H0 * scale)), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    dark = _dark_mask(g) if o["dark"] else np.zeros_like(g)
    theta = None
    if o["table"]:
        raw = _binarize_raw(g)
        theta = _find_table(raw, dark)
    dbg = {"table": theta is not None}
    if theta is not None:
        angle = theta
        h, w = g.shape
        M, w, h = _rot_matrix(w, h, angle)
        raw_r = cv2.warpAffine(cv2.bitwise_and(raw, cv2.bitwise_not(dark * 255)), M, (w, h), flags=cv2.INTER_NEAREST)
        g_r = cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
        dark_r = cv2.warpAffine(dark, M, (w, h), flags=cv2.INTER_NEAREST)
        pre_mask, _, _ = _table_rules(raw_r, 20)
        ch0 = _char_height(cv2.bitwise_and(raw_r, cv2.bitwise_not(pre_mask)))
        rmask, ys, xs = _table_rules(raw_r, ch0)
        ink_r = _clean(cv2.bitwise_and(raw_r, cv2.bitwise_not(rmask)), g_r)
        ink_r[dark_r > 0] = 0
        ch = _char_height(ink_r)
        if len(ys) < 3 or not xs:
            theta = None; dbg["table"] = False
    if theta is None:
        ink, _ = _binarize(g)
        ink = _clean(ink, g)
        ink[dark > 0] = 0
        if o['stamp']:
            ink = _drop_sparse_structures(ink)
        angle = _skew(ink)
        h, w = ink.shape
        M, w, h = _rot_matrix(w, h, angle)
        ink_r = cv2.warpAffine(ink, M, (w, h), flags=cv2.INTER_NEAREST)
        ch = _char_height(ink_r)
        rmask = None
    pad_y_f = pad_frac
    boxes, cells, clamp = [], [], []
    if theta is not None:
        # grid geometry: column rules (xs) + vertical extent of long, possibly curved, row rules
        _, hy, hx, vs = _hough_rules(raw_r)
        gy0, gy1 = int(min(hy)), int(max(hy))
        wall = cv2.bitwise_or(cv2.dilate(rmask, np.ones((3, 3), np.uint8)), (dark_r > 0).astype(np.uint8) * 255)
        wall[:2, :] = 255; wall[-2:, :] = 255; wall[:, :2] = 255; wall[:, -2:] = 255
        nC, labC, stC, cenC = cv2.connectedComponentsWithStats(cv2.bitwise_not(wall), 4)
        cellc = []
        for i in range(1, nC):
            x, y, bw, bh, a = stC[i]
            if a < (1.6 * ch) ** 2 or bw < 1.2 * ch or bh < 0.8 * ch or a > 0.3 * w * h: continue
            if x <= 3 or y <= 3 or x + bw >= w - 3 or y + bh >= h - 3: continue
            cellc.append(i)
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(ink_r, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, int(ch * 1.8)), max(1, int(ch * 0.12))))), 8)
        wide = sorted(int(st_[i, 3]) for i in range(1, n_) if st_[i, 2] > 2 * ch and 0.35 * ch <= st_[i, 3] < 3 * ch and st_[i, 2] * st_[i, 3] >= ch * ch * 0.4)
        line_h = float(np.median(wide)) if wide else ch * 2.0
        allcell = np.zeros_like(ink_r)
        cell_lines = []   # (cell_index, L)
        for k, i in enumerate(cellc):
            reg = (labC == i).astype(np.uint8) * 255
            x, y, bw, bh, a = stC[i]
            sub = reg[y:y + bh, x:x + bw]
            kk = max(15, int(2 * ch)) | 1
            subc = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kk, kk)))
            subc = cv2.dilate(subc, np.ones((7, 7), np.uint8))
            ink_c = np.zeros_like(ink_r)
            ink_c[y:y + bh, x:x + bw] = cv2.bitwise_and(ink_r[y:y + bh, x:x + bw], subc)
            allcell[y:y + bh, x:x + bw] |= subc
            for L in _group_lines(ink_c, ch, line_h):
                if (L[2]-L[0]) < 1.5*ch or (L[3]-L[1]) < 0.5*line_h: continue
                cell_lines.append((k, L, (stC[i, 0] + cenC[i, 0] * 0)))
        outk = ink_r.copy(); outk[allcell > 0] = 0
        out_lines = _post_lines(_group_lines(outk, ch, line_h), outk, ch, line_h, o)
        # rows/cols for cells (cluster cell lines by centre y)
        cell_lines.sort(key=lambda t: (t[1][1] + t[1][3]) / 2)
        rows = []
        for it in cell_lines:
            cy = (it[1][1] + it[1][3]) / 2
            if rows and abs(cy - rows[-1][0]) < 0.6 * line_h:
                rows[-1][1].append(it); rows[-1][0] = float(np.mean([(t[1][1] + t[1][3]) / 2 for t in rows[-1][1]]))
            else:
                rows.append([cy, [it]])
        final = []
        for r, (cy, its) in enumerate(rows):
            for c, it in enumerate(sorted(its, key=lambda t: t[1][0])):
                # Share the row centre for ordering only. A per-word centre
                # would sort shorter glyphs ahead of their left neighbours.
                L = it[1]
                final.append((cy, L[0], (L[0], L[1], L[2], L[3]), (r, c)))
        for L in out_lines:
            final.append(((L[1] + L[3]) / 2, L[0], (L[0], L[1], L[2], L[3]), None))
        final.sort(key=lambda t: (t[0], t[1]))
        for _, _, bx, cell in final:
            boxes.append(bx); cells.append(cell); clamp.append(None)
        pad_y = int(line_h * pad_frac); pad_x = int(ch * 0.6)
        dbg["grid"] = {"gy": [gy0, gy1], "ncells": len(cellc)}
    else:
        hs = None
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(ink_r, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, int(ch * 1.8)), max(1, int(ch * 0.12))))), 8)
        wide = sorted(int(st_[i, 3]) for i in range(1, n_) if st_[i, 2] > 3 * ch and st_[i, 2] * st_[i, 3] >= ch * ch * 0.4)   # as v3 (incl. thin blobs)
        line_h = float(np.percentile(wide, o.get('lhp', 50))) if wide else ch * 1.6
        lines = _post_lines(_group_lines(ink_r, ch, line_h), ink_r, ch, line_h, o)
        lines.sort(key=lambda L: ((L[1] + L[3]) / 2))
        boxes = [(L[0], L[1], L[2], L[3]) for L in lines]
        cells = [None] * len(boxes); clamp = [None] * len(boxes)
        pad_y = int(line_h * pad_frac); pad_x = int(ch * 0.6)
    out = _boxes_to_out(boxes, M, scale, w, h, pad_x, pad_y, cells, clamp)
    res = {"angle": angle, "lines": out, "char_h": ch / scale, "line_h": line_h / scale, "dbg": dbg}
    if rmask is not None:
        res["rules_mask"] = rmask
    return res

def segment_lines_v5(img_bgr: np.ndarray, pad_frac: float = 0.25, opts=None):
    r = _segment_v5(img_bgr, pad_frac, opts)
    if r["dbg"].get("table") and r["dbg"].get("grid", {}).get("ncells", 0) < 25:
        o2 = dict(opts or {}); o2["table"] = False
        r = _segment_v5(img_bgr, pad_frac, o2)
    return r

def crops_v5(img_bgr: np.ndarray, seg: dict):
    rot = deskew_full(img_bgr, seg["angle"])
    rm = seg.get("rules_mask")
    if rm is not None:
        rmr = cv2.resize(rm, (rot.shape[1], rot.shape[0]), interpolation=cv2.INTER_NEAREST)
        rot = rot.copy(); rot[rmr > 0] = (255, 255, 255)
    return [rot[L["box_r"][1]:L["box_r"][3], L["box_r"][0]:L["box_r"][2]] for L in seg["lines"]]
