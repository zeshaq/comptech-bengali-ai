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
