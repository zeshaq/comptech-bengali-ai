"""Bangla handwriting OCR service: page image/PDF -> line segmentation -> PaddleOCR-VL-1.6-Bangla-HW-ft (vLLM) -> text.

Env: VLLM_BASE (default http://127.0.0.1:8000/v1), MODEL_NAME, AUTH_USER/AUTH_PASS (basic auth),
     MAX_PAGES (20), PDF_DPI (300), CONCURRENCY (16), LOW_CONF (0.80)
"""
from __future__ import annotations
import asyncio, base64, io, json, math, os, re, secrets, time, unicodedata
import cv2, numpy as np, httpx
from fastapi import FastAPI, File, UploadFile, Form, Request, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, Response, PlainTextResponse
from PIL import Image
from segment import segment_lines, deskew_full
from segment_v5 import segment_lines_v5, crops_v5

VLLM = os.environ.get("VLLM_BASE", "http://127.0.0.1:8000/v1")
MODEL = os.environ.get("MODEL_NAME", "bangla-hw-ocr")
USER, PASS = os.environ.get("AUTH_USER", ""), os.environ.get("AUTH_PASS", "")
MAX_PAGES = int(os.environ.get("MAX_PAGES", "20"))
PDF_DPI = int(os.environ.get("PDF_DPI", "300"))
SEM = asyncio.Semaphore(int(os.environ.get("CONCURRENCY", "16")))
LOW_CONF = float(os.environ.get("LOW_CONF", "0.80"))
MAX_UPLOAD = 60 * 1024 * 1024
app = FastAPI(title="Bangla handwriting OCR", version="1.0")
client = httpx.AsyncClient(timeout=180, limits=httpx.Limits(max_keepalive_connections=0))

@app.middleware("http")
async def basic_auth(request: Request, call_next):
    if request.url.path in ("/healthz",) or not USER:
        return await call_next(request)
    h = request.headers.get("authorization", "")
    ok = False
    if h.lower().startswith("basic "):
        try:
            u, _, p = base64.b64decode(h[6:]).decode().partition(":")
            ok = secrets.compare_digest(u, USER) and secrets.compare_digest(p, PASS)
        except Exception:
            ok = False
    if not ok:
        return Response("auth required", 401, {"WWW-Authenticate": 'Basic realm="bangla-ocr"'})
    return await call_next(request)

def load_pages(data: bytes, filename: str, dpi: int):
    name = (filename or "").lower()
    if name.endswith(".pdf") or data[:5] == b"%PDF-":
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(data)
        out = []
        for i in range(min(len(pdf), MAX_PAGES)):
            pil = pdf[i].render(scale=dpi / 72).to_pil().convert("RGB")
            out.append(cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR))
        return out
    pil = Image.open(io.BytesIO(data))
    frames = []
    try:
        n = getattr(pil, "n_frames", 1)
    except Exception:
        n = 1
    for i in range(min(n, MAX_PAGES)):
        pil.seek(i)
        try:
            from PIL import ImageOps
            fr = ImageOps.exif_transpose(pil.copy()).convert("RGB")
        except Exception:
            fr = pil.convert("RGB")
        frames.append(cv2.cvtColor(np.array(fr), cv2.COLOR_RGB2BGR))
    return frames

def b64jpg(img, q=92, max_side=None):
    if max_side and max(img.shape[:2]) > max_side:
        s = max_side / max(img.shape[:2]); img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return base64.b64encode(buf.tobytes()).decode()

def post(t: str) -> str:
    t = unicodedata.normalize("NFC", t or "")
    # degenerate repetition guard: a single char repeated 6+ times, or a 2-8 char unit repeated 4+ times
    t = re.sub(r"(.)\1{5,}", r"\1", t)
    t = re.sub(r"(.{2,8}?)\1{3,}", r"\1", t)
    t = re.sub(r"<[^>]+>", " ", t)
    return re.sub(r"\s+", " ", t).strip()

async def vlm(img, max_tokens=256):
    if max_tokens <= 256:   # line crops: bound generation by crop aspect (avoids runaway repetition)
        h, w = img.shape[:2]
        max_tokens = int(min(192, max(32, 24 + 10 * w / max(1, h))))
    payload = {"model": MODEL, "temperature": 0, "max_tokens": max_tokens, "logprobs": True,
               "messages": [{"role": "user", "content": [
                   {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64jpg(img)}},
                   {"type": "text", "text": "OCR:"}]}]}
    async with SEM:
        for attempt in range(4):
            try:
                r = await client.post(f"{VLLM}/chat/completions", json=payload)
                break
            except (httpx.ReadError, httpx.RemoteProtocolError, httpx.ConnectError):
                if attempt == 3:
                    raise
                await asyncio.sleep(0.3 * (attempt + 1))
    r.raise_for_status()
    ch = r.json()["choices"][0]
    lp = [t["logprob"] for t in ((ch.get("logprobs") or {}).get("content") or []) if t.get("logprob") is not None]
    conf = math.exp(sum(lp) / len(lp)) if lp else None
    minp = math.exp(min(lp)) if lp else None
    return post(ch["message"]["content"]), conf, minp, ch.get("finish_reason")

SEG_DEFAULT = os.environ.get("SEG_DEFAULT", "v3")   # v3 = deployed segmenter; v5 = table-aware + junk filters (opt-in via seg=v5)
PREP_DEFAULT = os.environ.get("PREP", "v3")
WHITEN_T = int(os.environ.get("WHITEN_T", "170"))

def prep_crop(c, prep):
    """prep: v3 = raw crop; pad = white margin; wb = background-normalise + whiten faint ghosts; wbpad = both."""
    if prep == "v3" or c is None or c.size == 0:
        return c
    h, w = c.shape[:2]
    if "wb" in prep:
        g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) if c.ndim == 3 else c
        k = max(15, (h // 2) | 1)
        bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        nd = cv2.divide(g, bg, scale=255)
        nd = np.where(nd > WHITEN_T, 255, nd).astype(np.uint8)
        c = cv2.cvtColor(nd, cv2.COLOR_GRAY2BGR)
    if "pad" in prep:
        c = cv2.copyMakeBorder(c, h // 4, h // 4, h // 2, h // 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return c

def flag_line(text, conf, finish):
    f = []
    if not text: f.append("empty")
    if finish == "length": f.append("truncated")
    if conf is not None and conf < LOW_CONF: f.append("low_confidence")
    if re.search(r"(.{3,}?)\1{3,}", text or ""): f.append("repetition")
    if text and not re.search(r"[\u0980-\u09FF]", text): f.append("no_bangla")
    return f

async def ocr_page(img, idx, mode="lines", preview=True, prep=PREP_DEFAULT, segv=SEG_DEFAULT):
    t0 = time.time()
    if mode in ("page", "crop"):
        text, conf, minp, fin = await vlm(prep_crop(img, prep) if mode == "crop" else img, max_tokens=2048 if mode == "page" else 256)
        res = {"page": idx + 1, "mode": mode, "angle": 0.0, "width": img.shape[1], "height": img.shape[0],
               "lines": [{"i": 1, "poly": [[0, 0], [img.shape[1], 0], [img.shape[1], img.shape[0]], [0, img.shape[0]]],
                          "text": text, "conf": conf, "flags": flag_line(text, conf, fin)}], "text": text}
    else:
        if segv == "v5":
            seg = await asyncio.to_thread(segment_lines_v5, img)
            crops = await asyncio.to_thread(crops_v5, img, seg)
        else:
            seg = await asyncio.to_thread(segment_lines, img)
            rot = await asyncio.to_thread(deskew_full, img, seg["angle"])
            crops = [rot[L["box_r"][1]:L["box_r"][3], L["box_r"][0]:L["box_r"][2]] for L in seg["lines"]]
        outs = await asyncio.gather(*[vlm(prep_crop(c, prep)) for c in crops])
        lines = []
        for i, (L, (text, conf, minp, fin)) in enumerate(zip(seg["lines"], outs), 1):
            d = {"i": i, "poly": L["poly"], "box_deskewed": L["box_r"], "text": text,
                 "conf": None if conf is None else round(conf, 4),
                 "min_token_p": None if minp is None else round(minp, 4),
                 "flags": flag_line(text, conf, fin)}
            if L.get("cell") is not None:
                d["cell"] = L["cell"]
            lines.append(d)
        # table cells: same-row cells joined with " | " in the page text
        parts, i = [], 0
        while i < len(lines):
            l = lines[i]
            if l.get("cell") is not None:
                j = i
                while j + 1 < len(lines) and lines[j + 1].get("cell") is not None and lines[j + 1]["cell"][0] == l["cell"][0]:
                    j += 1
                row = " | ".join(x["text"] for x in lines[i:j + 1] if x["text"])
                if row: parts.append(row)
                i = j + 1
            else:
                if l["text"]: parts.append(l["text"])
                i += 1
        res = {"page": idx + 1, "mode": "lines", "angle": seg["angle"], "width": img.shape[1], "height": img.shape[0],
               "lines": lines, "text": "\n".join(parts), "seg": segv}
    res["n_flagged"] = sum(1 for l in res["lines"] if l["flags"])
    res["seconds"] = round(time.time() - t0, 2)
    if preview:
        res["preview_jpeg_b64"] = b64jpg(img, 80, 1600)
    return res

@app.get("/healthz")
async def healthz():
    try:
        r = await client.get(f"{VLLM}/models", timeout=5)
        return {"ok": r.status_code == 200, "model": MODEL}
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)[:200]}, 503)

@app.post("/api/ocr")
async def api_ocr(file: UploadFile = File(...), mode: str = Form("lines"), preview: bool = Form(False),
                  dpi: int = Form(PDF_DPI), prep: str = Form(PREP_DEFAULT), seg: str = Form(SEG_DEFAULT)):
    data = await file.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "file too large (60 MB max)")
    if prep not in ("v3", "pad", "wb", "wbpad"):
        raise HTTPException(400, "prep must be v3, pad, wb or wbpad")
    if seg not in ("v3", "v5"):
        raise HTTPException(400, "seg must be v3 or v5")
    if mode not in ("lines", "page", "crop"):
        raise HTTPException(400, "mode must be lines, page or crop (image is already one text line)")
    try:
        pages = await asyncio.to_thread(load_pages, data, file.filename, max(100, min(dpi, 400)))
    except Exception as e:
        raise HTTPException(400, f"cannot read image/PDF: {e}")
    t0 = time.time()
    res = await asyncio.gather(*[ocr_page(p, i, mode, preview, prep, seg) for i, p in enumerate(pages)])
    return {"file": file.filename, "model": MODEL, "n_pages": len(res), "seconds": round(time.time() - t0, 2),
            "text": "\n\n".join(r["text"] for r in res), "pages": res}

@app.get("/", response_class=HTMLResponse)
async def index():
    return open(os.path.join(os.path.dirname(__file__), "index.html"), encoding="utf-8").read()
