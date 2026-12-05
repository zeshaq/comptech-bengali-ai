#!/usr/bin/env python3
"""Send test-set images to a local vLLM OpenAI-compatible server and write a gcer jsonl.

Env:
  VLLM_BASE   default http://127.0.0.1:8000/v1
  MODEL_NAME  served model name
  TESTSET     dir containing manifest.jsonl (default /eval/testset)
  OUT         output jsonl path
  KIND        line|page|all (default line)
  LIMIT       optional int
  PROMPT      optional override
"""
from __future__ import annotations
from pathlib import Path
import os, sys
_REPO = Path(__file__).resolve().parents[1]
_DATA = Path(os.environ.get('DATA_ROOT', _REPO / 'data'))
import os, json, sys, time, base64, argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

PROMPT = os.environ.get("PROMPT") or (
    "You are a Bengali OCR engine. Transcribe every character in the image exactly, "
    "including conjunct letters (juktakkhor). Do not translate. Do not add commentary, "
    "markdown, or quotes. Output only the transcribed text."
)

def recs(test_dir: Path, kind: str):
    out = []
    for line in open(test_dir / "manifest.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if kind != "all" and r["kind"] != kind:
            continue
        out.append(r)
    return out

def b64_image(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("VLLM_BASE", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--model", default=os.environ.get("MODEL_NAME", "ocr"))
    ap.add_argument("--testset", default=os.environ.get("TESTSET", "/eval/testset"))
    ap.add_argument("--out", default=os.environ.get("OUT", "/eval/results/out.jsonl"))
    ap.add_argument("--kind", default=os.environ.get("KIND", "line"))
    ap.add_argument("--limit", type=int, default=int(os.environ.get("LIMIT", "0")))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("WORKERS", "4")))
    ap.add_argument("--max-tokens", type=int, default=int(os.environ.get("MAX_TOKENS", "512")))
    args = ap.parse_args()

    # Prefer the openai package if present; else stdlib urllib
    test_dir = Path(args.testset)
    items = recs(test_dir, args.kind)
    if args.limit:
        items = items[: args.limit]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"n={len(items)} model={args.model} base={args.base} out={out_path}", flush=True)

    try:
        from openai import OpenAI
        client = OpenAI(base_url=args.base, api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"))
        use_openai = True
    except Exception:
        use_openai = False
        client = None

    def one(rec):
        img = test_dir / rec["img"]
        data = b64_image(img)
        mime = "image/png"
        url = f"data:{mime};base64,{data}"
        if use_openai:
            resp = client.chat.completions.create(
                model=args.model,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": PROMPT},
                        {"type": "image_url", "image_url": {"url": url}},
                    ],
                }],
                max_tokens=args.max_tokens,
                temperature=0,
            )
            text = (resp.choices[0].message.content or "").strip()
        else:
            import urllib.request
            body = json.dumps({
                "model": args.model,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": PROMPT},
                        {"type": "image_url", "image_url": {"url": url}},
                    ],
                }],
                "max_tokens": args.max_tokens,
                "temperature": 0,
            }).encode()
            req = urllib.request.Request(
                args.base.rstrip("/") + "/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                payload = json.load(r)
            text = payload["choices"][0]["message"]["content"].strip()
        rec2 = dict(rec)
        rec2["hyp"] = text
        rec2["engine"] = args.model
        return rec2

    t0 = time.time()
    done = 0
    with open(out_path, "w", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(one, rec) for rec in items]
        for fut in as_completed(futs):
            rec2 = fut.result()
            f.write(json.dumps(rec2, ensure_ascii=False) + "\n")
            f.flush()
            done += 1
            if done % 25 == 0 or done == len(items):
                print(f"  {done}/{len(items)} elapsed={time.time()-t0:.1f}s", flush=True)
    print(f"ALL_DONE n={done} seconds={time.time()-t0:.1f}", flush=True)

if __name__ == "__main__":
    main()
