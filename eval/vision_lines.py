"""Read line crops once with a vision model behind llama.cpp servers on Unix sockets.

Writes one JSON line per crop, in manifest order, with the fields eval/real118.py scores.
A rerun with --resume keeps finished crops and reads only the rest.

    python3 eval/vision_lines.py --socket S [--socket S2] --inputs DIR --prompt-file F --out FILE [--resume]
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
from pathlib import Path
import socket
import time

LIMIT = 1024  # includes any private reasoning the model cannot switch off


class Local(http.client.HTTPConnection):
    """HTTP over a Unix socket, so the server needs no network."""

    def __init__(self, path):
        super().__init__("localhost", timeout=180)
        self.path = str(path)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def request(image, prompt):
    url = "data:image/png;base64," + base64.b64encode(image).decode()
    return dict(messages=[dict(role="user", content=[
        dict(type="image_url", image_url=dict(url=url)), dict(type="text", text=prompt)])],
        temperature=0, seed=42, max_tokens=LIMIT, cache_prompt=False,
        chat_template_kwargs=dict(reasoning_effort="low"))


def parse(reply):
    choice = reply["choices"][0]
    message = choice["message"]
    text = message.get("content") or ""
    return dict(raw_hyp=text, hyp=text.strip(), tokens=reply["usage"]["completion_tokens"],
                truncated=choice["finish_reason"] == "length",
                reasoning=bool(message.get("reasoning_content")))


def ask(path, image, prompt):
    link = Local(path)
    try:
        link.request("POST", "/v1/chat/completions", json.dumps(request(image, prompt)),
                     {"Content-Type": "application/json"})
        answer = link.getresponse()
        body = answer.read()
    finally:
        link.close()
    if answer.status != 200:
        raise RuntimeError(f"server answered {answer.status}: {body[:300]!r}")
    return parse(json.loads(body))


def finished(path, rows):
    """Crops already read; they must be an exact prefix of the manifest."""
    done = [json.loads(line)["id"] for line in path.read_text().splitlines()] if path.exists() else []
    if done != [r["id"] for r in rows[:len(done)]]:
        raise SystemExit("existing output does not match the manifest order")
    return len(done)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--socket", type=Path, action="append", required=True)
    parser.add_argument("--workers", type=int, default=1, help="requests in flight per server")
    for name in ("inputs", "prompt-file", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.out.exists() and not args.resume:
        raise SystemExit("output exists")
    rows = [json.loads(line) for line in (args.inputs / "manifest.jsonl").read_text().splitlines()]
    prompt = args.prompt_file.read_text().strip()
    start = finished(args.out, rows)
    began = time.monotonic()

    def read(job):
        number, row = job
        image = (args.inputs / row["img"]).read_bytes()
        if hashlib.sha256(image).hexdigest() != row["image_sha256"]:
            raise SystemExit("crop does not match the manifest")
        return dict(id=row["id"], img=row["img"],
                    **ask(args.socket[number % len(args.socket)], image, prompt))

    # map() yields in manifest order, so an interrupted file is always a resumable prefix.
    with args.out.open("a") as out, ThreadPoolExecutor(args.workers * len(args.socket)) as pool:
        for answer in pool.map(read, enumerate(rows[start:])):
            out.write(json.dumps(answer, ensure_ascii=False, sort_keys=True) + "\n")
            out.flush()
    print(json.dumps(dict(read=len(rows) - start, kept=start, seconds=round(time.monotonic() - began, 1),
                          prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())))


if __name__ == "__main__":
    main()
