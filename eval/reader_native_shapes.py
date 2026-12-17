"""Content-free envelope inventory and a separate synthetic, offline contract replay."""
from collections import Counter
import json
import math
from pathlib import Path
import sys

READER = "ba5500638abb6cb39a911f73902c90c5e0455cd6"
GATEWAY = "fd8ddc6abbec4001f688538f909dbd7ce48a84eb"
LIMIT = 256 * 1024
_CANARY = "synthetic-nonexport-marker"
USAGE = {
    "$": "prompt_tokens completion_tokens total_tokens prompt_tokens_details completion_tokens_details image_tokens",
    "$.prompt_tokens_details": "cached_tokens audio_tokens image_tokens",
    "$.completion_tokens_details": ("reasoning_tokens audio_tokens accepted_prediction_tokens "
                                     "rejected_prediction_tokens"),
}
# The keys in the report are built only from these constants. Some are known
# incompatibilities. Including a field here grants no permission to accept it.
SCHEMAS = {
    "models": {
        "$": "object data",
        "$.data[]": "object id created owned_by root parent max_model_len permission",
    },
    "chat": {
        "$": ("object model id created choices usage system_fingerprint service_tier "
              "prompt_logprobs prompt_token_ids token_ids error"),
        "$.choices[]": "index finish_reason message logprobs stop_reason token_ids",
        "$.choices[].message": ("role content tool_calls refusal function_call reasoning "
                                "reasoning_content annotations audio"),
        **{"$.usage" + path[1:]: fields for path, fields in USAGE.items()},
    },
    "usage": USAGE,
}
TYPES = {type(None): "null", bool: "boolean", int: "integer", float: "number",
         list: "array", dict: "object", str: "string"}


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def _bounded(value, depth=0):
    if type(value) is dict:
        return depth < 32 and all(_bounded(k) and _bounded(v, depth + 1) for k, v in value.items())
    if type(value) is list:
        return depth < 32 and all(_bounded(v, depth + 1) for v in value)
    if type(value) is str:
        value.encode("utf-8", "strict")
    return type(value) is not float or math.isfinite(value)


def _decode(raw):
    if type(raw) is not bytes or len(raw) > LIMIT:
        return None
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
        if type(value) is dict and _bounded(value):
            return value
    except (ValueError, OverflowError, RecursionError):
        pass
    return None


def inventory(kind, samples):
    """Count observed JSON types only. A missing field needs an observed parent object.

    Supply a bytes object or a list/tuple of bounded, UTF-8 response bodies.
    This function neither parses embedded text as JSON nor reports payload values.
    """
    if type(kind) is not str or kind not in SCHEMAS:
        raise ValueError("Unknown envelope family")
    if type(samples) is bytes:
        samples = [samples]
    if type(samples) not in (list, tuple):
        raise ValueError("Expected response bodies")
    schema = SCHEMAS[kind]
    fields, unknown = {}, Counter()

    def observe(path, value):
        counts = fields.setdefault(path, Counter())
        counts["present"] += 1
        counts[TYPES[type(value)]] += 1
        if type(value) is list and path + "[]" in schema:
            for item in value:
                observe(path + "[]", item)
        if type(value) is dict and path in schema:
            names = schema[path].split()
            extras = len(value.keys() - set(names))
            if extras:
                unknown[path] += extras
            for name in names:
                child = path + "." + name
                if name in value:
                    observe(child, value[name])
                else:
                    fields.setdefault(child, Counter())["absent"] += 1

    invalid = 0
    for body in samples:
        item = _decode(body)
        if item is None:
            invalid += 1
        else:
            observe("$", item)
    return dict(family=kind, samples=len(samples), invalid=invalid, fields=fields, unknown=unknown)


# Only the fabricated replay below uses other projects. Never accept persisted
# replies, settings, tokens, approvals or model identifiers in this path.
def _require(condition):
    if not condition:
        raise ValueError("Synthetic replay failed")


def _archive(repo, revision, destination, paths):
    import io
    import os
    import subprocess
    import tarfile

    env = dict(PATH=os.defpath, HOME=str(destination), GIT_ALLOW_PROTOCOL="", GIT_NO_LAZY_FETCH="1",
               GIT_TERMINAL_PROMPT="0", GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    data = subprocess.check_output(
        ["git", "--no-replace-objects", "-C", repo, "archive", revision, "--", *paths],
        stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, env=env)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for entry in tar:
            if entry.isdir():
                continue
            _require(entry.isfile() and entry.name.endswith(".py"))
            tar.extract(entry, destination, filter="data")


def _wire(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def _lists(model):
    entry = dict(object="model", id=model)
    one = dict(object="list", data=[entry])
    yield "minimal", _wire(one)
    yield "wrong_name", _wire(dict(one, data=[dict(entry, id=model + "x")]))
    yield "extra_model", _wire(dict(one, data=[entry, entry]))
    yield "duplicate_key", b'{"object":"list",' + _wire(one)[1:]
    yield "unknown", _wire(dict(one, data=[{**entry, _CANARY: _CANARY}]))
    for key in ("created", "owned_by", "parent", "max_model_len", "permission", "root"):
        yield "extra_" + key, _wire(dict(one, data=[dict(entry, **{key: None})]))


def _chats(model, version):
    from copy import deepcopy

    word = dict(text="০a", script="Mixed", confidence=0.875, bounds=[8, 3, 38, 31])
    page = dict(page=1, copy_version=version, lines=[dict(word, words=[word])])
    content = _wire(page).decode()
    message = dict(role="assistant", content=content)
    choice = dict(index=0, finish_reason="stop", message=message)
    counts = dict(prompt_tokens=29, completion_tokens=8, total_tokens=37)
    base = dict(object="chat.completion", id="f", model=model, created=1, choices=[choice], usage=counts)

    def change(path, value):
        obj = deepcopy(base)
        node = obj
        for p in path[:-1]:
            node = node[p]
        node[path[-1]] = value
        return _wire(obj)

    yield "minimal", "accepted", _wire(base)
    optional = dict(choice, logprobs=None, stop_reason=None,
                    message=dict(message, tool_calls=[], refusal=None, reasoning=None, reasoning_content=None))
    yield "optional", "accepted", _wire(dict(base, choices=[optional], system_fingerprint=None, service_tier=None))
    yield "zero_counts", "accepted", _wire(dict(base, usage=dict.fromkeys(counts, 0)))

    msg = ("choices", 0, "message")
    for name, path, value in (
        ("wrong_name", ("model",), model + "x"),
        ("unknown", msg + (_CANARY,), {_CANARY: _CANARY}),
        ("extra_choice", ("choices",), [choice, choice]),
        ("length", ("choices", 0, "finish_reason"), "length"),
        ("refusal", msg + ("refusal",), "declined"),
        ("tool", msg + ("tool_calls",), [{}]),
        ("reasoning", msg + ("reasoning",), "hidden"),
        ("empty", msg + ("content",), " "),
        ("prompt_logprobs", ("prompt_logprobs",), None),
        ("token_ids", ("choices", 0, "token_ids"), None),
        ("audio", msg + ("audio",), None),
        ("annotations", msg + ("annotations",), None),
        ("prompt_details", ("usage", "prompt_tokens_details"), None),
        ("completion_details", ("usage", "completion_tokens_details"), None),
        ("bad_sum", ("usage", "total_tokens"), 38),
        ("bool", ("usage",), dict(counts, completion_tokens=True, total_tokens=30)),
        ("float", ("usage", "prompt_tokens"), 29.0),
        ("negative", ("usage",), dict(counts, completion_tokens=-1, total_tokens=28)),
        ("overflow", ("usage",), dict(counts, prompt_tokens=2**31 - 8, total_tokens=2**31)),
    ):
        yield name, "native_rejected", change(path, value)
    yield "duplicate_key", "native_rejected", b'{"id":"dup",' + _wire(base)[1:]
    yield "malformed", "native_rejected", b'{"object":'
    exact = _wire(base).ljust(LIMIT, b" ")
    yield "native_too_large", "native_rejected", exact + b" "
    # Pad inside the content to retain all bytes on rebuilding the response.
    padded = content + " " * (LIMIT - len(_wire(base)))
    yield "rebuilt_too_large", "rebuilt_too_large", change(msg + ("content",), padded)
    rejected = {
        "plain": "invented",
        "duplicate_inner": '{"page":1,' + content[1:],
        "wrong_version": _wire(dict(page, copy_version=version + "x")).decode(),
        "no_lines": _wire(dict(page, lines=[])).decode(),
        "two_lines": _wire(dict(page, lines=page["lines"] * 2)).decode(),
        "no_words": _wire(dict(page, lines=[dict(word, words=[])])).decode(),
        "outside": _wire(dict(page, lines=[dict(word, words=[dict(word, bounds=[7, 3, 38, 31])])])).decode(),
        "precision": content.replace("0.875", "0.87500000000000001"),
        "hard_break": _wire(dict(page, lines=[dict(word, text=word["text"] + "\n", words=[word])])).decode(),
    }
    for i, (name, text) in enumerate(rejected.items(), 1):
        # Distinct totals expose a lost or copied usage report.
        usage = dict(prompt_tokens=29 + i, completion_tokens=8 + i, total_tokens=37 + 2 * i)
        returned = dict(choice, message=dict(message, content=text))
        yield name, "content_rejected", _wire(dict(base, usage=usage, choices=[returned]))


async def _exercise():
    from types import SimpleNamespace
    from bench.bridge import contract
    from gateway.comptech.reader_backend import ReaderBackend, ReaderSuccess, _completion, MAX_REPLY_BYTES
    from gateway.comptech.reader_body import decode_reader_json
    from gateway.comptech.reader_route import _response_bytes

    _require(MAX_REPLY_BYTES == LIMIT == contract.engine.MAX_REPLY)
    version = "contrast-v1-cw90-line-v1-" + "b" * 32 + "-0"
    part = contract.Part(version, b"", 0, 12, 48)
    page = contract.Page("1" * 32, "2" * 32, 2000, "contrast-v1-cw90", 96, 64, 90, (part,))
    cards = dict(_lists(contract.MODEL))
    readiness = {}
    for name, raw in cards.items():
        async def memory(body):
            _require(body is None)
            return decode_reader_json(raw)

        # No backend instance or network identity exists.
        ready = await ReaderBackend.ready(SimpleNamespace(model=contract.MODEL, _request=memory))
        _require(ready == (name == "minimal"))
        readiness[name] = ready

    cases = list(_chats(contract.MODEL, version))
    stages, evidence, totals = Counter(), {}, Counter()
    for name, expected, raw in cases:
        outer = decode_reader_json(raw) if len(raw) <= LIMIT else None
        result = _completion(outer, contract.MODEL) if outer is not None else None
        stage, record = "native_rejected", {}
        if isinstance(result, ReaderSuccess):
            usage = dict(prompt_tokens=result.prompt_tokens, completion_tokens=result.completion_tokens,
                         total_tokens=result.total_tokens)
            _require(usage == outer["usage"] and result.content == outer["choices"][0]["message"]["content"])
            record["native_usage"] = usage
            wire = _response_bytes(contract.MODEL, result)
            if len(wire) > LIMIT:
                _require(len(raw) == LIMIT)
                stage = "rebuilt_too_large"
            else:
                # Supply synthetic receipt fields directly. No headers, grants or trace are verified.
                receipt = dict(model_version=contract.REVISION, gateway_call_id="3" * 32, line_index=0)
                try:
                    lines = contract.reading(wire, page, part, receipt)
                except contract.GatewayError:
                    stage = "content_rejected"
                else:
                    line, = lines
                    word, = line["words"]
                    for item in (line, word):
                        _require(item["text"] == "০a" and item["confidence"] == 0.875
                                 and item["box"]["bounds"] == [8, 15, 38, 43]
                                 and item["original_box"]["bounds"] == [15, 58, 43, 88])
                    stage = "accepted"
                _require(receipt.get("usage") == usage)
                record["receipt_usage"] = receipt["usage"]
                totals.update(receipt["usage"])
        _require(stage == expected and name not in evidence)
        stages[stage] += 1
        evidence[name] = dict(stage=stage, **record)
    report = dict(synthetic_only=True, reader=READER, gateway=GATEWAY, readiness=readiness,
                  stages=stages, receipt_totals=totals, cases=evidence,
                  models=inventory("models", list(cards.values())),
                  chat=inventory("chat", [r for _, _, r in cases]))
    _require(_CANARY not in json.dumps(report))
    return report


def _replay(reader, gateway):
    """Run only in a fresh isolated CLI process. No endpoint or service construction."""
    import asyncio
    import socket
    import tempfile

    _require(sys.flags.isolated and sys.dont_write_bytecode)
    _require(not any(x in sys.modules for x in ("bench", "reader", "gateway")))
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        _archive(reader, READER, root, ["reader/*.py", "bench/bridge/__init__.py", "bench/bridge/contract.py",
                                        "bench/bridge/line_inputs.py", "bench/line_pages/check.py"])
        _archive(gateway, GATEWAY, root, ["gateway/comptech/*.py"])
        for package in ("bench", "bench/line_pages", "gateway"):
            (root / package / "__init__.py").touch()
        sys.path.insert(0, work)

        def deny(event, args):
            # asyncio uses an unnamed local wake-up pair. Forbid lookups, connects and listeners.
            if event.startswith("socket.") and not (event == "socket.__new__" and args[1] == socket.AF_UNIX):
                raise PermissionError

        sys.addaudithook(deny)
        return asyncio.run(_exercise())


def main(args):
    # Do not echo command-line arguments, source snippets, exception strings or file paths.
    if len(args) == 2 and args[0] == "inventory" and args[1] in SCHEMAS:
        report = inventory(args[1], sys.stdin.buffer.read(LIMIT + 1))
        status = 2 if report["invalid"] else 0
    elif len(args) == 3 and args[0] == "replay":
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            report = _replay(Path(args[1]), Path(args[2]))
        status = 0
    else:
        print("Use inventory models|chat|usage, or replay READER_REPO GATEWAY_REPO", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return status


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except Exception:
        print("Offline check unavailable or failed", file=sys.stderr)
        raise SystemExit(1) from None
