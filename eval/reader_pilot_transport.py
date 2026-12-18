"""In-memory parser exercise for invented multi-crop pages only.

In a fresh Python -IB process use isolated(reader_repo, gateway_repo) as lab
and call lab.read(issuer, width, height, clockwise, crops). Dimensions are
those of the reading copy. Each Crop supplies one scripted Reader line
(bounds relative to the crop) and its own explicit chat usage object.

This runs the pinned Gateway response decoder, completion validator and
serializer, then Reader's header, length and evidence checks. Synthetic
trace values never leave this layer. Issuer labels separate invented
calls. This does not test authentication, grants, charges or an actual
model. Attempts retain native_usage when Gateway verifies the scripted
usage, and reader_usage when Reader separately verifies it, even on
invalid inner content. These observations cannot serve as receipts.
"""
from asyncio import IncompleteReadError
from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


READER = "704f61294ba2170a9d6bcdff672d9d7be24a6640"
GATEWAY = "fd8ddc6abbec4001f688538f909dbd7ce48a84eb"
READER_SOURCES = "2a084b9ae5a61320fa76718de5d0af45290fde0fb482dfc0fe1907fa6999bfa2"
GATEWAY_SOURCES = "ed51cbfa073e9b96ff12b8e60636f99ed65f49f81609ddda60257108327fd9f9"
_READER_FILES = {
    "reader": ("__init__ _native _pdf digit_shapes digits document_lab documents "
               "engine gateway geometry layout png scan"),
    "bench/bridge": "__init__ client contract line_inputs",
    "bench/line_pages": "check",
    "bench/pilot": "__init__ geometry numeric schema score text",
}
_GATEWAY_FILES = {
    "gateway/comptech": ("__init__ allowlist answers egress engine_settings events fingerprint limits logs "
                         "model_rules reader_backend reader_body reader_policy reader_route records"),
}
ISSUERS = ("digidoc", "DataMesh")
LIMIT = 256 * 1024
FAULTS = (None, "wrong_model", "wrong_version", "plain", "repeat_id", "wrong_revision", "refused",
          "duplicate_inner", "native_too_large", "rebuilt_too_large")
_OVERFLOW = {"native_too_large", "rebuilt_too_large", "page_too_large", "page_exhausted"}


@dataclass(frozen=True)
class Crop:
    top: int
    bottom: int
    line: dict = field(repr=False)
    usage: dict = field(repr=False)
    fault: str | None = None


def _require(ok):
    if not ok:
        raise ValueError("Invalid synthetic pilot input or changed protocol")


def _export(repo, revision, files, pin, root):
    """Only allowlisted Python blobs. Verify their names and bytes before importing."""
    env = dict(PATH=os.defpath, HOME=str(root), GIT_ALLOW_PROTOCOL="", GIT_NO_LAZY_FETCH="1", GIT_OPTIONAL_LOCKS="0",
               GIT_TERMINAL_PROMPT="0", GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    digest = sha256()
    for name in sorted(f"{p}/{m}.py" for p, modules in files.items() for m in modules.split()):
        try:
            body = subprocess.check_output(
                ["git", "--no-replace-objects", "-C", repo, "cat-file", "blob", revision + ":" + name],
                stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, env=env)
        except (OSError, subprocess.CalledProcessError, ValueError):
            raise ValueError("Pinned pilot sources unavailable") from None
        digest.update(name.encode() + b"\0" + sha256(body).digest())
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    _require(digest.hexdigest() == pin)


def _wire(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def _native(crop, model, version):
    """Construct a scripted native reply. Never derive usage from the line or its size."""
    if crop.fault == "wrong_version":
        # A well-formed version from another copy with the same turn and ordinal.
        prefix, nonce, index = version.rsplit("-", 2)
        version = f"{prefix}-{'0' if nonce[0] != '0' else '1'}{nonce[1:]}-{index}"
    if crop.fault == "wrong_model":
        model = model[:-1] + ("b" if model[-1] == "a" else "a")
    try:
        page = _wire(dict(page=1, copy_version=version, lines=[crop.line])).decode()
        if crop.fault == "plain":
            page = "invented"
        if crop.fault == "duplicate_inner":
            page = '{"page":1,' + page[1:]
        message = dict(role="assistant", content=page)
        choice = dict(index=0, finish_reason="stop", message=message)
        reply = dict(object="chat.completion", model=model, id="example", created=1,
                     choices=[choice], usage=crop.usage)
        raw = _wire(reply)
        if crop.fault == "native_too_large":
            return raw.ljust(LIMIT+1)
        if crop.fault == "rebuilt_too_large":
            # Grow only the inner string. Gateway replaces the short envelope ID.
            message["content"] += " " * (LIMIT-len(raw))
            return _wire(reply)
        return raw
    except (TypeError, ValueError, RecursionError, OverflowError):
        raise ValueError("Invalid scripted reply") from None


class _Buffer:
    """A complete, finite response for the pinned client's three reads."""

    def __init__(self, body, call_id, revision, refused):
        status = "429 Too Many Requests" if refused else "200 OK"
        headers = [f"HTTP/1.1 {status}", "Content-Type: application/json", f"Content-Length: {len(body)}",
                   f"X-Comptech-Call-ID: {call_id}"]
        if not refused:
            headers.append(f"X-Comptech-Model-Revision: {revision}")
        self.head = ("\r\n".join(headers) + "\r\n\r\n").encode("ascii")
        self.body = body

    async def readuntil(self, delimiter):
        _require(self.head.endswith(delimiter))
        return self.head

    async def readexactly(self, n):
        if len(self.body) < n:
            raise IncompleteReadError(self.body, n)
        return await self.read(n)

    async def read(self, n):
        data, self.body = self.body[:n], self.body[n:]
        return data


def _receive(buffer, state, seen, remaining):
    """Run the real response parser without creating an event loop or even a socket pair."""
    from bench.bridge import client
    import h11

    parser = h11.Connection(h11.CLIENT, max_incomplete_event_size=client.HEAD_LIMIT)
    job = client._reply(buffer, parser, state, seen, remaining)
    # Every buffer read completes synchronously. Any suspension fails the replay.
    try:
        job.send(None)
    except StopIteration as done:
        return done.value
    finally:
        job.close()
    raise ValueError("Unexpected pilot I/O")


def _attempt(crop, page, part, call_id, seen, remaining, record):
    from bench.bridge import contract
    from gateway.comptech.reader_backend import ReaderSuccess, _completion
    from gateway.comptech.reader_body import decode_reader_json
    from gateway.comptech.reader_route import _response_bytes

    refused = crop.fault == "refused"
    body = b""
    if not refused:
        raw = _native(crop, contract.MODEL, part.version)
        if len(raw) > LIMIT:
            return "native_too_large", [], 0
        data = decode_reader_json(raw)
        result = _completion(data, contract.MODEL) if data is not None else None
        if not isinstance(result, ReaderSuccess):
            return "native_rejected", [], 0
        _require(data["usage"] == dict(prompt_tokens=result.prompt_tokens,
                                       completion_tokens=result.completion_tokens, total_tokens=result.total_tokens))
        record["native_usage"] = data["usage"]
        body = _response_bytes(contract.MODEL, result)
        if len(body) > LIMIT:
            return "rebuilt_too_large", [], 0
    revision = "b"*40 if crop.fault == "wrong_revision" else contract.REVISION
    state = dict(line_index=part.index)
    try:
        received = _receive(_Buffer(body, call_id, revision, refused), state, seen, remaining)
    except contract.GatewayError as exc:
        if exc.code == "gateway_refused":
            _require(refused and state.get("gateway_call_id") == call_id)
            return "refused", [], 0
        if state.get("model_version") == contract.REVISION and len(body) > remaining:
            return "page_too_large", [], 0
        return "headers_rejected", [], 0
    _require(not refused and received == body and len(body) <= remaining
             and state.get("gateway_call_id") == call_id and state.get("model_version") == contract.REVISION)
    try:
        lines = contract.reading(received, page, part, state)
    except contract.GatewayError:
        lines = []
    # Reader records usage on a good envelope even when its inner evidence fails.
    if "usage" in state:
        _require(state["usage"] == record["native_usage"])
        record["reader_usage"] = state["usage"]
    if not lines:
        return "content_rejected", [], 0
    _require(len(lines) == 1 and "reader_usage" in record)
    return "accepted", lines, len(body)


class _Lab:
    def __init__(self):
        from bench.bridge import contract
        from gateway.comptech.reader_backend import MAX_REPLY_BYTES

        _require(MAX_REPLY_BYTES == LIMIT == contract.engine.MAX_REPLY)
        self._accounts = {item.product: item for item in contract.ACCOUNTS}
        _require(tuple(self._accounts) == ISSUERS)
        self._serial = 0
        self._seen = set()
        self._active = True

    @property
    def distinct_ids(self):
        """Count synthetic call IDs observed by Reader, excluding duplicate IDs."""
        return len(self._seen)

    def read(self, issuer, width, height, clockwise, crops):
        """Stop at the first rejection. Discard all partial text while retaining validated usage."""
        _require(self._active)
        from bench.bridge import contract
        from gateway.comptech.reader_body import _fixture_key

        _require(issuer in ISSUERS and type(width) is type(height) is type(clockwise) is int
                 and 0 < min(width, height) <= max(width, height) <= contract.layout.MAX_SIDE
                 and width*height <= contract.png.MAX_PIXELS and clockwise in (0, 90, 180, 270)
                 and type(crops) in (list, tuple) and 1 <= len(crops) <= contract.layout.MAX_LINES)
        self._serial += 1
        context = self._accounts[issuer].label + "/" + str(self._serial)

        def trace(kind):
            return sha256((context + "/" + kind).encode()).hexdigest()[:32]

        copy = "contrast-v1" + (f"-cw{clockwise}" if clockwise else "")
        parts, calls = [], []
        previous = 0
        for i, crop in enumerate(crops):
            _require(type(crop) is Crop and type(crop.top) is type(crop.bottom) is int
                     and previous <= crop.top < crop.bottom <= height and crop.fault in FAULTS
                     and (i > 0 or crop.fault != "repeat_id"))
            previous = crop.bottom
            version = f"{copy}-line-v1-{trace('crops')}-{i}"
            _require(_fixture_key(contract.engine.LINE_VERSION, version, dict(line_index=i)) == f"{copy}-line-v1-{i}")
            parts.append(contract.Part(version, b"", i, crop.top, crop.bottom))
            calls.append(trace(str(i)))
        page = contract.Page(trace("call"), trace("correlation"), contract.MAX_MS,
                             copy, width, height, clockwise, tuple(parts))
        attempts, lines, remaining = [], [], LIMIT
        for i, (crop, part) in enumerate(zip(crops, parts, strict=True)):
            if not remaining:
                return dict(status="overflow", stage="page_exhausted", attempts=attempts, lines=[])
            record = dict(line_index=i)
            call_id = calls[i-1] if crop.fault == "repeat_id" else calls[i]
            stage, accepted, size = _attempt(crop, page, part, call_id, self._seen, remaining, record)
            record["stage"] = stage
            attempts.append(record)
            if stage != "accepted":
                status = "overflow" if stage in _OVERFLOW else "rejected"
                return dict(status=status, stage=stage, attempts=attempts, lines=[])
            remaining -= size
            lines.extend(accepted)
        return dict(status="ok", stage="accepted", attempts=attempts, lines=lines)


def _forbid_sockets(event, args):
    if event.startswith("socket."):
        raise PermissionError("Offline parser exercise")


@contextmanager
def isolated(reader_repo, gateway_repo):
    """Use once in a fresh isolated interpreter. The socket ban lasts for the process."""
    _require(sys.flags.isolated and sys.dont_write_bytecode)
    _require(not any(name.partition(".")[0] in ("reader", "gateway", "bench") for name in sys.modules))
    sys.addaudithook(_forbid_sockets)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        _export(reader_repo, READER, _READER_FILES, READER_SOURCES, root)
        _export(gateway_repo, GATEWAY, _GATEWAY_FILES, GATEWAY_SOURCES, root)
        for name in ("bench", "bench/line_pages", "gateway"):
            (root / name / "__init__.py").touch()
        sys.path.insert(0, tmp)
        try:
            from bench import pilot  # Available for caller-side scoring of the same invented pages.
            _require(Path(pilot.__file__).parent == root / "bench/pilot")
            lab = _Lab()
            try:
                yield lab
            finally:
                lab._active = False
        finally:
            sys.path.remove(tmp)
