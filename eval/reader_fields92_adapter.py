"""Private, in-memory study 92 adapter. Never a native reply, release, usage or service.

Use isolated() once in a fresh -IB process. Supply previously verified synthetic observations,
calibration and band records in order. Call place() per occurrence and review() once per
complete prepared copy. Discard the whole pending page on a rejection. Only the caller's
aggregate counters may leave the lab. Both returned reports contain private evidence.
"""
import ast
from base64 import b64decode
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re
import secrets
import sys
from tempfile import TemporaryDirectory

if __package__:
    from . import reader_line_content as local, reader_pilot_transport as transport
else:
    import reader_line_content as local
    import reader_pilot_transport as transport


READER = "704f61294ba2170a9d6bcdff672d9d7be24a6640"
GATEWAY = "fd8ddc6abbec4001f688538f909dbd7ce48a84eb"
READER_SOURCES = "7d1da2c73fcfc64af66b40816e4fbe32bcf24349645f3db50dd6695688c0f2b7"
GATEWAY_SOURCES = "02bf47cb1a2bd9cf44855a731ec5dce3bb67bce98f69e767e70ca0175772e42c"
TARGET_SOURCE = "b596a594f5db81480b74329096b81809442c8a0a523f12d0162921f3b6001121"
_READER_FILES = {
    "reader": ("__init__ _native _pdf amount_shapes amounts digit_shapes digits document_lab documents "
               "engine gateway geometry layout observations png scan"),
    "reader/extraction": "__init__ _fields _grid _normalize _page _tables",
}
_GATEWAY_FILES = {"gateway/comptech": "reader_body"}
_ROLES = {"receipt_number":"id", "grand_total":"amount", "issue_date":"date"}


def _require(ok):
    if not ok:
        raise ValueError("Invalid private receipt evidence")


def _signature(obj):
    """Compare exact JSON types, Unicode and confidence values without retaining private rows."""
    return sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                             separators=(",", ":")).encode()).digest()


def template():
    """Only the fixed label vocabulary. Do not import the generator or load any cases."""
    source = Path(__file__).with_name("receipt_pages_text.py").read_bytes()
    _require(sha256(source).hexdigest() == TARGET_SOURCE)
    target, = (ast.literal_eval(a.value) for a in ast.parse(source).body if isinstance(a, ast.Assign)
               and len(a.targets) == 1 and isinstance(a.targets[0], ast.Name) and a.targets[0].id == "TARGET")
    _require([name for name,_ in target] == list(_ROLES))
    return dict(version="receipt-fields-92-v1", tables=[],
                fields=[dict(id=k,kind=_ROLES[k],labels=list(aliases)) for k,aliases in target])


def _extracted(report, page, enabled):
    """Rejoin each returned occurrence by index, without using spelling or overlap as a key."""
    _require(report.keys() == ({"extraction","checks","issues","version"} |
                              ({"amount_checks"} if enabled else set())))
    result = report["extraction"]
    for node in [result, report["checks"], *([report["amount_checks"]] if enabled else [])]:
        _require(node["page"] == 1 and node["copy_version"] == page["copy_version"])
    _require(result["template_version"] == "receipt-fields-92-v1" and result["tables"] == []
             and [(f["id"],f["kind"]) for f in result["fields"]] == list(_ROLES.items()))
    for field in result["fields"]:
        for evidence in field["anchors"] + field["words"]:
            i,j = evidence["line_index"],evidence["word_index"]
            _require(type(i) is type(j) is int and min(i,j) >= 0)
            line = page["lines"][i]
            word = line["words"][j]
            expected = dict(line_index=i, word_index=j, box=word["box"], text=word["text"],
                            script=word["script"], confidence=word["confidence"], line_confidence=line["confidence"])
            _require(_signature(evidence) == _signature(expected))


class _Lab:
    def __init__(self, engine, decode, review_page):
        self.engine = engine
        self._decode = decode
        self._review_page = review_page
        self._seen = set()
        self._pending = []
        self._failed = False

    def discard(self):
        """Release the whole pending page, retaining only the run's consumed version hashes."""
        self._pending.clear()
        self._failed = False

    def place(self, item, obs, scores, crop_version, *, top, copy):
        """Check identical bare content bytes through both parsers, with no completion envelope."""
        try:
            _require(self.engine is not None and len(self._pending) < self.engine.layout.MAX_LINES)
            # Version format assigned before inference by reader_receipt_pages.prepare.
            prefix = re.escape(copy["copy_version"]) + r"-line-v1-([a-f0-9]{32})-(0|[1-9][0-9]?)"
            match = re.fullmatch(prefix, crop_version)
            _require(match is not None)
            nonce, index = match.groups()
            version = _signature(crop_version)
            _require(version not in self._seen)
            self._seen.add(version)
            raw = local.content(item, obs, scores, crop_version)
            if len(raw) > self.engine.MAX_REPLY:
                raise local.Rejected("content_size")
            decoded = self._decode(raw)
            if decoded is None:
                raise local.Rejected("gateway_json")
            _require(_signature(decoded) == _signature(local.parse(raw)))
            line = local.place(self.engine, item, raw, crop_version, top=top, copy=copy)
            # local.place independently verifies copy and source coordinates. Bind the
            # calibrated values and text directly to the input rather than to a new reading.
            text = " ".join(w["text"] for w in obs["words"])
            records = [(text, scores["line_score"], obs["extent"])]
            records.extend((w["text"], score, w["box"]) for w,score in
                           zip(obs["words"], scores["word_scores"], strict=True))
            for placed,(text,confidence,(x,y,u,v)) in zip([line,*line["words"]],records,strict=True):
                _require(placed["text"] == text and placed["script"] == local.script(text)
                         and _signature(placed["confidence"]) == _signature(confidence)
                         and placed["box"]["bounds"] == [x,top+y,u,top+v])
            self._pending.append((_signature(nonce), int(index), _signature(copy), top,
                                  top+item["height"], item["id"], _signature(line)))
            return line
        except local.Rejected:
            self._failed = True
            raise
        except Exception:
            self._failed = True
            raise ValueError("Invalid private crop evidence") from None

    def _bind(self, copy, pixels, lines):
        _require(type(copy) is dict and copy.keys() == {"width","height","coordinates","page","regions",
                                                      "clockwise","copy_version"})
        w,h = copy["width"],copy["height"]
        _require(type(pixels) is bytes and len(pixels) == w*h and type(lines) is list and lines)
        layout = self.engine.layout
        turn = copy["clockwise"]
        version = layout.VERSION + (f"-cw{turn}" if turn else "")
        _require(copy["copy_version"] == version and copy["regions"] == layout.regions(w,h,pixels))
        bands = layout.line_bands(w,h,pixels)
        _require(bands and len(bands) == len(self._pending) == len(lines))
        stamp = _signature(copy)
        nonce = self._pending[0][0]
        for i,((top,bottom),line,pending) in enumerate(zip(bands,lines,self._pending,strict=True)):
            raw = b64decode(layout.line_png(w,pixels,top,bottom), validate=True)
            _require(pending == (nonce, i, stamp, top, bottom, sha256(raw).hexdigest(), _signature(line)))

    def review(self, copy, pixels, lines):
        """Return both private review_page reports, or neither on any disagreement."""
        try:
            _require(self.engine is not None and not self._failed)
            self._bind(copy, pixels, lines)
            page = dict(page=1, copy_version=copy["copy_version"], lines=lines)
            reports = {}
            for label,enabled in (("disabled",False),("enabled",True)):
                candidate = deepcopy(page)
                report = self._review_page(candidate, copy["width"], copy["height"], pixels,
                                           template=template(), check_amounts=enabled)
                _require(_signature(candidate) == _signature(page))
                _extracted(report, page, enabled)
                reports[label] = report
            for key in ("extraction","checks"):
                _require(_signature(reports["disabled"][key]) == _signature(reports["enabled"][key]))
            self.discard()
            return reports
        except Exception:
            self._failed = True
            raise ValueError("Invalid private page evidence") from None


def _load(name, path):
    spec = spec_from_file_location(name, path)
    module = sys.modules[name] = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def isolated(reader_repo, gateway_repo):
    """Temporary private import names. The socket ban persists for this process."""
    _require(sys.flags.isolated and sys.dont_write_bytecode)
    sys.addaudithook(transport._forbid_sockets)
    token = "_fields92_" + secrets.token_hex(12)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        transport._export(reader_repo, READER, _READER_FILES, READER_SOURCES, root)
        transport._export(gateway_repo, GATEWAY, _GATEWAY_FILES, GATEWAY_SOURCES, root)
        try:
            decoder = _load(token+"_json", root/"gateway/comptech/reader_body.py")
            _load(token, root/"reader/__init__.py")
            engine = import_module(token+".engine")
            review = import_module(token+".observations").review_page
            # Reader verifies font contents by hash. Do not silently measure an unavailable comparator.
            for name in engine.digits.shapes.FONTS:
                engine.digits.shapes._font_bytes(name)
            lab = _Lab(engine, decoder.decode_reader_json, review)
            try:
                yield lab
            finally:
                lab.discard()
                lab.engine = lab._decode = lab._review_page = None
        finally:
            for name in tuple(sys.modules):
                if name in (token, token+"_json") or name.startswith(token+"."):
                    del sys.modules[name]
