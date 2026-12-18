"""Offline only. Compare pinned Reader payloads with Gateway's synthetic body checks."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import secrets
import sys
import tempfile
import time
from types import SimpleNamespace

if __name__ == "__main__" and sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from reader_gateway import IMAGE, LAB, NORTH, PATH, check, export, replay_file
from reader_preflight import bounds, inputs

READER = "614b730090be2b1d91d9a4a1d46a6eaa9d927b16"
GATEWAY = "de75435d9af8e22bb0300cb609b98ed98b3f6e65"
# Stand-in from tests/comptech/fixtures/reader-page.json. No host, key or deployed policy.
STUB = SimpleNamespace(model="reader-synthetic-" + "a" * 40, revision="a" * 40)


def substitute(raw):
    """Change only the JSON model value and preserve Reader's actual wire spacing."""
    data = json.loads(raw)
    check(data["model"] == "scripted-ocr" and json.dumps(data).encode() == raw,
          "Review Reader model or serialization change")
    return json.dumps(dict(data, model=STUB.model)).encode()


def validate_attempt(raw, prepared, cap, seen):
    data = json.loads(raw)
    meta = data.pop("metadata")
    expected = dict(data, max_tokens=cap)
    check(json.loads(prepared.body) == prepared.data == expected, "Unexpected forwarded fields")
    attempt = prepared.attempt
    call = attempt.gateway_call_id
    check(re.fullmatch("[0-9a-f]{32}", call) and call not in seen
          and call not in (meta["call_id"], meta["correlation_id"]), "Unexpected trace linkage")
    seen.add(call)
    reserved = (len(raw) + 1) // 2 + cap
    check(attempt.fields() == dict(meta, gateway_call_id=call, expected_model_revision=STUB.revision,
                                   reserved_tokens=reserved), "Trace, revision or reservation changed")
    return reserved


def refusal(raw, grant, status):
    from gateway.comptech.reader_body import ReaderRejection, parse_reader

    result = parse_reader(raw, STUB.model, grant)
    check(isinstance(result, ReaderRejection) and result.status == status, "Unexpected body decision")


def checked(raw, caller, grant, cap, seen):
    from gateway.comptech.reader_route import Admission, Denied, _prepare

    # Direct parser and preparation only. The ticket never goes to a service or record keeper.
    ticket = Admission(caller, grant, time.monotonic() + 5, cap)
    prepared = _prepare(raw, ticket, STUB)
    check(not isinstance(prepared, Denied), "Unexpected rejection of matched synthetic input")
    return validate_attempt(raw, prepared, cap, seen)


def first_refused(caller, costs, limits):
    """Replay the example counters in memory with a fresh minute and no model reports."""
    from gateway.comptech.limits import LimitError, Limiter

    # Capture refusal events locally. Never write per-call traces to the console.
    failures = []
    events = SimpleNamespace(refused=lambda *args: failures.append(args))
    counter = Limiter(lambda _: limits, events=events, clock=lambda: 0, wall=lambda: 0)
    for ordinal, cost in enumerate(costs, 1):
        try:
            counter.check_request(caller)
            counter.reserve(caller, cost, reader=True)
        except LimitError as exc:
            check(exc.limit == "requests_per_minute" and failures == [(caller, exc.limit, ordinal - 1, 60)],
                  "Unexpected quota outcome")
            return ordinal
    return None


def preflight(images, caller, limits, cap, seen):
    from gateway.comptech.limits import estimate
    from gateway.comptech.reader_body import ReaderGrant
    from reader import engine

    identity = engine.CALLERS[LAB[caller]]
    other, = (engine.CALLERS[lab] for key, lab in LAB.items() if key != caller)
    totals = {}
    for mode in ("page", "lines"):
        costs, deltas, first = [], [], []
        for group in images.values():
            trace = dict(call_id=secrets.token_hex(16), correlation_id=secrets.token_hex(16))
            request = dict(zip(engine.IDENTITY, identity, strict=True), **trace,
                           model_policy="offline", sensitivity="synthetic")
            parent, version, _ = next(iter(group["page"].values()))
            page = ReaderGrant(*identity, {version: frozenset({digest(parent)})})
            nonce = secrets.token_hex(16)
            batch = []
            for image, _, index in group[mode].values():
                key = version if index is None else f"{version}-line-v1-{index}"
                copy = version if index is None else f"{version}-line-v1-{nonce}-{index}"
                grant = ReaderGrant(*identity, {key: frozenset({digest(image)})})
                original = engine.payload(dict(request, image_base64=image), copy, line_index=index).encode()
                refusal(original, grant, 403)
                baseline, _ = estimate("chat", json.loads(original), len(original), cap)
                candidate = substitute(original)
                refusal(candidate, ReaderGrant(*other, grant.fixtures), 403)
                if index is not None:
                    refusal(candidate, page, 400)
                cost = checked(candidate, caller, grant, cap, seen)
                deltas.append(cost - baseline)
                batch.append(cost)
            costs.append(sum(batch))
            first.append(first_refused(caller, batch, limits))
        check(set(first) == ({4} if mode == "lines" else {None}), "Example quota behavior changed")
        if mode == "lines":
            # Compare per page to Gateway de75435d9a docs/comptech/plan-document-reader.md.
            check(costs == [16874, 20691, 18560, 23089, 21869, 21315], "Gateway crop budget drift")
        totals[mode] = dict(calls=len(deltas), extra_reserved_per_call=bounds(deltas),
                            reserved_before_reports=sum(costs), first_refused_per_page=first[0])
    return totals


def digest(encoded):
    return hashlib.sha256(base64.b64decode(encoded, validate=True)).hexdigest()


def fixture(root, cap, replay):
    from gateway.comptech.reader_backend import ReaderFailure, ReaderSuccess, _completion
    from gateway.comptech.reader_body import ReaderGrant
    from gateway.comptech.reader_route import _response_bytes, deadline_for
    from reader import engine, png

    example = json.loads((root / "tests/comptech/fixtures/reader-page.json").read_bytes())
    request = json.loads((root / "tests/fixtures/request.json").read_bytes())
    check(digest(request["image_base64"]) == IMAGE, "Changed fixture")
    grant = ReaderGrant(*engine.CALLERS[LAB[NORTH]], {engine.COPY: frozenset({IMAGE})})
    source = engine.payload(request, engine.COPY).encode()
    refusal(source, grant, 403)
    trace = {name: example["request"]["metadata"][name] for name in engine.TRACE}
    for name in engine.TRACE:
        # Isolate each shorter identifier from Reader's example.
        short = dict(request, **trace)
        short[name] = request[name]
        refusal(substitute(engine.payload(short, engine.COPY).encode()), grant, 400)
    raw = substitute(engine.payload(dict(request, **trace), engine.COPY).encode())
    check(json.loads(raw) == example["request"], "Pinned page or prompt drift")
    cost = checked(raw, NORTH, grant, cap, set())
    check((len(raw), cost) == (5727, 4912), "Gateway page budget drift")
    check(deadline_for({"path": PATH, "headers": [(b"content-type", b"application/json")]}).status == 400,
          "Expected missing absolute deadline to fail independently of authentication")
    control = json.loads((root / "tests/fixtures/gateway.json").read_bytes())
    check(example["evidence"]["lines"] and example["evidence"] == control,
          "Changed scripted control")
    w, h, _ = png.decode(request["image_base64"])
    for line in example["evidence"]["lines"]:
        engine.evidence(line, w, h, engine.COPY, line=True)

    # Construct an envelope in memory with the replay's actual label. No fake geometry or relabelling.
    answer = ReaderSuccess(replay["text"], replay["prompt_tokens"], replay["completion_tokens"])
    envelope = json.loads(_response_bytes(replay["model"], answer))
    check(_completion(envelope, replay["model"]) == answer, "Envelope did not preserve content and usage")
    check(isinstance(_completion(envelope, STUB.model), ReaderFailure), "Wrong model accepted")
    try:
        engine.parse(answer.content)
    except ValueError:
        return dict(source=replay["model"], revision=replay["revision"], text_is_reader_object=False,
                    original_reader_model_status=403, short_trace_status=400, missing_deadline_status=400)
    raise AssertionError("Expected plain OCR text to fail the Reader JSON object check")


def run(root, replay):
    from gateway.comptech.limits import limits_from_settings
    from gateway.comptech.reader_policy import reader_policy
    from gateway.comptech.signin import load_settings_file

    settings = load_settings_file(root / "config/gateway-signin.dev.example.yaml")
    check(reader_policy(settings) is None, "Review changed Reader example grants")
    images, seen, results, caps = inputs(), set(), {}, {}
    for issuer in settings["issuers"]:
        application, = issuer["applications"]
        caller = issuer["label"] + "/" + application
        limits = limits_from_settings(issuer["default_limits"], issuer.get("application_limits", {}).get(application))
        caps[caller] = issuer["default_max_tokens"]
        results[caller] = preflight(images, caller, limits, caps[caller], seen)
    check(results.keys() == LAB.keys() and len(seen) == 68, "Caller or fixture count changed")
    return dict(reader=READER, gateway=GATEWAY, example_reader_policy=False, prepared_attempts=len(seen),
                preflight=results, fixture=fixture(root, caps[NORTH], replay_file(replay)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", type=Path, default=Path.home() / "comptech-document-reader")
    parser.add_argument("--gateway", type=Path, default=Path.home() / "comptech-ai-gateway")
    parser.add_argument("--ocr-replay", type=Path, help="private reader_fixture.py export")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as workspace:
        root = Path(workspace)
        export(args.reader, READER, root, "reader", "bench/line_pages", "config/gateway-signin.dev.example.yaml",
               "tests/fixtures/request.json", "tests/fixtures/gateway.json")
        export(args.gateway, GATEWAY, root, "gateway/comptech", "tests/comptech/fixtures/reader-page.json")
        for package in ("gateway", "bench"):
            (root / package / "__init__.py").touch()
        sys.path.insert(0, workspace)
        print(json.dumps(run(root, args.ocr_replay), indent=2))
