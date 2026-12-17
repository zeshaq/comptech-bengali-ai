"""Offline Reader / AI Gateway contract drill. Never starts a server or sends a page to a model."""
import argparse
import asyncio
import base64
import contextlib
import contextvars
import hashlib
import io
import json
import os
import runpy
import secrets
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

READER = "f3cbe4e89ec487f38dee2d31a015659ff6f024df"
GATEWAY = "bd35eb84c69b039ba2fbb5fe69aa137e2494ab11"
IMAGE = "456de1b93f162084838953e4524d6fcf924a31630078d75bb763eb9465aee5c7"
REVISIONS = {
    "hasanmdsadadul/PaddleOCR-VL-1.6-Bangla": "1429249a4aff1455812af052e58701cf2462684c",
    "zeshaq/comptech-paddleocr-bangla": "89dff80b34cb7c70e914d75deb67d3ab414a3c02",
}
NORTH = "digidoc-north/reader-aix-020"
SOUTH = "datamesh-south/reader-aix-021"
LAB = {NORTH: "lab-a", SOUTH: "lab-b"}
PATH = "/v1/chat/completions"
LOOKUP = {
    "model": "local-model",
    "messages": [{"role": "user", "content": f"Replay synthetic fixture SHA256 {IMAGE}"}],
    "response_format": {"type": "json_object"},
}
# One link per in-process request. This context is unavailable across a network boundary.
pending = contextvars.ContextVar("pending")


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def export(repository, revision, root, *paths):
    archive = subprocess.check_output(
        ["git", "--no-replace-objects", "-C", repository, "archive", revision, "--", *paths],
        env=dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0"))
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        files.extractall(root, filter="data")


def replay_file(path):
    from reader import engine

    if not path:
        return dict(model="synthetic-text", revision="control-1", text="unpositioned text",
                    prompt_tokens=10, completion_tokens=2)
    with path.open("rb") as source:
        raw = source.read(engine.MAX_REPLY + 1)
    check(len(raw) <= engine.MAX_REPLY, "Replay too large")
    return validate_replay(engine.parse(raw))


def validate_replay(item):
    check(item.keys() == {"model", "revision", "image_sha256", "text", "prompt_tokens", "completion_tokens"},
          "Unexpected replay fields")
    check(item["image_sha256"] == IMAGE, "Replay belongs to another image")
    check(isinstance(item["model"], str) and item["model"] in REVISIONS
          and item["revision"] == REVISIONS[item["model"]], "Unexpected model revision")
    check(isinstance(item["text"], str) and type(item["prompt_tokens"]) is int and item["prompt_tokens"] > 0
          and type(item["completion_tokens"]) is int and 0 <= item["completion_tokens"] <= 256,
          "Expected unmodified OCR text and token counts")
    item["text"].encode("utf-8")
    return item


def identities(root, settings):
    import jwt
    from cryptography.hazmat.primitives.asymmetric import ec
    from gateway.comptech import signin

    check(not signin.settings_problems(settings, lambda _: "network disabled"), "Reader example policy rejected")
    headers = {}
    for entry in settings["issuers"]:
        key = ec.generate_private_key(ec.SECP256R1())
        public = jwt.algorithms.ECAlgorithm.to_jwk(key.public_key(), as_dict=True)
        path = root / (entry["label"] + ".jwks")
        path.write_text(json.dumps({"keys": [dict(public, kid="lab", alg="ES256")]}))
        entry["jwks_file"] = str(path)
        app, = entry["applications"]
        caller = entry["label"] + "/" + app
        now = int(time.time())
        claims = dict(entry["required_claims"], iss=entry["issuer"], aud=entry["audience"],
                      azp=app, iat=now, exp=now + 120)

        def signed(values, signer):
            return "Bearer " + jwt.encode(values, signer, algorithm="ES256", headers={"kid": "lab"})

        headers[caller] = signed(claims, key)
        if caller == NORTH:
            headers["unregistered"] = signed(dict(claims, azp="unknown"), key)
            headers["expired"] = signed(dict(claims, iat=now - 240, exp=now - 120), key)
            headers["wrong-key"] = signed(claims, ec.generate_private_key(ec.SECP256R1()))
    auth = signin.SignIn(signin.build_issuers(settings), secrets.token_hex(32))
    return auth, headers


def call_key(record):
    return record["start_up_id"], record["platform"], record["call"]


class Keeper:
    """A separate in-memory record destination for each platform."""

    def __init__(self):
        self.online = True
        self.entries = []

    async def write(self, entries):
        from gateway.comptech.records import KeeperError

        if not self.online:
            raise KeeperError("synthetic keeper outage")
        for entry in entries:
            if entry["phase"] == "write_ahead":
                link = pending.get()
                check(link["caller"] == entry["caller"], "Write-ahead caller mismatch")
                link["key"] = call_key(entry)
            self.entries.append(entry)


def usage(item):
    prompt, completion = item["prompt_tokens"], item["completion_tokens"]
    return dict(prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion)


class Drill:
    def __init__(self, root, replay):
        from gateway.comptech import limits, model_rules, records, request_filter, signin
        from reader import engine, png

        settings = signin.load_settings_file(root / "config/gateway-signin.dev.example.yaml")
        self.auth, self.headers = identities(root, settings)
        self.request = engine.parse((root / "tests/fixtures/request.json").read_bytes())
        self.page = (root / "tests/fixtures/gateway.json").read_text()
        image = self.request["image_base64"]
        self.size = png.validate(image)
        check(hashlib.sha256(base64.b64decode(image, validate=True)).hexdigest() == IMAGE, "Fixture changed")
        self.candidate = replay_file(replay)
        self.route = "scripted"
        self.refusals = {}
        self.calls = []
        self.links = []
        self.barrier = None
        self.limiter = limits.Limiter(self.auth.limits_for)
        start = records.new_start_up_id()
        self.platforms = {
            issuer.label: records.PlatformRecords(issuer.label, Keeper(), secrets.token_bytes(32),
                                                   issuer.record["key_id"], issuer.keep_text,
                                                   issuer.record["on_keeper_failure"] == "refuse", start)
            for issuer in self.auth.issuers.values()
        }
        self.ledger = records.Ledger(self.platforms)
        self.filter = request_filter.RequestFilter(
            self.backend, signin=self.auth, rules=model_rules.ModelRules(settings),
            limiter=self.limiter, ledger=self.ledger, max_body_bytes=16_384)
        self.filter.ready = True

    async def backend(self, scope, receive, send):
        """Pass the replay engine’s usage report to the gateway limiter and ledger."""
        from gateway.comptech.signin_hook import RESERVATION_SCOPE_KEY, identity_from_scope
        from reader import engine
        from starlette.requests import Request
        from starlette.responses import JSONResponse

        request = Request(scope, receive)
        caller = identity_from_scope(scope).name
        reservation = scope["state"][RESERVATION_SCOPE_KEY]
        body = await request.json()
        check("authorization" not in request.headers, "Bearer token reached the backend")
        check(body == dict(LOOKUP, max_tokens=self.auth.default_max_tokens_for(caller)), "Unexpected replay body")
        self.calls.append(caller)
        if self.barrier:
            await self.barrier.wait()
        item = (self.candidate if self.route == "candidate" else
                dict(model=engine.MODEL, revision="fake-1", text=self.page,
                     prompt_tokens=20 if caller == NORTH else 21, completion_tokens=12))
        failed = self.route == "offline"
        counts = {} if failed else usage(item)
        reply = ({"error": {"message": "scripted-private-error"}} if failed else
                 dict(id="engine-completion", model=item["model"], model_version=item["revision"], usage=counts,
                      choices=[dict(finish_reason="stop", message=dict(role="assistant", content=item["text"]))]))
        self.limiter.report(reservation, counts.get("total_tokens"))
        self.ledger.note_report(reservation, dict(
            counts, response=reply, status="failure" if failed else "success",
            model_group=body["model"], messages=body["messages"], metadata={"user_api_key_alias": caller}), None)
        response = JSONResponse(reply, status_code=503 if failed else 200, headers={"x-request-id": "engine-id"})
        await response(scope, receive, send)

    def payload(self, caller, call):
        from reader import engine

        identity = dict(zip(engine.IDENTITY, engine.CALLERS[LAB[caller]], strict=True))
        req = dict(self.request, **identity, call_id=call, correlation_id=LAB[caller] + "-group")
        engine.validate_request(req)
        return engine.parse(engine.payload(req, engine.COPY))

    async def post(self, client, caller, body):
        headers = {"Authorization": self.headers[caller]} if caller else {}
        return await client.post(PATH, json=body, headers=headers)

    async def read(self, client, caller, call, payload=None):
        from gateway.comptech.limits import estimate
        from reader import engine

        auth = self.headers[caller]
        verified = self.auth.check([auth.encode()]).name
        expected = self.payload(verified, call)
        if payload is not None and payload != expected:
            return "fixture_refused"
        metadata = expected["metadata"]
        link = dict(caller=verified, call_id=metadata["call_id"], correlation_id=metadata["correlation_id"])
        token = pending.set(link)
        try:
            response = await self.post(client, caller, LOOKUP)
        finally:
            pending.reset(token)
        if "key" in link:
            reserved, _ = estimate("chat", LOOKUP, len(response.request.content),
                                   self.auth.default_max_tokens_for(verified))
            link.update(status=response.status_code, reserved=reserved)
            self.links.append(link)
        if response.status_code != 200:
            check("scripted-private-error" not in response.text, "Backend error leaked")
            return response.status_code
        reply = engine.parse(response.content)
        check(reply["id"] == "engine-completion" and "x-request-id" not in response.headers,
              "Gateway trace contract changed")
        link.update(model=reply["model"], revision=reply["model_version"])
        if self.route == "candidate":
            check(reply["model"] == self.candidate["model"] and reply["model_version"] == self.candidate["revision"]
                  and reply["usage"] == usage(self.candidate)
                  and reply["choices"][0]["message"]["content"] == self.candidate["text"],
                  "Candidate attribution or content changed")
        try:
            result = engine.result(reply, self.size, engine.COPY)
        except (KeyError, TypeError, ValueError):
            return "invalid_reply"
        check(len(result["lines"]) == len(engine.parse(self.page)["lines"]), "Missing positioned lines")
        return "success"

    async def controls(self, client):
        native = self.payload(NORTH, "control")
        image_only = {k: v for k, v in native.items() if k != "metadata"}
        for case, who, body, status in [
            ("unsigned", None, native, 401),
            ("wrong_signature", "wrong-key", native, 401),
            ("expired", "expired", native, 401),
            ("unregistered", "unregistered", native, 403),
            ("signed", NORTH, native, 400),
            ("metadata_only", NORTH, dict(LOOKUP, metadata=native["metadata"]), 400),
            ("inline_png", NORTH, dict(image_only, model=LOOKUP["model"]), 400),
            ("unapproved_model", NORTH, dict(LOOKUP, model="scripted-ocr"), 403),
            ("token_limit", NORTH, dict(LOOKUP, max_tokens=90000), 429),
        ]:
            response = await self.post(client, who, body)
            self.refusals[case] = response.status_code
            check(response.status_code == status, f"Expected gateway refusal {status} for {case}")
        changed_page = self.payload(NORTH, "control")
        changed_page["messages"][0]["content"][1]["image_url"]["url"] = "https://fixture.invalid/test.png"
        for changed in (self.payload(SOUTH, "control"), self.payload(NORTH, "other-call"),
                        changed_page, dict(native, messages=LOOKUP["messages"])):
            check(await self.read(client, NORTH, "control", changed) == "fixture_refused", "Fixture substitution")
        platform = self.ledger.platform_of(NORTH)
        platform.keeper.online = False
        check(await self.read(client, NORTH, "outage") == 503 and platform.gate_closed(), "Keeper did not close gate")
        check(await self.read(client, NORTH, "retry") == 503 and not self.calls, "Refused call reached backend")
        self.route = "offline"
        check(await self.read(client, SOUTH, "south-1") == 502, "Engine failure was not contained")
        self.route = "scripted"
        platform.keeper.online = True
        await platform.drain(2)
        check(not platform.gate_closed(), "Keeper did not recover")

    async def exercise(self, client):
        await self.controls(client)
        self.barrier = asyncio.Barrier(2)
        results = await asyncio.gather(self.read(client, NORTH, "north-1"), self.read(client, SOUTH, "south-2"))
        self.barrier = None
        check(results == ["success", "success"], "Concurrent scripted evidence failed")
        self.route = "candidate"
        check(await self.read(client, NORTH, "north-2") == "invalid_reply", "Unexpected candidate acceptance")
        self.route = "scripted"
        check(await self.read(client, NORTH, "north-3") == "success", "Rollback failed")
        check(await self.read(client, NORTH, "north-4") == 429, "Fourth request exceeded quota")
        check(await self.read(client, SOUTH, "south-3") == "success", "Other caller affected by refusal")
        self.ledger.flush_folds(everything=True)
        for platform in self.platforms.values():
            await platform.drain(2)
        check(not self.ledger.open_calls(), "Unfinished call records")

    def check_charge(self, caller, total):
        from gateway.comptech.limits import LimitError

        # Probe the available minute budget without changing the final charge.
        remaining = self.auth.limits_for(caller).tokens_per_minute - total
        check(remaining > 0, "Replay exceeded the configured token budget")
        self.limiter.cancel(self.limiter.reserve(caller, remaining))
        try:
            self.limiter.reserve(caller, remaining + 1)
        except LimitError as error:
            check(error.limit == "tokens_per_minute", "Wrong limit applied")
        else:
            raise AssertionError("Missing token charge")

    def verify_records(self):
        records = []
        check(len(self.calls) == len(self.links) == len({link["key"] for link in self.links}) == 6,
              "Expected six distinct admitted calls and no fallback")
        for caller, lab in LAB.items():
            platform = self.ledger.platform_of(caller)
            entries = platform.keeper.entries
            check(not platform.waiting() and not platform.keep_text, "Unexpected record retention")
            check(all(row["caller"] == caller and row["platform"] == platform.label for row in entries),
                  "Cross-platform records")
            records.extend(entries)
            links = [item for item in self.links if item["caller"] == caller]
            name = "north" if caller == NORTH else "south"
            check([item["call_id"] for item in links] == [f"{name}-{i}" for i in range(1, 4)], "Missing reader trace")
            total = 0
            for link in links:
                check(link["correlation_id"] == lab + "-group", "Cross-platform trace")
                rows = [row for row in entries if "call" in row and call_key(row) == link["key"]]
                check([row["phase"] for row in rows] == ["write_ahead", "final"], "Broken record pair")
                start, final = rows
                check(start["prompt_fingerprint"] == final["prompt_fingerprint"] and final["engine_prompt_matches"]
                      and final["engine_named_caller"] and final["status"] == link["status"]
                      and final["model"] == LOOKUP["model"] and final["model_kind"] == "own",
                      "Request attribution or status mismatch")
                if link["call_id"] == "south-1":
                    check(final["outcome"] == "model_failed" and final["engine_status"] == 503,
                          "Missing controlled failure")
                    total += link["reserved"]
                else:
                    tokens = (usage(self.candidate)["total_tokens"] if link["call_id"] == "north-2"
                              else 32 if caller == NORTH else 33)
                    check(final["outcome"] == "answered" and final["total_tokens"] == tokens,
                          "Wrong charge on an answered call")
                    total += tokens
            self.check_charge(caller, total)
        return json.dumps(records, ensure_ascii=False)

    def summary(self, logs):
        from reader import engine

        for private in [*(header.removeprefix("Bearer ") for header in self.headers.values()), IMAGE,
                        self.request["image_base64"][:32],
                        "Transcribe printed", "scripted-private-error", "prompt_text", "answer_text",
                        json.loads(self.page)["lines"][0]["text"]]:
            check(private not in logs, "Content or token found in logs or records")
        for ascii_only in (True, False):
            rendered = json.dumps(self.candidate["text"], ensure_ascii=ascii_only)
            if len(rendered) > 7:
                check(rendered[1:-1] not in logs, "OCR text found in logs or records")
        try:
            engine.parse(self.candidate["text"])
        except ValueError:
            pass
        else:
            raise AssertionError("Expected a plain OCR string, reassess the candidate evidence")
        return {"reader": READER, "gateway": GATEWAY, "fixture_sha256": IMAGE,
                "gateway_refusals": self.refusals, "cc_by_sa_lock_accepted": False,
                "concurrent_scripted": 2, "pairs": len(self.links), "candidate": self.candidate["model"],
                "revision": self.candidate["revision"], "candidate_tokens": usage(self.candidate),
                "candidate_reader": "invalid_reply", "candidate_page_json": False,
                "engine_outage": 502, "keeper_outage": 503, "quota": 429, "scripted_rollback": True}


async def run(root, replay):
    import httpx

    checker = runpy.run_path(str(root / "model-server/fetch_weights.py"))
    baseline = checker["read_lock"](root / "model-server/weights.lock")
    check(checker["lock_problems"](dict(baseline, licence="cc-by-sa-4.0")), "Review changed gateway licence policy")
    lab = Drill(root, replay)
    logs = io.StringIO()
    with contextlib.redirect_stderr(logs), contextlib.redirect_stdout(logs):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=lab.filter), trust_env=False,
                                     base_url="http://fixture.invalid") as client:
            async with asyncio.timeout(10):
                await lab.exercise(client)
        records = lab.verify_records()
    return lab.summary(logs.getvalue() + records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", type=Path, default=Path.home() / "comptech-document-reader")
    parser.add_argument("--gateway", type=Path, default=Path.home() / "comptech-ai-gateway")
    parser.add_argument("--ocr-replay", type=Path, help="Local JSON for the one pinned invented page")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        export(args.reader, READER, root, "reader", "tests/fixtures/request.json", "tests/fixtures/gateway.json",
               "config/gateway-signin.dev.example.yaml")
        export(args.gateway, GATEWAY, root, "gateway/comptech", "model-server/fetch_weights.py",
               "model-server/weights.lock")
        (root / "gateway/__init__.py").touch()
        sys.path.insert(0, directory)
        attempts = []

        def deny_network(event, args):
            if event in {"socket.connect", "socket.bind", "socket.getaddrinfo", "socket.sendto"}:
                attempts.append(event)
                raise RuntimeError("Network disabled for this drill")

        sys.addaudithook(deny_network)
        summary = asyncio.run(run(root, args.ocr_replay))
        check(not attempts, "Network attempt made")
        print(json.dumps(dict(summary, network_attempts=len(attempts)), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
