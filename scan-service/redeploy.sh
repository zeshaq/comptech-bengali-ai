#!/usr/bin/env bash
# Rebuild the app ConfigMap from scan-service/app/ and restart the app container.
# Usage: NAMESPACE=bangla-ocr KUBECTL=kubectl ./scan-service/redeploy.sh
set -euo pipefail
export APP="$(cd "$(dirname "$0")/app" && pwd)"
export NS="${NAMESPACE:-bangla-ocr}"
KC="${KUBECTL:-kubectl}"
CTX=()
if [ -n "${KUBE_CONTEXT:-}" ]; then CTX=(--context "$KUBE_CONTEXT"); fi
python3 - <<'PY' > /tmp/bangla-ocr-app-cm.yaml
import os, pathlib, yaml
app = pathlib.Path(os.environ["APP"])
ns = os.environ["NS"]
files = ["app.py", "segment.py", "segment_v5.py", "index.html",
         "fetch-model.sh", "start-vllm.sh", "start-app.sh"]
data = {f: (app / f).read_text(encoding="utf-8") for f in files}
print(yaml.safe_dump({
    "apiVersion": "v1",
    "kind": "ConfigMap",
    "metadata": {"name": "bangla-ocr-app", "namespace": ns, "labels": {"app": "bangla-ocr"}},
    "data": data,
}, allow_unicode=True, sort_keys=False))
PY
"$KC" "${CTX[@]}" apply -f /tmp/bangla-ocr-app-cm.yaml
"$KC" "${CTX[@]}" -n "$NS" rollout restart deployment/bangla-ocr
