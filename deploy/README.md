# Example Kubernetes manifests

These are **templates**. Replace the container image, namespace, storage class and model path for your cluster. They do not describe any particular site or registry.

- `bangla-ocr.yaml` — Deployment + Service for the scan service (vLLM + app). Create a Secret `bangla-ocr-auth` with `username` / `password` if you want HTTP basic auth; otherwise leave `AUTH_USER` empty.
- `ocr-eval-job.yaml` — batch Job that runs `scripts/gpu-job-entrypoint.sh` over a test-set volume.
- `llm-eval-job.yaml` — batch Job for `llm-eval/scripts/llm-entrypoint.sh`.

Use your own image pull credentials and model cache. Prefer downloading weights from Hugging Face (`MODEL_ID` / `HF_TOKEN` if the repo is gated) or from an archive URL you control (`MODEL_ARCHIVE_URL`, optional `MODEL_REGISTRY_USER` / `MODEL_REGISTRY_PASS`).
