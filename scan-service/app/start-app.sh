#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=/app:/models/pylib
cd /app && exec python3 -m uvicorn app:app --host 0.0.0.0 --port 8080 --workers 1 --timeout-keep-alive 300
