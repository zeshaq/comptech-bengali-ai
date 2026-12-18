#!/usr/bin/env bash
# Compare schema-constrained receipt choices offline. No service listener.
set -euo pipefail
umask 077
: "${LOCK_DIR:?}" "${RUN_ROOT:?}" "${MODEL_DIR:?}" "${MANIFEST:?}" "${GPU_UUIDS:?}" "${PROMPTS:?}"
checkpoint=${1:?base or bangla}
pin=${2:?prompt digest}
[[ $checkpoint == base || $checkpoint == bangla ]]
[[ $GPU_UUIDS =~ ^GPU-[0-9a-f-]{36},GPU-[0-9a-f-]{36}$ && $pin =~ ^[a-f0-9]{64}$ ]]
[[ -d $MODEL_DIR && -f $MANIFEST && -d $LOCK_DIR && -d $RUN_ROOT && -f $PROMPTS ]]
test "$(sha256sum "$PROMPTS" | cut -c1-64)" = "$pin"
src=$(cd "$(dirname "$0")" && pwd)
image=vllm/vllm-openai@sha256:2bc6605febd23ee04e059289f098f85346c403fb43c674df16279ed1aeb7d9ff
IFS=, read -r -a cards <<< "$GPU_UUIDS"
[[ ${cards[0]} != "${cards[1]}" ]]
for card in "${cards[@]}"; do
    exec {fd}>>"$LOCK_DIR/$card.lock"
    flock -n "$fd" || { echo "GPU reserved" >&2; exit 1; }
    jobs=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)
    [[ -z $jobs ]] || { echo "GPU busy" >&2; exit 1; }
    test "$(nvidia-smi -i "$card" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 43000
done
out=$RUN_ROOT/$checkpoint
mkdir "$out"
printf '%s\n' "$image" > "$out/image"
nvidia-smi -i "$GPU_UUIDS" --query-gpu=uuid,name,driver_version,memory.total,memory.free --format=csv > "$out/inventory.csv"
nvidia-smi -i "$GPU_UUIDS" --query-gpu=timestamp,uuid,memory.used,memory.free,utilization.gpu,power.draw \
    --format=csv,noheader,nounits -lms 200 > "$out/gpu.csv" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true' EXIT
inputs=()
for file in role71_run.py role71_input.py line_guard_run.py line_roles_run.py line_roles_b_prompt.py receipt_run.py inference.py cases.py snapshot.py; do
    [[ -f $src/$file && ! -L $src/$file ]]
    inputs+=(-v "$src/$file:/src/$file:ro")
done
sudo -n docker run --rm --pull never --read-only --network none --cap-drop ALL \
    --security-opt=no-new-privileges --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,nosuid,size=4g \
    --shm-size 2g --gpus "\"device=$GPU_UUIDS\"" -e HOME=/tmp -e USER="$(id -un)" \
    -e HF_HUB_OFFLINE=1 -e HF_HUB_DISABLE_PROGRESS_BARS=1 -e VLLM_NO_USAGE_STATS=1 \
    -e DO_NOT_TRACK=1 -e OMP_NUM_THREADS=4 -e PYTHONDONTWRITEBYTECODE=1 \
    -e VLLM_WORKER_MULTIPROC_METHOD=spawn -e VLLM_HOST_IP=127.0.0.1 \
    -e GLOO_SOCKET_IFNAME=lo -e NCCL_SOCKET_IFNAME=lo \
    --tmpfs /jit:rw,exec,nosuid,nodev,size=2g,mode=1777 -e TRITON_CACHE_DIR=/jit/triton \
    -e TORCHINDUCTOR_CACHE_DIR=/jit/inductor -e TORCH_EXTENSIONS_DIR=/jit/extensions \
    -v "$PROMPTS:/prompts.jsonl:ro" "${inputs[@]}" \
    -v "$MODEL_DIR:/model:ro" -v "$MANIFEST:/manifest.json:ro" -v "$out:/out" \
    --entrypoint python3 "$image" -B -u /src/role71_run.py --mode generate --checkpoint "$checkpoint" \
    --prompts /prompts.jsonl --expected "$pin" --snapshot /model --manifest /manifest.json \
    --output /out/run >"$out/log" 2>&1
echo "Completed $checkpoint"
