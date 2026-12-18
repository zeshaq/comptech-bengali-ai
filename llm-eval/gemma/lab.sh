#!/usr/bin/env bash
# Run from a clean source archive, with all paths and GPUs explicitly assigned.
set -euo pipefail
umask 077
: "${LOCK_DIR:?}" "${RUN_ROOT:?}" "${MODEL_DIR:?}" "${MANIFEST:?}" "${GPU_UUIDS:?}" "${COMMIT:?}"
checkpoint=${1:?base or bangla}
engine=${2:?transformers or vllm}
batch=${3:?batch size}
shift 3
[[ $checkpoint == base || $checkpoint == bangla ]]
[[ $batch =~ ^(1|2|4|8|16)$ && $COMMIT =~ ^[0-9a-f]{40}$ ]]
[[ $GPU_UUIDS =~ ^GPU-[0-9a-f-]{36}(,GPU-[0-9a-f-]{36})?$ ]]
[[ -d $MODEL_DIR && -f $MANIFEST && -d $LOCK_DIR && -d $RUN_ROOT ]]
src=$(cd "$(dirname "$0")/../.." && pwd)
extra=()
case $engine in
  transformers)
    : "${DEPS:?path to the lab deps directory with env/bin/python}"
    image=pytorch/pytorch@sha256:417bd75df6365104c283ea4c1651fb3530d9eb5a4c2fafa51943cff2a94e6385
    python=/deps/env/bin/python
    extra=(-v "$DEPS:/deps:ro")
    ;;
  vllm)
    image=vllm/vllm-openai@sha256:2bc6605febd23ee04e059289f098f85346c403fb43c674df16279ed1aeb7d9ff
    python=python3
    # Triton dynamically loads its own compiled kernels. Keep executable
    # scratch space ephemeral and isolated from the read-only model and code.
    extra=(-e VLLM_WORKER_MULTIPROC_METHOD=spawn -e VLLM_HOST_IP=127.0.0.1
           -e GLOO_SOCKET_IFNAME=lo -e NCCL_SOCKET_IFNAME=lo
           --tmpfs /jit:rw,exec,nosuid,nodev,size=2g,mode=1777 -e TRITON_CACHE_DIR=/jit/triton
           -e TORCHINDUCTOR_CACHE_DIR=/jit/inductor -e TORCH_EXTENSIONS_DIR=/jit/extensions)
    ;;
  *) exit 2 ;;
esac
IFS=, read -r -a cards <<< "$GPU_UUIDS"
for card in "${cards[@]}"; do
    exec {fd}>>"$LOCK_DIR/$card.lock"
    flock -n "$fd" || { echo "GPU reserved" >&2; exit 1; }
    jobs=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)
    [[ -z $jobs ]] || { echo "GPU busy" >&2; exit 1; }
done
out=$(mktemp -d "$RUN_ROOT/$checkpoint-$engine-b$batch-XXXXXXXX")
echo "Run directory $out"
printf '%s\n' "$image" > "$out/image"
nvidia-smi -i "$GPU_UUIDS" --query-gpu=uuid,name,driver_version,memory.total,memory.free --format=csv > "$out/inventory.csv"
nvidia-smi -i "$GPU_UUIDS" --query-gpu=timestamp,uuid,memory.used,utilization.gpu,power.draw \
    --format=csv,noheader,nounits -lms 200 > "$out/gpu.csv" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true' EXIT
sudo -n docker run --rm --pull never --read-only --network none --cap-drop ALL \
    --security-opt=no-new-privileges --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,nosuid,size=4g \
    --shm-size 2g --gpus "\"device=$GPU_UUIDS\"" -e HOME=/tmp -e USER="$(id -un)" \
    -e HF_HUB_OFFLINE=1 -e HF_HUB_DISABLE_PROGRESS_BARS=1 -e VLLM_NO_USAGE_STATS=1 \
    -e DO_NOT_TRACK=1 -e OMP_NUM_THREADS=4 -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$src/llm-eval/gemma:/src/llm-eval/gemma:ro" \
    -v "$src/gemma-ft/scripts/probe_prompts.json:/src/gemma-ft/scripts/probe_prompts.json:ro" \
    -v "$MODEL_DIR:/model:ro" -v "$MANIFEST:/manifest.json:ro" -v "$out:/out" \
    "${extra[@]}" --entrypoint "$python" "$image" -u /src/llm-eval/gemma/run.py \
    --checkpoint "$checkpoint" --engine "$engine" --batch-size "$batch" \
    --commit "$COMMIT" --snapshot /model --manifest /manifest.json --output /out/run \
    --splits "$@" 2>&1 | tee "$out/log"
