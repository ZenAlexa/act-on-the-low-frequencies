#!/usr/bin/env bash
# Run the task shards of the pi0.5 every-chunk protocol from one queue, one worker per GPU slot.
# Usage: SLOTS="0 0 1 1" scripts/run_pi05_jobs.sh <protocol> [revision]
# Protocols: pi05-every-chunk (seed 7) and pi05-every-chunk-seed8, its replicate at seed 8.
# Each shard starts its own openpi policy server, so the policy's sampling key restarts at every shard and
# the arms of one task draw the same noise sequence call by call. The same command started again attaches
# more workers to the running queue. ROOT holds openpi at its pinned revision, its .venv and the
# pi05_libero checkpoint; the LIBERO client runs in the OpenVLA-OFT runtime under OFT.
# A server sizes its XLA thread pools by the CPUs it may use; pinned to three cores it holds about 160 threads.
set -uo pipefail
ROOT=${ROOT:-$PWD/runtime-pi05}
OFT=${OFT:-$PWD/runtime}
SRC=${SRC:-$(cd "$(dirname "$0")/.." && pwd)}
PROTOCOL=$1
REVISION=${2:-$(git -C "$SRC" rev-parse HEAD)}
RUNS=$ROOT/runs/$PROTOCOL
CKPT=$ROOT/openpi-data/openpi-assets/checkpoints/pi05_libero
read -r -a SLOTS <<<"${SLOTS:?set SLOTS to one GPU index per worker}"
SEED=7; [ "$PROTOCOL" = pi05-every-chunk-seed8 ] && SEED=8
export OPENPI_DATA_HOME=$ROOT/openpi-data XLA_PYTHON_CLIENT_MEM_FRACTION=${FRAC:-0.07}
# Later servers reuse the compiled program of the first; the cache changes compile time only.
export JAX_COMPILATION_CACHE_DIR=$ROOT/jax-cache
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 LIBERO_CONFIG_PATH=$OFT/libero-config MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

emit_jobs() {
  local suite task arm
  case $PROTOCOL in
    pi05-every-chunk|pi05-every-chunk-seed8)
      # Longest suites first; the four arms of one task run back to back.
      for suite in libero_10 libero_goal libero_object libero_spatial; do for task in $(seq 0 9); do
        for arm in native freq5 freq2 freq4; do echo "$suite $task $arm"; done
      done; done ;;
    *) echo "unknown protocol $PROTOCOL" >&2; exit 2 ;;
  esac
}

next_job() {
  flock "$RUNS/queue.lock" bash -c 'n=$(cat "$1"); line=$(sed -n "$((n + 1))p" "$2"); [ -n "$line" ] && echo $((n + 1)) > "$1"; echo "$line"' _ "$RUNS/next" "$RUNS/jobs.txt"
}

worker() {
  local gpu=$1 port=$2 cpus=$3 line suite task arm out flags server
  while line=$(next_job) && [ -n "$line" ]; do
    read -r suite task arm <<<"$line"
    out="$RUNS/$suite-task$task-$arm"
    if [ -f "$out.exit" ] && [ "$(cut -d' ' -f1 "$out.exit")" = 0 ]; then continue; fi
    rm -rf "$out"
    flags=""; [ "$arm" != native ] && flags="--frequency-rows ${arm#freq}"
    local start; start=$(date -u +%FT%TZ)
    (cd "$ROOT/src/openpi" && CUDA_VISIBLE_DEVICES=$gpu exec taskset -c "$cpus" .venv/bin/python scripts/serve_policy.py \
      --port "$port" policy:checkpoint --policy.config=pi05_libero --policy.dir="$CKPT") > "$out.server.log" 2>&1 &
    server=$!
    # shellcheck disable=SC2086
    PYTHONPATH=$ROOT/src/openpi/packages/openpi-client/src:$OFT/src/LIBERO timeout 6h \
      "$OFT/env/bin/python" "$SRC/scripts/run_pi05_task.py" --suite "$suite" --task-id "$task" \
      --port "$port" --seed "$SEED" $flags --checkpoint gs://openpi-assets/checkpoints/pi05_libero \
      --openpi-source "$ROOT/src/openpi" --libero-source "$OFT/src/LIBERO" --launcher-revision "$REVISION" \
      --output "$out" > "$out.log" 2>&1
    echo "$? $start $(date -u +%FT%TZ) gpu$gpu" > "$out.exit"
    kill "$server" 2>/dev/null; wait "$server" 2>/dev/null
  done
}

mkdir -p "$RUNS"
if [ ! -f "$RUNS/jobs.txt" ]; then
  emit_jobs > "$RUNS/jobs.txt"
  echo 0 > "$RUNS/next"
fi
# Ports stay distinct across attaches: each launch takes the next block of 100.
BASE=$(flock "$RUNS/queue.lock" bash -c 'b=$(cat "$1" 2>/dev/null || echo 8400); echo $((b + 100)) > "$1"; echo "$b"' _ "$RUNS/port-base")
index=0
for gpu in "${SLOTS[@]}"; do
  first=$(((3 * (BASE + index)) % 189))
  worker "$gpu" $((BASE + index)) "$first-$((first + 2))" &
  index=$((index + 1))
  sleep 5
done
wait
echo ALL-DONE
