#!/usr/bin/env bash
# Run the task shards of one OpenVLA-OFT protocol from one queue, one worker per GPU slot.
# Usage: SLOTS="0 0 1 1" scripts/run_openvla_oft_jobs.sh <protocol> [revision]
# Protocols: every-chunk, second-seed, goal-third-seed, every-chunk-extensions, equal-bit-codes,
# libero10-coded-equal-bits, libero10-three-bit-binning, rate-success-curves, noise-scale and relational-panel.
# A binning or waypoint arm runs initial states 0-9 first (label -first10); the <protocol>-rest lists run the
# remaining states 10-49 of the arms that continue.
# The same command started again attaches more workers to the running queue.
# scripts/setup_openvla_oft_runtime.sh builds ROOT first; SRC is this repository, and <revision> (default: its HEAD)
# is recorded in every shard.
set -uo pipefail
ROOT=${ROOT:-$PWD/runtime}
SRC=${SRC:-$(cd "$(dirname "$0")/.." && pwd)}
PROTOCOL=$1
REVISION=${2:-$(git -C "$SRC" rev-parse HEAD)}
RUNS=$ROOT/runs/$PROTOCOL
read -r -a SLOTS <<<"${SLOTS:?set SLOTS to one GPU index per worker}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 LIBERO_CONFIG_PATH="$ROOT/libero-config" MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa HF_HOME="$ROOT/hf" LD_LIBRARY_PATH="$ROOT/env/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4 LP_NUM_THREADS=4 TF_CPP_MIN_LOG_LEVEL=2
# These caps hold a shard near 28 threads.
export TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
declare -A CHECKPOINT=([libero_spatial]=spatial [libero_goal]=goal [libero_10]=libero10
  [libero_object]=object)
declare -A REVISION_OF=([libero_spatial]=6d0231af0e48c5985f1ff86908f4674b84bc049b
  [libero_goal]=c2d0f9fbbd82674683b397ff923168a12f6a307b [libero_10]=95220f9a3421a7ff12d4218e73d09ade830fa9a3
  [libero_object]=4c89574e1c538b6c102f43f0526d60a9d3650148)
# Gaussian sampling scale of the relational panel: the smallest noise-scale value whose full-code success over
# 32 rollouts lies in [0.40, 0.80].
RELATIONAL_SIGMA=${RELATIONAL_SIGMA:-0.4}

emit_jobs() {
  local suite task rows
  case $PROTOCOL in
    every-chunk)
      # The seed-7 study: native execution, time truncation to the first four steps, the quantized full code
      # and its two- and four-row prefixes on Spatial, Goal and LIBERO-10; LIBERO-Object is in every-chunk-extensions.
      for suite in libero_spatial libero_goal libero_10; do for task in $(seq 0 9); do
        echo "$suite $task native"
        echo "$suite $task time4 --open-loop-steps 4"
        for rows in 8 2 4; do echo "$suite $task freq$rows --frequency-rows $rows"; done
      done; done ;;
    second-seed)
      for suite in libero_10 libero_spatial; do for rows in 8 2 4; do for task in $(seq 0 9); do
        echo "$suite $task freq$rows --seed 8 --environment-seed 8 --frequency-rows $rows"
      done; done; done ;;
    equal-bit-codes)
      for suite in libero_spatial libero_goal; do for task in $(seq 0 9); do
        echo "$suite $task freq8 --frequency-rows 8"
        echo "$suite $task freq2 --frequency-rows 2"
        echo "$suite $task time2 --time-samples 2"
        echo "$suite $task uniform2-first10 --uniform-bits 2 --trials 10"
      done; done ;;
    equal-bit-codes-rest)
      for suite in libero_spatial libero_goal; do for task in $(seq 0 9); do
        echo "$suite $task uniform2-rest --uniform-bits 2 --start-episode 10"
      done; done ;;
    every-chunk-extensions)
      # Longest shards first. LIBERO-10 pairs with the seed-8 shards of second-seed; Spatial and Goal
      # at seed 7 pair with equal-bit-codes; Goal at seed 8 is the second Goal seed.
      for task in $(seq 0 9); do
        echo "libero_10 $task freq1 --seed 8 --environment-seed 8 --frequency-rows 1"
        echo "libero_10 $task time4 --seed 8 --environment-seed 8 --time-samples 4"
        echo "libero_10 $task uniform4-first10 --seed 8 --environment-seed 8 --uniform-bits 4 --trials 10"
      done
      for rows in 8 2 4; do for task in $(seq 0 9); do
        echo "libero_goal $task seed8-freq$rows --seed 8 --environment-seed 8 --frequency-rows $rows"
      done; done
      for suite in libero_spatial libero_goal; do for task in $(seq 0 9); do
        echo "$suite $task freq1 --frequency-rows 1"
      done; done
      for task in $(seq 0 9); do
        echo "libero_object $task native"
        echo "libero_object $task freq8 --frequency-rows 8"
        echo "libero_object $task freq2 --frequency-rows 2"
        echo "libero_object $task freq4 --frequency-rows 4"
      done ;;
    every-chunk-extensions-rest)
      for task in $(seq 0 9); do
        echo "libero_10 $task uniform4-rest --seed 8 --environment-seed 8 --uniform-bits 4 --start-episode 10"
      done ;;
    libero10-coded-equal-bits)
      # 2-bit binning on LIBERO-10 at seed 8, paired with the seed-8 shards of second-seed.
      for task in $(seq 0 9); do
        echo "libero_10 $task uniform2-first10 --seed 8 --environment-seed 8 --uniform-bits 2 --trials 10"
      done ;;
    libero10-three-bit-binning)
      # 3-bit binning on LIBERO-10 at seed 8, between the failing 2-bit and the passing 4-bit arms.
      for task in $(seq 0 9); do
        echo "libero_10 $task uniform3-first10 --seed 8 --environment-seed 8 --uniform-bits 3 --trials 10"
      done ;;
    libero10-three-bit-binning-rest)
      for task in $(seq 0 9); do
        echo "libero_10 $task uniform3-rest --seed 8 --environment-seed 8 --uniform-bits 3 --start-episode 10"
      done ;;
    libero10-coded-equal-bits-rest)
      for task in $(seq 0 9); do
        echo "libero_10 $task uniform2-rest --seed 8 --environment-seed 8 --uniform-bits 2 --start-episode 10"
      done ;;
    goal-third-seed)
      # Goal at seed 9, the third Goal seed; pooled with the reported seed-7 run and seed 8.
      for rows in 8 2 4; do for task in $(seq 0 9); do
        echo "libero_goal $task seed9-freq$rows --seed 9 --environment-seed 9 --frequency-rows $rows"
      done; done ;;
    rate-success-curves)
      # Success against coefficient bits for cosine rows, waypoints and binning. LIBERO-10 at seed 8
      # pairs with second-seed and every-chunk-extensions; Spatial and Goal at seed 7 pair with
      # equal-bit-codes and every-chunk-extensions. New waypoint and binning arms start on initial
      # states 0-9.
      for task in $(seq 0 9); do
        echo "libero_10 $task time1-first10 --seed 8 --environment-seed 8 --time-samples 1 --trials 10"
        echo "libero_10 $task time2-first10 --seed 8 --environment-seed 8 --time-samples 2 --trials 10"
        echo "libero_10 $task uniform1-first10 --seed 8 --environment-seed 8 --uniform-bits 1 --trials 10"
        echo "libero_10 $task uniform8-first10 --seed 8 --environment-seed 8 --uniform-bits 8 --trials 10"
      done
      for suite in libero_spatial libero_goal; do for task in $(seq 0 9); do
        echo "$suite $task freq4 --frequency-rows 4"
        echo "$suite $task time4 --time-samples 4"
      done; done
      for suite in libero_spatial libero_goal; do for task in $(seq 0 9); do
        echo "$suite $task time1-first10 --time-samples 1 --trials 10"
        for bits in 1 3 4 8; do
          echo "$suite $task uniform$bits-first10 --uniform-bits $bits --trials 10"
        done
      done; done ;;
    rate-success-curves-rest)
      # EXTEND lists the arms whose states 0-9 came within 5 points of their cosine reference, as
      # "suite:label:flags" items separated by semicolons, e.g.
      # "libero_goal:uniform4:--uniform-bits 4;libero_10:time2:--seed 8 --environment-seed 8 --time-samples 2".
      IFS=';' read -r -a extend <<<"${EXTEND:?set EXTEND to the arms to extend}"
      for item in "${extend[@]}"; do
        IFS=: read -r suite label flags <<<"$item"
        for task in $(seq 0 9); do echo "$suite $task $label-rest $flags --start-episode 10"; done
      done ;;
    noise-scale)
      # Goal tasks 0 and 1 at initial state 1, outside the panel; candidate 0's full code at each sampling scale.
      for sigma in 0.1 0.25 0.3 0.35 0.4 0.45 0.5; do for task in 0 1; do
        echo "libero_goal $task init1-sigma$sigma-c0-freq8 --repeat-initial-state 1 --sampling-noise $sigma --decision-candidate 0 --frequency-rows 8 --trials 16 --seed 7"
      done; done ;;
    relational-panel)
      # Goal tasks 0-9 at initial state 0. Seeds 0-63 run for every state before seeds 64-127, and two seeds
      # of option 0 rerun as controls.
      for pass in 1 2; do
        for task in $(seq 0 9); do for candidate in 0 1 2 3; do for rows in 2 8; do
          range="--trials 64"; [ "$pass" = 2 ] && range="--start-episode 64 --trials 128"
          echo "libero_goal $task init0-c$candidate-freq$rows-p$pass --repeat-initial-state 0 --sampling-noise $RELATIONAL_SIGMA --decision-candidate $candidate --frequency-rows $rows $range --seed 7"
        done; done; done
        if [ "$pass" = 1 ]; then for task in $(seq 0 9); do
          echo "libero_goal $task init0-c0-freq2-control --repeat-initial-state 0 --sampling-noise $RELATIONAL_SIGMA --decision-candidate 0 --frequency-rows 2 --trials 2 --seed 7"
        done; fi
      done ;;
    *) echo "unknown protocol $PROTOCOL" >&2; exit 2 ;;
  esac
}

next_job() {
  # One lock serializes the queue cursor across workers.
  flock "$RUNS/queue.lock" bash -c 'n=$(cat "$1"); line=$(sed -n "$((n + 1))p" "$2"); [ -n "$line" ] && echo $((n + 1)) > "$1"; echo "$line"' _ "$RUNS/next" "$RUNS/jobs.txt"
}

worker() {
  local gpu=$1 line suite task label out
  while line=$(next_job) && [ -n "$line" ]; do
    read -r suite task label flags <<<"$line"
    out="$RUNS/$suite-task$task-$label"
    if [ -f "$out.exit" ] && [ "$(cut -d' ' -f1 "$out.exit")" = 0 ]; then continue; fi
    rm -rf "$out"
    local start; start=$(date -u +%FT%TZ)
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES=$gpu timeout 10h "$ROOT/env/bin/python" "$SRC/scripts/run_openvla_oft_task.py" \
      --oft-source "$ROOT/src/openvla-oft" --libero-source "$ROOT/src/LIBERO" \
      --checkpoint "$ROOT/ckpt/${CHECKPOINT[$suite]}" --checkpoint-revision "${REVISION_OF[$suite]}" \
      --suite "$suite" --task-id "$task" --trials 50 $flags --local-log-dir "$out" \
      --run-note "$PROTOCOL-$label" --launcher-revision "$REVISION" --no-video > "$out.log" 2>&1
    echo "$? $start $(date -u +%FT%TZ) gpu$gpu" > "$out.exit"
  done
}

mkdir -p "$RUNS"
# A second launch adds workers to the same queue; after a restart, reset "next" to 0 so the
# workers rerun every job without a zero exit record.
if [ ! -f "$RUNS/jobs.txt" ]; then
  emit_jobs > "$RUNS/jobs.txt"
  echo 0 > "$RUNS/next"
fi
for gpu in "${SLOTS[@]}"; do
  worker "$gpu" &
  sleep 20
done
wait
echo ALL-DONE
