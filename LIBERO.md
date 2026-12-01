# Closed-loop LIBERO episodes

This page runs the whole-episode experiments of Section 4: LIBERO episodes with OpenVLA-OFT and π0.5 at a given number
of cosine rows *k*, and the conversion of finished runs into the shard records under `results/` that `make reproduce`
reads. Everything else in the repository runs on a CPU.

## Requirements

- Linux with an NVIDIA GPU and a driver that supports CUDA 12.6, plus `conda` and `git` on `PATH`.
- The recorded episodes ran on NVIDIA H200 GPUs, and the 120 episodes of Table 2 on NVIDIA H100 80 GB GPUs.

The runners execute inside the upstream runtimes (Python 3.10, NumPy below 2). They import the codec from this checkout
and need no installation of the package.

## Pinned revisions

These are the revisions of Table 3 of the paper.

| Component | Revision |
|---|---|
| [OpenVLA-OFT](https://github.com/moojink/openvla-oft) LIBERO runner | `e4287e94541f459edc4feabc4e181f537cd569a8` |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | `8f1084e3132a39270c3a13ebe37270a43ece2a01` |
| [Spatial checkpoint](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-spatial) | `6d0231af0e48c5985f1ff86908f4674b84bc049b` |
| [Goal checkpoint](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-goal) | `c2d0f9fbbd82674683b397ff923168a12f6a307b` |
| [LIBERO-10 checkpoint](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-10) | `95220f9a3421a7ff12d4218e73d09ade830fa9a3` |
| [Object checkpoint](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-object) | `4c89574e1c538b6c102f43f0526d60a9d3650148` |
| [openpi](https://github.com/Physical-Intelligence/openpi), serving π0.5 | `215abfb217dbac7d5f1273282331b9b1866c0479` with `gs://openpi-assets/checkpoints/pi05_libero` |

## OpenVLA-OFT

`scripts/setup_openvla_oft_runtime.sh` builds the runtime of the recorded runs under `ROOT`: both repositories at their
revisions, a Python 3.10 conda environment with OSMesa rendering (torch 2.9.0+cu126, the OpenVLA-OFT transformers fork,
tensorflow 2.15.0, robosuite 1.4.1, mujoco 3.3.4) and the four checkpoints at their revisions. The commands below run
Spatial task 0 with two rows on all 50 official initial states.

```sh
export ROOT=$PWD/runtime
bash scripts/setup_openvla_oft_runtime.sh
export LIBERO_CONFIG_PATH=$ROOT/libero-config MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa HF_HOME=$ROOT/hf \
  TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 LD_LIBRARY_PATH=$ROOT/env/lib:$LD_LIBRARY_PATH
$ROOT/env/bin/python scripts/run_openvla_oft_task.py \
  --oft-source $ROOT/src/openvla-oft --libero-source $ROOT/src/LIBERO \
  --checkpoint $ROOT/ckpt/spatial --checkpoint-revision 6d0231af0e48c5985f1ff86908f4674b84bc049b \
  --suite libero_spatial --task-id 0 --trials 50 --seed 7 --frequency-rows 2 --no-video \
  --local-log-dir runs/libero_spatial-task0-freq2 --run-note example --launcher-revision "$(git rev-parse HEAD)"
```

The runner applies `fpe.transmit` to every predicted chunk. The flags select the execution:

| Flag | Execution |
|---|---|
| none | Native execution of the policy's own chunk |
| `--frequency-rows 1\|2\|4\|8` | FPE with *k* rows; 8 is the quantized full code |
| `--frequency-rows 2 --preserve-quantized-gripper` | FPE with a ternary gripper channel (Appendix C.5) |
| `--quantization-scale S` | Rounding scale *s* of the codec, 10 by default; Table 2 uses 1, 10 and 100 |
| `--open-loop-steps 4` | Time truncation: execute the first four steps, then call the policy again |
| `--time-samples 1\|2\|4` | Waypoints sent as their own code and interpolated linearly |
| `--uniform-bits B` | Every step binned uniformly at *B* bits per action dimension over the checkpoint's [q01, q99] range |
| `--seed`, `--environment-seed` | Policy seed and LIBERO environment seed of the replicates |

`scripts/run_openvla_oft_jobs.sh` holds the job list of every recorded OpenVLA-OFT study and runs it from one queue,
one worker per GPU slot. For example, the seed-7 study of Table 1 on four GPUs:

```sh
SLOTS="0 1 2 3" bash scripts/run_openvla_oft_jobs.sh every-chunk
```

The other studies are `second-seed`, `goal-third-seed`, `every-chunk-extensions`, `equal-bit-codes`,
`libero10-coded-equal-bits`, `libero10-three-bit-binning`, `rate-success-curves`, `noise-scale` and `relational-panel`,
and the script lists their arms. A binning or waypoint arm runs initial states 0 to 9 first (label `-first10`), and the
study name with the suffix `-rest` runs states 10 to 49 of the arms that continue; `rate-success-curves-rest` reads them
from `EXTEND`. `relational-panel` samples Gaussian chunks at the scale `RELATIONAL_SIGMA`, 0.4 by default, which
`noise-scale` selects. Starting the same command again adds workers to the running queue, and each run writes
`$ROOT/runs/<study>/<suite>-task<id>-<arm>/`.

`scripts/wrap_openvla_oft_runs.py` turns finished run directories into shard records, one JSON file per suite, task and
arm, with each episode's outcome, policy calls and message bits:

```sh
uv run --frozen python scripts/wrap_openvla_oft_runs.py --run $ROOT/runs/every-chunk/libero_spatial-task0-freq2 \
  --shard-dir shards/every-chunk
```

`experiments/analyze_openvla_oft_official_scale.py` aggregates shard directories into the study records; the
`every-chunk`, `extensions` and `precision-prefix` targets of the `Makefile` give its arguments for each record.

## π0.5

`scripts/run_pi05_task.py` is the episode loop of openpi's `examples/libero/main.py` at the pinned revision, with
`fpe.transmit` applied to the five executed steps of every call (`--frequency-rows 2|4|5`, where 5 is the quantized
full code). It runs in the OpenVLA-OFT runtime above with `openpi-client` and LIBERO on the path, against a policy
server in an openpi checkout. `OPENPI_DATA_HOME` keeps the downloaded checkpoint where the job script below reads it.

```sh
export OPENPI_DATA_HOME=$PWD/runtime-pi05/openpi-data
git clone https://github.com/Physical-Intelligence/openpi.git runtime-pi05/src/openpi
git -C runtime-pi05/src/openpi checkout 215abfb217dbac7d5f1273282331b9b1866c0479
(cd runtime-pi05/src/openpi && GIT_LFS_SKIP_SMUDGE=1 uv sync)
(cd runtime-pi05/src/openpi && uv run scripts/serve_policy.py --port 8000 policy:checkpoint \
  --policy.config=pi05_libero --policy.dir=gs://openpi-assets/checkpoints/pi05_libero) &
PYTHONPATH=runtime-pi05/src/openpi/packages/openpi-client/src:$ROOT/src/LIBERO \
  $ROOT/env/bin/python scripts/run_pi05_task.py --suite libero_spatial --task-id 0 --port 8000 \
  --seed 7 --frequency-rows 2 --checkpoint gs://openpi-assets/checkpoints/pi05_libero \
  --openpi-source runtime-pi05/src/openpi --libero-source $ROOT/src/LIBERO \
  --launcher-revision "$(git rev-parse HEAD)" --output runs/pi05-libero_spatial-task0-freq2
```

`scripts/run_pi05_jobs.sh` runs a whole study (`pi05-every-chunk` at seed 7, `pi05-every-chunk-seed8` at seed 8) with a
fresh policy server per shard, so the four arms of one task draw the same sampling-key sequence call by call:

```sh
SLOTS="0 0 1 1" ROOT=$PWD/runtime-pi05 OFT=$PWD/runtime bash scripts/run_pi05_jobs.sh pi05-every-chunk
```

`experiments/analyze_pi05_every_chunk.py` compacts the finished runs into one shard record per suite, task and arm and
aggregates them; the `pi05` target of the `Makefile` reads the recorded shards the same way:

```sh
uv run --frozen python experiments/analyze_pi05_every_chunk.py --compact runtime-pi05/runs/pi05-every-chunk \
  --shard-dir shards/pi05-every-chunk --output pi05-every-chunk-v1.json
```
