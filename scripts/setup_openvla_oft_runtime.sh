#!/usr/bin/env bash
# Build the OpenVLA-OFT LIBERO runtime of the recorded runs under ROOT: OpenVLA-OFT and LIBERO at their pinned revisions,
# a Python 3.10 conda environment with OSMesa rendering, and the four released LIBERO checkpoints. Every cache stays under
# ROOT. Requires conda and git on PATH and a CUDA 12.6 capable driver. The job launchers read the same ROOT.
set -euo pipefail
ROOT=${ROOT:-$PWD/runtime}
mkdir -p "$ROOT/src" "$ROOT/ckpt" "$ROOT/hf" "$ROOT/libero-config"
export HF_HOME="$ROOT/hf" PIP_CACHE_DIR="$ROOT/pip-cache" CONDA_PKGS_DIRS="$ROOT/conda-pkgs"
cd "$ROOT/src"
[ -d openvla-oft ] || git clone -q https://github.com/moojink/openvla-oft.git
git -C openvla-oft checkout -q e4287e94541f459edc4feabc4e181f537cd569a8
[ -d LIBERO ] || git clone -q https://github.com/Lifelong-Robot-Learning/LIBERO.git
git -C LIBERO checkout -q 8f1084e3132a39270c3a13ebe37270a43ece2a01
[ -x "$ROOT/env/bin/python" ] || conda create -q -y -p "$ROOT/env" -c conda-forge --override-channels python=3.10 pip "mesalib=23.2.1"
ls "$ROOT/env/lib" | grep -i osmesa
PY="$ROOT/env/bin/python"
$PY -m pip install -q torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu126
$PY -m pip install -q "transformers @ git+https://github.com/moojink/transformers-openvla-oft.git" tokenizers==0.19.1 \
  accelerate draccus==0.8.0 einops huggingface_hub json-numpy jsonlines peft==0.11.1 rich sentencepiece==0.1.99 timm==0.9.10 \
  tensorflow==2.15.0 tensorflow_datasets==4.9.3 tensorflow-metadata==1.16.1 protobuf==3.20.3 \
  "dlimp @ git+https://github.com/moojink/dlimp_openvla" diffusers==0.30.3 "imageio[ffmpeg]" \
  robosuite==1.4.1 mujoco==3.3.4 bddl easydict cloudpickle gym==0.25.2 "numpy<2" opencv-python-headless PyOpenGL matplotlib
$PY -m pip install -q --no-deps tensorflow-graphics==2021.12.3
$PY -m pip install -q --no-deps -e "$ROOT/src/LIBERO"
cat > "$ROOT/libero-config/config.yaml" <<YAML
benchmark_root: $ROOT/src/LIBERO/libero/libero
bddl_files: $ROOT/src/LIBERO/libero/libero/bddl_files
init_states: $ROOT/src/LIBERO/libero/libero/init_files
datasets: $ROOT/src/LIBERO/libero/datasets
assets: $ROOT/src/LIBERO/libero/libero/assets
YAML
for pair in libero10:libero-10:95220f9a3421a7ff12d4218e73d09ade830fa9a3 spatial:libero-spatial:6d0231af0e48c5985f1ff86908f4674b84bc049b \
            goal:libero-goal:c2d0f9fbbd82674683b397ff923168a12f6a307b object:libero-object:4c89574e1c538b6c102f43f0526d60a9d3650148; do
  IFS=: read -r name repo revision <<<"$pair"
  [ -f "$ROOT/ckpt/$name/config.json" ] || "$ROOT/env/bin/huggingface-cli" download "moojink/openvla-7b-oft-finetuned-$repo" \
    --revision "$revision" --local-dir "$ROOT/ckpt/$name" >/dev/null
done
$PY - <<'PY'
import importlib.metadata as m, json, torch, transformers, tensorflow
print(json.dumps({"torch": torch.__version__, "transformers": transformers.__version__, "tensorflow": tensorflow.__version__,
                  "robosuite": m.version("robosuite"), "mujoco": m.version("mujoco"), "cuda": torch.cuda.is_available()}))
PY
echo SETUP-DONE
