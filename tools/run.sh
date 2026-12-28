#!/bin/bash
# Train one case on one GPU with LeanRetarget, then write its results and its video.
#
#   LEAN_RETARGET=../lean-retarget GPU=0 tools/run.sh cases/<case> [LeanRetarget settings]
#
# BLENDER, the executable of Blender 4.5, gives the ray traced video of the gallery instead of a quick one.
# ROBOT is a directory of robots/ (default vw_free_sharpa_wave), OUT the output directory (default runs/<case>/<robot>).
set -euo pipefail
gallery=$(cd "$(dirname "$0")/.." && pwd); case_dir=$(cd "$1" && pwd); shift; name=$(basename "$case_dir")
lean=$(cd "${LEAN_RETARGET:-$gallery/../lean-retarget}" && pwd); robot=${ROBOT:-vw_free_sharpa_wave}; gpu=${GPU:-0}
out=${OUT:-$gallery/runs/$name/$robot}; mkdir -p "$out"; out=$(cd "$out" && pwd)
export MUJOCO_GL=${MUJOCO_GL:-egl} PYTHONUNBUFFERED=1 PATH=$lean/.venv/bin:$PATH; unset CUDA_VISIBLE_DEVICES

# A task is the demonstration, the robot and the scene that joins them.
task=$out/task
if [ ! -f "$task/task.json" ]; then
  mkdir -p "$task"; cp -r "$case_dir/demo" "$task/demo"; cp -r "$gallery/robots/$robot" "$task/robot"
  cp "$case_dir/tasks/$robot"/* "$task/"
fi

cd "$lean"
# Training needs CUDA MPS. A service that already runs on this GPU is used.
if ! uni-cumps status | grep -q "state=live.*$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)"; then
  uni-cumps start --gpus "$gpu" --name "gallery-$gpu"; trap 'uni-cumps stop --name "gallery-$gpu" > /dev/null' EXIT
fi
export CUDA_VISIBLE_DEVICES=$gpu
leanretarget run --task "$task" --run-dir "$out/train" robot="$robot" "$@" 2>&1 | tee "$out/train.log"
python "$gallery/tools/results.py" "$out/train" | tee "$out/results.json"

python "$gallery/tools/rollout.py" "$out/train" "$out/rollout.npz" 2>&1 | tee "$out/rollout.log"
camera=$(sed -n 's/^camera: *//p' "$case_dir/case.yaml")
python "$gallery/tools/render.py" "$out/rollout.npz" "$task" "$out/preview.mp4" $camera
echo "video: $out/preview.mp4"
