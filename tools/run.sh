#!/bin/bash
# Train and evaluate one case on one GPU: assemble the task, run LeanRetarget, evaluate in h2r-bench, make the video.
#
#   LEAN_RETARGET=../lean-retarget H2R_BENCH=../h2r-bench GPU=0 tools/run.sh cases/<case> [LeanRetarget settings]
#
# ROBOT is a directory of robots/ (default vw_free_sharpa_wave), OUT the output directory (default runs/<case>).
set -euo pipefail
gallery=$(cd "$(dirname "$0")/.." && pwd); case_dir=$(cd "$1" && pwd); shift; name=$(basename "$case_dir")
lean=$(cd "${LEAN_RETARGET:-$gallery/../lean-retarget}" && pwd); bench=$(cd "${H2R_BENCH:-$gallery/../h2r-bench}" && pwd)
seed=42; for setting in "$@"; do [[ $setting == seed=* ]] && seed=${setting#seed=}; done
robot=${ROBOT:-vw_free_sharpa_wave}; gpu=${GPU:-0}; out=${OUT:-$gallery/runs/$name}; h2r=$bench/.venv/bin/h2r-bench
mkdir -p "$out"; out=$(cd "$out" && pwd); export MUJOCO_GL=${MUJOCO_GL:-egl} PYTHONUNBUFFERED=1; unset CUDA_VISIBLE_DEVICES

# The h2r-bench commands write relative to their checkout.
task=$out/task; [ -f "$task/task.json" ] || (cd "$bench" && "$h2r" prepare-task --demo "$case_dir/demo" --robot "$gallery/robots/$robot" --output "$task")

export PATH=$lean/.venv/bin:$PATH; cd "$lean"
uni-cumps start --gpus "$gpu" --name "gallery-$gpu"; trap 'uni-cumps stop --name "gallery-$gpu" > /dev/null' EXIT
export CUDA_VISIBLE_DEVICES=$gpu; start=$SECONDS
leanretarget run --task "$task" --run-dir "$out/train" robot="$robot" "$@" 2>&1 | tee "$out/train.log"
echo $((SECONDS - start)) > "$out/train_seconds.txt"

product=$(sed -n 's/^.*physics retarget product: *//p' "$out/train.log" | tail -1)
context=$(ls "$out"/train/*/*-rl_train/training_logs/deployment/deployment.json)
cd "$bench"; batch=$(realpath "$("$h2r" create-evaluation-batch --root "$out/evaluation" --label "$name" | tail -1)")
mkdir -p "$batch/inputs/tasks"; cp -r "$task" "$batch/inputs/tasks/$name"; seeds="0 1 2 3 4 5 6 7 8 9"; socket=$(mktemp -u /tmp/gallery-XXXXXX.sock)
"$h2r" prepare-metrics task="$batch/inputs/tasks/$name" batch="$batch" name="$name"
"$h2r" declare-evaluation --batch "$batch" --method leanretarget --case "$name" --task "inputs/tasks/$name" \
  --spec "inputs/metric-specs/$name" --run-prefix "$name" --backend mujoco --modes sim --seeds $seeds --training-seed $seed
"$h2r" evaluate-server task="$batch/inputs/tasks/$name" spec="$batch/inputs/metric-specs/$name" mode=sim backend=mujoco \
  "seeds=[${seeds// /,}]" training_seed=$seed socket="$socket" batch="$batch" name="$name-sim" video.enabled=false > "$out/evaluate.log" 2>&1 & server=$!
until [ -S "$socket" ] || ! kill -0 $server 2>/dev/null; do sleep 1; done
(cd "$lean" && leanretarget eval --socket "$socket" --context "$context" --checkpoint "$product/controller/checkpoint.pth" --output "$batch/controller") >> "$out/evaluate.log" 2>&1
wait $server; "$h2r" summarize-evaluations --batch "$batch"
camera=$(sed -n 's/^camera: *//p' "$case_dir/case.yaml" 2>/dev/null || true)
"$bench/.venv/bin/python" "$gallery/tools/render.py" "$batch/rollouts/$name-sim" "$out/preview.mp4" $camera
"$bench/.venv/bin/python" "$gallery/tools/collect.py" "$out" "$batch"
