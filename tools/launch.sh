#!/bin/bash
# Launch a train/test run in its own timestamped folder, detached from the terminal.
#
#   GPU=0 [TAG=name] tools/launch.sh train <config> [extra train.py args]
#   GPU=0 [TAG=name] tools/launch.sh test  <config> <checkpoint> [extra test.py args]
#
# Every run gets  work_dirs/<mode>_<config>[_<checkpoint>][_<TAG>]_<YYYYmmdd_HHMMSS>/
#   run.log     full stdout/stderr
#   info.txt    command, GPU, host, git commit, start time
#   git.diff    uncommitted changes at launch (empty if clean)
#   status      "exit=<code> <end time>" once finished
#   + what mmdet writes there (config copy, <time>.log/.log.json, checkpoints, eval_*.json)
# Nothing is overwritten. Closing the terminal or the session does not stop the run.
set -euo pipefail
cd "$(dirname "$0")/.."

usage() { sed -n '4,5p' "$0" | sed 's/^# //'; exit 1; }
[ $# -ge 2 ] || usage
mode=$1; config=$2; shift 2
[ -f "$config" ] || { echo "config not found: $config"; exit 1; }
: "${GPU:?set GPU=<nvidia-smi index>, e.g. GPU=0}"

name="${mode}_$(basename "$config" .py)"
case $mode in
  train) args=("$config") ;;
  test)
    [ $# -ge 1 ] || usage
    ckpt=$1; shift
    [ -f "$ckpt" ] || { echo "checkpoint not found: $ckpt"; exit 1; }
    name+="_$(basename "$ckpt" .pth)"
    args=("$config" "$ckpt") ;;
  *) usage ;;
esac
[ -n "${TAG:-}" ] && name+="_${TAG}"
run_dir="work_dirs/${name}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$run_dir"

PY=${PY:-/home/Henry/miniconda3/envs/CDiffLane/bin/python}
cmd=(env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU"
     "$PY" "tools/$mode.py" "${args[@]}" --work-dir "$run_dir" "$@")

{
  echo "start:   $(date '+%Y-%m-%d %H:%M:%S')"
  echo "host:    $(hostname)"
  echo "gpu:     $GPU ($(nvidia-smi --query-gpu=name --format=csv,noheader -i "$GPU" 2>/dev/null || echo ?))"
  echo "commit:  $(git rev-parse --short HEAD 2>/dev/null || echo none)$(git diff --quiet HEAD 2>/dev/null || echo ' (+ uncommitted changes, see git.diff)')"
  echo "command: ${cmd[*]}"
} > "$run_dir/info.txt"
git diff HEAD > "$run_dir/git.diff" 2>/dev/null || true

setsid nohup bash -c '"${@:2}" > "$1/run.log" 2>&1; echo "exit=$? $(date "+%Y-%m-%d %H:%M:%S")" > "$1/status"' \
  _ "$run_dir" "${cmd[@]}" < /dev/null > /dev/null 2>&1 &

echo "started: $run_dir"
echo "follow:  tail -f $run_dir/run.log"
