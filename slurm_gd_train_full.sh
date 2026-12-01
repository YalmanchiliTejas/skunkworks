#!/usr/bin/env bash
#SBATCH --job-name=gd-full
#SBATCH --account=scholar
#SBATCH --partition=gpu
#SBATCH --constraint=A40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --signal=B:USR1@180
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --output=/dev/null
set -euo pipefail

TRAIN_PID=""
GD_SIGNAL_READY_FILE=""
requested=0
forwarded=0
interrupted=0

forward_if_ready() {
    if (( requested && !forwarded )) && [[ -n "$TRAIN_PID" && -f "$GD_SIGNAL_READY_FILE" ]]; then
        forwarded=1
        echo "Forwarding USR1 to trainer pid $TRAIN_PID"
        kill -USR1 "$TRAIN_PID" 2>/dev/null || true  # A finished child will be reaped below.
    fi
}

wall_warning() {
    requested=1
    interrupted=1
    echo "Batch shell received the wall-time warning"
    forward_if_ready
}

# A warning during setup stays pending until Python has installed its handlers.
trap wall_warning USR1
: "${SLURM_SUBMIT_DIR:?submit from the skunkworks checkout}" "${SLURM_JOB_ID:?run via sbatch}"
SCRIPT_PATH="${SLURM_SUBMIT_DIR}/slurm_gd_train_full.sh"
source "${SLURM_SUBMIT_DIR}/scripts/gd_job_env.sh"
log=$("$GD_PYTHON" -c '
import os
from vton3d.garment_diffusion.storage import root, scratch_path
p = scratch_path(root() / "checkpoints/job-logs" / ("full-" + os.environ["SLURM_JOB_ID"] + ".log"))
p.parent.mkdir(parents=True, exist_ok=True)
print(p)')
exec >> "$log" 2>&1

GD_RESTART_COUNT="${GD_RESTART_COUNT:-0}"
GD_MAX_RESTARTS="${GD_MAX_RESTARTS:-20}"
native_count="${SLURM_RESTART_COUNT:-0}"
for value in "$GD_RESTART_COUNT" "$GD_MAX_RESTARTS" "$native_count"; do
    if [[ ! "$value" =~ ^[0-9]+$ ]]; then
        echo "Restart counts must be nonnegative integers"
        exit 2
    fi
done
chain_count=$((10#$GD_RESTART_COUNT + 10#$native_count))
if (( chain_count > 10#$GD_MAX_RESTARTS )); then
    echo "Job restart count $chain_count already exceeds cap $GD_MAX_RESTARTS"
    exit 99
fi
# Use the trainer's actual CLI defaults and the same scratch boundary as its writer.
run_dir=$("$GD_PYTHON" -c '
from vton3d.garment_diffusion.storage import root, scratch_path
from vton3d.garment_diffusion.train import parse_args
p = scratch_path(root() / "checkpoints" / parse_args().run_name)
scratch_path(p / ".launcher.lock")
p.mkdir(parents=True, exist_ok=True)
print(p)' "$@")
exec 9>>"$run_dir/.launcher.lock"
"$GD_PYTHON" -c '
import fcntl, sys
try:
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit("Another batch launcher owns this run")'

checkpoint_signature() {
    "$GD_PYTHON" -c '
import os, stat, sys
try:
    st = os.stat(sys.argv[1], follow_symlinks=False)
    if not stat.S_ISREG(st.st_mode):
        sys.exit("latest.pt must be a regular checkpoint file")
    if st.st_size:
        print(st.st_ino, st.st_size, st.st_mtime_ns)
except FileNotFoundError:
    pass' "$run_dir/latest.pt"
}
before=$(checkpoint_signature)
export GD_SIGNAL_READY_FILE="$run_dir/.signal-ready.$SLURM_JOB_ID.$native_count.$$"
rm -f -- "$GD_SIGNAL_READY_FILE"
trap 'rm -f -- "$GD_SIGNAL_READY_FILE"' EXIT
echo "Starting $SLURM_JOB_ID in $run_dir, restart $chain_count/$GD_MAX_RESTARTS"
"$GD_PYTHON" -m vton3d.garment_diffusion.train --auto-resume "$@" 9>&- &
TRAIN_PID=$!
# Never deliver an early USR1 while Python's default action is still termination.
while [[ ! -f "$GD_SIGNAL_READY_FILE" ]] && kill -0 "$TRAIN_PID" 2>/dev/null; do
    sleep 0.15
done
forward_if_ready
while :; do
    interrupted=0
    rc=0
    wait "$TRAIN_PID" || rc=$?
    # A trapped signal interrupts Bash wait before the child has an exit status.
    if (( interrupted && rc > 128 )); then continue; fi
    break
done
TRAIN_PID=""
echo "Trainer exit status $rc"
if (( rc != 0 && rc != 99 )); then
    exit "$rc"
fi
if [[ -f "$run_dir/training_complete.flag" ]] || (( rc == 0 && !requested )); then
    exit 0
fi
after=$(checkpoint_signature)
if [[ -z "$after" || "$after" == "$before" ]]; then
    echo "Missing fresh, committed latest.pt for scheduler handoff"
    exit 1
fi
if (( chain_count >= 10#$GD_MAX_RESTARTS )); then
    echo "Restart cap reached. Committed checkpoint remains at $run_dir/latest.pt"
    exit 0
fi
next=$((chain_count + 1))
# ALL takes precedence over explicit --export values on some Slurm versions.
# Set both values consistently, and don't carry a previous job's native count.
# An afterany dependency prevents a fast successor racing this launcher's lock.
submit_options=(--dependency="afterany:$SLURM_JOB_ID" --export="ALL,GD_RESTART_COUNT=$next")
# Also apply the dry-run overrides explicitly to the successor's allocation.
[[ -z "${SBATCH_TIMELIMIT:-}" ]] || submit_options+=(--time="$SBATCH_TIMELIMIT")
[[ -z "${SBATCH_SIGNAL:-}" ]] || submit_options+=(--signal="$SBATCH_SIGNAL")
if env -u SLURM_RESTART_COUNT GD_RESTART_COUNT="$next" \
    sbatch "${submit_options[@]}" \
        "$SCRIPT_PATH" "$@" 9>&-; then
    echo "Submitted continuation $next/$GD_MAX_RESTARTS"
    exit 0
fi
echo "sbatch failed. Requesting native requeue of $SLURM_JOB_ID"
scontrol requeue "$SLURM_JOB_ID" 9>&-
