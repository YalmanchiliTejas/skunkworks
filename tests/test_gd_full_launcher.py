"""Exercise the real batch shell with a child process and a recording scheduler."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
LAUNCHER = REPO / "slurm_gd_train_full.sh"


def executable(path, body):
    path.write_text(f"#!{sys.executable}\n" + body)
    path.chmod(0o755)


@pytest.fixture
def jobs(tmp_path):
    scratch = tmp_path / "scratch"
    root = scratch / "garment_diffusion"
    run = root / "checkpoints" / "run with spaces"
    run.mkdir(parents=True)
    tools = tmp_path / "tools"
    tools.mkdir()
    # The trainer shim models the on-disk readiness/commit protocol. Slurm itself
    # is never invoked from this suite.
    child = tools / "trainer-python"
    executable(
        child,
        f"""
import os, signal, sys, json, time
from pathlib import Path
if sys.argv[1:3] != ["-m", "vton3d.garment_diffusion.train"]:
    os.execv({str(sys.executable)!r}, [{str(sys.executable)!r}, *sys.argv[1:]])
run = Path({str(run)!r})
mode = os.environ["TEST_MODE"]
(run / "invoked").write_text(json.dumps(sys.argv[1:]))
if mode.startswith("early"):
    time.sleep(0.3)
def stop(*args):
    (run / "delivered").write_text("USR1")
    if mode.endswith("crash"):
        sys.exit(1)
    if mode.endswith("done"):
        (run / "training_complete.flag").touch()
    (run / "latest.tmp").write_bytes(b"committed")
    (run / "latest.tmp").replace(run / "latest.pt")
    sys.exit(99)
signal.signal(signal.SIGUSR1, stop)
Path(os.environ["GD_SIGNAL_READY_FILE"]).touch()
(run / "listening").touch()
if mode == "checkpoint":
    stop()
if mode == "stale":
    sys.exit(99)
if mode == "oom":
    os.kill(os.getpid(), signal.SIGKILL)
if mode == "done":
    (run / "training_complete.flag").touch()
    sys.exit(0)
while True:
    signal.pause()
""",
    )
    scheduler = f"""
import os, sys, json
from pathlib import Path
with Path({str(run / "scheduler.jsonl")!r}).open("a") as f:
    f.write(json.dumps([Path(sys.argv[0]).name,sys.argv[1:],os.getenv("GD_RESTART_COUNT"),os.getenv("SBATCH_TIMELIMIT"),os.getenv("SBATCH_SIGNAL")])+"\\n")
sys.exit(int(os.getenv("TEST_"+Path(sys.argv[0]).name.upper()+"_RC","0")))
"""
    executable(tools / "sbatch", scheduler)
    executable(tools / "scontrol", scheduler)
    options = ["--epochs", "100", "--run-name", run.name]
    processes = []

    def launch(mode, **settings):
        env = {
            **os.environ,
            "SCRATCH": str(scratch),
            "SLURM_SUBMIT_DIR": str(REPO),
            "SLURM_JOB_ID": "123",
            "GD_PYTHON": str(child),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PATH": str(tools) + ":" + os.environ["PATH"],
            "TEST_MODE": mode,
            "SBATCH_TIMELIMIT": "00:03:00",
            "SBATCH_SIGNAL": "B:USR1@60",
            **settings,
        }
        p = subprocess.Popen(
            ["bash", str(LAUNCHER), *options],
            env=env,
            cwd=tmp_path,
            start_new_session=True,
        )
        processes.append(p)
        return p

    yield launch, run, options
    for p in processes:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()


def wait_for(path, job):
    deadline = time.monotonic() + 30
    while not path.exists():
        assert job.poll() is None, (
            f"launcher exited {job.returncode} awaiting {path.name}"
        )
        assert time.monotonic() < deadline, path
        time.sleep(0.02)


def scheduler_calls(run):
    log = run / "scheduler.jsonl"
    return [json.loads(s) for s in log.read_text().splitlines()] if log.exists() else []


@pytest.mark.parametrize("mode", ["early", "normal", "checkpoint"])
def test_checkpoint_handoff_preserves_args_and_submit_options(jobs, mode):
    launch, run, options = jobs
    job = launch(mode, GD_RESTART_COUNT="2", SLURM_RESTART_COUNT="1")
    if mode != "checkpoint":
        wait_for(run / ("invoked" if mode == "early" else "listening"), job)
        os.kill(job.pid, signal.SIGUSR1)
    assert job.wait(timeout=30) == 0
    assert json.loads((run / "invoked").read_text())[-len(options) :] == options
    assert "--auto-resume" in json.loads((run / "invoked").read_text())
    [(command, args, count, limit, warning)] = scheduler_calls(run)
    assert command == "sbatch" and args[-1 - len(options) :] == [
        str(LAUNCHER),
        *options,
    ]
    assert "--export=ALL,GD_RESTART_COUNT=4" in args and count == "4"
    assert "--time=00:03:00" in args and "--signal=B:USR1@60" in args
    assert (limit, warning) == ("00:03:00", "B:USR1@60")
    assert (run / "latest.pt").read_bytes() == b"committed"


@pytest.mark.parametrize(
    "mode,send,rc",
    [
        ("normalcrash", True, 1),
        ("oom", False, 137),
        ("normaldone", True, 0),
        ("done", False, 0),
    ],
)
def test_crash_or_completion_never_enqueues(jobs, mode, send, rc):
    launch, run, _ = jobs
    job = launch(mode)
    if send:
        wait_for(run / "listening", job)
        os.kill(job.pid, signal.SIGUSR1)
    assert job.wait(timeout=30) == rc
    assert not scheduler_calls(run)


def test_cap_counts_interleaved_scheduler_requeues(jobs):
    launch, run, _ = jobs
    job = launch(
        "checkpoint", GD_RESTART_COUNT="3", SLURM_RESTART_COUNT="2", GD_MAX_RESTARTS="5"
    )
    assert job.wait(timeout=30) == 0
    assert not scheduler_calls(run)


def test_uncommitted_handoff_is_rejected(jobs):
    launch, run, _ = jobs
    (run / "latest.pt").write_bytes(b"previous checkpoint")
    (run / "latest.tmp").write_bytes(b"partial")
    assert launch("stale").wait(timeout=30) != 0
    assert not scheduler_calls(run)


@pytest.mark.parametrize("requeue_rc", [0, 7])
def test_failed_submission_tries_native_requeue(jobs, requeue_rc):
    launch, run, _ = jobs
    job = launch("checkpoint", TEST_SBATCH_RC="1", TEST_SCONTROL_RC=str(requeue_rc))
    assert (job.wait(timeout=30) == 0) == (requeue_rc == 0)
    submit, requeue = scheduler_calls(run)
    assert submit[0] == "sbatch" and requeue[:2] == ["scontrol", ["requeue", "123"]]


def test_competing_launcher_cannot_handoff_a_running_trainers_checkpoint(jobs):
    launch, run, _ = jobs
    first = launch("normal")
    wait_for(run / "listening", first)
    assert launch("checkpoint").wait(timeout=30) != 0
    assert not scheduler_calls(run)
    os.kill(first.pid, signal.SIGUSR1)
    assert first.wait(timeout=30) == 0
    assert len(scheduler_calls(run)) == 1
