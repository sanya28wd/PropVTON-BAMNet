"""Wait for capacity on the existing L4 VM, upload final inputs, and launch training.

Run on the Mac with caffeinate until the script confirms launch. Only capacity
errors are retried; authentication, quota, and configuration errors fail loudly.
The existing VM is stopped if upload or launch fails. No other VMs are created.
"""
import argparse
import fcntl
import hashlib
import json
import subprocess
import tarfile
import time
from datetime import date
from pathlib import Path
from typing import TypedDict, cast


PROJECT: str = "xenon-anvil-510717-u1"
ZONE: str = "us-central1-b"
INSTANCE: str = "bamnet-vm"
FLAGS: tuple[str, ...] = (f"--project={PROJECT}", f"--zone={ZONE}", "--quiet")


class InstanceState(TypedDict):
    status: str


def report(event: str, fields: dict[str, str | int | bool]) -> None:
    print(json.dumps({"event": event, **fields}), flush=True)


def execute(command: list[str]) -> subprocess.CompletedProcess[str]:
    result: subprocess.CompletedProcess[str] = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        report("command_failed", {"command": str(command), "exit_code": result.returncode,
                                  "stdout": result.stdout, "stderr": result.stderr})
        raise subprocess.CalledProcessError(result.returncode, command, result.stdout, result.stderr)
    return result


def state() -> str:
    result: subprocess.CompletedProcess[str] = execute([
        "gcloud", "compute", "instances", "describe", INSTANCE, *FLAGS, "--format=json(status)",
    ])
    snapshot: InstanceState = cast(InstanceState, json.loads(result.stdout))
    return snapshot["status"]


def archive_filter(member: tarfile.TarInfo) -> tarfile.TarInfo | None:
    parts: tuple[str, ...] = Path(member.name).parts
    if "__pycache__" in parts or any(part.startswith("._") for part in parts):
        return None
    return member


def package_inputs(workspace: Path) -> tuple[Path, str]:
    destination: Path = workspace / "outputs/final_input_check/bamnet-final-20261128.tar.gz"
    destination.parent.mkdir(parents=True, exist_ok=True)
    required: tuple[str, ...] = (
        "train.py", "train_final.py", "bamnet", "scripts", "splits", "configs",
        "person2_cloud/run_final_training.sh", "data/derived",
    )
    for relative in required:
        if not (workspace / relative).exists():
            raise FileNotFoundError(f"Required final training input is missing: {workspace / relative}")
    if not (workspace / "configs/garment_sleeves_official.json").is_file():
        raise FileNotFoundError("Prepare official inputs first: .venv/bin/python -m scripts.prepare_final_inputs")
    report("packaging_inputs", {"archive": str(destination)})
    with tarfile.open(destination, "w:gz", compresslevel=1) as archive:
        for relative in required:
            archive.add(workspace / relative, arcname=relative, filter=archive_filter)
    digest = hashlib.sha256()
    with destination.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return destination, digest.hexdigest()


def wait_for_capacity(attempts: int, wait_seconds: int) -> None:
    for attempt in range(1, attempts + 1):
        current: str = state()
        if current != "TERMINATED":
            raise RuntimeError(f"Refusing to start or modify an instance that is not stopped: status={current}")
        execute(["gcloud", "compute", "instances", "set-scheduling", INSTANCE, *FLAGS,
                 "--max-run-duration=4h", "--instance-termination-action=STOP"])
        result: subprocess.CompletedProcess[str] = subprocess.run(
            ["gcloud", "compute", "instances", "start", INSTANCE, *FLAGS], capture_output=True, text=True,
        )
        if result.returncode == 0:
            if state() != "RUNNING":
                raise RuntimeError("Google reported a successful start but the VM is not RUNNING")
            report("vm_started", {"attempt": attempt, "instance": INSTANCE, "zone": ZONE})
            return
        details: str = result.stdout + result.stderr
        if "ZONE_RESOURCE_POOL_EXHAUSTED" not in details:
            report("start_failed", {"attempt": attempt, "exit_code": result.returncode, "response": details})
            raise subprocess.CalledProcessError(result.returncode, result.args, result.stdout, result.stderr)
        report("capacity_unavailable", {"attempt": attempt, "attempt_limit": attempts, "response": details})
        if attempt == attempts:
            raise subprocess.CalledProcessError(result.returncode, result.args, result.stdout, result.stderr)
        time.sleep(wait_seconds)


def wait_for_ssh() -> None:
    for attempt in range(1, 13):
        result: subprocess.CompletedProcess[str] = subprocess.run([
            "gcloud", "compute", "ssh", INSTANCE, *FLAGS,
            "--ssh-flag=-o ConnectTimeout=10", "--ssh-flag=-o BatchMode=yes", "--command=true",
        ], capture_output=True, text=True)
        if result.returncode == 0:
            return
        details: str = result.stdout + result.stderr
        transient: bool = any(message in details for message in (
            "Connection refused", "Connection timed out", "Connection closed", "Connection reset",
        ))
        if not transient or attempt == 12:
            report("ssh_failed", {"attempt": attempt, "response": details})
            raise subprocess.CalledProcessError(result.returncode, result.args, result.stdout, result.stderr)
        report("waiting_for_ssh", {"attempt": attempt, "response": details})
        time.sleep(10)


def launch(workspace: Path, package: Path, checksum: str) -> None:
    bootstrap: Path = workspace / "person2_cloud/bootstrap_final_training.sh"
    wait_for_ssh()
    execute(["gcloud", "compute", "scp", str(package), str(bootstrap), f"{INSTANCE}:~/", *FLAGS])
    result: subprocess.CompletedProcess[str] = execute([
        "gcloud", "compute", "ssh", INSTANCE, *FLAGS,
        "--command=sha256sum ~/bamnet-final-20261128.tar.gz",
    ])
    if not result.stdout.split() or result.stdout.split()[0] != checksum:
        raise ValueError(f"Uploaded archive checksum mismatch: expected={checksum}, response={result.stdout}")
    execute(["gcloud", "compute", "ssh", INSTANCE, *FLAGS,
             "--command=bash ~/bootstrap_final_training.sh"])
    execute(["gcloud", "compute", "ssh", INSTANCE, *FLAGS,
             "--command=tmux has-session -t bamnet_final_20261128"])
    report("training_launched", {
        "run": "bamnet_final_official_20261128", "instance": INSTANCE, "max_vm_hours": 4,
        "log": "~/propvton_final_20261128/training.log",
        "message": "You can now close this terminal. The VM stops on completion, failure, or its time limit.",
    })


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempts", type=int, required=True)
    parser.add_argument("--wait-seconds", type=int, required=True)
    args: argparse.Namespace = parser.parse_args()
    if date.today() >= date(2027, 2, 21):
        raise RuntimeError("The confirmed promotional credit has expired. Verify billing before launching again.")
    if args.attempts < 1 or not 1 <= args.wait_seconds <= 60:
        raise ValueError("Use --attempts >= 1 and --wait-seconds between 1 and 60")
    workspace: Path = Path(__file__).resolve().parents[1]
    lock_path: Path = workspace / "outputs/final_input_check/cloud_launch.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another final-training launcher is already running") from error
        if state() != "TERMINATED":
            raise RuntimeError("The VM must be stopped before starting this launcher")
        package: Path
        checksum: str
        package, checksum = package_inputs(workspace)
        wait_for_capacity(args.attempts, args.wait_seconds)
        try:
            launch(workspace, package, checksum)
        except (subprocess.CalledProcessError, OSError, ValueError, RuntimeError, KeyboardInterrupt) as error:
            report("stopping_vm_after_launch_failure", {"instance": INSTANCE})
            try:
                execute(["gcloud", "compute", "instances", "stop", INSTANCE, *FLAGS])
            except subprocess.CalledProcessError as stop_error:
                report("vm_stop_failed", {"instance": INSTANCE, "message": "Stop the VM manually in Google Cloud Console"})
                raise error from stop_error
            raise


if __name__ == "__main__":
    main()
