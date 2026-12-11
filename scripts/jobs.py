#!/usr/bin/env python3
"""Run long jobs detached from the terminal session, and check on them later.

Why this exists
---------------
Training runs can take hours. A job started as a normal child process dies when
the agent's session ends (usage limit, crash, closed terminal). Jobs started with
this script keep running on their own, write all output to a log file, and record
their exit code when they finish, so a later session can pick up the result.

Usage (always from the repo root)
---------------------------------
  python scripts/jobs.py start NAME -- python scripts/07_train_dqn.py --source best --seed 0
  python scripts/jobs.py status              # table of all jobs
  python scripts/jobs.py status NAME         # one job
  python scripts/jobs.py wait NAME --max-seconds 540
        exit code 0 = finished OK, 1 = failed or died, 3 = still running, 4 = unknown job
  python scripts/jobs.py tail NAME --lines 30
  python scripts/jobs.py stop NAME

Files
-----
  artifacts/jobs/NAME.json   static info written at start (command, log path, runner pid)
  artifacts/jobs/NAME.exit   written by the runner when the job ends (exit code, end time)
  artifacts/logs/NAME.log    combined stdout/stderr of the job

State is derived, never stored, so there are no race conditions:
  NAME.exit exists          -> "finished" (exit code 0) or "failed" (non-zero)
  runner process alive      -> "running"
  neither                   -> "died" (for example the machine rebooted)

Only the Python standard library is used. Tested on Linux; macOS uses the same code
path. Native Windows is best-effort (use WSL2).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOBS_DIR = ROOT / "artifacts" / "jobs"
LOGS_DIR = ROOT / "artifacts" / "logs"

EXIT_OK, EXIT_FAILED, EXIT_RUNNING, EXIT_UNKNOWN = 0, 1, 3, 4


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _info_path(name: str) -> Path:
    return JOBS_DIR / f"{name}.json"


def _exit_path(name: str) -> Path:
    return JOBS_DIR / f"{name}.exit"


def _write_json(path: Path, data: dict) -> None:
    """Write JSON atomically (write a temp file, then rename over the target)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def _alive(pid: int | None) -> bool:
    """Return True if a process with this pid is still running."""
    if not pid:
        return False
    if os.name == "nt":  # best effort on native Windows
        import ctypes

        process_query_limited_information = 0x1000
        still_active = 259
        handle = ctypes.windll.kernel32.OpenProcess(process_query_limited_information, False, pid)
        if not handle:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return code.value == still_active
    try:
        os.kill(pid, 0)  # signal 0 = existence check only
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # A finished child that nobody reaped is a zombie: treat it as not running.
    try:
        with open(f"/proc/{pid}/stat") as f:
            if f.read().split(")")[-1].split()[0] == "Z":
                return False
    except OSError:
        pass
    return True


def job_state(name: str) -> dict | None:
    """Return the job's info dict with a derived 'state' key, or None if unknown."""
    info_path = _info_path(name)
    if not info_path.exists():
        return None
    info = json.loads(info_path.read_text())
    exit_path = _exit_path(name)
    if exit_path.exists():
        ended = json.loads(exit_path.read_text())
        info.update(ended)
        info["state"] = "finished" if ended.get("exit_code") == 0 else "failed"
    elif _alive(info.get("runner_pid")):
        info["state"] = "running"
    else:
        info["state"] = "died"
    return info


def _tail(path: Path, lines: int) -> str:
    if not path.exists():
        return "(no log yet)"
    with open(path, "rb") as f:
        data = f.read()[-200_000:]
    return "\n".join(data.decode("utf-8", errors="replace").splitlines()[-lines:])


def cmd_start(args: argparse.Namespace) -> int:
    if not args.command:
        print("error: give the command after '--'", file=sys.stderr)
        return 2
    current = job_state(args.name)
    if current and current["state"] == "running":
        print(f"error: job '{args.name}' is already running (pid {current['runner_pid']})", file=sys.stderr)
        return 2

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / f"{args.name}.log"
    if log_path.exists():  # keep the previous attempt's log for debugging
        log_path.rename(log_path.with_name(f"{args.name}.{datetime.now():%Y%m%d_%H%M%S}.log"))
    _exit_path(args.name).unlink(missing_ok=True)

    info = {
        "name": args.name,
        "command": args.command,
        "log": str(log_path.relative_to(ROOT)),
        "started": _now(),
        "runner_pid": None,
    }
    _write_json(_info_path(args.name), info)

    runner = [sys.executable, str(Path(__file__).resolve()), "_run", args.name, "--", *args.command]
    popen_kwargs: dict = dict(
        cwd=ROOT,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
    )
    if os.name == "nt":
        popen_kwargs["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True  # survives the parent session and terminal
    proc = subprocess.Popen(runner, **popen_kwargs)

    info["runner_pid"] = proc.pid
    _write_json(_info_path(args.name), info)
    print(f"started job '{args.name}' (pid {proc.pid}); log: {info['log']}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """Internal: runs inside the detached runner process."""
    info = json.loads(_info_path(args.name).read_text())
    log_path = ROOT / info["log"]
    env = dict(os.environ, PYTHONUNBUFFERED="1")  # stream Python output into the log
    with open(log_path, "ab", buffering=0) as log:
        log.write(f"# job {args.name} started {_now()}: {' '.join(args.command)}\n".encode())
        try:
            code = subprocess.call(args.command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, env=env)
        except Exception as exc:  # e.g. command not found
            log.write(f"# could not start command: {exc}\n".encode())
            code = 127
        log.write(f"# job {args.name} ended {_now()} with exit code {code}\n".encode())
    _write_json(_exit_path(args.name), {"exit_code": code, "ended": _now()})
    return code


def _print_state(info: dict) -> None:
    extra = f" exit_code={info.get('exit_code')}" if "exit_code" in info else ""
    print(f"{info['name']}: {info['state']}{extra} | started {info['started']} | log {info['log']}")


def cmd_status(args: argparse.Namespace) -> int:
    if args.name:
        info = job_state(args.name)
        if not info:
            print(f"unknown job '{args.name}'")
            return EXIT_UNKNOWN
        _print_state(info)
        return 0
    names = sorted(p.stem for p in JOBS_DIR.glob("*.json")) if JOBS_DIR.exists() else []
    if not names:
        print("no jobs")
    for name in names:
        info = job_state(name)
        if info:
            _print_state(info)
    return 0


def cmd_wait(args: argparse.Namespace) -> int:
    deadline = time.time() + args.max_seconds
    info = job_state(args.name)
    if not info:
        print(f"unknown job '{args.name}'")
        return EXIT_UNKNOWN
    while info["state"] == "running" and time.time() < deadline:
        time.sleep(min(args.poll_seconds, max(0.0, deadline - time.time())))
        info = job_state(args.name)
    _print_state(info)
    print("--- last log lines ---")
    print(_tail(ROOT / info["log"], args.lines))
    if info["state"] == "running":
        return EXIT_RUNNING
    return EXIT_OK if info["state"] == "finished" else EXIT_FAILED


def cmd_tail(args: argparse.Namespace) -> int:
    info = job_state(args.name)
    if not info:
        print(f"unknown job '{args.name}'")
        return EXIT_UNKNOWN
    print(_tail(ROOT / info["log"], args.lines))
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    info = job_state(args.name)
    if not info:
        print(f"unknown job '{args.name}'")
        return EXIT_UNKNOWN
    if info["state"] != "running":
        print(f"job '{args.name}' is not running ({info['state']})")
        return 0
    pid = info["runner_pid"]
    if os.name == "nt":
        subprocess.call(["taskkill", "/PID", str(pid), "/T", "/F"])
    else:
        os.killpg(os.getpgid(pid), signal.SIGTERM)  # runner and its child share a process group
    for _ in range(50):
        if not _alive(pid):
            break
        time.sleep(0.2)
    if not _exit_path(args.name).exists():
        _write_json(_exit_path(args.name), {"exit_code": -15, "ended": _now(), "stopped": True})
    print(f"stopped job '{args.name}'")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run and track detached long-running jobs.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("start", help="start a detached job")
    p.add_argument("name")
    p.add_argument("command", nargs=argparse.REMAINDER)
    p.set_defaults(func=cmd_start)

    p = sub.add_parser("_run", help=argparse.SUPPRESS)
    p.add_argument("name")
    p.add_argument("command", nargs=argparse.REMAINDER)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("status", help="show job state(s)")
    p.add_argument("name", nargs="?")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("wait", help="wait up to --max-seconds for a job to end")
    p.add_argument("name")
    p.add_argument("--max-seconds", type=float, default=540)
    p.add_argument("--poll-seconds", type=float, default=5)
    p.add_argument("--lines", type=int, default=15)
    p.set_defaults(func=cmd_wait)

    p = sub.add_parser("tail", help="print the last lines of a job's log")
    p.add_argument("name")
    p.add_argument("--lines", type=int, default=30)
    p.set_defaults(func=cmd_tail)

    p = sub.add_parser("stop", help="stop a running job")
    p.add_argument("name")
    p.set_defaults(func=cmd_stop)

    args = parser.parse_args(argv)
    if getattr(args, "command", None) and args.command[:1] == ["--"]:
        args.command = args.command[1:]
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
