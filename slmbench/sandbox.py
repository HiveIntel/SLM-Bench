"""Run untrusted Python (a model's code answer plus its tests) in a bubblewrap sandbox on the Spark.

The program goes in on stdin and runs under the repo's venv Python (numpy is there; MBPP+ test scripts import it):
- no network and no other namespaces shared (`--unshare-all`);
- read-only /usr and venv, nothing else of the host's files, a private tmpfs as /tmp and the working directory;
- `prlimit`: 4 GB of address space and 30 s of CPU; a 60 s wall cap from here. Two MBPP+ reference solutions
  need more than 2 GB and 10 s (mbpp-255, mbpp-599: their plus tests are large).
- one program at a time on the host (a lock file), so the campaign's runners, which all score on the Spark,
  never hold more than one sandbox's memory at once: the Spark has about 10 GB free while the campaign runs.

Pass = exit status 0. EvalPlus's own `reliability_guard` says it is not a security sandbox; this is the isolation.
"""
from __future__ import annotations

import fcntl, shutil, subprocess, sys
from functools import lru_cache
from pathlib import Path

VENV = Path(sys.prefix)
MEM_BYTES = 4_000_000_000
CPU_S = 30
WALL_S = 60
LOCK = Path(__file__).resolve().parents[1] / "logs" / ".sandbox.lock"


class SandboxError(RuntimeError):
    """The sandbox itself does not work (as opposed to the program failing in it)."""


def _cmd() -> list[str]:
    bwrap, prlimit = shutil.which("bwrap"), shutil.which("prlimit")
    if not bwrap or not prlimit:
        raise SandboxError("bwrap and prlimit are needed to run generated code")
    py = VENV / "bin" / "python"
    return [bwrap, "--unshare-all", "--die-with-parent", "--new-session",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
            "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache", "--ro-bind", str(VENV), str(VENV),
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/tmp",
            "--clearenv", "--setenv", "PATH", "/usr/bin", "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            "--setenv", "PYTHONHASHSEED", "0",
            prlimit, f"--as={MEM_BYTES}", f"--cpu={CPU_S}", "--", str(py), "-I", "-"]


def run_python(program: str, wall_s: float = WALL_S) -> tuple[bool, str]:
    """(passed, status): status is "pass", "timeout", or "fail: <last line of stderr>"."""
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open("a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            p = subprocess.run(_cmd(), input=program.encode(), capture_output=True, timeout=wall_s)
        except subprocess.TimeoutExpired:
            return False, "timeout"
    if p.returncode == 0:
        return True, "pass"
    err = p.stderr.decode(errors="replace").strip().splitlines()
    if p.returncode < 0 or (p.returncode == 137 and not err):
        return False, f"killed (signal {-p.returncode if p.returncode < 0 else 9})"
    return False, "fail: " + (err[-1][:200] if err else f"exit {p.returncode}")


@lru_cache(maxsize=None)
def selftest() -> None:
    """Raise SandboxError unless a passing program passes, a failing one fails and the network is closed."""
    ok, st = run_python("import numpy\nassert 1 + 1 == 2\n")
    if not ok:
        raise SandboxError(f"a trivial program failed in the sandbox: {st}")
    ok, _ = run_python("assert False\n")
    if ok:
        raise SandboxError("a failing program passed in the sandbox")
    ok, _ = run_python("import socket\nsocket.create_connection(('1.1.1.1', 53), timeout=2)\n")
    if ok:
        raise SandboxError("the sandbox has network access")
