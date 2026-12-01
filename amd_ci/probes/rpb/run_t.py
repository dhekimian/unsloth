#!/usr/bin/env python3
"""Windows stand-in for `timeout N cmd > log 2>&1; echo rc=$?` (no `timeout` binary, and PowerShell 5.1 `>` re-encodes
a native command's output to UTF-16 and wraps its stderr lines as error records).

  run_t.py --timeout S --log FILE [--cwd DIR] -- cmd args...

stdout + stderr go byte for byte into FILE. The child runs with PYTHONUTF8=1 / PYTHONIOENCODING=utf-8 so a non-cp1252
log line cannot raise inside logging. On timeout the whole process tree is killed (`taskkill /T /F`, else kill()) and
the exit code is 124, as GNU timeout. Prints one `rc=<n> seconds=<s>` line and exits with the child's code."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time


def kill_tree(p: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], stdout = subprocess.DEVNULL,
                       stderr = subprocess.DEVNULL, check = False)
    try:
        p.kill()
    except OSError:
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type = float, required = True)
    ap.add_argument("--log", required = True)
    ap.add_argument("--cwd", default = None)
    ap.add_argument("cmd", nargs = argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("no command")
    env = dict(os.environ, PYTHONUTF8 = "1", PYTHONIOENCODING = "utf-8")
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    t0 = time.time()
    with open(a.log, "wb") as fh:
        p = subprocess.Popen(cmd, stdout = fh, stderr = subprocess.STDOUT, stdin = subprocess.DEVNULL,
                             cwd = a.cwd, env = env, creationflags = flags)
        try:
            rc = p.wait(timeout = a.timeout)
        except subprocess.TimeoutExpired:
            kill_tree(p)
            try:
                p.wait(timeout = 60)
            except subprocess.TimeoutExpired:
                pass
            rc = 124
            fh.write(f"\n[run_t] TIMEOUT after {a.timeout:.0f}s, process tree killed\n".encode())
    # A Windows crash code (0xC0000005 = 3221225477) does not fit an exit status: printed in full, returned as 1.
    print(f"rc={rc} ({rc & 0xFFFFFFFF:#x}) seconds={time.time() - t0:.1f}", flush = True)
    return rc if 0 <= rc <= 255 else 1


if __name__ == "__main__":
    sys.exit(main())
