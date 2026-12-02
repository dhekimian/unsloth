#!/usr/bin/env python3
"""Probe for unsloth PR 20798 (fp8 `_FP8_RN_CAST` gated on is_rocm_torch) at one state on gfx1151. Observes only.

1. pytest (probes/pytest_probe.py, --subdir .) of --tests as they exist at this state.
2. pr20798_cell.py in its own process, the state's checkout first on PYTHONPATH: _FP8_RN_CAST, torch.version.hip,
   and act_quant's e4m3 bytes against torch's `.to(torch.float8_e4m3fn)`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--python", default = sys.executable)
    ap.add_argument("--tests", nargs = "+", required = True)
    a = ap.parse_args()
    a.out = a.out.resolve()
    work = a.out.parent / f"{a.state}_artifacts"
    work.mkdir(parents = True, exist_ok = True)
    obs: dict = {"state": a.state, "checkout": a.checkout}
    obs["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = a.checkout, capture_output = True,
                                     text = True).stdout.strip()

    def dump():
        a.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    env = dict(os.environ)
    env["PYTHONPATH"] = a.checkout + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.pop("UNSLOTH_FP8_RN_CAST", None)
    env["UNSLOTH_COMPILE_LOCATION"] = str(work / "compiled")

    cell_out = work / "cell.json"
    with open(work / "cell.log", "wb") as fh:
        try:
            rc = subprocess.run([a.python, "-u", str(HERE / "pr20798_cell.py"), "--out", str(cell_out)],
                                cwd = str(work), env = env, stdout = fh, stderr = subprocess.STDOUT,
                                timeout = 1800).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    cell: dict = {"rc": rc}
    try:
        cell.update(json.loads(cell_out.read_text(encoding = "utf-8")))
    except Exception as e:  # noqa: BLE001
        cell["missing_output"] = repr(e)
    cell["log_tail"] = (work / "cell.log").read_text(encoding = "utf-8", errors = "replace")[-2500:]
    obs["cell"] = cell
    dump()

    pj = work / "pytest.json"
    subprocess.run([a.python, str(HERE / "pytest_probe.py"), "--state", a.state, "--checkout", a.checkout,
                    "--out", str(pj), "--subdir", ".", "--python", a.python, "--tests", *a.tests],
                   env = env, stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL)
    try:
        obs["pytest"] = json.loads(pj.read_text(encoding = "utf-8"))
    except Exception as e:  # noqa: BLE001
        obs["pytest"] = {"error": repr(e)}
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
