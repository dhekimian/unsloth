#!/usr/bin/env python3
"""Probe for unsloth-zoo #3244 post merge (merge d8abecf vs parent 0111fbae): Triton fused-linear entropy with a -inf
LM head bias, Linux (ROCm) and Windows. Observes only; JSON to --out, never stdout. Per state:
  1. environment: Linux builds one shared venv with zoo_venv (AMD gfx1151 ROCm torch + the checkout's deps); Windows
     uses --python (the job venv with ROCm torch) and pip installs the checkout's deps once with torch held, plus
     triton-windows, pytest and unsloth (--no-deps; zoo's import guard only needs it to exist)
  2. pytest, one process and one timeout per file: tests/test_fused_linear_neg_inf_bias_entropy.py (copied from the
     merge into the parent checkout, so it runs against base code) and tests/test_fused_linear.py
  3. zoo3244pm_cell.py in its own process (-inf bias cell + finite bitwise cell), checkout first on PYTHONPATH
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
NEWTEST = "tests/test_fused_linear_neg_inf_bias_entropy.py"
TESTS = [NEWTEST, "tests/test_fused_linear.py"]
FIX_MARK = 'm_e = tl.where(m_new > -float("inf"), m_new, 0.0)'
WIN = os.name == "nt"

ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True, type = Path)
ap.add_argument("--python", default = sys.executable)
ap.add_argument("--torch-pin", default = "torch==2.11.0+rocm7.13.0")
ap.add_argument("--file-timeout", type = int, default = 2700)
a = ap.parse_args()
ck = Path(a.checkout).resolve()
a.out = a.out.resolve()
art = a.out.parent / f"{a.state}_artifacts"
art.mkdir(parents = True, exist_ok = True)
rt = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir())
obs: dict = {"state": a.state, "checkout": str(ck), "os": os.name, "tests": TESTS}


def save():
    a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")


def run(cmd, timeout, env = None, cwd = None):
    try:
        p = subprocess.run(cmd, capture_output = True, text = True, encoding = "utf-8", errors = "replace",
                           timeout = timeout, env = env, cwd = cwd)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired as e:
        o = e.stdout or ""
        o = o.decode("utf-8", "replace") if isinstance(o, bytes) else o
        return "timeout", o + f"\nTIMEOUT after {timeout}s"


def state_env(extra = None):
    e = dict(os.environ)
    e["PYTHONPATH"] = str(ck) + (os.pathsep + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
    e.update(UNSLOTH_IS_PRESENT = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", PYTHONUNBUFFERED = "1",
             PYTHONIOENCODING = "utf-8", PYTHONUTF8 = "1")
    for k in ("PYTEST_ADDOPTS", "CI", "UNSLOTH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE", "TRITON_INTERPRET",
              "UNSLOTH_FUSED_LINEAR_SPLIT_COLS"):
        e.pop(k, None)
    e.update(extra or {})
    return e


def env_linux():
    import zoo_venv
    info = zoo_venv.build_venv(rt / "zvenv3244pm", str(ck), a.torch_pin, "amd", None, art)
    return info.get("python"), info


def env_windows():
    py = a.python
    marker = rt / "zoo3244pm_deps_ok"
    info: dict = {"python": py}
    if marker.is_file():
        info["reused"] = True
    else:
        rc, out = run([py, "-c", "import torch; print('AMDCI' + torch.__version__)"], 600)
        tv = next((ln[5:].strip() for ln in out.splitlines() if ln.startswith("AMDCI")), None)
        info["torch_before"] = tv
        if not tv:
            info["error"] = "torch not importable in job venv: " + out[-1500:]
            return py, info
        cons = rt / "zoo3244pm_constraints.txt"
        cons.write_text(f"torch=={tv}\n", encoding = "utf-8")
        steps = [("deps", [py, "-m", "pip", "install", "-q", "-c", str(cons), str(ck), "pytest",
                           "triton-windows>=3.8.0.post29"]),
                 ("unsloth", [py, "-m", "pip", "install", "-q", "--no-deps", "unsloth"])]
        info["steps"] = {}
        for name, cmd in steps:
            rc, out = run(cmd, 3000)
            info["steps"][name] = rc
            (art / f"pip_{name}.log").write_text(out, encoding = "utf-8")
            if rc != 0:
                info["error"] = f"step {name} rc={rc}"
                info["log_tail"] = out[-3000:]
                return py, info
        marker.write_text("ok", encoding = "utf-8")
    import zoo_venv
    rc, out = run([py, "-c", zoo_venv.ENV_CODE], 900)
    line = next((ln for ln in out.splitlines() if ln.startswith("AMDCI")), None)
    info["env"] = json.loads(line[5:]) if line else {"error": out[-1500:]}
    rc, out = run([py, "-m", "pip", "list"], 300)
    info["pip_list"] = [ln for ln in out.splitlines() if ln.split(" ")[0].lower() in
                        ("torch", "triton", "triton-windows", "transformers", "unsloth", "unsloth-zoo", "unsloth_zoo",
                         "pytest", "torchao")]
    return py, info


def _junit(junit):
    cases = {}
    for case in ET.parse(junit).getroot().iter("testcase"):
        tid = f"{case.get('classname')}::{case.get('name')}"
        kids = {c.tag: c for c in case}
        oc = next((o for k, o in (("error", "error"), ("failure", "failed"), ("skipped", "skipped")) if k in kids),
                  "passed")
        el = kids.get({"error": "error", "failed": "failure", "skipped": "skipped"}.get(oc, ""))
        msg = "" if el is None else ((el.get("message") or "") + " " + (el.text or "")[-800:])[:1200]
        cases[tid] = {"outcome": oc, "message": msg}
    return cases


def _verbose(out):
    cases = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and "::" in parts[0] and parts[1] in ("PASSED", "FAILED", "ERROR", "SKIPPED", "XFAIL", "XPASS"):
            mod, _, name = parts[0].partition("::")
            tid = mod.replace("/", ".").replace("\\", ".").removesuffix(".py") + "::" + name
            cases[tid] = {"outcome": {"PASSED": "passed", "FAILED": "failed", "ERROR": "error"}.get(parts[1], "skipped"),
                          "message": "(from -v output; file timed out)"}
    return cases


def run_tests(py):
    rec = {"per_file": {}, "cases": {}}
    for i, t in enumerate(TESTS):
        if not (ck / t).is_file():
            rec["per_file"][t] = {"rc": "absent", "n": 0}
            continue
        junit = art / f"junit_{i}.xml"
        cmd = [py, "-m", "pytest", "-v", "-o", "addopts=", "-p", "no:cacheprovider", "-rfEs", "--color=no",
               f"--junitxml={junit}", "-o", "junit_family=xunit1", t]
        rc, out = run(cmd, a.file_timeout, env = state_env(), cwd = str(ck))
        (art / f"pytest_{i}.log").write_text(out, encoding = "utf-8")
        cs = {}
        if junit.is_file():
            try:
                cs = _junit(junit)
            except Exception as ex:  # noqa: BLE001
                out += f"\nJUNIT {ex!r}"
        if not cs:
            cs = _verbose(out)
        n = {k: sum(1 for c in cs.values() if c["outcome"] == k) for k in ("passed", "failed", "error", "skipped")}
        rec["per_file"][t] = {"rc": rc, "n": len(cs), "counts": n, "tail": out[-1500:]}
        rec["cases"].update(cs)
        obs["test"] = rec
        save()
    return rec


def cell(py):
    f = art / "cell.json"
    rc, out = run([py, "-u", str(HERE / "zoo3244pm_cell.py"), "--out", str(f)], 3600, env = state_env(), cwd = str(ck))
    r = json.loads(f.read_text(encoding = "utf-8")) if f.is_file() else {"stage": "no_output"}
    r["rc"] = rc
    r["log_tail"] = out[-3000:]
    return r


rc, out = run(["git", "rev-parse", "HEAD"], 120, cwd = str(ck))
obs["head_commit"] = out.strip()
flp = ck / "unsloth_zoo" / "fused_losses" / "fused_linear.py"
obs["fix_in_tree"] = (FIX_MARK in flp.read_text(encoding = "utf-8", errors = "replace")) if flp.is_file() else None
nt = ck / NEWTEST
obs["newtest_in_tree"] = nt.is_file()
if not nt.is_file():
    shutil.copyfile(HERE / "zoo3244pm_data" / "test_fused_linear_neg_inf_bias_entropy.py", nt)
    obs["newtest_copied_from_merge"] = True
save()
py, obs["venv"] = env_windows() if WIN else env_linux()
save()
if py and not obs["venv"].get("error"):
    obs["test"] = run_tests(py)
    save()
    obs["cell"] = cell(py)
    save()
