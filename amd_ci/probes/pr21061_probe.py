#!/usr/bin/env python3
"""Probe for unsloth #21061 (merged 8508cf9d5f, parent cf30fa0f5a): SwiGLU / GeGLU backward keeps dg in fp32 for fp16.
Observes only. Per state:
  1. deps: unsloth_zoo, transformers, trl, peft, triton importable by --python; missing ones pip installed once per venv
     with torch held at its installed version (Windows also gets triton-windows)
  2. pytest of the GLU-touching kernel tests present at the state, plus the PR's tests/test_glu_fp16_backward_overflow.py
     (shipped in amd_ci/probes/pr21061_data/, copied into the base checkout where absent so it runs against base code)
  3. pr21061_cell.py (kernel outputs per dtype, overflow counts) in its own process, the state's checkout first on PYTHONPATH
JSON to --out, never stdout.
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
NEWTEST = "tests/test_glu_fp16_backward_overflow.py"
TESTS = [NEWTEST, "tests/test_triton_fp_fusion.py", "tests/test_lora_gradient_layout.py", "tests/test_lora_traced_inplace.py",
         "tests/test_fast_lora_retained_graph.py", "tests/test_fp8_fp16_lora_dtype.py", "tests/test_gc_skip_replay_mlp_down.py"]
NEED = ("peft", "unsloth_zoo", "trl", "transformers", "datasets", "accelerate")
PIP_SPECS = ["unsloth_zoo", "transformers", "trl", "peft", "accelerate", "datasets",
             "sentencepiece", "protobuf", "hf_transfer", "safetensors", "typer", "rich", "pydantic", "pyyaml", "tyro",
             "nest-asyncio", "diffusers", "bitsandbytes", "pytest"]

ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True, type = Path)
ap.add_argument("--python", default = sys.executable)
ap.add_argument("--timeout", type = int, default = 2400)
a = ap.parse_args()
ck = Path(a.checkout).resolve()
work = Path(tempfile.mkdtemp(prefix = f"p21061_{a.state}_"))
obs: dict = {"state": a.state, "checkout": str(ck), "os": os.name}


def save():
    a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")


def env_for(extra = None):
    e = dict(os.environ, PYTHONPATH = os.pathsep.join([str(ck)] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])),
             UNSLOTH_DISABLE_AUTO_UPDATES = "1", PYTHONUNBUFFERED = "1", PYTHONIOENCODING = "utf-8", PYTHONUTF8 = "1")
    for k in ("PYTEST_ADDOPTS", "CI", "UNSLOTH_COMPILE_DISABLE",
              "TORCHDYNAMO_DISABLE"):
        e.pop(k, None)
    e.update(extra or {})
    return e


def git(*args):
    p = subprocess.run(["git", *args], cwd = ck, capture_output = True, text = True, encoding = "utf-8", errors = "replace")
    return p.returncode, (p.stdout + p.stderr).strip()


def probe_imports():
    code = ("import importlib, json, sys\nr = {}\n"
            f"for n in {list(NEED)!r} + ['torch', 'triton']:\n"
            "    try:\n        m = importlib.import_module(n); r[n] = getattr(m, '__version__', 'ok')\n"
            "    except Exception as e:\n        r[n] = None; r[n + '_error'] = repr(e)[:300]\n"
            "try:\n    import torch; r['hip'] = torch.version.hip; r['gpu'] = torch.cuda.is_available()\n"
            "except Exception:\n    pass\n"
            "open(sys.argv[1], 'w', encoding='utf-8').write(json.dumps(r))\n")
    f = work / "imports.json"
    p = subprocess.run([a.python, "-c", code, str(f)], cwd = work, capture_output = True, text = True, encoding = "utf-8",
                       errors = "replace", env = env_for(), timeout = 900)
    return json.loads(f.read_text(encoding = "utf-8")) if f.is_file() else {"error": (p.stdout + p.stderr)[-800:]}


def deps():
    before = probe_imports()
    rec = {"before": before}
    missing = [n for n in NEED if not before.get(n)]
    if not before.get("triton"):
        missing.append("triton")
    rec["missing"] = missing
    if missing and before.get("torch"):
        cons = work / "constraints.txt"
        cons.write_text(f"torch=={before['torch']}\n", encoding = "utf-8")
        specs = list(PIP_SPECS)
        if os.name == "nt":
            specs.append("triton-windows>=3.8.0.post29")
        p = subprocess.run([a.python, "-m", "pip", "install", "-q", "-c", str(cons), *specs], capture_output = True,
                           text = True, encoding = "utf-8", errors = "replace", timeout = 2400)
        rec["pip_rc"] = p.returncode
        rec["pip_tail"] = (p.stdout + p.stderr)[-2500:]
        if p.returncode != 0 and shutil.which("uv"):
            p = subprocess.run(["uv", "pip", "install", "-q", "--python", a.python, "-c", str(cons), *specs],
                               capture_output = True, text = True, encoding = "utf-8", errors = "replace", timeout = 2400)
            rec["uv_rc"] = p.returncode
            rec["uv_tail"] = (p.stdout + p.stderr)[-2500:]
        rec["after"] = probe_imports()
    return rec


def _junit(junit):
    cases = {}
    for case in ET.parse(junit).getroot().iter("testcase"):
        tid = f"{case.get('classname')}::{case.get('name')}"
        kids = {c.tag: c for c in case}
        oc = next((o for k, o in (("error", "error"), ("failure", "failed"), ("skipped", "skipped")) if k in kids), "passed")
        el = kids.get({"error": "error", "failed": "failure", "skipped": "skipped"}.get(oc, ""), None)
        msg = "" if el is None else ((el.get("message") or "") + " " + (el.text or ""))[:500]
        cases[tid] = {"outcome": oc, "message": msg}
    return cases


def _verbose(out):
    # partial results of a timed-out file: "tests/x.py::name PASSED [ 10%]" lines from -v
    cases = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and "::" in parts[0] and parts[1] in ("PASSED", "FAILED", "ERROR", "SKIPPED", "XFAIL", "XPASS"):
            mod, _, name = parts[0].partition("::")
            tid = mod.replace("/", ".").removesuffix(".py") + "::" + name
            cases[tid] = {"outcome": {"PASSED": "passed", "FAILED": "failed", "ERROR": "error"}.get(parts[1], "skipped"),
                          "message": "(from -v output; file timed out)"}
    return cases


def run_tests():
    present = [t for t in TESTS if (ck / t).is_file()]
    rec = {"present": present, "absent": [t for t in TESTS if t not in present], "per_file": {}, "cases": {}}
    rcs = []
    for t in present:
        junit = work / ("junit_" + Path(t).stem + ".xml")
        cmd = [a.python, "-m", "pytest", "-v", "-o", "addopts=", "-p", "no:cacheprovider", "-rA", "--color=no",
               f"--junitxml={junit}", "-o", "junit_family=xunit1", t]
        lim = 900 if t == NEWTEST else 300
        try:
            p = subprocess.run(cmd, cwd = ck, capture_output = True, text = True, encoding = "utf-8", errors = "replace",
                               env = env_for({"UNSLOTH_COMPILE_LOCATION": str(work / "ucache_t")}), timeout = lim)
            rc, out = p.returncode, p.stdout + p.stderr
        except subprocess.TimeoutExpired as e:
            o = e.stdout or ""
            o = o.decode("utf-8", "replace") if isinstance(o, bytes) else o
            rc, out = "timeout", o + f"\nTIMEOUT after {lim}s"
        cs = {}
        if junit.is_file():
            try:
                cs = _junit(junit)
            except Exception as ex:  # noqa: BLE001
                out += f"\nJUNIT {ex!r}"
        if not cs:
            cs = _verbose(out)
        rcs.append(rc)
        rec["per_file"][t] = {"rc": rc, "n": len(cs), "tail": out[-1500:]}
        rec["cases"].update(cs)
        save_partial = obs.setdefault("test_partial", {})
        save_partial[t] = rc
        save()
    rec["rc"] = 1 if any(r not in (0, 5) for r in rcs) else 0
    rec["timeouts"] = [t for t in present if rec["per_file"][t]["rc"] == "timeout"]
    rec["newtest_rc"] = (rec["per_file"].get(NEWTEST) or {}).get("rc")
    rec["tail"] = "\n".join(f"{t}: rc={v['rc']} n={v['n']}" for t, v in rec["per_file"].items())
    return rec


def cell():
    cw = work / "cell"
    cw.mkdir(exist_ok = True)
    f = cw / "cell.json"
    try:
        p = subprocess.run([a.python, "-u", str(HERE / "pr21061_cell.py"), "--out", str(f)], cwd = cw,
                           capture_output = True, text = True, encoding = "utf-8", errors = "replace",
                           env = env_for({"UNSLOTH_COMPILE_LOCATION": str(cw / "ucache")}), timeout = a.timeout)
        r = json.loads(f.read_text(encoding = "utf-8")) if f.is_file() else {"stage": "no_output"}
        r["rc"] = p.returncode
        r["stderr_tail"] = (p.stderr or "")[-2500:]
    except subprocess.TimeoutExpired:
        r = json.loads(f.read_text(encoding = "utf-8")) if f.is_file() else {}
        r["timeout"] = True
    return r


obs["head_commit"] = git("rev-parse", "HEAD")[1]
_sw = ck / "unsloth/kernels/swiglu.py"
obs["fix_in_tree"] = ("DW_row.to(tl.float32) * g_row.to(tl.float32)" in _sw.read_text(encoding = "utf-8", errors = "replace")) if _sw.is_file() else None
nt = ck / NEWTEST
obs["newtest_in_tree"] = nt.is_file()
if not nt.is_file():
    shutil.copyfile(HERE / "pr21061_data" / "test_glu_fp16_backward_overflow.py", nt)
    obs["newtest_copied_from_head"] = True
save()
obs["deps"] = deps()
save()
obs["test"] = run_tests()
save()
obs["cell"] = cell()
save()
