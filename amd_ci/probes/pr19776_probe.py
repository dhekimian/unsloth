#!/usr/bin/env python3
"""PR 19776 (Windows APU carve-out in the shared-pool GPU cap), one state. Observes only; JSON via --out.

0. Environment once per job (marker beside the interpreter): Studio backend requirements + psutil + pytest
   into the current interpreter (Windows: the job venv the workflow put ROCm torch in; Linux: the Studio venv).
1. GGUF header of unsloth/Qwen3-30B-A3B-GGUF Q4_K_M (16 MiB range download; size passed explicitly), cached.
2. pr19776_cell.py once per scenario (real, ramhold, reporter), one process each, the state's
   studio/backend first on sys.path.
3. pytest of --tests at this state (absent files recorded), one process.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIN = sys.platform == "win32"
GGUF_URL = "https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf"
GGUF_SIZE = 18556686912
CLEAR = ("PYTEST_ADDOPTS", "GGML_CUDA_ENABLE_UNIFIED_MEMORY", "UNSLOTH_ENABLE_UNIFIED_MEMORY",
         "LLAMA_SERVER_PATH", "UNSLOTH_LLAMA_CPP_PATH")


def sh(cmd, log: Path, timeout = 3600, env = None, cwd = None):
    with open(log, "ab") as fh:
        fh.write(("\n$ " + " ".join(map(str, cmd)) + "\n").encode("utf-8"))
        fh.flush()
        try:
            return subprocess.run(cmd, stdout = fh, stderr = subprocess.STDOUT, timeout = timeout, env = env,
                                  cwd = cwd).returncode
        except subprocess.TimeoutExpired:
            return "timeout"


def tail(p: Path, n = 2500):
    return p.read_text(encoding = "utf-8", errors = "replace")[-n:] if p.is_file() else ""


def state_env() -> dict:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    for k in CLEAR:
        env.pop(k, None)
    env.update({"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
    return env


def pip_cmd(py: str) -> list:
    uv = shutil.which("uv")
    if uv and not WIN:
        return [uv, "pip", "install", "--python", py]
    return [py, "-m", "pip", "install", "-q", "--disable-pip-version-check"]


def build_env(checkout: str, work: Path) -> dict:
    py = sys.executable
    marker = Path(sys.prefix) / ".p19776_ready"
    info = {"python": py}
    if marker.is_file():
        info["reused"] = True
        return info
    log = work / "env_build.log"
    req = Path(checkout) / "studio" / "backend" / "requirements" / "studio.txt"
    cmd = pip_cmd(py) + ["psutil", "pytest", "pytest-timeout", "pytest-asyncio"]
    if req.is_file() and WIN:
        cmd += ["-r", str(req)]
    rc = sh(cmd, log, timeout = 2400)
    info["pip_rc"] = rc
    if rc != 0:
        info["log_tail"] = tail(log)
        # Retry without the requirements file: the probe only needs the backend's import set.
        rc2 = sh(pip_cmd(py) + ["psutil", "pytest", "pytest-timeout", "pytest-asyncio",
                  "structlog", "httpx", "rich", "click", "zstandard", "brotli", "attrs", "pygments", "pyyaml",
                  "fastapi", "pydantic", "huggingface_hub"], log, timeout = 1200)
        info["pip_fallback_rc"] = rc2
    marker.write_text("ok", encoding = "utf-8")
    return info


def fetch_gguf(work: Path) -> dict:
    dest = work / "qwen3_30b_a3b_q4km_head.gguf"
    if dest.is_file() and dest.stat().st_size == 16 * 2**20:
        return {"path": str(dest), "cached": True}
    try:
        req = urllib.request.Request(GGUF_URL, headers = {"Range": "bytes=0-16777215",
                                                          "User-Agent": "amd-ci-probe"})
        data = urllib.request.urlopen(req, timeout = 300).read()
        dest.write_bytes(data)
        return {"path": str(dest), "bytes": len(data)}
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def run_cell(checkout: str, out_dir: Path, state: str, scenario: str, gguf: dict) -> dict:
    out = out_dir / f"cell_{state}_{scenario}.json"
    log = out_dir / f"cell_{state}_{scenario}.log"
    cmd = [sys.executable, "-u", str(HERE / "pr19776_cell.py"), "--backend-dir",
           str(Path(checkout) / "studio" / "backend"), "--out", str(out), "--scenario", scenario]
    if gguf.get("path"):
        cmd += ["--gguf", gguf["path"], "--gguf-size-bytes", str(GGUF_SIZE)]
    rc = sh(cmd, log, timeout = 1200, env = state_env())
    rec: dict = {"rc": rc}
    if out.is_file():
        try:
            rec.update(json.loads(out.read_text(encoding = "utf-8")))
        except Exception as e:  # noqa: BLE001
            rec["parse_error"] = repr(e)
    else:
        rec["missing_output"] = True
    rec["log_tail"] = tail(log, 1500)
    return rec


def run_pytest(checkout: str, out_dir: Path, state: str, tests: list[str]) -> dict:
    backend = Path(checkout) / "studio" / "backend"
    present = [t for t in tests if (backend / t).is_file()]
    absent = [t for t in tests if t not in present]
    junit = out_dir / f"junit_{state}.xml"
    log = out_dir / f"pytest_{state}.log"
    rec: dict = {"present": present, "absent_at_this_state": absent}
    if not present:
        rec["rc"] = None
        return rec
    importlib.invalidate_caches()
    tmo = ["--timeout=600"] if importlib.util.find_spec("pytest_timeout") else []
    cmd = [sys.executable, "-m", "pytest", "-q", "-rfE", "--tb=short", "-p", "no:cacheprovider",
           *tmo, f"--junitxml={junit}", *present]
    rec["rc"] = sh(cmd, log, timeout = 3000, env = state_env(), cwd = str(backend))
    failed, errors, n = [], [], {"passed": 0, "failed": 0, "skipped": 0, "error": 0}
    if junit.is_file():
        try:
            for tc in ET.parse(junit).getroot().iter("testcase"):
                tid = f"{tc.get('classname')}::{tc.get('name')}"
                if tc.find("failure") is not None:
                    failed.append(tid)
                    n["failed"] += 1
                elif tc.find("error") is not None:
                    errors.append(tid)
                    n["error"] += 1
                elif tc.find("skipped") is not None:
                    n["skipped"] += 1
                else:
                    n["passed"] += 1
        except Exception as e:  # noqa: BLE001
            rec["junit_error"] = repr(e)
    rec.update({"failed": failed, "errors": errors, **{f"n_{k}": v for k, v in n.items()}})
    rec["log_tail"] = tail(log, 2500)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--tests", nargs = "*", default = [])
    ap.add_argument("--scenarios", default = "real,ramhold,reporter")
    args = ap.parse_args()
    out_dir = args.out.parent
    out_dir.mkdir(parents = True, exist_ok = True)
    work = out_dir.parent
    obs: dict = {"state": args.state, "checkout": args.checkout, "platform": sys.platform}
    try:
        head = subprocess.run(["git", "-C", args.checkout, "rev-parse", "HEAD"], capture_output = True,
                              text = True).stdout.strip()
        obs["sha"] = head
    except Exception:
        pass
    obs["env"] = build_env(args.checkout, work)
    obs["gguf"] = fetch_gguf(work.parent)
    obs["cells"] = {}
    for sc in [s for s in args.scenarios.split(",") if s]:
        obs["cells"][sc] = run_cell(args.checkout, out_dir, args.state, sc, obs["gguf"])
    obs["pytest"] = run_pytest(args.checkout, out_dir, args.state, args.tests)
    args.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
