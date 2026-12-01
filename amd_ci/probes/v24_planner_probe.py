#!/usr/bin/env python3
"""Probe (V24): UNSLOTH_PARALLEL=auto's ROCm topology read and block swap gate on gfx1151, at one state.

OBSERVES only (JSON via --out). Per state, with the checkout and a pinned unsloth-zoo on PYTHONPATH:
  1. pytest of the planner tests (the head's test file at the base too, so the flip tests run on base code);
  2. v24_planner_cell.py: the real KFD topology, _xgmi_active / _gpu_link, the block swap gate;
  3. head only: v24_blockswap_cell.py with offload_layers 0 and 8 under UNSLOTH_FORCE_UMA=0 (block swap
     streaming on ROCm; the APU is treated as discrete so the loader streams).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
ZOO_URL = "https://github.com/unslothai/unsloth-zoo.git"
TESTS = ["tests/test_parallel_auto.py"]
KSEL = "xgmi or rocm or offload or nvlink or streamed"


def tail(p: Path, n = 3000):
    return p.read_text(encoding = "utf-8", errors = "replace")[-n:] if p.is_file() else ""


def run(cmd, log: Path, env = None, cwd = None, timeout = 3600):
    with open(log, "ab") as fh:
        fh.write(("\n$ " + " ".join(map(str, cmd)) + "\n").encode())
        fh.flush()
        try:
            return subprocess.run(cmd, stdout = fh, stderr = subprocess.STDOUT, env = env, cwd = cwd,
                                  timeout = timeout).returncode
        except subprocess.TimeoutExpired:
            return "timeout"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--zoo-sha", required = True)
    ap.add_argument("--model", default = "unsloth/Qwen3-0.6B")
    a = ap.parse_args()
    a.out = a.out.resolve()
    work = a.out.parent
    od = work / f"{a.state}_v24"
    od.mkdir(parents = True, exist_ok = True)
    py = sys.executable
    obs: dict = {"state": a.state, "python": py}

    def dump():
        a.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    obs["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = a.checkout, capture_output = True,
                                     text = True).stdout.strip()
    if a.state not in ("base", "head"):
        obs["_skipped"] = ["everything: only base and head are compared"]
        dump()
        return 0
    log = od / "setup.log"
    zoo = work / "zoo_pinned"
    if not (zoo / "unsloth_zoo").is_dir():
        run(["git", "clone", "-q", "--filter=blob:none", ZOO_URL, str(zoo)], log)
        run(["git", "checkout", "-q", a.zoo_sha], log, cwd = str(zoo))
    obs["zoo_sha"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = zoo, capture_output = True,
                                    text = True).stdout.strip()
    model_dir = work / "qwen3_06b"
    if not (model_dir / "config.json").is_file():
        code = ("import sys; from huggingface_hub import snapshot_download; "
                "snapshot_download(sys.argv[1], local_dir = sys.argv[2], allow_patterns = ['*.json', '*.safetensors', "
                "'*.txt', '*.model', 'merges.txt', 'vocab.json'])")
        obs["model_download_rc"] = run([py, "-c", code, a.model, str(model_dir)], log, timeout = 1800)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([a.checkout, str(zoo), env.get("PYTHONPATH", "")])
    for k in ("UNSLOTH_TRITON_FAST_LAUNCH", "UNSLOTH_COMPILE_DISABLE", "PYTEST_ADDOPTS", "TORCHDYNAMO_DISABLE"):
        env.pop(k, None)
    env.update(PYTHONIOENCODING = "utf-8", HF_HUB_OFFLINE = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1",
               HF_HUB_DISABLE_TELEMETRY = "1")
    code = ("import json, torch, triton, unsloth, unsloth_zoo, importlib.metadata as m\n"
            "p = torch.cuda.get_device_properties(0)\n"
            "d = {'torch': torch.__version__, 'hip': torch.version.hip, 'triton': triton.__version__,"
            " 'arch': getattr(p, 'gcnArchName', None), 'device': p.name, 'unsloth_file': unsloth.__file__,"
            " 'zoo_file': unsloth_zoo.__file__}\n"
            "try:\n from triton import knobs; d['amd_use_buffer_ops'] = bool(knobs.amd.use_buffer_ops)\n"
            "except Exception as e: d['amd_use_buffer_ops'] = repr(e)\n"
            "print('V24ENV' + json.dumps(d))\n")
    p = subprocess.run([py, "-c", code], env = env, capture_output = True, text = True, cwd = str(od))
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("V24ENV")), None)
    obs["env"] = json.loads(line[6:]) if line else {"error": (p.stderr or p.stdout)[-2000:]}
    dump()

    # 1. Tests (base runs the head's copy against base code).
    if a.state == "base":
        hd = Path(a.checkout).parent / "head"
        obs["tests_copied_from_head"] = []
        for t in TESTS:
            if (hd / t).is_file():
                shutil.copy2(hd / t, Path(a.checkout) / t)
                obs["tests_copied_from_head"].append(t)
    junit = od / "junit.xml"
    penv = dict(env)
    penv["CUDA_VISIBLE_DEVICES"] = ""
    penv["HIP_VISIBLE_DEVICES"] = ""
    rc = run([py, "-m", "pytest", "-q", "-rfEs", "-p", "no:cacheprovider", "-o", "addopts=", "--tb=short",
              f"--junitxml={junit}", "-k", KSEL, *TESTS], od / "pytest.log", env = penv, cwd = a.checkout, timeout = 2400)
    pt = {"rc": rc, "passed": [], "failed": [], "skipped": {}}
    if junit.is_file():
        for tc in ET.parse(junit).getroot().iter("testcase"):
            tid = f"{tc.get('classname')}::{tc.get('name')}"
            kinds = {c.tag for c in tc}
            if kinds & {"failure", "error"}:
                pt["failed"].append(tid)
            elif "skipped" in kinds:
                pt["skipped"][tid] = (next(c for c in tc if c.tag == "skipped").get("message") or "")[:200]
            else:
                pt["passed"].append(tid)
    pt["log_tail"] = tail(od / "pytest.log", 4000)
    obs["pytest"] = pt
    dump()

    def cell(script, tag, args = (), extra = None):
        e = dict(env)
        e.update(extra or {})
        e["UNSLOTH_COMPILE_LOCATION"] = str(od / f"cc_{tag}")
        out = od / f"{tag}.json"
        rc = run([py, "-u", str(HERE / script), str(out), *args], od / f"{tag}.log", env = e, cwd = str(od),
                 timeout = 1800)
        rec = json.loads(out.read_text(encoding = "utf-8")) if out.is_file() else {"missing_output": True}
        rec["rc"] = rc
        text = tail(od / f"{tag}.log", 200000)
        rec["offload_lines"] = [ln for ln in text.splitlines() if "offload_layers" in ln][:12]
        if rc != 0 or rec.get("error"):
            rec["log_tail"] = tail(od / f"{tag}.log", 3000)
        return rec

    obs["planner"] = cell("v24_planner_cell.py", "planner")
    dump()
    if a.state == "head":
        obs["blockswap"] = {}
        for n in ("0", "8"):
            obs["blockswap"][n] = cell("v24_blockswap_cell.py", f"blockswap_{n}", (str(model_dir), n),
                                       {"UNSLOTH_FORCE_UMA": "0"})
            dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
