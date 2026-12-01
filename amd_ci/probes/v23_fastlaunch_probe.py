#!/usr/bin/env python3
"""Probe (V23): Triton fast launcher on ROCm gfx1151, at one state of the unsloth checkout.

OBSERVES only (JSON via --out). Per state, with the checkout and a pinned unsloth-zoo on PYTHONPATH:
  1. pytest of the fast-launch tests (the head's copies at the base too, so the flip test runs on base code);
  2. v23_micro_cell.py: eager RMSNorm / LayerNorm per-call wall time, output / grad digests, cache hits;
     base twice (A/A), head with the fast launcher on and with UNSLOTH_TRITON_FAST_LAUNCH=0, alternating;
  3. v23_train_cell.py: Qwen3-0.6B bf16 LoRA steps, the same arms (base 2, head off / on alternating x3).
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
TESTS = ["tests/test_triton_launch.py", "tests/test_triton_launch_rocm_key.py", "tests/test_norm_fast_launch.py"]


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
    ap.add_argument("--train-repeats", type = int, default = 3)
    a = ap.parse_args()
    a.out = a.out.resolve()
    work = a.out.parent
    od = work / f"{a.state}_v23"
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
            "print('V23ENV' + json.dumps(d))\n")
    p = subprocess.run([py, "-c", code], env = env, capture_output = True, text = True, cwd = str(od))
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("V23ENV")), None)
    obs["env"] = json.loads(line[6:]) if line else {"error": (p.stderr or p.stdout)[-2000:]}
    dump()

    # 1. Tests (base runs the head's copies against base code).
    if a.state == "base":
        head = Path(a.checkout).parent / "head"
        copied = []
        for t in TESTS:
            if (head / t).is_file():
                shutil.copy2(head / t, Path(a.checkout) / t)
                copied.append(t)
        obs["tests_copied_from_head"] = copied
    junit = od / "junit.xml"
    rc = run([py, "-m", "pytest", "-q", "-rfEs", "-p", "no:cacheprovider", "-o", "addopts=", "--tb=short",
              f"--junitxml={junit}", *TESTS], od / "pytest.log", env = env, cwd = a.checkout, timeout = 1800)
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

    # 2. Micro, 3. training: arms alternate inside a state.
    def cell(script, tag, fast, args = ()):
        e = dict(env)
        if fast is not None:
            e["UNSLOTH_TRITON_FAST_LAUNCH"] = fast
        e["UNSLOTH_COMPILE_LOCATION"] = str(od / f"cc_{tag}")
        out = od / f"{tag}.json"
        rc = run([py, "-u", str(HERE / script), str(out), *args], od / f"{tag}.log", env = e, cwd = str(od),
                 timeout = 1800)
        rec = json.loads(out.read_text(encoding = "utf-8")) if out.is_file() else {"missing_output": True}
        rec["rc"] = rc
        if rc != 0 or rec.get("error"):
            rec["log_tail"] = tail(od / f"{tag}.log", 3000)
        return rec

    arms = ([("base", None)] * 2) if a.state == "base" else [("off", "0"), ("on", "1")] * a.train_repeats
    obs["micro"] = []
    for i, (arm, fast) in enumerate(arms[:4]):
        r = cell("v23_micro_cell.py", f"micro_{arm}_{i}", fast)
        r["arm"] = arm
        obs["micro"].append(r)
        dump()
    obs["train"] = []
    for i, (arm, fast) in enumerate(arms):
        r = cell("v23_train_cell.py", f"train_{arm}_{i}", fast, (str(model_dir), "30", "1", "512"))
        r["arm"] = arm
        obs["train"].append(r)
        dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
