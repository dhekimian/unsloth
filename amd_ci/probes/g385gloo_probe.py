#!/usr/bin/env python3
"""G385 probe: Windows ROCm torch, 2 ranks over gloo on one GPU. Observes only; JSON to --out.

Cells (each = 2 rank processes of g385gloo_cell.py, with a timeout, so a native crash is recorded as an
exit code instead of killing the job):
  raw_{allreduce,allgather,reduce_scatter}_{cuda,cpu}   raw torch collectives
  fsdp_{cuda,cpu}                                       torch fully_shard, one fwd / bwd / step
  unsloth_gpu                                           unsloth native FSDP2 shard_model, GPU visible
  unsloth_cpuenv                                        same with ACCELERATE_USE_CPU=1 (the named workaround)
Then pytest over tests/test_fsdp2_native_windows_rocm_gloo.py when the state has it.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CELLS = {
    "raw_allreduce_cpu": ("raw_allreduce", "cpu", {}),
    "raw_allreduce_cuda": ("raw_allreduce", "cuda", {}),
    "raw_allgather_cpu": ("raw_allgather", "cpu", {}),
    "raw_allgather_cuda": ("raw_allgather", "cuda", {}),
    "raw_reduce_scatter_cpu": ("raw_reduce_scatter", "cpu", {}),
    "raw_reduce_scatter_cuda": ("raw_reduce_scatter", "cuda", {}),
    "fsdp_cpu": ("fsdp", "cpu", {}),
    "fsdp_cuda": ("fsdp", "cuda", {}),
    "unsloth_gpu": ("unsloth", "cuda", {}),
    "unsloth_cpuenv": ("unsloth", "cpu", {"ACCELERATE_USE_CPU": "1"}),
}
TEST = "tests/test_fsdp2_native_windows_rocm_gloo.py"
TIMEOUT = 300


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _env(checkout, extra):
    env = dict(os.environ)
    for k in ("ACCELERATE_USE_CPU", "UNSLOTH_FSDP2_ALLOW_WINDOWS_ROCM_GLOO", "UNSLOTH_FSDP2_BACKEND",
              "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env.pop(k, None)
    env["UNSLOTH_FSDP2"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.update(extra)
    return env


def run_cell(checkout, name, out_dir, state, python):
    mode, device, extra = CELLS[name]
    port = _port()
    procs, logs, outs = [], [], []
    t0 = time.time()
    for rank in range(2):
        out = out_dir / f"cell_{state}_{name}_r{rank}.json"
        log = out_dir / f"cell_{state}_{name}_r{rank}.log"
        out.unlink(missing_ok = True)
        fh = open(log, "wb")
        cmd = [python, "-u", str(HERE / "g385gloo_cell.py"), "--mode", mode, "--device", device,
               "--rank", str(rank), "--port", str(port), "--checkout", checkout, "--out", str(out)]
        procs.append(subprocess.Popen(cmd, cwd = str(out_dir), env = _env(checkout, extra), stdout = fh,
                                      stderr = subprocess.STDOUT))
        logs.append((log, fh))
        outs.append(out)
    rcs = []
    for p in procs:
        left = max(1.0, TIMEOUT - (time.time() - t0))
        try:
            rcs.append(p.wait(timeout = left))
        except subprocess.TimeoutExpired:
            p.kill()  # this cell's own rank process, by its Popen handle
            p.wait()
            rcs.append("timeout")
    rec = {"mode": mode, "device": device, "env": extra, "rcs": rcs,
           "rcs_hex": [hex(r & 0xFFFFFFFF) if isinstance(r, int) else r for r in rcs],
           "seconds": round(time.time() - t0, 1), "ranks": []}
    for (log, fh), out in zip(logs, outs):
        fh.close()
        r = {}
        if out.is_file():
            try:
                r = json.loads(out.read_text(encoding = "utf-8"))
            except Exception as e:  # noqa: BLE001
                r = {"parse_error": repr(e)}
        else:
            r = {"missing_output": True}
        text = log.read_text(encoding = "utf-8", errors = "replace")
        r["access_violation_in_log"] = "0xC0000005" in text
        r["gloo_frames"] = [ln.strip()[:240] for ln in text.splitlines() if "ProcessGroupGloo" in ln][:4]
        r["log_tail"] = text[-2000:]
        rec["ranks"].append(r)
    rec["last_stages"] = [(r.get("stages") or ["<none>"])[-1] for r in rec["ranks"]]
    rec["all_clean"] = all(x == 0 for x in rcs) and all(s == "exit_clean" for s in rec["last_stages"])
    rec["refused"] = all(r.get("refused") for r in rec["ranks"])
    rec["crashed"] = any(not (isinstance(x, int) and x in (0, 2)) for x in rcs)
    return rec


def run_pytest(checkout, out_dir, state, python):
    if not (Path(checkout) / TEST).exists():
        return {"absent": True}
    cmd = [python, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rfEs", TEST]
    try:
        p = subprocess.run(cmd, cwd = checkout, env = _env(checkout, {}), capture_output = True, text = True,
                           encoding = "utf-8", errors = "replace", timeout = 600)
        rc, out = p.returncode, (p.stdout or "") + "\n--- stderr ---\n" + (p.stderr or "")
    except subprocess.TimeoutExpired:
        rc, out = "timeout", ""
    (out_dir / f"pytest_{state}.log").write_text(out, encoding = "utf-8")
    return {"rc": rc, "tail": out[-2500:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--python", default = sys.executable)
    args = ap.parse_args()
    args.out = args.out.resolve()
    out_dir = args.out.parent
    obs = {"state": args.state, "checkout": args.checkout, "runner_name": os.environ.get("RUNNER_NAME"),
           "computername": os.environ.get("COMPUTERNAME"), "platform": sys.platform}
    obs["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = args.checkout, capture_output = True,
                                     text = True, encoding = "utf-8", errors = "replace").stdout.strip()
    try:
        import transformers  # noqa: F401
    except Exception:
        r = subprocess.run([args.python, "-m", "pip", "install", "-q", "transformers"], capture_output = True,
                           text = True, encoding = "utf-8", errors = "replace")
        obs["pip_transformers_rc"] = r.returncode
    obs["cells"] = {}
    if args.state == "merge":
        obs["_skipped"] = ["merge state not exercised"]
    else:
        for name in CELLS:
            obs["cells"][name] = run_cell(args.checkout, name, out_dir, args.state, args.python)
            args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
        obs["pytest"] = run_pytest(args.checkout, out_dir, args.state, args.python)
    args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
