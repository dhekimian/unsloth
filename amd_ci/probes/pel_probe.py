#!/usr/bin/env python3
"""Probe: Studio's Qwen-VL patch embed on gfx1151 at 16384 patches, each arm in a fresh process with a fresh, empty
MIOpen user db + cache and the default (NORMAL) find mode. Observes only; criteria/pel_criteria.py judges.

Per state: embed bf16 / fp32 / h3 (the state's tree installs its rewrite, or not, then the real transformers
Qwen3VLVisionPatchEmbed forward), a stock-conv reference per dtype under MIOPEN_FIND_MODE=FAST (fresh db), and the
whole Qwen3-VL-4B-dims vision tower (random weights) at a 128 x 128 grid. No token is read or passed.

  python pel_probe.py --state head --checkout <tree> --out obs.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SECRET_HINTS = ("TOKEN", "KEY", "SECRET", "PASSWORD", "CREDENTIAL")


def child_env(extra):
    env = {k: v for k, v in os.environ.items() if not any(h in k.upper() for h in SECRET_HINTS)}
    for k in ("MIOPEN_FIND_MODE", "MIOPEN_FIND_ENFORCE", "MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR"):
        env.pop(k, None)
    env.update({k: str(v) for k, v in extra.items()})
    return env


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--n", type = int, default = 16384)
    a = ap.parse_args()
    out = Path(a.out)
    backend = Path(a.checkout).resolve() / "studio" / "backend"
    work = out.parent / f"pel_{a.state}"
    work.mkdir(parents = True, exist_ok = True)
    scratch = Path(os.environ.get("RUNNER_TEMP") or work) / f"pel_db_{a.state}_{os.getpid()}"
    obs: dict = {"state": a.state, "backend": str(backend), "arms": {}}

    def save():
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
        os.replace(tmp, out)

    arms = [("ref_bf16", "ref", "bf16", True), ("ref_fp32", "ref", "fp32", True), ("ref_h3", "ref", "h3", True),
            ("embed_bf16", "embed", "bf16", False), ("embed_fp32", "embed", "fp32", False),
            ("embed_h3", "embed", "h3", False), ("encode", "encode", "bf16", False)]
    for name, mode, dt, fast in arms:
        db = scratch / name
        (db / "user").mkdir(parents = True, exist_ok = True)
        (db / "cache").mkdir(parents = True, exist_ok = True)
        pre = sorted(str(p) for p in db.rglob("*") if p.is_file())
        env = {"MIOPEN_USER_DB_PATH": db / "user", "MIOPEN_CUSTOM_CACHE_DIR": db / "cache"}
        if fast:
            env["MIOPEN_FIND_MODE"] = "FAST"
        jo, to, lo = work / f"{name}.json", work / f"{name}.pt", work / f"{name}.log"
        cmd = [sys.executable, "-u", str(HERE / "pel" / "pel_child.py"), mode, "--backend", str(backend),
               "--n", str(a.n), "--dtype", dt, "--out", str(jo),
               "--device", os.environ.get("PEL_SELFTEST_DEVICE", "cuda")]
        if mode != "encode":
            cmd += ["--tensor", str(to)]
        t = time.time()
        with open(lo, "wb") as fh:
            try:
                rc = subprocess.run(cmd, stdout = fh, stderr = subprocess.STDOUT, env = child_env(env),
                                    timeout = 1500).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        r = {"rc": rc, "wall_s": round(time.time() - t, 1), "find_mode": "FAST" if fast else "default (unset)",
             "db_files_before": pre, "db_files_after": len([p for p in db.rglob("*") if p.is_file()])}
        if jo.is_file():
            r.update(json.loads(jo.read_text(encoding = "utf-8")))
        r["log_tail"] = lo.read_text(encoding = "utf-8", errors = "replace")[-1500:]
        obs["arms"][name] = r
        save()
    try:
        import torch
        for dt in ("bf16", "fp32", "h3"):
            e, f = work / f"embed_{dt}.pt", work / f"ref_{dt}.pt"
            if e.is_file() and f.is_file():
                x, y = torch.load(e), torch.load(f)
                d = (x.double() - y.double()).abs()
                obs["arms"][f"embed_{dt}"]["vs_fast_conv"] = {
                    "bitwise": bool(torch.equal(x, y)), "maxabs": float(d.max()), "ref_absmax": float(y.double().abs().max()),
                    "dtype": str(x.dtype), "ref_dtype": str(y.dtype), "shape": list(x.shape)}
        for p in work.glob("*.pt"):
            p.unlink()
    except Exception as exc:  # noqa: BLE001
        obs["compare_error"] = repr(exc)
    save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
