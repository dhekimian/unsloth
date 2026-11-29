#!/usr/bin/env python3
"""Probe: run-to-run determinism of Qwen-Image-2.1 W8A8 on gfx1151 (observes only; criteria/rwd.py judges). Every
process is fresh and runs rwd/arm.py from the head checkout: a fixed (prompt, seed) plan with per-stage tensor hashes
(text encoder, every denoiser call in/out, VAE in/out, image), then fixed-input repeats and the autotune picks.
No token is read or passed (fetches are token-free, child envs drop every *TOKEN* / *SECRET* variable).

  --procs TAG:WIDTH:STEPS[:env=K=V;K=V],...   one fresh process each, in order
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RV = HERE / "rwd"
sys.path.insert(0, str(HERE))
from i8auto_probe import arm_env, fetch  # noqa: E402

REPO = "Qwen/Qwen-Image-2.1"
IGNORE = ["*.png", "*.jpg", "*.webp", "assets/*"]


def parse_procs(raw: str) -> list:
    out = []
    for tok in [t for t in raw.split(",") if t]:
        parts = tok.split(":")
        env, tree, hooks = {}, "head", True
        for extra in parts[3:]:
            if extra.startswith("env="):
                for kv in extra[4:].split(";"):
                    if "=" in kv:
                        k, v = kv.split("=", 1)
                        env[k] = v
            elif extra.startswith("tree="):
                tree = extra[5:]
            elif extra == "nohooks":
                hooks = False
            elif extra == "lite":
                hooks = "lite"
            elif extra == "ref":
                hooks = "ref"
            elif extra == "startup":
                env["__startup"] = "1"
        out.append({"tag": parts[0], "width": int(parts[1]), "steps": int(parts[2]), "env": env, "tree": tree,
                    "hooks": hooks})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--procs", default = "S1:512:4,S2:512:4,S3:512:4")
    ap.add_argument("--plan", default = "0:0,1:1,2:2")
    ap.add_argument("--warmup", type = int, default = 2)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    obs: dict = {"state": a.state, "platform": sys.platform, "args": vars(a)}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    try:
        import torch
        obs["env"] = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None),
                      "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None),
                      "python": sys.version.split()[0]}
    except Exception as exc:  # noqa: BLE001
        obs["env_error"] = repr(exc)[:500]
    if a.state != "head":
        obs["skipped"] = "measured from the head step only"
        save()
        return 0
    head = Path(a.checkout).resolve()
    work = out.parent / "rwdwork"
    work.mkdir(parents = True, exist_ok = True)
    hf_home = Path(os.environ.get("AMD_CI_WORK") or work) / "hf_rwd"
    got = fetch(REPO, IGNORE, hf_home, obs.setdefault("fetch", []))
    if got["rc"] != 0:
        obs["error"] = "fetch failed"
        save()
        return 0
    obs["trees_exist"] = {"head": head.is_dir(), "base": (head.parent / "base").is_dir()}
    obs["procs"] = {}
    for spec in parse_procs(a.procs):
        backend = (head if spec["tree"] == "head" else head.parent / "base") / "studio" / "backend"
        tag = spec["tag"]
        gen = {"width": spec["width"], "height": spec["width"], "steps": spec["steps"]}
        cmd = [sys.executable, "-u", str(RV / "arm.py"), "--root", str(backend), "--model", REPO, "--tag", tag,
               "--out", str(work), "--load", json.dumps({"model_kind": "pipeline"}), "--gen", json.dumps(gen),
               "--plan", a.plan, "--warmup", str(a.warmup)] + ({True: [], False: ["--no-hooks"], "lite": ["--lite"], "ref": ["--ref"]}[spec["hooks"]]) + (["--startup"] if spec["env"].pop("__startup", None) else [])
        log = work / f"{tag}.log"
        t0 = time.time()
        try:
            with open(log, "w", encoding = "utf-8") as fh:
                rc = subprocess.run(cmd, cwd = backend, stdout = fh, stderr = subprocess.STDOUT,
                                    env = arm_env(hf_home, spec["env"]), timeout = 5400).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
        try:
            rec = json.loads((work / tag / "record.json").read_text(encoding = "utf-8"))
        except Exception as exc:  # noqa: BLE001
            rec = {"verdict": "error", "error": f"no record: {exc}"[:300]}
        rec.update({"rc": rc, "proc_s": round(time.time() - t0, 1), "spec": spec})
        text = log.read_text(encoding = "utf-8", errors = "replace") if log.is_file() else ""
        rec["log_tail"] = text[-2500:]
        obs["procs"][tag] = rec
        save()
    shutil.rmtree(hf_home / "hub", ignore_errors = True)
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
