#!/usr/bin/env python3
"""Probe: can the merged Qwen-Image-2.1 fused q/k RMSNorm + RoPE + K/V pack kernel (#20362, 068d29f8aa) run on this
AMD GPU? Observes only; criteria/q21k.py judges. Writes JSON to --out, never stdout.

Measured from the head state (the #20362 merge commit; nothing there changes later on main). Base = its parent, where
the module does not exist: recorded and skipped.

  perop  q21k/perop.py in a fresh child: the ROCm gate bypassed in that process only (no checkout edit), the stock
         kernel through the shipped verdict(), a search over HIP variants (q21k/q21kvar.py) for a bitwise match of
         the eager chain, real shapes + per-call device time with the winner.
  e2e    only when perop found a bf16 winner: Studio Qwen-Image-2.1 (unsloth/Qwen-Image-2.1) 1024^2, 25 steps, Studio
         defaults, ABBA M1 K1 K2 M2, one fresh process per arm (q21k/arm.py). M = the checkout as merged (kernel off on
         ROCm), K = the same checkout with q21k/q21kpatch.py (gate bypass + winner kernel). LPIPS / identity per prompt.

No token or secret is read or passed: children drop every *TOKEN* / *SECRET* / *PASSWORD* / *API_KEY* variable and
the model fetch is token=False.

  python q21k_probe.py --state head --checkout states/head --out obs_head.json [--no-e2e] [--prompts 4]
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
K = HERE / "q21k"
REPO = "unsloth/Qwen-Image-2.1"
SECRET = ("TOKEN", "SECRET", "PASSWORD", "API_KEY")


def child_env(extra = None, hf_home = None) -> dict:
    env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in SECRET) and k != "PYTHONPATH"}
    env.update({"PYTHONUNBUFFERED": "1", "UNSLOTH_DISABLE_AUTO_UPDATES": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                "HF_HUB_ETAG_TIMEOUT": "60", "HF_HUB_DOWNLOAD_TIMEOUT": "120", "PYTHONIOENCODING": "utf-8",
                "UNSLOTH_DIFFUSION_ALLOW_OVERSIZED_LOAD": "1"})
    if hf_home is not None:
        env["HF_HOME"] = str(hf_home)
    env.update(extra or {})
    return env


def run_child(cmd, log: Path, env, timeout, cwd = None):
    t = time.time()
    with open(log, "a", encoding = "utf-8") as fh:
        fh.write(f"\n=== {' '.join(map(str, cmd))}\n")
        fh.flush()
        try:
            rc = subprocess.run(cmd, stdout = fh, stderr = subprocess.STDOUT, env = env, timeout = timeout,
                                cwd = cwd).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    return rc, round(time.time() - t, 1)


def fetch(hf_home: Path, log: Path) -> dict:
    code = ("import sys, time; from huggingface_hub import snapshot_download\n"
            "t=time.time()\n"
            "for i in range(6):\n"
            "    try:\n"
            "        p=snapshot_download(sys.argv[1], ignore_patterns=['assets/*','*.png','*.jpg'], token=False,"
            " max_workers=8); break\n"
            "    except Exception as e:\n"
            "        print('retry', i, repr(e)[:300], flush=True); time.sleep(20)\n"
            "else:\n"
            "    raise SystemExit(3)\n"
            "print('FETCHED', p, round(time.time()-t,1), flush=True)\n")
    rc, s = run_child([sys.executable, "-c", code, REPO], log, child_env(hf_home = hf_home), 5400)
    return {"rc": rc, "seconds": s}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--no-e2e", action = "store_true")
    ap.add_argument("--prompts", type = int, default = 4)
    ap.add_argument("--warmup", type = int, default = 2)
    ap.add_argument("--steps", type = int, default = 25)
    ap.add_argument("--arms", default = "M1,K1,K2,M2")
    ap.add_argument("--tune", action = "store_true", help = "per-op launch-config sweep (ROWS x warps) + fp16 diag")
    ap.add_argument("--e2e-gate", type = float, default = 0.0,
                    help = "with --tune: run e2e only when the best tuned fused time <= this x the compiled chain")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    obs: dict = {"state": a.state, "platform": sys.platform, "args": vars(a)}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    tree = Path(a.checkout).resolve()
    backend = tree / "studio" / "backend"
    mod = backend / "core" / "inference" / "diffusion_qwenimage21_qkrope.py"
    obs["module_present"] = mod.is_file()
    if a.state != "head" or not mod.is_file():
        obs["_skipped"] = ["perop", "e2e"]
        obs["skipped"] = "measured at the head state only" if a.state != "head" else "module absent"
        save()
        return 0
    work = out.parent / "q21kwork"
    work.mkdir(parents = True, exist_ok = True)
    log = out.parent / "q21k_children.log"
    root = Path(os.environ.get("AMD_CI_WORK") or work)
    hf_home = root / "hf_q21k"

    # ------------------------------------------------------------------ per-op
    po = work / "perop.json"
    rc, s = run_child([sys.executable, "-u", str(K / "perop.py"), "--backend", str(backend), "--out", str(po),
                       "--work", str(work / "variants")] + (["--tune"] if a.tune else []), log, child_env(), 2700,
                      cwd = str(backend))
    try:
        obs["perop"] = json.loads(po.read_text(encoding = "utf-8"))
    except Exception as exc:  # noqa: BLE001
        obs["perop"] = {"error": f"no perop json: {exc}"}
    obs["perop_rc"], obs["perop_s"] = rc, s
    save()
    win = ((obs["perop"].get("winner") or {}).get("torch.bfloat16"))
    if a.no_e2e:
        obs["_skipped"] = ["e2e"]
        obs["e2e_skipped"] = "--no-e2e"
        save()
        return 0
    if not win:
        obs["e2e_skipped"] = "no bf16 bitwise winner in the per-op step"
        save()
        return 0
    best = obs["perop"].get("tune_best") or {}
    if a.e2e_gate > 0:
        cm, fm = best.get("compiled_ms"), best.get("median_ms")
        if not (cm and fm and fm <= a.e2e_gate * cm):
            obs["e2e_skipped"] = f"tuned fused {fm} ms is not <= {a.e2e_gate} x compiled {cm} ms"
            obs["_skipped"] = ["e2e"]
            save()
            return 0

    # ------------------------------------------------------------------ end to end, ABBA
    obs["fetch"] = fetch(hf_home, log)
    save()
    arms_dir = work / "arms"
    arms_dir.mkdir(exist_ok = True)
    patch = json.dumps({"spec": win["spec"], "fusion": win["fusion"], "work": str(work / "variants_arm"),
                        "rows": best.get("rows"), "warps": best.get("warps")})
    obs["arms"] = {}
    for tag in [x for x in a.arms.split(",") if x]:
        extra = {"Q21K_PATCH": patch} if tag.startswith("K") else {}
        cmd = [sys.executable, "-u", str(K / "arm.py"), "--root", str(backend), "--kind", "image", "--model", REPO,
               "--tag", f"q21_{tag}", "--out", str(arms_dir), "--load", json.dumps({"model_kind": "pipeline"}),
               "--gen", json.dumps({"width": 1024, "height": 1024, "steps": a.steps, "guidance": 1.0}),
               "--prompts", str(a.prompts), "--warmup", str(a.warmup), "--tf", "none", "--prof-step", "-1"]
        alog = arms_dir / f"q21_{tag}.log"
        rc, s = run_child(cmd, alog, child_env(extra, hf_home), 5400, cwd = str(backend))
        try:
            rec = json.loads((arms_dir / f"q21_{tag}" / "record.json").read_text(encoding = "utf-8"))
        except Exception as exc:  # noqa: BLE001
            rec = {"verdict": "error", "error": f"no record: {exc}"[:300]}
        for k in ("proc_load", "proc_end", "proc_dropped", "shapes", "i8_log", "flags_load", "flags_end",
                  "dispatch_status_load", "dispatch_status", "int8_status_load", "int8_status"):
            rec.pop(k, None)
        text = alog.read_text(encoding = "utf-8", errors = "replace") if alog.is_file() else ""
        rec["q21k_lines"] = [x[:600] for x in text.splitlines()
                             if any(t in x for t in ("q21_qkrope", "q21_dense_fused", "q21_convrot", "compile",
                                                     "Traceback", "Error"))][:80]
        rec["log_tail"] = text[-2500:]
        rec.update({"rc": rc, "arm_seconds": s})
        obs["arms"][tag] = rec
        save()
    # identity / LPIPS per prompt index
    sc_log = work / "score.log"
    for inst in ([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "lpips"],
                 ["uv", "pip", "install", "-q", "--python", sys.executable, "--no-deps", "lpips"]):
        try:
            if subprocess.run(inst, capture_output = True, timeout = 600).returncode == 0:
                break
        except Exception:  # noqa: BLE001
            continue
    rc, _ = run_child([sys.executable, "-u", str(K / "score.py"), "--out", str(arms_dir), "--family", "q21",
                       "--ref", "M1", "--pairs", "K1:M1,M2:M1,K2:K1,K2:M2,K1:M2", "--kind", "image"], sc_log,
                      child_env(hf_home = hf_home), 1800)
    try:
        obs["scores"] = json.loads((arms_dir / "scores_q21.json").read_text(encoding = "utf-8"))
    except Exception as exc:  # noqa: BLE001
        obs["scores"] = {"error": repr(exc)[:300], "rc": rc,
                         "tail": sc_log.read_text(encoding = "utf-8", errors = "replace")[-1500:]
                         if sc_log.is_file() else ""}
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
