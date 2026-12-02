#!/usr/bin/env python3
"""Probe (gfx1151 ROCm attention layout; observes only, judged by criteria/rlayout_measure.py).

Both states: which q/k layouts the tree's own diffusers dispatch hands SDPA on this GPU (rlayout/layout_bench.py
--engage-only), as JSON.
Head state only (its sibling ``base`` checkout ran first):
  bench    rlayout/layout_bench.py on the head tree: Studio main's call (q strided, k/v copied) vs q/k/v copied vs
           heads-major projections vs compiled, at the 1024^2 / 768^2 / 512^2 DiT joint sequences, copies included
  renders  (--families, Windows) per family, fresh-process arms through Studio at its defaults (1024^2), order
           B0 H0 (throwaway warm arms, 1 render) B1 H1 H2 B2 (--prompts timed renders each, fixed seeds), then
           LPIPS / PSNR / equality of every arm vs B1 (wintiers/score.py)
No token is used (every HF token variable is dropped); public unsloth/* weights only.

  python rlayout_probe.py --state head --checkout states/head --out obs_head.json [--families klein,q21]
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
sys.path.insert(0, str(HERE))
TOOLS = HERE / "rlayout"
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN")
FAMILIES = {
    "klein": {"repo": "unsloth/flux-3-image-klein", "kind": "image", "ignore": ["*.png", "*.jpg", "variants/*"],
              "load": {}, "gen": {"width": 1024, "height": 1024}, "warmup": 1},
    "q21": {"repo": "unsloth/Qwen-Image-2.1", "kind": "image", "ignore": ["*.png", "*.jpg", "*.webp", "assets/*"],
            "load": {}, "gen": {"width": 1024, "height": 1024}, "warmup": 3},
}


def run_step(cmd: list, log: Path, timeout: int, cwd: str | None = None) -> dict:
    t0 = time.time()
    try:
        with open(log, "w", encoding = "utf-8") as fh:
            rc = subprocess.run(cmd, stdout = fh, stderr = subprocess.STDOUT, timeout = timeout, cwd = cwd).returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    text = log.read_text(encoding = "utf-8", errors = "replace") if log.is_file() else ""
    return {"rc": rc, "seconds": round(time.time() - t0, 1), "tail": text[-2500:]}


def bench(backend: Path, logs: Path, name: str, extra: list, timeout: int) -> tuple:
    js = logs / f"{name}.json"
    run = run_step([sys.executable, "-u", str(TOOLS / "layout_bench.py"), "--backend", str(backend), "--out",
                    str(js), *extra], logs / f"{name}.log", timeout, cwd = str(backend))
    try:
        res = json.loads(js.read_text(encoding = "utf-8"))
    except Exception as exc:  # noqa: BLE001
        res = {"error": f"no output: {exc}"[:300]}
    return run, res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--families", default = "klein,q21")
    ap.add_argument("--prompts", type = int, default = 3)
    ap.add_argument("--no-bench", action = "store_true")
    a = ap.parse_args()
    for k in TOKEN_VARS:
        os.environ.pop(k, None)
    out = Path(a.out).resolve()
    checkout = Path(a.checkout).resolve()
    backend = checkout / "studio" / "backend"
    obs: dict = {"state": a.state, "platform": sys.platform, "python": sys.executable, "checkout": str(checkout)}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    try:
        obs["rev"] = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], capture_output = True,
                                    text = True).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    logs = out.parent / f"rl_logs_{a.state}"
    logs.mkdir(parents = True, exist_ok = True)
    obs["engage_run"], obs["engage"] = bench(backend, logs, "engage", ["--engage-only"], 900)
    save()
    if a.state != "head":
        return 0
    if not a.no_bench:
        obs["bench_run"], obs["bench"] = bench(backend, logs, "bench", [], 3600)
        save()
    fams = [f for f in a.families.split(",") if f and f != "none"]
    if not fams:
        obs["done"] = True
        save()
        return 0
    trees = {"base": checkout.parent / "base", "head": checkout}
    if not (trees["base"] / "studio").is_dir():
        obs["driver_error"] = f"no base checkout at {trees['base']}"
        save()
        return 0
    import wintiers_probe as W
    from i8auto_probe import arm_env, fetch

    W.TOOLS = HERE / "wintiers"
    work = Path(os.environ.get("AMD_CI_WORK") or out.parent) / "rl_work"
    work.mkdir(parents = True, exist_ok = True)
    hf_home = work / "hf"
    arms_dir = out.parent / "rl_arms"
    arms_dir.mkdir(parents = True, exist_ok = True)
    obs["lpips_install"] = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "--no-deps", "lpips"],
        capture_output = True, text = True).returncode
    obs["fetch"], obs["arms"], obs["scores"] = [], {}, {}
    for fam in fams:
        spec = FAMILIES[fam]
        got = fetch(spec["repo"], spec["ignore"], hf_home, obs["fetch"])
        save()
        if got["rc"] != 0:
            obs.setdefault("driver_errors", []).append(f"{fam}: fetch failed")
            save()
            continue
        plan = [("B0", "base", 1), ("H0", "head", 1), ("B1", "base", a.prompts), ("H1", "head", a.prompts),
                ("H2", "head", a.prompts), ("B2", "base", a.prompts)]
        for tag, tree, prompts in plan:
            rec = W.run_arm(trees[tree], fam, tag, spec, {}, arms_dir, hf_home, prompts, spec["warmup"], spec["gen"])
            rec.update(side = tag.rstrip("0123456789"), family = fam, warm_only = tag.endswith("0"))
            obs["arms"][f"{fam}_{tag}"] = rec
            save()
        try:
            sc = subprocess.run([sys.executable, "-u", str(W.TOOLS / "score.py"), "--out", str(arms_dir), "--family",
                                 fam, "--ref", "B1", "--pairs", "H1:B1,B2:B1,H2:H1,H2:B2", "--kind", spec["kind"]],
                                capture_output = True, text = True, encoding = "utf-8", errors = "replace",
                                env = arm_env(hf_home, {}), timeout = 3600)
            obs.setdefault("score_rc", {})[fam] = sc.returncode
            obs.setdefault("score_tail", {})[fam] = (sc.stdout + sc.stderr)[-2000:]
        except subprocess.TimeoutExpired:
            obs.setdefault("score_rc", {})[fam] = "timeout"
        try:
            obs["scores"][fam] = json.loads((arms_dir / f"scores_{fam}.json").read_text(encoding = "utf-8"))
        except Exception as exc:  # noqa: BLE001
            obs["scores"][fam] = {"error": repr(exc)[:300]}
        save()
        shutil.rmtree(hf_home / "hub", ignore_errors = True)
    obs["done"] = True
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
