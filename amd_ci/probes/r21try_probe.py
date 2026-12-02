#!/usr/bin/env python3
"""Probe: round-21 TRY items on this GPU (observes only; judged by criteria/r21try.py).

Head = base + item A (LTX-2.5 weightless RMSNorm on F.rms_norm, video backend) + item B (H3 / LTX-2.5 fused q/k norm +
RoPE Triton kernels allowed on ROCm). The two items touch disjoint files, so each item's own tree is rebuilt here as
the base checkout plus that item's files from the head checkout (the file lists are checked against the diff).

Both states: a tiny engagement cell per item (1 block, small width) in the state's own tree.
Head state also: per item, ABBA x --rounds (base, item, item, base), one fresh process per arm (probes/r21try/arm.py):
LTX-2.5 real config, --layers of 48 blocks, synthetic weights, 768x512x121 (6144 video tokens); median s / forward per
arm process; the outputs of every arm compared with the first base arm. Then the H3-Image q/k chain share
(probes/r21try/h3share.py) on the head tree. Every number lands in the observation JSON (--out)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ITEM_FILES = {
    "rms": ("core/inference/diffusion_eager_patches.py", "core/inference/diffusion_autoopt/patches.py"),
    "qk": ("core/inference/video_ltx25_qk_rope.py",),
}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.is_file() else "-"


def _changed(base: Path, head: Path) -> list:
    out = []
    root = head / "studio" / "backend" / "core"
    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(head / "studio" / "backend").as_posix()
        if _sha(p) != _sha(base / "studio" / "backend" / rel):
            out.append(rel)
    return out


def _tree(work: Path, base: Path, head: Path, item: str) -> Path:
    t = work / f"tree_{item}"
    shutil.rmtree(t, ignore_errors = True)
    shutil.copytree(base / "studio" / "backend", t / "studio" / "backend",
                    ignore = shutil.ignore_patterns("tests", "__pycache__", "node_modules", "frontend"))
    for rel in ITEM_FILES[item]:
        shutil.copy2(head / "studio" / "backend" / rel, t / "studio" / "backend" / rel)
    return t


def _arm(py: str, script: Path, args: list, out: Path, timeout: int) -> dict:
    t = time.time()
    r = subprocess.run([py, str(script), *args, "--out", str(out)], capture_output = True, text = True,
                       timeout = timeout, encoding = "utf-8", errors = "replace")
    obs = {}
    if out.is_file():
        obs = json.loads(out.read_text(encoding = "utf-8"))
    obs["rc"] = r.returncode
    obs["wall_s"] = round(time.time() - t, 1)
    if r.returncode or obs.get("error"):
        obs["stderr_tail"] = (r.stderr or "")[-2500:]
    return obs


def _cmp(a: Path, b: Path) -> dict:
    import torch

    x = torch.load(a).double()
    y = torch.load(b).double()
    d = (x - y)
    rng = float(x.max() - x.min())
    mse = float((d * d).mean())
    import math

    return {"equal": bool(torch.equal(x, y)), "max_abs": float(d.abs().max()),
            "rel_l2": float(d.norm() / x.norm()) if float(x.norm()) else 0.0,
            "psnr_db": float("inf") if mse == 0 else 10 * math.log10(rng * rng / mse),
            "finite": bool(torch.isfinite(y).all())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--items", default = "rms,qk")
    ap.add_argument("--rounds", type = int, default = 3)
    ap.add_argument("--layers", type = int, default = 6)
    ap.add_argument("--iters", type = int, default = 5)
    ap.add_argument("--h3-layers", type = int, default = 4)
    ap.add_argument("--device", default = "cuda")
    ap.add_argument("--arm-timeout", type = int, default = 1500)
    a = ap.parse_args()
    py = sys.executable
    work = a.out.parent / f"r21try_{a.state}"
    work.mkdir(parents = True, exist_ok = True)
    obs: dict = {"state": a.state, "python": py, "items": a.items.split(","), "rounds": a.rounds,
                 "layers": a.layers, "iters": a.iters}
    t_start = time.time()
    try:
        import torch

        obs["torch"] = torch.__version__
        obs["hip"] = getattr(torch.version, "hip", None)
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            obs["arch"] = str(getattr(props, "gcnArchName", "")).split(":")[0] or f"sm{props.major}{props.minor}"
            obs["device_name"] = props.name
    except Exception as exc:  # noqa: BLE001
        obs["torch_error"] = repr(exc)
    arm = HERE / "r21try" / "arm.py"
    dev = ["--device", a.device]
    # 1. tiny engagement cell in this state's own tree
    obs["engage"] = {}
    for item in obs["items"]:
        o = work / f"engage_{item}.json"
        obs["engage"][item] = _arm(py, arm, ["--tree", str(a.checkout), "--item", item, "--tiny", "--layers", "1",
                                              "--warm", "1", "--iters", "1", *dev], o, 600)
    if a.state != "head":
        obs["elapsed_s"] = round(time.time() - t_start, 1)
        a.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
        return 0
    base = a.checkout.parent / "base"
    obs["base_checkout"] = str(base)
    obs["changed_core_files"] = _changed(base, a.checkout)
    want = sorted(f for item in obs["items"] for f in ITEM_FILES[item])
    obs["changed_matches_items"] = sorted(obs["changed_core_files"]) == want
    trees = {"base": base}
    for item in obs["items"]:
        trees[item] = _tree(work, base, a.checkout, item)
    # 2. ABBA per item
    obs["abba"] = {}
    for item in obs["items"]:
        res = {"order": [], "runs": [], "cmp": {}}
        ref = None
        for r in range(a.rounds):
            for k, arm_name in enumerate(("base", item, item, "base")):
                tag = f"{item}_r{r}_{k}_{arm_name}"
                save = work / f"{tag}.pt"
                o = _arm(py, arm, ["--tree", str(trees[arm_name]), "--item", item, "--layers", str(a.layers),
                                   "--iters", str(a.iters), "--save", str(save), *dev], work / f"{tag}.json",
                         a.arm_timeout)
                o["arm"] = arm_name
                o["round"] = r
                res["order"].append(arm_name)
                res["runs"].append({k2: o.get(k2) for k2 in ("arm", "round", "median_s", "times", "finite", "error",
                                                              "install", "rms_fast_bound", "qk_stats", "qk_verdicts",
                                                              "rc", "wall_s", "stderr_tail", "video_tokens",
                                                              "audio_tokens", "params_b", "triton", "diffusers",
                                                              "rmsnorm_weightless")})
                if save.is_file():
                    if ref is None and arm_name == "base":
                        ref = save
                    elif ref is not None:
                        res["cmp"][tag] = _cmp(ref, save)
        obs["abba"][item] = res
        a.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    # 3. LTX-2.x kernel vs a float64 oracle across shapes / dtypes (head tree)
    if "qk" in obs["items"]:
        obs["ltx_oracle"] = _arm(py, HERE / "r21try" / "ltx_oracle.py", ["--tree", str(a.checkout), *dev],
                                 work / "ltx_oracle.json", 1500)
    # 4. H3-Image q/k chain share (head tree: the Triton check runs where ROCm is now allowed)
    if "qk" in obs["items"]:
        obs["h3"] = _arm(py, HERE / "r21try" / "h3share.py", ["--tree", str(a.checkout), "--layers",
                                                                str(a.h3_layers), *dev], work / "h3.json", 1500)
    obs["elapsed_s"] = round(time.time() - t_start, 1)
    a.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
