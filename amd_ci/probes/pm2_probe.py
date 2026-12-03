#!/usr/bin/env python3
"""Probe (post-merge Dec 3, gfx1151; BASE 29f0a03665 vs HEAD cd8151af61): Studio Auto picks, render bytes and render time on the BASE tree vs the HEAD tree
for four diffusion families. Observes only; criteria/pm2_noregress.py judges.

The base state records its environment only. The head step runs every arm: fresh processes (pm2/arm.py) from the
sibling `base` checkout (BASE) and the `head` checkout (BASE + the BASE..HEAD diff), in the order B1 H1 H2 B2 per family
(B1/B2 and H1/H2 are the A/A pairs), same prompts and seeds, Studio defaults (no load kwargs beyond model_kind).
Weights come token-free from the public repos (Studio fetches what Auto needs on the first arm); the family's hub
cache is deleted before the next family. Per render: wall s, torch peak alloc / reserved, process RSS, sha256 of the
pixels (image) or every frame (video). Per arm: engine status, the #20787 decision calls (te_bf16_auto_wanted / fits,
auto_bf16_when_resident_cap_reason, ...) with their results, the memory kind Studio reads. PSNR of every render whose
sha differs from the same-index B1 render.

  python pm2_probe.py --state head --checkout states/head --out obs_head.json [--families klein4b,q21,zimage,wan]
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
ARM = HERE / "pm2" / "arm.py"
SECRET = ("TOKEN", "SECRET", "PASSWORD", "WANDB_API_KEY")
FAMILIES = {
    "klein4b": {"repo": "black-forest-labs/FLUX.2-klein-4B", "kind": "image", "load": {"model_kind": "pipeline"},
                "gen": {"width": 512, "height": 512}},
    "q21": {"repo": "Qwen/Qwen-Image-2.1", "kind": "image", "load": {"model_kind": "pipeline"},
            "gen": {"width": 1024, "height": 1024, "steps": 8}},
    "zimage": {"repo": "Tongyi-MAI/Z-Image-Turbo", "kind": "image", "load": {"model_kind": "pipeline"},
               "gen": {"width": 1024, "height": 1024}},
    "ltx": {"repo": "Lightricks/LTX-2.5-Diffusers", "kind": "video", "load": {},
            "gen": {"width": 512, "height": 320, "num_frames": 17}},
    "wan": {"repo": "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "kind": "video", "load": {},
            "gen": {"width": 832, "height": 480, "num_frames": 17, "steps": 4}},
}
ENGAGE_KEYS = ("video.ltx2", "video.rmsnorm", "vae_fold_race", "ENGAGE03", "PAL_DISABLE_SDMA", "AMD_SERIALIZE_COPY", "NaN", "text_encoder_quant", "transformer_quant", "bf16 kept", "bf16 encoder", "memory kind", "unified",
               "offload", "diffusion.loaded", "video.loaded", "diffusion.speed", "video.speed", "speed_mode",
               "Traceback", "Error", "fallback", "CPU")


def child_env(hf_home: Path) -> dict:
    env = {k: v for k, v in os.environ.items()
           if not any(s in k.upper() for s in SECRET)
           and k not in ("CI", "PYTHONPATH", "PAL_DISABLE_SDMA", "AMD_SERIALIZE_COPY", "AMD_SERIALIZE_KERNEL")}
    env.update({"HF_HOME": str(hf_home), "PYTHONUNBUFFERED": "1", "UNSLOTH_DISABLE_AUTO_UPDATES": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_ETAG_TIMEOUT": "60", "HF_HUB_DOWNLOAD_TIMEOUT": "120",
                "HF_XET_HIGH_PERFORMANCE": "1", "PYTHONIOENCODING": "utf-8"})
    return env


def run_arm(tree: Path, fam: str, tag: str, spec: dict, outdir: Path, hf_home: Path, timeout: int) -> dict:
    backend = tree / "studio" / "backend"
    cmd = [sys.executable, "-u", str(ARM), "--root", str(backend), "--kind", spec["kind"], "--model", spec["repo"],
           "--tag", f"{fam}_{tag}", "--out", str(outdir), "--load", json.dumps(spec["load"]),
           "--gen", json.dumps(spec["gen"]), "--prompts", str(spec["prompts"]), "--warmup", str(spec["warmup"]),
           "--tf", "none", "--prof-step", "-1", "--save-frames-every", "4"]
    log = outdir / f"{fam}_{tag}.log"
    t0 = time.time()
    try:
        with open(log, "w", encoding = "utf-8") as fh:
            rc = subprocess.run(cmd, cwd = backend, stdout = fh, stderr = subprocess.STDOUT,
                                env = child_env(hf_home), timeout = timeout).returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    try:
        rec = json.loads((outdir / f"{fam}_{tag}" / "record.json").read_text(encoding = "utf-8"))
    except Exception as exc:  # noqa: BLE001
        rec = {"verdict": "error", "error": f"no record: {exc}"[:300]}
    rec.update({"rc": rc, "arm_seconds": round(time.time() - t0, 1), "tree": tree.name})
    text = log.read_text(encoding = "utf-8", errors = "replace") if log.is_file() else ""
    rec["log_tail"] = text[-4000:]
    rec["engage_lines"] = [x[:700] for x in text.splitlines() if any(k in x for k in ENGAGE_KEYS)][:300]
    rec["nan_in_log"] = sum(("NaN" in x or "infinite latents" in x) for x in text.splitlines())
    rec["rt_note_in_log"] = [x[:300] for x in text.splitlines() if "set after the HIP runtime started" in x]
    for k in ("proc_load", "proc_end", "shapes", "i8_log", "flags_load", "flags_end"):
        rec.pop(k, None)
    return rec


def _load_media(path: Path):
    import numpy as np
    if path.suffix == ".png":
        from PIL import Image
        return np.asarray(Image.open(path).convert("RGB"), dtype = np.float64)
    with np.load(path) as z:
        return z["frames"].astype(np.float64)


def psnr(a: Path, b: Path):
    import numpy as np
    try:
        x, y = _load_media(a), _load_media(b)
        if x.shape != y.shape:
            return {"shape_mismatch": [list(x.shape), list(y.shape)]}
        mse = float(((x - y) ** 2).mean())
        return {"psnr_db": None if mse == 0 else round(10 * np.log10(255.0 ** 2 / mse), 3), "mse": round(mse, 5),
                "max_abs": float(np.abs(x - y).max())}
    except Exception as exc:  # noqa: BLE001
        return {"error": repr(exc)[:200]}


def family(ctx, obs, fam, plan):
    trees = {"base": ctx["base_root"], "head": ctx["head_root"]}
    spec = dict(FAMILIES[fam], warmup = ctx["warmup"], prompts = ctx["prompts"])
    if ctx["small"]:
        spec["gen"] = dict(spec["gen"], steps = 2) if fam != "ltx" else dict(spec["gen"])
        if fam == "wan":
            spec["gen"]["num_frames"] = 9
    arms_dir = ctx["work"] / f"{fam}_arms"
    arms_dir.mkdir(parents = True, exist_ok = True)
    res = obs.setdefault(fam, {})
    for tag, tree in plan:
        res[tag] = run_arm(trees[tree], fam, tag, spec, arms_dir, ctx["hf_home"], ctx["arm_timeout"])
        obs[fam] = res
        ctx["save"]()
    obs[f"{fam}_shas"] = {tag: [r.get("sha") for r in (rec.get("renders") or [])] for tag, rec in res.items()}
    obs[f"{fam}_warm_shas"] = {tag: [r.get("sha") for r in (rec.get("warm") or [])] for tag, rec in res.items()}
    ext = "npz" if spec["kind"] == "video" else "png"
    ref_tag = plan[0][0]
    cmp = {}
    for tag, _ in plan[1:]:
        for i, s in enumerate(obs[f"{fam}_shas"].get(tag) or []):
            r0 = (obs[f"{fam}_shas"].get(ref_tag) or [None] * (i + 1))
            if i < len(r0) and s is not None and s != r0[i]:
                cmp[f"{tag}[{i}] vs {ref_tag}[{i}]"] = psnr(arms_dir / f"{fam}_{tag}" / f"r{i}.{ext}",
                                                          arms_dir / f"{fam}_{ref_tag}" / f"r{i}.{ext}")
    obs[f"{fam}_psnr"] = cmp
    for p in list(arms_dir.glob(f"{fam}_*/r*.npz")):
        if p.stat().st_size > 200 * 2**20:
            p.unlink()
    shutil.rmtree(ctx["hf_home"] / "hub", ignore_errors = True)
    shutil.rmtree(ctx["hf_home"] / "xet", ignore_errors = True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--families", default = "klein4b,q21,zimage,wan")
    ap.add_argument("--plan", default = "B1:base,H1:head,H2:head,B2:base")
    ap.add_argument("--small", action = "store_true", help = "smoke: 2 steps, no warm-up, one render per arm")
    ap.add_argument("--prompts", type = int, default = 2)
    ap.add_argument("--warmup", type = int, default = 3)
    ap.add_argument("--arm-timeout", type = int, default = 5400)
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
        import diffusers
        obs["env"]["diffusers"] = diffusers.__version__
    except Exception as exc:  # noqa: BLE001
        obs["env_error"] = repr(exc)[:500]
    head = Path(a.checkout).resolve()
    try:
        obs["tree_sha"] = subprocess.run(["git", "-C", str(head), "rev-parse", "HEAD"], capture_output = True,
                                         text = True, timeout = 60).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        obs["tree_sha"] = repr(exc)[:200]
    if a.state != "head":
        obs["skipped"] = "measured from the head step only (base-tree arms run from there, same process tree)"
        save()
        return 0
    work = out.parent / "pmwork"
    work.mkdir(parents = True, exist_ok = True)
    small = a.small
    ctx = {"head_root": head, "base_root": head.parent / "base", "work": work, "save": save, "small": small,
           "hf_home": Path(os.environ.get("AMD_CI_WORK") or work) / "hf_pm", "arm_timeout": a.arm_timeout,
           "warmup": min(1, a.warmup) if small else a.warmup, "prompts": 1 if small else a.prompts}
    obs["trees_exist"] = {"head": head.is_dir(), "base": ctx["base_root"].is_dir()}
    plan = [tuple(x.split(":")) for x in a.plan.split(",") if x]
    obs["plan"] = plan
    save()
    for fam in [f for f in a.families.split(",") if f]:
        t = time.time()
        try:
            family(ctx, obs, fam, plan)
        except Exception:  # noqa: BLE001
            import traceback
            obs[f"{fam}_error"] = traceback.format_exc()[-2000:]
        obs.setdefault("family_s", {})[fam] = round(time.time() - t, 1)
        save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
