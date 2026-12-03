#!/usr/bin/env python3
"""Probe (dec03, gfx1151), two items in one job. Observes only; criteria/dec03_judge.py judges.

Item A (r27 I-e54d09fb): MiniMax-H3-Image VAE tiled decode through Studio's canvas, base tree vs head tree (head =
the Windows ROCm no-tile-graphs guard). Fresh process per arm (dec03/vae_arm.py), order B1 H1 H2 B2. Per decode:
host wall ms, sha256 of the decoded image, graph captures / replays, canvas stats.

Item B (Z-Image-Turbo bf16 with the ROCm weight pitch, not deterministic run to run on Linux): base tree only (main;
the pitch code is the same in both trees), arms in fresh processes (dec03/zarm.py), every arm at Studio defaults
(transformer_quant none) unless its variant says otherwise:
  C* pitch on, empty compile cache (local compile); W* pitch on, the compile cache C1 left; X* = W with no
  instrumentation at all; G* = W with the background compile off; K* = W with the compile cache off (local compile
  every time); Z* pitch on, pad columns zero-filled; N* pad NaN-filled; P* pitch off; E* speed_mode eager;
  U1 pitch off with TunableOp tuning the Z-Image denoiser shapes at lda = K into a fresh cache; T* Studio defaults
  reading that tuned table (the pitch then keeps every tuned (N, K) contiguous: lda = K rows pinned).
Per arm: per-render sha, per-step denoiser output hashes, two repeats of timed render 0, weight / pad checksums, and
an in-process GEMM repeatability check on the real padded weights. Weights are public; no token is sent.

  python dec03_probe.py --state head --checkout states/head --out obs_head.json [--parts vae,zimage] [--small]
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
ZARM = HERE / "dec03" / "zarm.py"
VARM = HERE / "dec03" / "vae_arm.py"
SECRET = ("TOKEN", "SECRET", "PASSWORD", "WANDB_API_KEY")
PITCH_ENV = "UNSLOTH_DIFFUSION_ROCM_WEIGHT_PITCH"
CACHE_DIR_ENV = "UNSLOTH_DIFFUSION_COMPILE_CACHE_DIR"
ZSPEC = {"repo": "Tongyi-MAI/Z-Image-Turbo", "load": {"model_kind": "pipeline", "transformer_quant": "none"},
         "gen": {"width": 1024, "height": 1024, "steps": 8}}
ZPLAN_FULL = "C1,W1,X1,G1,K1,Z1,N1,W2,P1,E1,X2,G2,K2,C2,E2,U1,T1,T2"
ZPLAN_SMALL = "C1,W1,N1,P1"


def child_env(hf_home: Path) -> dict:
    env = {k: v for k, v in os.environ.items()
           if not any(s in k.upper() for s in SECRET)
           and k not in ("CI", "PYTHONPATH", "PAL_DISABLE_SDMA", "AMD_SERIALIZE_COPY", "AMD_SERIALIZE_KERNEL")}
    env.update({"HF_HOME": str(hf_home), "PYTHONUNBUFFERED": "1", "UNSLOTH_DISABLE_AUTO_UPDATES": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_ETAG_TIMEOUT": "60", "HF_HUB_DOWNLOAD_TIMEOUT": "120",
                "HF_XET_HIGH_PERFORMANCE": "1", "PYTHONIOENCODING": "utf-8"})
    for k in (PITCH_ENV, CACHE_DIR_ENV, "AMDCI_PAD_FILL", "AMDCI_DIAG", "AMDCI_STEP_HASH",
              "UNSLOTH_DIFFUSION_ROCM_TUNABLEOP", "UNSLOTH_DIFFUSION_BG_COMPILE", "UNSLOTH_DIFFUSION_COMPILE_CACHE"):
        env.pop(k, None)
    return env


def _run(cmd, cwd, env, log, timeout):
    try:
        with open(log, "w", encoding = "utf-8") as fh:
            return subprocess.run(cmd, cwd = cwd, stdout = fh, stderr = subprocess.STDOUT, env = env,
                                  timeout = timeout).returncode
    except subprocess.TimeoutExpired:
        return "timeout"


def _record(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding = "utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {"verdict": "error", "error": f"no record: {exc}"[:300]}


def _psnr(a: Path, b: Path):
    import numpy as np
    try:
        from PIL import Image
        x = np.asarray(Image.open(a).convert("RGB"), dtype = np.float64)
        y = np.asarray(Image.open(b).convert("RGB"), dtype = np.float64)
        mse = float(((x - y) ** 2).mean())
        return {"psnr_db": None if mse == 0 else round(10 * np.log10(255.0 ** 2 / mse), 3),
                "max_abs": float(np.abs(x - y).max())}
    except Exception as exc:  # noqa: BLE001
        return {"error": repr(exc)[:200]}


# ---------------------------------------------------------------- Item A
def part_vae(ctx, obs):
    from huggingface_hub import snapshot_download
    t = time.time()
    root = Path(snapshot_download("MiniMaxAI/MiniMax-H3-Image", allow_patterns = ["vae/*"], token = False,
                                  cache_dir = str(ctx["hf_home"] / "hub")))
    obs["vae_download_s"] = round(time.time() - t, 1)
    trees = {"B": ctx["base_root"], "H": ctx["head_root"]}
    work = ctx["work"] / "vae_arms"
    work.mkdir(parents = True, exist_ok = True)
    res = obs.setdefault("vae", {})
    sizes = "1024" if ctx["small"] else "1024,2048"
    decodes = 3 if ctx["small"] else 8
    for tag in (["B1", "H1"] if ctx["small"] else ["B1", "H1", "H2", "B2"]):
        tree = trees[tag[0]]
        backend = tree / "studio" / "backend"
        env = child_env(ctx["hf_home"])
        cmd = [sys.executable, "-u", str(VARM), "--root", str(backend), "--vae-root", str(root), "--tag", tag,
               "--out", str(work), "--sizes", sizes, "--decodes", str(decodes)]
        t0 = time.time()
        rc = _run(cmd, backend, env, work / f"{tag}.log", 1800)
        rec = _record(work / tag / "record.json")
        rec.update({"rc": rc, "arm_s": round(time.time() - t0, 1), "tree": tree.name})
        text = (work / f"{tag}.log").read_text(encoding = "utf-8", errors = "replace")
        rec["log_tail"] = text[-3000:]
        res[tag] = rec
        ctx["save"]()


# ---------------------------------------------------------------- Item B
def _variant_env(tag: str, env: dict, caches: dict) -> dict:
    kind = tag[0]
    if kind == "C":
        d = caches.setdefault(tag, caches["root"] / f"cold_{tag}")
        shutil.rmtree(d, ignore_errors = True)
        d.mkdir(parents = True, exist_ok = True)
        caches["warm"] = caches.get("warm") or d
        env[CACHE_DIR_ENV] = str(d)
    elif kind in ("U", "T"):
        d = caches["root"] / "tuned"
        if kind == "U":
            shutil.rmtree(d, ignore_errors = True)
            d.mkdir(parents = True, exist_ok = True)
            env["UNSLOTH_DIFFUSION_ROCM_TUNABLEOP"] = "tune"
            env[PITCH_ENV] = "0"
        env[CACHE_DIR_ENV] = str(d)
    else:
        env[CACHE_DIR_ENV] = str(caches.get("warm") or caches["root"] / "warm_fallback")
    if kind == "X":
        env["AMDCI_DIAG"] = "0"
    if kind == "G":
        env["UNSLOTH_DIFFUSION_BG_COMPILE"] = "0"
    if kind == "K":
        env["UNSLOTH_DIFFUSION_COMPILE_CACHE"] = "off"
    if kind == "Z":
        env["AMDCI_PAD_FILL"] = "zero"
    if kind == "N":
        env["AMDCI_PAD_FILL"] = "nan"
    if kind == "P":
        env[PITCH_ENV] = "0"
    return env


def _snap(d: Path) -> dict:
    out = {}
    try:
        for p in d.rglob("*"):
            if p.is_file():
                out[str(p.relative_to(d))] = p.stat().st_size
    except Exception:  # noqa: BLE001
        pass
    return out


def _new_files(d: Path, before: dict) -> dict:
    after = _snap(d)
    new = sorted(k for k in after if k not in before)
    by_ext: dict = {}
    for k in new:
        ext = Path(k).suffix or Path(k).name
        by_ext[ext] = by_ext.get(ext, 0) + 1
    configs = {}
    for k in new:
        if k.endswith(".best_config") and len(configs) < 60:
            try:
                configs[k[-60:]] = (d / k).read_text(encoding = "utf-8")[:400]
            except Exception:  # noqa: BLE001
                pass
    return {"n_new": len(new), "by_ext": by_ext, "best_configs": configs, "sample": new[:30]}


def _tuned_rows(d: Path):
    try:
        return {p.name: sum(1 for x in p.read_text(encoding = "utf-8").splitlines() if x.startswith("Gemm"))
                for p in (d / "tunableop").glob("*.csv")}
    except Exception as exc:  # noqa: BLE001
        return repr(exc)[:200]


def part_zimage(ctx, obs):
    work = ctx["work"] / "zimage_arms"
    work.mkdir(parents = True, exist_ok = True)
    res = obs.setdefault("zimage", {})
    caches = {"root": ctx["work"] / "ccache"}
    tree = ctx["base_root"]
    backend = tree / "studio" / "backend"
    gen = dict(ZSPEC["gen"])
    warm, prompts = 3, 2
    if ctx["small"]:
        gen["steps"] = 4
        warm, prompts = 3, 1
    for tag in [x for x in ctx["zplan"].split(",") if x]:
        env = _variant_env(tag, child_env(ctx["hf_home"]), caches)
        env["TORCH_LOGS"] = "recompiles"
        load = dict(ZSPEC["load"])
        if tag[0] == "E":
            load["speed_mode"] = "eager"
        cmd = [sys.executable, "-u", str(ZARM), "--root", str(backend), "--kind", "image", "--model", ZSPEC["repo"],
               "--tag", tag, "--out", str(work), "--load", json.dumps(load), "--gen", json.dumps(gen),
               "--prompts", str(prompts), "--warmup", str(warm), "--tf", "none", "--prof-step", "-1"]
        t0 = time.time()
        cdir = Path(env[CACHE_DIR_ENV])
        before = _snap(cdir)
        rc = _run(cmd, backend, env, work / f"{tag}.log", 3600)
        rec = _record(work / tag / "record.json")
        rec["cache_new"] = _new_files(cdir, before)
        text = (work / f"{tag}.log").read_text(encoding = "utf-8", errors = "replace")
        rec.update({"rc": rc, "arm_s": round(time.time() - t0, 1), "tree": tree.name,
                    "cache_dir": env.get(CACHE_DIR_ENV), "pad_fill": env.get("AMDCI_PAD_FILL"),
                    "pitch_env": env.get(PITCH_ENV), "diag": rec.get("diag"),
                    "tunableop_env": env.get("UNSLOTH_DIFFUSION_ROCM_TUNABLEOP"),
                    "tuned_rows": _tuned_rows(Path(env[CACHE_DIR_ENV])),
                    "recompile_lines": sum("Recompiling function" in x for x in text.splitlines()),
                    "engage": [x[:400] for x in text.splitlines()
                               if any(k in x for k in ("rocm_weight_pitch", "compile-cache", "deferred profile",
                                                       "Recompiling", "Traceback", "Error", "NaN"))][:80],
                    "log_tail": text[-3000:]})
        for k in ("proc_load", "proc_end", "shapes", "i8_log", "flags_load", "status_all", "guards"):
            rec.pop(k, None)
        res[tag] = rec
        ctx["save"]()
    # pixel comparisons against the first arm and against the pitch-off arm, same render index
    ref = next(iter(res))
    pref = next((t for t in res if t.startswith("P")), None)
    cmp = {}
    for tag, rec in res.items():
        for row in (rec.get("warm") or []) + (rec.get("renders") or []) + (rec.get("repeat") or []):
            i = row.get("i")
            for other in (ref, pref):
                if other is None or other == tag:
                    continue
                orow = next((r for r in (res[other].get("warm") or []) + (res[other].get("renders") or [])
                             + (res[other].get("repeat") or []) if r.get("i") == i), None)
                if orow is None or orow.get("sha") == row.get("sha"):
                    continue
                cmp[f"{tag}[{i}] vs {other}[{i}]"] = _psnr(work / tag / f"r{i}.png", work / other / f"r{i}.png")
    obs["zimage_psnr"] = cmp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--parts", default = "vae,zimage")
    ap.add_argument("--zplan", default = "")
    ap.add_argument("--small", action = "store_true")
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
    head = Path(a.checkout).resolve()
    try:
        obs["tree_sha"] = subprocess.run(["git", "-C", str(head), "rev-parse", "HEAD"], capture_output = True,
                                         text = True, timeout = 60).stdout.strip()
        obs["base_sha"] = subprocess.run(["git", "-C", str(head.parent / "base"), "rev-parse", "HEAD"],
                                         capture_output = True, text = True, timeout = 60).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        obs["tree_sha"] = repr(exc)[:200]
    if a.state != "head":
        obs["skipped"] = "measured from the head step only (base-tree arms run from there, same process tree)"
        save()
        return 0
    work = out.parent / "dwork"
    work.mkdir(parents = True, exist_ok = True)
    ctx = {"head_root": head, "base_root": head.parent / "base", "work": work, "save": save, "small": a.small,
           "hf_home": Path(os.environ.get("AMD_CI_WORK") or work) / "hf_dec03",
           "zplan": a.zplan or (ZPLAN_SMALL if a.small else ZPLAN_FULL)}
    obs["trees_exist"] = {"head": head.is_dir(), "base": ctx["base_root"].is_dir()}
    save()
    parts = [p for p in a.parts.split(",") if p]
    if sys.platform == "win32" and "zimage" in parts and not a.zplan:
        parts.remove("zimage")
        obs["zimage_skipped"] = "Windows: Item B is a Linux defect (R26 Windows renders were deterministic)"
    for part in parts:
        t = time.time()
        try:
            {"vae": part_vae, "zimage": part_zimage}[part](ctx, obs)
        except Exception:  # noqa: BLE001
            import traceback
            obs[f"{part}_error"] = traceback.format_exc()[-2000:]
        obs.setdefault("part_s", {})[part] = round(time.time() - t, 1)
        save()
    for d in ("hub", "xet"):
        shutil.rmtree(ctx["hf_home"] / d, ignore_errors = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
