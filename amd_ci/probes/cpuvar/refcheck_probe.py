#!/usr/bin/env python3
"""Probe: is the AVX-512 (head, ggml CPU variants) text encoder output closer to a full-precision text encoder than
the AVX2 (base, pinned static bundle) output? Text encoder on the CPU (--clip-on-cpu), DiT + VAE on Vulkan.

Arms (one render per prompt x seed; each arm is deterministic, see run 47013286077):
  base_q4   = base bundle, Qwen3-4B Q4_K_M            (today's AVX2 bundle)
  head_q4   = head bundle, Qwen3-4B Q4_K_M            (zen4 variant on Zen 5)
  ref_f32   = base bundle, Qwen3-4B BF16 gguf upcast to f32 at load (--tensor-type-rules text_encoders=f32)
  ref_bf16  = base bundle, Qwen3-4B BF16 gguf as is   (second reference, sanity)
  head_f32  = head bundle, same f32 text encoder       (floor: kernel-only perturbation at full precision)
sd-cli cannot dump the conditioning, so the comparison is image space (PSNR/LPIPS computed off the runner).
Writes only under --work and --out; downloads are anonymous; secret-looking env vars are dropped.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cpuvar_probe as cp  # noqa: E402

LLM_BF16 = "unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-BF16.gguf"
PROMPTS = cp.PROMPTS + [
    "an old fisherman with a weathered face and a grey beard mending a net on a wooden pier, overcast morning, "
    "documentary portrait, natural light, gulls in the background",
    "a futuristic city street at night in the rain, neon signs in red and blue reflecting on wet asphalt, people with "
    "umbrellas, a tram passing by, cinematic wide shot",
    "a bowl of ramen with a soft boiled egg, sliced pork, green onions and nori, steam rising, top-down food "
    "photography on a dark wooden table",
    "a watercolor painting of a lighthouse on a rocky cliff above a stormy sea, loose brush strokes, muted blues and "
    "greys, a small boat near the rocks",
    "a cozy reading nook with a green velvet armchair, a tall bookshelf full of books, a sleeping orange cat on a "
    "knitted blanket, warm lamp light, interior design photo",
    "a vintage red bicycle leaning against a yellow wall with a blue door, cobblestone street, potted geraniums, "
    "bright midday sun, mediterranean village",
]
SEEDS = (42, 7)


def render(a, exe: Path, llm: str, rules: str | None, runs: Path, label: str, prompt: str, seed: int) -> dict:
    png, logp = runs / f"{label}.png", runs / f"{label}.log"
    png.unlink(missing_ok = True)
    cmd = [exe, "--diffusion-model", a.models["dit"], "--llm", llm, "--vae", a.models["vae"], "-p", prompt,
           "-W", str(a.size), "-H", str(a.size), "--steps", str(a.steps), "--cfg-scale", "1.0", "-s", str(seed),
           "--rng", "cpu", "--clip-on-cpu", "--flash-attn", "off,diffusion=on,te=auto", "-o", png, "-v"]
    if rules:
        cmd += ["--tensor-type-rules", rules]
    t0 = time.time()
    r = cp.sh(cmd, timeout = a.run_timeout, cwd = runs,
              env = cp.clean_env({"MESA_SHADER_CACHE_DIR": str(a.work / "shader_cache"), "XDG_CACHE_HOME": str(a.work / "cache")}))
    text = r["out"]
    logp.write_text(text[-400000:], encoding = "utf-8", errors = "replace")
    rec: dict = {"label": label, "rc": r["rc"], "wall_s": round(time.time() - t0, 2), "seed": seed}
    for k, rx in cp.RX.items():
        rec[k] = cp.secs(text, rx)
    m = re.findall(r"loaded CPU backend from (.+)", text)
    rec["cpu_backend"] = Path(m[0].strip()).name if m else "static (none loaded)"
    rec["vk_device"] = (re.findall(r"ggml_vulkan: 0 = ([^\n]+)", text) or [None])[0]
    # evidence of the text encoder weight types actually loaded (conversion + buffer sizes)
    rec["type_lines"] = [ln.strip()[:300] for ln in text.splitlines()
                         if re.search(r"(wtype|conditioner|text_encoder|llm|clip|tensor_type|params backend buffer|"
                                      r"buffer size|f32|bf16)", ln, re.I)][:40]
    if r["rc"] == 0 and png.is_file():
        rec["sha256"] = cp.sha(png)[:16]
    else:
        rec["tail"] = text[-3000:]
    return rec


def run(a) -> dict:
    a.work.mkdir(parents = True, exist_ok = True)
    out: dict = {"args": {k: str(v) for k, v in vars(a).items()}, "host": cp.host_info()}
    cp.say(f"host: {out['host'].get('cpu')} avx512f={out['host'].get('avx512f')} vnni={out['host'].get('avx512_vnni')}")
    files = dict(cp.FILES, llm_bf16 = LLM_BF16)
    name = lambda f: Path(f).name.replace("diffusion_pytorch_model", "flux2_vae")  # noqa: E731
    out["fetch"] = {k: cp.fetch(f"{cp.HF}/{f}", a.work / "models" / name(f)) for k, f in files.items()}
    base_zip = a.work / "dl" / Path(a.base_url).name
    out["fetch"]["base_zip"] = cp.fetch(a.base_url, base_zip)
    if any("error" in v for v in out["fetch"].values()):
        out["skipped"] = "download failed"
        return out
    a.models = {k: str(a.work / "models" / name(f)) for k, f in files.items()}
    out["zips"] = {"base": {"name": base_zip.name, "sha256": cp.sha(base_zip)},
                   "head": {"name": Path(a.head_zip).name, "sha256": cp.sha(Path(a.head_zip))}}
    exes = {"base": cp.unpack(base_zip, a.work / "bin_base"), "head": cp.unpack(Path(a.head_zip), a.work / "bin_head")}
    out["variants"] = {k: cp.variants(e.parent) for k, e in exes.items()}
    rules = "text_encoders=f32"
    arms = {"base_q4": (exes["base"], a.models["llm"], None),
            "head_q4": (exes["head"], a.models["llm"], None),
            "ref_f32": (exes["base"], a.models["llm_bf16"], rules),
            "ref_bf16": (exes["base"], a.models["llm_bf16"], None),
            "head_f32": (exes["head"], a.models["llm_bf16"], rules)}
    runs = a.work / "runs"
    runs.mkdir(parents = True, exist_ok = True)
    out["renders"] = []
    deadline = cp.T0 + a.budget_min * 60
    for pi in range(a.prompts):
        for seed in SEEDS:
            for arm, (exe, llm, rl) in arms.items():
                if time.time() > deadline:
                    out["budget_hit"] = f"stopped before p{pi} s{seed} {arm}"
                    return out
                r = render(a, exe, llm, rl, runs, f"p{pi}_s{seed}_{arm}", PROMPTS[pi], seed)
                r.update(arm = arm, prompt_i = pi)
                out["renders"].append(r)
                cp.say(f"  {r['label']} rc={r['rc']} cond={r['cond_s']} wall={r['wall_s']} backend={r['cpu_backend']} "
                       f"sha={r.get('sha256')}")
                (a.out.parent / "partial.json").write_text(json.dumps(out, indent = 1, default = str), encoding = "utf-8")
    # determinism spot check: base_q4 and head_q4 on p0 s42 again
    out["repeat"] = [render(a, *arms[arm], runs, f"rep_p0_s42_{arm}", PROMPTS[0], 42) for arm in ("base_q4", "head_q4", "ref_f32")]
    out["probe_minutes"] = round((time.time() - cp.T0) / 60, 1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type = Path, required = True)
    ap.add_argument("--out", type = Path, required = True)
    ap.add_argument("--base-url", required = True)
    ap.add_argument("--head-zip", required = True)
    ap.add_argument("--prompts", type = int, default = len(PROMPTS))
    ap.add_argument("--size", type = int, default = 512)
    ap.add_argument("--steps", type = int, default = 4)
    ap.add_argument("--budget-min", type = int, default = 120)
    ap.add_argument("--run-timeout", type = int, default = 1800)
    a = ap.parse_args()
    a.work, a.out = a.work.resolve(), a.out.resolve()
    a.out.parent.mkdir(parents = True, exist_ok = True)
    try:
        obs = run(a)
    except Exception as e:  # noqa: BLE001
        obs = {"error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-3000:]}
    tmp = a.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
    os.replace(tmp, a.out)
    cp.say(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
