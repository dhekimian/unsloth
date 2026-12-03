#!/usr/bin/env python3
"""Probe: sd.cpp Vulkan bundle with ggml CPU variants (cpu_floor x64, GGML_BACKEND_DL) vs the pinned static AVX2
Vulkan bundle, text encoder on the CPU (--clip-on-cpu, what Studio passes on Vulkan).

Arms (all prebuilt bundles, no compiler needed):
  base     = pinned release bundle (static ggml, one AVX2 CPU backend), downloaded anonymously
  head     = the same source built with the CPU variants (ggml picks the best variant for this CPU)
  head_hsw = head with every variant above haswell deleted (attributes any difference to the variant, not packaging)

Workload: FLUX.2 klein 4B Q4_K_M + Qwen3-4B Q4_K_M text encoder on the CPU, fixed seeds. Per render: rc, wall,
get_learned_condition time (text encoder), the CPU variant loaded, the System Info feature line, PNG sha256.
Writes only under --work and --out; no token or secret is read or sent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HF = "https://huggingface.co"
FILES = {"dit": "unsloth/FLUX.2-klein-4B-GGUF/resolve/main/flux-2-klein-4b-Q4_K_M.gguf",
         "llm": "unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
         "vae": "unsloth/FLUX.2-klein-4B/resolve/main/vae/diffusion_pytorch_model.safetensors"}
PROMPTS = ["a red fox sitting in fresh snow in a pine forest at golden hour, detailed fur, soft rim light, shallow depth "
           "of field, a frozen river in the background, falling snowflakes, cinematic composition, 85mm photograph",
           "a white porcelain teapot on a black table against a bright white wall, studio product photo, hard shadows, "
           "a small sprig of mint beside it, steam rising from the spout, high contrast, minimalist styling"]
ABOVE_HASWELL = ("skylakex", "cannonlake", "cascadelake", "icelake", "cooperlake", "zen4", "sapphirerapids", "alderlake")
SECRET = ("TOKEN", "API_KEY", "HF_AUTH", "SECRET", "PASSWORD")
RX = {"cond_s": r"get_learned_condition completed, taking ([0-9.]+)\s*(m?s)",
      "sampling_s": r"sampling completed, taking ([0-9.]+)\s*(m?s)",
      "decode_s": r"decode_first_stage completed, taking ([0-9.]+)\s*(m?s)",
      "total_s": r"generate_image completed in ([0-9.]+)\s*(m?s)"}
WIN = os.name == "nt"
T0 = time.time()


def say(msg: str) -> None:
    print(f"[cpuvar {time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:.1f}m] {msg}", flush = True)


def clean_env(extra: dict | None = None) -> dict:
    env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in SECRET)}
    env.pop("LD_LIBRARY_PATH", None)
    env.pop("GGML_BACKEND_PATH", None)
    env.update(extra or {})
    return env


def sh(cmd, timeout = 900, cwd = None, env = None) -> dict:
    try:
        p = subprocess.run([str(c) for c in cmd], capture_output = True, text = True, errors = "replace",
                           timeout = timeout, cwd = cwd, env = env or clean_env())
        return {"rc": p.returncode, "out": p.stdout + p.stderr}
    except subprocess.TimeoutExpired as e:
        return {"rc": "timeout", "out": str(e.stdout or "")}
    except OSError as e:
        return {"rc": "missing", "out": str(e)}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path) -> dict:
    dest.parent.mkdir(parents = True, exist_ok = True)
    if dest.is_file() and dest.stat().st_size > 0:
        return {"cached": True, "bytes": dest.stat().st_size}
    for _ in range(3):  # anonymous only: no auth header
        r = sh(["curl.exe" if WIN else "curl", "-sS", "--fail", "-L", "--retry", "5", "--retry-delay", "5",
                "-o", str(dest) + ".part", url], timeout = 5400)
        if r["rc"] == 0:
            os.replace(str(dest) + ".part", dest)
            return {"url": url, "bytes": dest.stat().st_size}
        time.sleep(10)
    return {"url": url, "error": r["out"][-500:]}


def host_info() -> dict:
    info: dict = {"platform": platform.platform(), "machine": platform.machine(), "nproc": os.cpu_count(),
                  "runner": os.environ.get("RUNNER_NAME")}
    if WIN:
        r = sh(["powershell", "-NoProfile", "-Command",
                "Get-CimInstance Win32_Processor | Select-Object -First 1 Name,NumberOfCores,NumberOfLogicalProcessors | Format-List"],
               timeout = 60)
        info["cpu"] = r["out"].strip()
    else:
        txt = Path("/proc/cpuinfo").read_text(errors = "replace")
        m = re.search(r"^model name\s*:\s*(.+)$", txt, re.M)
        info["cpu"] = m.group(1).strip() if m else None
        f = re.search(r"^flags\s*:\s*(.+)$", txt, re.M)
        flags = set(f.group(1).split()) if f else set()
        info["flags"] = sorted(x for x in flags if x.startswith(("avx", "amx", "fma", "f16c", "bmi2", "sse4_2")))
        info["avx512f"] = "avx512f" in flags
        info["avx512_vnni"] = "avx512_vnni" in flags
        info["lscpu"] = sh(["lscpu"], timeout = 60)["out"][:3000]
    return info


def unpack(zip_path: Path, dst: Path) -> Path:
    shutil.rmtree(dst, ignore_errors = True)
    dst.mkdir(parents = True)
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            target = (dst / m.filename).resolve()
            if not str(target).startswith(str(dst.resolve())):
                raise RuntimeError(f"unsafe member {m.filename}")
            is_link = (m.external_attr >> 16) & 0o170000 == 0o120000
            if m.is_dir():
                target.mkdir(parents = True, exist_ok = True)
                continue
            target.parent.mkdir(parents = True, exist_ok = True)
            data = z.read(m)
            if is_link and not WIN:
                os.symlink(data.decode(), target)
            else:
                target.write_bytes(data)
                mode = (m.external_attr >> 16) & 0o777
                if mode and not WIN:
                    os.chmod(target, mode | 0o400)
    cli = [p for p in dst.rglob("sd-cli.exe" if WIN else "sd-cli") if p.is_file()]
    if not cli:
        raise RuntimeError(f"no sd-cli in {zip_path}")
    if not WIN:
        os.chmod(cli[0], 0o755)
    return cli[0]


def variants(d: Path) -> list:
    pat = "ggml-cpu-*.dll" if WIN else "libggml-cpu-*.so"
    return sorted(re.sub(r"^(lib)?ggml-cpu-|\.(dll|so)$", "", p.name) for p in d.glob(pat))


def secs(text: str, rx: str):
    v = re.findall(rx, text)
    if not v:
        return None
    num, unit = v[-1]
    return float(num) / (1000.0 if unit == "ms" else 1.0)


def render(a, exe: Path, models: dict, runs: Path, label: str, prompt: str, seed: int) -> dict:
    png, logp = runs / f"{label}.png", runs / f"{label}.log"
    png.unlink(missing_ok = True)
    cmd = [exe, "--diffusion-model", models["dit"], "--llm", models["llm"], "--vae", models["vae"], "-p", prompt,
           "-W", str(a.size), "-H", str(a.size), "--steps", str(a.steps), "--cfg-scale", "1.0", "-s", str(seed),
           "--rng", "cpu", "--clip-on-cpu", "--flash-attn", "off,diffusion=on,te=auto", "-o", png, "-v"]
    if a.threads:
        cmd += ["-t", str(a.threads)]
    t0 = time.time()
    r = sh(cmd, timeout = a.run_timeout, cwd = runs,
           env = clean_env({"MESA_SHADER_CACHE_DIR": str(a.work / "shader_cache"), "XDG_CACHE_HOME": str(a.work / "cache")}))
    text = r["out"]
    logp.write_text(text[-200000:], encoding = "utf-8", errors = "replace")
    rec: dict = {"label": label, "rc": r["rc"], "wall_s": round(time.time() - t0, 2)}
    for k, rx in RX.items():
        rec[k] = secs(text, rx)
    m = re.findall(r"loaded CPU backend from (.+)", text)
    rec["cpu_backend"] = Path(m[0].strip()).name if m else "static (none loaded)"
    m = re.findall(r"System Info:\s*\n?(.*)", text)
    rec["system_info"] = m[0].strip()[:600] if m else None
    rec["vk_device"] = (re.findall(r"ggml_vulkan: 0 = ([^\n]+)", text) or [None])[0]
    rec["vk_loaded"] = bool(re.search(r"loaded Vulkan backend from", text)) or rec["vk_device"] is not None
    rec["te_on_cpu"] = bool(re.search(r"(clip|llm|text encoder|cond_stage)[^\n]*(CPU|cpu)", text))
    if r["rc"] == 0 and png.is_file():
        rec["sha256"] = sha(png)[:16]
    else:
        rec["tail"] = text[-3000:]
    return rec


def med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(statistics.median(xs), 4) if xs else None


def run(a) -> dict:
    a.work.mkdir(parents = True, exist_ok = True)
    out: dict = {"args": {k: str(v) for k, v in vars(a).items()}, "host": host_info()}
    say(f"host: {out['host'].get('cpu')} avx512f={out['host'].get('avx512f')} vnni={out['host'].get('avx512_vnni')}")
    dl = a.work / "dl"
    out["fetch"] = {k: fetch(f"{HF}/{f}", a.work / "models" / Path(f).name.replace("diffusion_pytorch_model", "flux2_vae"))
                    for k, f in FILES.items()}
    base_zip = dl / Path(a.base_url).name
    out["fetch"]["base_zip"] = fetch(a.base_url, base_zip)
    if any("error" in v for v in out["fetch"].values()):
        out["skipped"] = "download failed"
        return out
    out["zips"] = {"base": {"name": base_zip.name, "sha256": sha(base_zip)},
                   "head": {"name": Path(a.head_zip).name, "sha256": sha(Path(a.head_zip))}}
    exes = {"base": unpack(base_zip, a.work / "bin_base"), "head": unpack(Path(a.head_zip), a.work / "bin_head")}
    hsw = unpack(Path(a.head_zip), a.work / "bin_head_hsw")
    removed = []
    for v in ABOVE_HASWELL:
        for p in hsw.parent.glob(f"ggml-cpu-{v}.dll" if WIN else f"libggml-cpu-{v}.so"):
            p.unlink()
            removed.append(p.name)
    exes["head_hsw"] = hsw
    out["variants"] = {k: variants(e.parent) for k, e in exes.items()}
    out["hsw_removed"] = removed
    out["listing"] = {k: sh([e, "--list-devices"], timeout = 120, cwd = a.work)["out"][-1500:] for k, e in exes.items()}
    models = {k: str(a.work / "models" / Path(f).name.replace("diffusion_pytorch_model", "flux2_vae")) for k, f in FILES.items()}
    runs = a.work / "runs"
    runs.mkdir(parents = True, exist_ok = True)
    say("warm-up per arm")
    out["warmup"] = [render(a, exes[arm], models, runs, f"warm_{arm}", PROMPTS[0], 1) for arm in exes]
    for w in out["warmup"]:
        say(f"  warm {w['label']} rc={w['rc']} backend={w['cpu_backend']} cond={w['cond_s']} vk={w['vk_device']}")
    order = a.order.split(",")
    deadline = T0 + a.budget_min * 60
    out["renders"] = []
    for pi in range(a.prompts):
        for i, arm in enumerate(order):
            if time.time() > deadline:
                out["budget_hit"] = f"stopped before p{pi}/{i}"
                break
            r = render(a, exes[arm], models, runs, f"p{pi}_{i:02d}_{arm}", PROMPTS[pi], 42 + pi)
            r.update(arm = arm, prompt_i = pi, i = i)
            out["renders"].append(r)
            say(f"  {r['label']} rc={r['rc']} cond={r['cond_s']} wall={r['wall_s']} backend={r['cpu_backend']} sha={r.get('sha256')}")
            (a.out.parent / "partial.json").write_text(json.dumps(out, indent = 1, default = str), encoding = "utf-8")
    summ: dict = {}
    for arm in exes:
        rs = [r for r in out["renders"] if r["arm"] == arm]
        summ[arm] = {"n": len(rs), "rc": sorted({str(r["rc"]) for r in rs}),
                     "cpu_backend": sorted({r["cpu_backend"] for r in rs}),
                     "cond_med": med([r["cond_s"] for r in rs]), "cond_all": [r["cond_s"] for r in rs],
                     "wall_med": med([r["wall_s"] for r in rs]),
                     "sha_by_prompt": {pi: sorted({r.get("sha256") for r in rs if r["prompt_i"] == pi}) for pi in range(a.prompts)}}
    out["summary"] = summ
    if summ.get("base", {}).get("cond_med") and summ.get("head", {}).get("cond_med"):
        out["te_speedup_head_vs_base"] = round(summ["base"]["cond_med"] / summ["head"]["cond_med"], 4)
    out["probe_minutes"] = round((time.time() - T0) / 60, 1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type = Path, required = True)
    ap.add_argument("--out", type = Path, required = True)
    ap.add_argument("--base-url", required = True)
    ap.add_argument("--head-zip", required = True)
    ap.add_argument("--order", default = "base,head,head_hsw,head_hsw,head,base,base,head,head_hsw")
    ap.add_argument("--prompts", type = int, default = 2)
    ap.add_argument("--size", type = int, default = 512)
    ap.add_argument("--steps", type = int, default = 4)
    ap.add_argument("--threads", type = int, default = 0)
    ap.add_argument("--budget-min", type = int, default = 150)
    ap.add_argument("--run-timeout", type = int, default = 1800)
    a = ap.parse_args()
    a.work = a.work.resolve()
    a.out = a.out.resolve()
    a.out.parent.mkdir(parents = True, exist_ok = True)
    try:
        obs = run(a)
    except Exception as e:  # noqa: BLE001
        import traceback
        obs = {"error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-3000:]}
    tmp = a.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
    os.replace(tmp, a.out)
    say(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
