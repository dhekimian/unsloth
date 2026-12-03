#!/usr/bin/env python3
"""Probe: Studio's sd.cpp prebuilt pin A/B, installed by Studio's own installer, Vulkan, FLUX.2 klein whole VAE decode.

  A = unslothai/unsloth at --unsloth-sha (Studio main, DEFAULT_TAG master-982-0518b34-u0c69df2)
  B = the same checkout + installer_pin.diff (DEFAULT_TAG master-982-0518b34-ue027360 + its sha256 table)

Each arm runs studio/install_sd_cpp_prebuilt.py main(["--accelerator", "vulkan", "--install-dir", D]) through a thin
wrapper that only LOGS the sha256 check and the ggml-vulkan module load check (it calls the originals unchanged).
Then: sd-cli --list-devices, a 512 warm-up per arm, FLUX.2 klein 4B Q4_K_M + Qwen3-4B Q4_K_M, 4 steps, seed 42,
--rng cpu, --flash-attn off,diffusion=on,te=auto, VAE on the GPU, one VAE tile covering the whole image (tile size =
image size, "num tiles : 1, 1"), order A,B,B,A per size. Extra on B: whole tile vs --vae-tile-size 1024, 2 repeats.
Per render: rc, stage times, vae compute buffer lines, CPU backend variant loaded, Vulkan errors, PNG sha256, PSNR vs
the first A render of that size. Writes only under --work and --out; secret-looking env vars are dropped and every
download is anonymous (public GitHub clone / releases, public HF repos).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

UNSLOTH = "https://github.com/unslothai/unsloth.git"
HF = "https://huggingface.co"
FILES = {"dit": "unsloth/FLUX.2-klein-4B-GGUF/resolve/main/flux-2-klein-4b-Q4_K_M.gguf",
         "llm": "unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
         "vae": "unsloth/FLUX.2-klein-4B/resolve/main/vae/diffusion_pytorch_model.safetensors"}
PROMPT = "a red fox sitting in fresh snow in a pine forest at golden hour, detailed fur, soft rim light"
SECRET = ("TOKEN", "API_KEY", "HF_AUTH", "SECRET", "PASSWORD")
RX = {"cond_s": r"get_learned_condition completed, taking ([0-9.]+)\s*(m?s)\b",
      "sampling_s": r"\bsampling completed, taking ([0-9.]+)\s*(m?s)\b",
      "vae_graph_s": r"computing vae decode graph completed, taking ([0-9.]+)\s*(m?s)\b",
      "decode_s": r"decode_first_stage completed, taking ([0-9.]+)\s*(m?s)\b",
      "total_s": r"generate_image completed in ([0-9.]+)\s*(m?s)\b"}
BAD_RX = re.compile(r"VK_ERROR|ErrorDeviceLost|device lost|pipeline creation failed|GGML_ASSERT|Segmentation|"
                    r"exception|failed to allocate|out of memory", re.I)
WIN = os.name == "nt"
T0 = time.time()

WRAPPER = r'''
import sys, hashlib
studio = sys.argv[1]
sys.path.insert(0, studio)
import install_sd_cpp_prebuilt as m
print(f"[wrap] installer {m.__file__} DEFAULT_TAG={m.DEFAULT_TAG}", flush=True)
_v = m._verify_sha256
def _verify(path, expected):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    pinned = m.PINNED_RELEASE_ASSETS.get(m.DEFAULT_TAG, {}).get(path.name)
    print(f"[wrap] sha256 check {path.name}: expected={expected} got=sha256:{h.hexdigest()} pinned_table={pinned}", flush=True)
    _v(path, expected)
    print(f"[wrap] sha256 check passed for {path.name}", flush=True)
m._verify_sha256 = _verify
_p = m.probe_module_loads
def _probe(module, **kw):
    why = _p(module, **kw)
    print(f"[wrap] ggml-vulkan module load check {module.name}: {'OK (loader accepted it)' if why is None else 'REFUSED: ' + why}", flush=True)
    return why
m.probe_module_loads = _probe
sys.exit(m.main(sys.argv[2:]))
'''


def say(msg: str) -> None:
    print(f"[sdpin {time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:.1f}m] {msg}", flush = True)


def clean_env(extra: dict | None = None) -> dict:
    env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in SECRET)}
    for k in list(env):
        if k.upper().startswith("UNSLOTH_SD_CPP") or k.upper() in ("LD_LIBRARY_PATH", "GGML_BACKEND_PATH"):
            env.pop(k)
    env.update(extra or {})
    return env


def sh(cmd, timeout = 900, cwd = None, env = None, log: Path | None = None) -> dict:
    t0 = time.time()
    try:
        p = subprocess.run([str(c) for c in cmd], capture_output = True, text = True, errors = "replace",
                           timeout = timeout, cwd = cwd, env = env or clean_env())
        rec = {"rc": p.returncode, "out": p.stdout + p.stderr}
    except subprocess.TimeoutExpired as e:
        rec = {"rc": "timeout", "out": str(e.stdout or "")}
    except OSError as e:
        rec = {"rc": "missing", "out": str(e)}
    rec["s"] = round(time.time() - t0, 1)
    if log:
        with open(log, "a", encoding = "utf-8", errors = "replace") as fh:
            fh.write(f"\n$ {' '.join(map(str, cmd))[:400]}\n{rec['out']}\n[rc={rec['rc']} {rec['s']}s]\n")
    return rec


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
    r = {"out": ""}
    for _ in range(3):  # anonymous only: no auth header
        r = sh(["curl.exe" if WIN else "curl", "-sS", "--fail", "-L", "--retry", "5", "--retry-delay", "5",
                "-o", str(dest) + ".part", url], timeout = 5400)
        if r["rc"] == 0:
            os.replace(str(dest) + ".part", dest)
            return {"url": url, "bytes": dest.stat().st_size, "s": r["s"]}
        time.sleep(10)
    return {"url": url, "error": r["out"][-500:]}


def host_info() -> dict:
    info: dict = {"platform": platform.platform(), "machine": platform.machine(), "nproc": os.cpu_count(),
                  "runner": os.environ.get("RUNNER_NAME"), "python": sys.version.split()[0]}
    if WIN:
        r = sh(["powershell", "-NoProfile", "-Command",
                "Get-CimInstance Win32_Processor | Select-Object -First 1 Name,NumberOfCores,NumberOfLogicalProcessors | Format-List;"
                "Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion | Format-List"], timeout = 120)
        info["cpu"] = r["out"].strip()
    else:
        txt = Path("/proc/cpuinfo").read_text(encoding = "utf-8", errors = "replace")
        m = re.search(r"^model name\s*:\s*(.+)$", txt, re.M)
        info["cpu"] = m.group(1).strip() if m else None
        f = re.search(r"^flags\s*:\s*(.+)$", txt, re.M)
        flags = set(f.group(1).split()) if f else set()
        info["flags"] = sorted(x for x in flags if x.startswith(("avx", "amx", "fma", "f16c", "bmi2")))
        info["lscpu"] = sh(["lscpu"], timeout = 60)["out"][:3000]
    return info


def ensure_pylibs(work: Path) -> dict:
    try:
        import numpy  # noqa: F401
        from PIL import Image  # noqa: F401
        return {"have": True}
    except Exception:  # noqa: BLE001
        pass
    tgt = work / "pylibs"
    r = sh([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "--target", tgt, "numpy", "pillow"],
           timeout = 900)
    sys.path.insert(0, str(tgt))
    try:
        import numpy  # noqa: F401
        from PIL import Image  # noqa: F401
        return {"installed": True}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"[:300], "rc": r["rc"], "out": r["out"][-800:]}


def pixels(p: Path):
    import numpy as np
    from PIL import Image
    return np.asarray(Image.open(p).convert("RGB"))


def img_stats(p: Path) -> dict:
    x = pixels(p).astype("int32")
    return {"mean": round(float(x.mean()), 3), "std": round(float(x.std()), 3),
            "black_frac": round(float((x.max(-1) == 0).mean()), 5), "constant": bool(x.std() < 0.5)}


def compare(p1: Path, p2: Path) -> dict:
    import numpy as np
    a, b = pixels(p1).astype(np.int32), pixels(p2).astype(np.int32)
    if a.shape != b.shape:
        return {"error": f"shape {a.shape} vs {b.shape}"}
    d = np.abs(a - b)
    mse = float((d.astype(np.float64) ** 2).mean())
    return {"identical": bool(d.max() == 0), "max_abs": int(d.max()), "frac_diff": round(float((d > 0).mean()), 6),
            "psnr_db": None if mse == 0 else round(10 * math.log10(255 ** 2 / mse), 3)}


def secs(text: str, rx: str):
    v = re.findall(rx, text)
    if not v:
        return None
    num, unit = v[-1]
    return round(float(num) / (1000.0 if unit == "ms" else 1.0), 3)


def install_arm(a, arm: str, src: Path, work: Path) -> dict:
    d = work / f"inst_{arm}"
    shutil.rmtree(d, ignore_errors = True)
    logp = a.out.parent / f"install_{arm}.log"
    wrap = work / "install_wrap.py"
    wrap.write_text(WRAPPER, encoding = "utf-8")
    cmd = [sys.executable, "-u", wrap, src / "studio", "--accelerator", "vulkan", "--install-dir", d]
    r = sh(cmd, timeout = 1800, cwd = src, env = clean_env({"PYTHONUTF8": "1"}))
    logp.write_text(f"$ {' '.join(map(str, cmd))}\n{r['out']}\n[rc={r['rc']} {r['s']}s]\n", encoding = "utf-8")
    rec: dict = {"rc": r["rc"], "s": r["s"], "log_tail": r["out"][-2500:]}
    rec["key_lines"] = [ln.strip()[:400] for ln in r["out"].splitlines()
                        if re.search(r"\[wrap\]|sd-cli: source|downloading |verified |installed sd-|error|WARNING|refus", ln)]
    m = re.findall(r"installed sd-cli -> (.+)", r["out"])
    exe = Path(m[-1].strip()) if m else None
    if exe is None or not exe.is_file():
        c = [p for p in d.rglob("sd-cli.exe" if WIN else "sd-cli") if p.is_file()]
        exe = c[0] if c else None
    rec["sd_cli"] = str(exe) if exe else None
    if exe:
        bdir = exe.parent
        rec["files"] = sorted(p.name for p in bdir.iterdir())[:80]
        rec["cpu_variants"] = sorted(re.sub(r"^(lib)?ggml-cpu-|\.(dll|so)$", "", p.name)
                                     for p in bdir.glob("ggml-cpu-*.dll" if WIN else "libggml-cpu-*.so*"))
        rec["vulkan_module"] = sorted(p.name for p in d.rglob("*") if p.name in ("libggml-vulkan.so", "ggml-vulkan.dll"))
        lst = sh([exe, "--list-devices"], timeout = 180, cwd = work,
                 env = clean_env({"MESA_SHADER_CACHE_DIR": str(work / "shader_cache")}))
        rec["list_devices"] = {"rc": lst["rc"], "out": lst["out"][-2500:]}
        with open(logp, "a", encoding = "utf-8", errors = "replace") as fh:
            fh.write(f"\n$ {exe} --list-devices\n{lst['out']}\n[rc={lst['rc']}]\n")
    rec["record"] = None
    for p in d.glob("*.json"):
        if "install" in p.name.lower() or "record" in p.name.lower():
            rec["record"] = p.read_text(encoding = "utf-8", errors = "replace")[:1500]
    return rec


def argv(exe: str, models: dict, out_png: Path, size: int, seed: int, steps: int, tile: int) -> list:
    return [exe, "--diffusion-model", models["dit"], "--llm", models["llm"], "--vae", models["vae"], "-p", PROMPT,
            "-W", str(size), "-H", str(size), "--steps", str(steps), "--cfg-scale", "1.0", "-s", str(seed), "--rng", "cpu",
            "--flash-attn", "off,diffusion=on,te=auto",
            # tile == size: Studio's whole-image GPU decode (one tile, "num tiles : 1, 1")
            "--vae-tiling", "--vae-tile-size", str(tile), "-o", str(out_png), "-v"]


def render(a, exe: str, models: dict, runs: Path, label: str, size: int, seed: int, work: Path, tile: int) -> dict:
    png, logp = runs / f"{label}.png", runs / f"{label}.log"
    png.unlink(missing_ok = True)
    env = clean_env({"MESA_SHADER_CACHE_DIR": str(work / "shader_cache"), "XDG_CACHE_HOME": str(work / "cache")})
    rec: dict = {"label": label, "size": size, "seed": seed, "tile": tile}
    lines: list = []
    t0 = time.time()
    p = subprocess.Popen(argv(exe, models, png, size, seed, a.steps, tile), stdout = subprocess.PIPE,
                         stderr = subprocess.STDOUT, env = env, cwd = runs, text = True, errors = "replace", bufsize = 1)

    def reader():
        for ln in p.stdout:
            lines.append((time.time() - t0, ln.rstrip("\n")))

    th = threading.Thread(target = reader, daemon = True)
    th.start()
    try:
        p.wait(timeout = a.run_timeout)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        rc = "timeout"
    th.join(timeout = 30)
    rec["wall_s"] = round(time.time() - t0, 2)
    rec["rc"] = rc
    text = "\n".join(ln for _, ln in lines)
    with open(logp, "w", encoding = "utf-8", errors = "replace") as fh:
        for t, ln in lines:
            if not re.search(r"\|\s*\d+/\d+", ln):  # drop progress bars
                fh.write(f"[{t:9.3f}] {ln[:600]}\n")
    for k, rx in RX.items():
        rec[k] = secs(text, rx)
    rec["tiles"] = (re.findall(r"num tiles : (\d+), (\d+)", text) or [None])[-1]
    rec["tile_line"] = (re.findall(r"VAE decode tile size: ([^\n]+?) ---", text) or [None])[-1]
    bufs = re.findall(r"vae compute buffer size: ([0-9.]+) MB\((\w+)\) on (\S+)", text)
    rec["vae_buf"] = [f"{mb} MB({kind}) on {dev}" for mb, kind, dev in bufs]
    rec["vae_vram_mb"] = round(sum(float(mb) for mb, kind, _ in bufs if kind == "VRAM"), 2)
    rec["vae_ram_mb"] = round(sum(float(mb) for mb, kind, _ in bufs if kind == "RAM"), 2)
    m = re.findall(r"loaded CPU backend from (.+)", text)
    rec["cpu_backend"] = Path(m[0].strip()).name if m else "static (none loaded)"
    rec["backend_loads"] = list(dict.fromkeys(ln.strip()[:250] for _, ln in lines if re.search(r"loaded \w+ backend from", ln)))[:6]
    rec["system_info"] = (re.findall(r"(CPU : [^\n]+)", text) or [None])[0]
    rec["vk_device"] = (re.findall(r"ggml_vulkan: 0 = ([^\n]+)", text) or [None])[0]
    rec["bad_lines"] = list(dict.fromkeys(ln.strip()[:250] for _, ln in lines if BAD_RX.search(ln)))[:12]
    rec["png"] = str(png) if png.is_file() else None
    if rc == 0 and png.is_file():
        rec["sha256"] = sha(png)
        rec["stats"] = img_stats(png)
    else:
        rec["tail"] = text[-3000:]
    return rec


def med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(statistics.median(xs), 3) if xs else None


def clone(a, work: Path, log: Path) -> dict:
    src = work / "unsloth"
    g = ["git", "-c", "core.autocrlf=false", "-c", "advice.detachedHead=false"]
    shutil.rmtree(src, ignore_errors = True)
    src.mkdir(parents = True)
    for cmd in (g + ["init", "-q"], g + ["remote", "add", "origin", UNSLOTH],
                g + ["fetch", "-q", "--depth", "1", "origin", a.unsloth_sha], g + ["checkout", "-q", "FETCH_HEAD"]):
        r = sh(cmd, timeout = 1800, cwd = src, log = log)
        if r["rc"] != 0:
            return {"error": f"{' '.join(cmd)} rc={r['rc']}: {r['out'][-600:]}"}
    head = sh(g + ["rev-parse", "HEAD"], cwd = src)["out"].strip()
    return {"src": src, "head": head}


def tag_of(src: Path) -> str | None:
    txt = (src / "studio" / "install_sd_cpp_prebuilt.py").read_text(encoding = "utf-8")
    m = re.search(r'^DEFAULT_TAG = "([^"]+)"', txt, re.M)
    return m.group(1) if m else None


def run(a) -> dict:
    work: Path = a.work
    work.mkdir(parents = True, exist_ok = True)
    log = work / "setup.log"
    out: dict = {"args": {k: str(v) for k, v in vars(a).items()}, "host": host_info(),
                 "disk_free_gb": round(shutil.disk_usage(work).free / 1e9, 1)}
    say(f"host: {out['host'].get('cpu')}")
    pool = cf.ThreadPoolExecutor(max_workers = 3)
    futs = {k: pool.submit(fetch, f"{HF}/{f}", work / "models" / Path(f).name.replace("diffusion_pytorch_model", "flux2_vae"))
            for k, f in FILES.items()}
    out["pylibs"] = ensure_pylibs(work)
    c = clone(a, work, log)
    out["clone"] = {k: str(v) for k, v in c.items()}
    if "error" in c:
        out["skipped"] = "clone failed"
        return out
    src = c["src"]
    out["tag_A"] = tag_of(src)
    say(f"install A ({out['tag_A']})")
    inst = {"A": install_arm(a, "A", src, work)}
    diff = Path(a.diff).resolve()
    out["diff_sha256"] = sha(diff)
    r = sh(["git", "-c", "core.autocrlf=false", "apply", "--verbose", diff], cwd = src, log = log)
    out["diff_apply"] = {"rc": r["rc"], "out": r["out"][-600:]}
    st = sh(["git", "status", "--porcelain"], cwd = src)
    out["diff_changed"] = st["out"].strip()
    if r["rc"] != 0:
        out["skipped"] = "diff did not apply"
        out["install"] = inst
        return out
    out["tag_B"] = tag_of(src)
    say(f"install B ({out['tag_B']})")
    inst["B"] = install_arm(a, "B", src, work)
    out["install"] = inst
    for arm, rec in inst.items():
        say(f"install {arm}: rc={rec['rc']} cli={rec.get('sd_cli')} variants={rec.get('cpu_variants')} key={rec['key_lines']}")
    out["model_fetch"] = {k: f.result() for k, f in futs.items()}
    pool.shutdown()
    if any(not inst[x].get("sd_cli") for x in inst) or any("error" in v for v in out["model_fetch"].values()) \
            or "error" in out["pylibs"]:
        out["skipped"] = "install, models or pylibs missing"
        return out
    exes = {x: inst[x]["sd_cli"] for x in inst}
    models = {k: str(work / "models" / Path(f).name.replace("diffusion_pytorch_model", "flux2_vae")) for k, f in FILES.items()}
    runs = work / "runs"
    runs.mkdir(parents = True, exist_ok = True)
    say("warm-up (shader compile) per arm at 512")
    out["warmup"] = [render(a, exes[x], models, runs, f"warm_{x}", 512, 1, work, 512) for x in ("A", "B")]
    for w in out["warmup"]:
        w.pop("tail", None)
        say(f"  warm {w['label']} rc={w['rc']} cpu={w['cpu_backend']} vk={w['vk_device']} bad={w['bad_lines']}")
    deadline = T0 + a.budget_min * 60
    out["renders"] = []
    ref: dict = {}

    def one(arm: str, size: int, label: str, tile: int, kind: str, i: int) -> None:
        say(f"render {label}")
        r = render(a, exes[arm], models, runs, label, size, a.seed, work, tile)
        r.update(arm = arm, i = i, kind = kind)
        if r.get("png"):
            if size not in ref:
                ref[size] = Path(r["png"])
            else:
                r["vs_first_A"] = compare(ref[size], Path(r["png"]))
                r["vs_first_A"]["first"] = ref[size].name
        out["renders"].append(r)
        say(f"  rc={r['rc']} decode={r['decode_s']} graph={r['vae_graph_s']} samp={r['sampling_s']} vram={r['vae_vram_mb']} "
            f"ram={r['vae_ram_mb']} tiles={r['tiles']} cpu={r['cpu_backend']} vs={r.get('vs_first_A')} bad={r['bad_lines']}")
        (a.out.parent / "partial.json").write_text(json.dumps(out, indent = 1, default = str), encoding = "utf-8")

    for size in [int(s) for s in a.sizes.split(",")]:
        for i, arm in enumerate(a.order.split(",")):
            if time.time() > deadline:
                out.setdefault("budget_hit", f"stopped before {size}/{i}")
                break
            one(arm, size, f"s{size}_{i}_{arm}", size, "ab", i)
    for size in [int(s) for s in a.tile_sizes.split(",")]:
        for rep in range(a.tile_reps):
            for kind, tile in (("whole", size), (f"tile{a.tile}", a.tile)):
                if time.time() > deadline:
                    out.setdefault("budget_hit", f"stopped before tile {size}/{rep}/{kind}")
                    break
                one("B", size, f"t{size}_B_{kind}_r{rep}", tile, kind, rep)
    summ: dict = {}
    for r in out["renders"]:
        k = f"{r['kind']}_{r['size']}_{r['arm']}"
        s = summ.setdefault(k, {"n": 0, "rc": [], "decode_s": [], "vae_graph_s": [], "sampling_s": [], "wall_s": [],
                                "vram": [], "ram": [], "cpu": [], "sha": [], "psnr": [], "identical": [], "tiles": [], "bad": []})
        s["n"] += 1
        s["rc"].append(r["rc"])
        for f in ("decode_s", "vae_graph_s", "sampling_s", "wall_s"):
            s[f].append(r.get(f))
        s["vram"].append(r["vae_vram_mb"])
        s["ram"].append(r["vae_ram_mb"])
        s["cpu"].append(r["cpu_backend"])
        s["sha"].append((r.get("sha256") or "")[:16])
        s["psnr"].append((r.get("vs_first_A") or {}).get("psnr_db"))
        s["identical"].append((r.get("vs_first_A") or {}).get("identical"))
        s["tiles"].append(r["tiles"])
        s["bad"].extend(r["bad_lines"])
    for s in summ.values():
        s["decode_med"] = med(s["decode_s"])
        s["graph_med"] = med(s["vae_graph_s"])
        s["sampling_med"] = med(s["sampling_s"])
    out["summary"] = summ
    out["probe_minutes"] = round((time.time() - T0) / 60, 1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type = Path, required = True)
    ap.add_argument("--out", type = Path, required = True)
    ap.add_argument("--unsloth-sha", required = True)
    ap.add_argument("--diff", default = str(Path(__file__).resolve().parent / "installer_pin.diff"))
    ap.add_argument("--order", default = "A,B,B,A")
    ap.add_argument("--sizes", default = "1024,1536,2048")
    ap.add_argument("--tile-sizes", default = "1536,2048")
    ap.add_argument("--tile", type = int, default = 1024)
    ap.add_argument("--tile-reps", type = int, default = 2)
    ap.add_argument("--seed", type = int, default = 42)
    ap.add_argument("--steps", type = int, default = 4)
    ap.add_argument("--budget-min", type = int, default = 120)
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
