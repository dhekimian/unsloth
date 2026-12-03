#!/usr/bin/env python3
"""Probe: query-chunked VAE attention on Vulkan for unslothai/stable-diffusion.cpp 0c69df28 (Studio pin u0c69df2).
One sd-cli Vulkan build per arm from ONE source tree:

  base = fork 0c69df28 + its ggml patch series
  head = base + vk_vae_chunk.patch (src/core/ggml_extend.cpp: unmasked attention split over query chunks, each chunk
         shrunk until the backend's supports_op accepts it), incremental rebuild

Workload: FLUX.2 klein 4B Q4_K_M + Qwen3-4B Q4_K_M, Studio's flash attention modules (off,diffusion=on,te=auto),
whole (untiled) VAE decode, 4 steps, fixed seeds. At 1536 / 2048 the base VAE score matrix (5.4 / 16.8 GB) is over
the Vulkan buffer limit, so ggml schedules it on the CPU. Per render: rc, wall, stage times, every "vae compute buffer
size" line (MB, RAM/VRAM, device), PNG sha256, pixel stats, max abs pixel diff and PSNR vs the first base render of
the same (size, prompt). Writes only under --work and --out; no token or secret is read or sent (secret-looking env
vars are dropped, downloads are anonymous from public repos).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

FORK = "https://github.com/unslothai/stable-diffusion.cpp.git"
FORK_SHA = "0c69df280ba527acc99ac8dc9cf8e2e0fbe1405d"  # Studio pin master-982-0518b34-u0c69df2
HF = "https://huggingface.co"
FILES = {"dit": "unsloth/FLUX.2-klein-4B-GGUF/resolve/main/flux-2-klein-4b-Q4_K_M.gguf",
         "llm": "unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
         "vae": "unsloth/FLUX.2-klein-4B/resolve/main/vae/diffusion_pytorch_model.safetensors"}
VK_VER = "1.4.363.1"
W64DEVKIT = "https://github.com/skeeto/w64devkit/releases/download/v2.11.0/w64devkit-x64-2.11.0.7z.exe"
PATCH = "vk_vae_chunk.patch"
PROMPTS = ["a red fox sitting in fresh snow in a pine forest at golden hour, detailed fur, soft rim light",
           "a white porcelain teapot on a black table against a bright white wall, studio product photo, hard shadows"]
SECRET = ("TOKEN", "API_KEY", "HF_AUTH", "SECRET", "PASSWORD")
RX = {"sampling_s": r"\bsampling completed, taking ([0-9.]+)s", "decode_s": r"decode_first_stage completed, taking ([0-9.]+)s",
      "cond_s": r"get_learned_condition completed, taking ([0-9.]+)s", "total_s": r"generate_image completed in ([0-9.]+)s"}
KEEP_RX = re.compile(r"vae|VAE|decode|completed|taking|sampling|error|Error|ERROR|assert|lost|nan|ggml_vulkan: \d|"
                     r"Device 0|buffer size|tile", re.I)
BAD_RX = re.compile(r"VK_ERROR|ErrorDeviceLost|device lost|pipeline creation failed|GGML_ASSERT|Segmentation|exception", re.I)
WIN = False
T0 = time.time()


def say(msg: str) -> None:
    print(f"[vkvc {time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:.1f}m] {msg}", flush = True)


def clean_env(extra: dict | None = None, base: dict | None = None) -> dict:
    env = {k: v for k, v in (base or os.environ).items() if not any(s in k.upper() for s in SECRET)}
    env.update(extra or {})
    return env


def sh(cmd, timeout = 900, cwd = None, env = None, log: Path | None = None, tail = 2500) -> dict:
    t0 = time.time()
    rec = {"cmd": " ".join(map(str, cmd))[:300]}
    try:
        p = subprocess.run([str(c) for c in cmd], capture_output = True, text = True, errors = "replace",
                           timeout = timeout, cwd = cwd, env = env or clean_env())
        out = p.stdout + p.stderr
        rec.update(rc = p.returncode, out = out[-tail:])
    except subprocess.TimeoutExpired as e:
        out = str(e.stdout or "")
        rec.update(rc = "timeout", out = out[-tail:])
    except OSError as e:
        out = str(e)
        rec.update(rc = "missing", out = out)
    rec["s"] = round(time.time() - t0, 1)
    if log:
        with open(log, "a", encoding = "utf-8", errors = "replace") as fh:
            fh.write(f"\n$ {rec['cmd']}\n{out}\n[rc={rec['rc']}]\n")
    return rec


def sha(p: Path, algo = "sha256") -> str:
    h = hashlib.new(algo)
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path, log: Path) -> dict:
    dest.parent.mkdir(parents = True, exist_ok = True)
    if dest.is_file() and dest.stat().st_size > 0:
        return {"cached": True, "bytes": dest.stat().st_size}
    rcs = []
    for _ in range(3):  # anonymous only: no auth header
        r = sh(["curl.exe" if WIN else "curl", "-sS", "--fail", "-L", "--retry", "5", "--retry-delay", "5",
                "-o", str(dest) + ".part", url], timeout = 5400, log = log)
        rcs.append(r["rc"])
        if r["rc"] == 0:
            os.replace(str(dest) + ".part", dest)
            return {"url": url, "bytes": dest.stat().st_size, "s": r["s"]}
        time.sleep(10)
    return {"url": url, "error": f"curl rc={rcs}"}


# ---------------------------------------------------------------- toolchain
def msvc_env() -> dict | None:
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio" / \
        "Installer" / "vswhere.exe"
    if not vswhere.is_file():
        return None
    r = sh([vswhere, "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property", "installationPath"], timeout = 60)
    inst = r["out"].strip().splitlines()[0].strip() if r["rc"] == 0 and r["out"].strip() else ""
    bat = Path(inst) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat" if inst else None
    if not bat or not bat.is_file():
        return None
    r = sh(["cmd", "/c", f'call "{bat}" >nul 2>&1 && set'], timeout = 120, tail = 10**6)
    env = dict(ln.split("=", 1) for ln in r["out"].splitlines() if "=" in ln and not ln.startswith("="))
    return env if r["rc"] == 0 and shutil.which("cl", path = env.get("Path") or env.get("PATH")) else None


def toolchain(a, work: Path, log: Path) -> tuple[dict, dict | None]:
    tc: dict = {"which": {t: shutil.which(t) for t in ("git", "curl", "cmake", "ninja", "c++", "cl", "glslc", "nvcc", "ccache")}}
    env = clean_env()
    sep = os.pathsep
    tools = work / "pytools"
    if not (tools / "cmake" / "data" / "bin").is_dir():
        tc["pip"] = sh([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "--target", tools,
                        "cmake>=3.28", "ninja"], timeout = 900, log = log)
    tool_bin = [str(tools / m / "data" / "bin") for m in ("cmake", "ninja")] + [str(tools / "bin"), str(tools / "Scripts")]
    missing = []
    if a.backend == "cuda":
        nvcc = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if Path("/usr/local/cuda/bin/nvcc").is_file() else None)
        tc["nvcc"] = nvcc
        if not nvcc:
            missing.append("nvcc")
        else:
            tool_bin.append(str(Path(nvcc).parent))
            tc["nvcc_version"] = sh([nvcc, "--version"], timeout = 60)["out"].strip().splitlines()[-1:]
        r = sh(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total", "--format=csv,noheader"], timeout = 60)
        tc["gpu"] = r["out"].strip()
        try:
            tc["cuda_arch"] = r["out"].strip().splitlines()[0].split(",")[1].strip().replace(".", "")
        except Exception:  # noqa: BLE001
            missing.append("compute capability")
        bin_dir = None
    else:
        sdk_root = work / "vulkan_sdk"
        if WIN:
            exe = work / "dl" / "vulkan_sdk.exe"
            if not (sdk_root / "Bin" / "glslc.exe").is_file():
                tc["sdk_fetch"] = fetch(f"https://sdk.lunarg.com/sdk/download/{VK_VER}/windows/vulkan_sdk.exe", exe, log)
                tc["sdk_install"] = sh([exe, "--root", sdk_root, "--accept-licenses", "--default-answer",
                                        "--confirm-command", "install", "copy_only=1"], timeout = 1800, log = log)
            sdk = sdk_root
            glslc = sdk / "Bin" / "glslc.exe"
            bin_dir = sdk / "Bin"
        else:
            arc = work / "dl" / "vulkan_sdk.tar.xz"
            if not list(sdk_root.glob("*/x86_64/bin/glslc")):
                tc["sdk_fetch"] = fetch(f"https://sdk.lunarg.com/sdk/download/{VK_VER}/linux/vulkan_sdk.tar.xz", arc, log)
                if arc.is_file():
                    sdk_root.mkdir(parents = True, exist_ok = True)
                    tc["sdk_untar"] = sh(["tar", "-xJf", arc, "-C", sdk_root], timeout = 1800, log = log)
                    arc.unlink(missing_ok = True)
            c = sorted(sdk_root.glob("*/x86_64/bin/glslc"))
            sdk = c[0].parent.parent if c else sdk_root / VK_VER / "x86_64"
            glslc = sdk / "bin" / "glslc"
            sysvk = [p for p in ("/usr/lib/x86_64-linux-gnu/libvulkan.so.1", "/usr/lib64/libvulkan.so.1") if Path(p).is_file()]
            libs = sysvk + [str(p) for p in sorted(sdk.rglob("libvulkan.so*"))]
            tc["vulkan_library"] = libs[0] if libs else None
            bin_dir = sdk / "bin"
        tc["sdk"], tc["glslc"] = str(sdk), glslc.is_file()
        if not glslc.is_file():
            missing.append(f"Vulkan SDK glslc ({glslc})")
        env["VULKAN_SDK"] = str(sdk)
    if WIN:
        ms = msvc_env()
        if ms:
            env.update(clean_env(base = ms))
            tc["compiler"] = "msvc"
        else:
            dk = work / "w64devkit"
            if not (dk / "bin" / "g++.exe").is_file():
                sfx = work / "dl" / "w64devkit.7z.exe"
                tc["w64devkit_fetch"] = fetch(W64DEVKIT, sfx, log)
                tc["w64devkit_extract"] = sh([sfx, f"-o{work}", "-y"], timeout = 900, log = log)
            if (dk / "bin" / "g++.exe").is_file():
                tool_bin.append(str(dk / "bin"))
                env.update(CC = "gcc", CXX = "g++")
                tc["compiler"] = "w64devkit"
            else:
                missing.append("C++ compiler")
        env = {k.upper(): v for k, v in env.items()}
    else:
        tc["compiler"] = shutil.which("c++") or shutil.which("g++")
        if not tc["compiler"]:
            missing.append("C++ compiler on PATH")
    env["PATH"] = sep.join([*([str(bin_dir)] if bin_dir else []), *tool_bin, env.get("PATH", "")])
    for k, cmd in (("cmake", ["cmake", "--version"]), ("ninja", ["ninja", "--version"])):
        r = sh(cmd, timeout = 60, env = env)
        tc[k] = r["out"].strip().splitlines()[0][:100] if r["rc"] == 0 and r["out"].strip() else f"rc={r['rc']}"
        if r["rc"] != 0:
            missing.append(k)
    tc["missing"] = missing
    return tc, (None if missing else env)


def build(a, src: Path, env: dict, tc: dict, log: Path) -> dict:
    b = src / "build"
    rec: dict = {}
    if not (b / "CMakeCache.txt").is_file():
        flags = ["-DCMAKE_BUILD_TYPE=Release", "-DSD_BUILD_EXAMPLES=ON", "-DSD_SERVER_BUILD_FRONTEND=OFF",
                 "-DSD_WEBP=OFF", "-DSD_WEBM=OFF", "-DGGML_NATIVE=OFF", "-DBUILD_SHARED_LIBS=OFF"]
        if a.backend == "cuda":
            flags += ["-DSD_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={tc['cuda_arch']}", f"-DCMAKE_CUDA_COMPILER={tc['nvcc']}"]
            if tc["which"].get("ccache"):
                flags += ["-DCMAKE_C_COMPILER_LAUNCHER=ccache", "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache",
                          "-DCMAKE_CUDA_COMPILER_LAUNCHER=ccache"]
        else:
            flags += ["-DSD_VULKAN=ON", "-DGGML_CCACHE=OFF"]
            if tc.get("vulkan_library"):
                flags.append(f"-DVulkan_LIBRARY={tc['vulkan_library']}")
        rec["configure"] = sh(["cmake", "-S", src, "-B", b, "-G", "Ninja", *flags], timeout = 900, env = env, log = log)
    rec["build"] = sh(["cmake", "--build", b, "--config", "Release", "-j", str(os.cpu_count() or 8), "--target", "sd-cli"],
                      timeout = 7200, env = env, log = log)
    exe = [p for p in b.rglob("sd-cli.exe" if WIN else "sd-cli") if p.is_file()]
    rec["exe"] = str(exe[0]) if exe else None
    return rec




def binaries(a, work: Path, env: dict, tc: dict, log: Path) -> dict:
    out: dict = {"fork_sha": FORK_SHA}
    src = work / "src"
    g = ["git", "-c", "core.autocrlf=false", "-c", "advice.detachedHead=false"]
    if not (src / ".git").is_dir():
        src.mkdir(parents = True, exist_ok = True)
        for cmd in (g + ["init", "-q"], g + ["remote", "add", "origin", FORK],
                    g + ["fetch", "-q", "--depth", "1", "origin", FORK_SHA], g + ["checkout", "-q", "FETCH_HEAD"],
                    g + ["submodule", "update", "--init", "--depth", "1", "ggml"]):
            r = sh(cmd, timeout = 1800, cwd = src, env = env, log = log)
            if r["rc"] != 0:
                out["error"] = f"{r['cmd']} rc={r['rc']}"
                return out
        pdir = src / "scripts" / "unsloth" / "ggml-patches"
        series = sorted(pdir.glob("*.patch"))
        out["series_len"] = len(series)
        out["series_has_0076"] = (pdir / PATCH).is_file()
        fails = [p.name for p in series
                 if sh(g + ["-C", src / "ggml", "apply", f"../scripts/unsloth/ggml-patches/{p.name}"], env = env, log = log)["rc"] != 0]
        out["series_failures"] = fails
        if fails:
            out["error"] = "ggml series did not apply"
            return out
    out["head"] = sh(g + ["rev-parse", "HEAD"], cwd = src, env = env)["out"].strip()
    ext_cpp = src / "src" / "core" / "ggml_extend.cpp"
    for arm in a.arms:
        if arm == "head":
            d = Path(a.diff_dir) / PATCH
            out["patch_sha256"] = sha(d)
            r = sh(g + ["-C", src, "apply", "--verbose", d.resolve()], env = env, log = log)
            if r["rc"] != 0:
                out["error"] = f"patch did not apply: {r['out'][-800:]}"
                return out
        txt = ext_cpp.read_text(encoding = "utf-8")
        out[f"chunk_code_{arm}"] = {"query_chunk": "ggml_ext_vec_concat(runner_ctx, outs, 1)" in txt,
                                    "backend_probe": "attention_query_chunk_for_backend" in txt}
        say(f"building {arm}")
        b = build(a, src, env, tc, log)
        out[f"build_{arm}"] = {"rc": b["build"]["rc"], "s": b["build"]["s"], "configure_rc": b.get("configure", {}).get("rc")}
        if not b["exe"] or b["build"]["rc"] != 0:
            out["error"] = f"build {arm} failed: {b['build']['out'][-2000:]}"
            return out
        dst = work / f"bin_{arm}"
        shutil.rmtree(dst, ignore_errors = True)
        dst.mkdir(parents = True)
        shutil.copy2(b["exe"], dst / Path(b["exe"]).name)
        out[arm] = str(dst / Path(b["exe"]).name)
        out[f"{arm}_sha256"] = sha(Path(out[arm]))
    return out


def ensure_pylibs(work: Path, log: Path) -> dict:
    try:
        import numpy  # noqa: F401
        from PIL import Image  # noqa: F401
        return {"have": True}
    except Exception:  # noqa: BLE001
        pass
    tgt = work / "pylibs"
    r = sh([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "--target", tgt, "numpy", "pillow"],
           timeout = 900, log = log)
    sys.path.insert(0, str(tgt))
    try:
        import numpy  # noqa: F401
        from PIL import Image  # noqa: F401
        return {"installed": True, "rc": r["rc"]}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"[:300], "rc": r["rc"]}


def pixels(p: Path):
    import numpy as np
    from PIL import Image
    return np.asarray(Image.open(p).convert("RGB"))


def img_stats(p: Path) -> dict:
    import numpy as np
    x = pixels(p).astype(np.int32)
    lum = x.mean(-1)
    return {"mean": round(float(x.mean()), 3), "std": round(float(x.std()), 3),
            "black_frac": round(float((x.max(-1) == 0).mean()), 5), "white_frac": round(float((x.min(-1) == 255).mean()), 5),
            "constant": bool(x.std() < 0.5), "lum_std_rows_min": round(float(lum.std(1).min()), 3),
            "px_sha": hashlib.sha256(pixels(p).tobytes()).hexdigest()[:16]}


def compare(p1: Path, p2: Path) -> dict:
    import numpy as np
    a, b = pixels(p1).astype(np.int32), pixels(p2).astype(np.int32)
    if a.shape != b.shape:
        return {"error": f"shape {a.shape} vs {b.shape}"}
    d = np.abs(a - b)
    mse = float((d.astype(np.float64) ** 2).mean())
    return {"identical": bool(d.max() == 0), "max_abs": int(d.max()), "frac_diff": round(float((d > 0).mean()), 6),
            "frac_gt1": round(float((d > 1).mean()), 6), "psnr_db": None if mse == 0 else round(10 * math.log10(255 ** 2 / mse), 3)}


def argv(exe: str, models: dict, out_png: Path, size: int, prompt: str, seed: int, steps: int) -> list:
    return [exe, "--diffusion-model", models["dit"], "--llm", models["llm"], "--vae", models["vae"], "-p", prompt,
            "-W", str(size), "-H", str(size), "--steps", str(steps), "--cfg-scale", "1.0", "-s", str(seed), "--rng", "cpu",
            "--flash-attn", "off,diffusion=on,te=auto",
            # Studio's whole-tile GPU decode: one tile covering the image (untiled), sd.cpp halves it only on OOM
            "--vae-tiling", "--vae-tile-size", str(size), "-o", str(out_png), "-v"]


def render(a, exe: str, models: dict, runs: Path, label: str, size: int, prompt: str, seed: int, work: Path) -> dict:
    png, logp = runs / f"{label}.png", runs / f"{label}.log"
    png.unlink(missing_ok = True)
    env = clean_env({"MESA_SHADER_CACHE_DIR": str(work / "shader_cache"), "XDG_CACHE_HOME": str(work / "cache")})
    rec: dict = {"label": label, "size": size, "seed": seed, "cols": (size // 8) ** 2}
    lines: list = []
    t0 = time.time()
    p = subprocess.Popen(argv(exe, models, png, size, prompt, seed, a.steps), stdout = subprocess.PIPE,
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
            if KEEP_RX.search(ln) and not re.search(r"\|\s*\d+/\d+", ln):
                fh.write(f"[{t:9.3f}] {ln[:400]}\n")
    for k, rx in RX.items():
        v = re.findall(rx, text)
        rec[k] = float(v[-1]) if v else None
    m = re.findall(r"decode_first_stage completed, taking ([0-9.]+)\s*ms", text)
    if rec["decode_s"] is None and m:
        rec["decode_s"] = float(m[-1]) / 1000
    rec["tiles"] = (re.findall(r"num tiles : (\d+), (\d+)", text) or [None])[-1]
    rec["vae_buf"] = [f"{mb} MB({kind}) on {dev}" for mb, kind, dev in
                      re.findall(r"vae compute buffer size: ([0-9.]+) MB\((\w+)\) on (\S+)", text)]
    rec["vae_ram_mb"] = sum(float(mb) for mb, kind, _ in
                            re.findall(r"vae compute buffer size: ([0-9.]+) MB\((\w+)\) on (\S+)", text) if kind == "RAM")
    rec["vk_device"] = (re.findall(r"ggml_vulkan: 0 = ([^\n]+)", text) or [None])[0]
    rec["bad_lines"] = list(dict.fromkeys(ln.strip()[:250] for _, ln in lines if BAD_RX.search(ln)))[:12]
    rec["png"] = str(png) if png.is_file() else None
    if rc == 0 and png.is_file():
        rec["sha256"] = sha(png)[:16]
        rec["stats"] = img_stats(png)
    else:
        rec["tail"] = text[-3000:]
    return rec


def med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(statistics.median(xs), 3) if xs else None


def run(a) -> dict:
    work: Path = a.work
    work.mkdir(parents = True, exist_ok = True)
    log = work / "build.log"
    out: dict = {"args": {k: str(v) for k, v in vars(a).items()}, "runner": os.environ.get("RUNNER_NAME"),
                 "python": sys.version.split()[0], "nproc": os.cpu_count(), "disk_free_gb": round(shutil.disk_usage(work).free / 1e9, 1)}
    pool = cf.ThreadPoolExecutor(max_workers = 3)
    futs = {k: pool.submit(fetch, f"{HF}/{f}", work / "models" / Path(f).name.replace("diffusion_pytorch_model", "flux2_vae"), log)
            for k, f in FILES.items()}
    out["pylibs"] = ensure_pylibs(work, log)
    say("toolchain")
    out["toolchain"], env = toolchain(a, work, log)
    path = (env or os.environ).get("PATH")
    vk = shutil.which("vulkaninfo", path = path) or shutil.which("vulkaninfoSDK", path = path)
    out["vulkaninfo"] = sh([vk, "--summary"], timeout = 60, env = env)["out"][-2000:] if vk else "vulkaninfo not found"
    if vk:
        full = sh([vk], timeout = 120, env = env, tail = 10**7)["out"]
        out["vk_limits"] = sorted(set(ln.strip() for ln in full.splitlines()
                                      if re.search(r"maxStorageBufferRange|maxBufferSize|maxMemoryAllocationSize|"
                                                   r"deviceName|shaderInt64", ln)))[:40]
    if env is None:
        out["skipped"] = "toolchain missing: " + "; ".join(out["toolchain"]["missing"])
        pool.shutdown(wait = False, cancel_futures = True)
        return out
    out["bin"] = binaries(a, work, env, out["toolchain"], log)
    say(f"binaries: { {k: v for k, v in out['bin'].items() if k.startswith(('build_', 'chunk_code_')) or k == 'error'} }")
    out["model_fetch"] = {k: f.result() for k, f in futs.items()}
    pool.shutdown()
    b = out["bin"]
    if any(arm not in b for arm in a.arms) or any("error" in v for v in out["model_fetch"].values()) or "error" in out["pylibs"]:
        out["skipped"] = "binaries, models or pylibs missing"
        out["build_log_tail"] = log.read_text(encoding = "utf-8", errors = "replace")[-4000:]
        return out
    models = {k: str(work / "models" / Path(f).name.replace("diffusion_pytorch_model", "flux2_vae")) for k, f in FILES.items()}
    runs = work / "runs"
    runs.mkdir(parents = True, exist_ok = True)
    say("warm-up (shader compile) per arm at 512")
    out["warmup"] = [render(a, b[arm], models, runs, f"warm_{arm}", 512, PROMPTS[0], 1, work) for arm in a.arms]
    for w in out["warmup"]:
        w.pop("tail", None)
    out["renders"] = []
    ref: dict = {}
    order = a.order.split(",")
    deadline = T0 + a.budget_min * 60
    for size in [int(s) for s in a.sizes.split(",")]:
        for pi in range(a.prompts):
            prompt, seed = PROMPTS[pi], 42 + pi
            for i, arm in enumerate(order):
                if time.time() > deadline:
                    out["budget_hit"] = f"stopped before {size}/{pi}/{i}"
                    break
                label = f"s{size}_p{pi}_{i}_{arm}"
                say(f"render {label}")
                r = render(a, b[arm], models, runs, label, size, prompt, seed, work)
                r.update(i = i, arm = arm, prompt_i = pi)
                key = (size, pi)
                if r.get("png"):
                    if key not in ref:
                        ref[key] = Path(r["png"])
                    else:
                        r["vs_first"] = compare(ref[key], Path(r["png"]))
                        r["vs_first"]["first"] = ref[key].name
                out["renders"].append(r)
                say(f"  rc={r['rc']} wall={r['wall_s']} decode={r.get('decode_s')} stats={r.get('stats')} vs_first={r.get('vs_first')}")
                (a.out.parent / "partial.json").write_text(json.dumps(out, indent = 1, default = str), encoding = "utf-8")
    summ = {}
    for r in out["renders"]:
        k = f"{r['size']}_p{r['prompt_i']}_{r['arm']}"
        s = summ.setdefault(k, {"rc": [], "sha256": [], "constant": [], "black_frac": [], "decode_s": [], "wall_s": [],
                                "max_abs_vs_first": [], "psnr_vs_first": [], "vae_buf": []})
        s["rc"].append(r["rc"])
        s["sha256"].append(r.get("sha256"))
        s["constant"].append((r.get("stats") or {}).get("constant"))
        s["black_frac"].append((r.get("stats") or {}).get("black_frac"))
        s["decode_s"].append(r.get("decode_s"))
        s["wall_s"].append(r.get("wall_s"))
        s["max_abs_vs_first"].append((r.get("vs_first") or {}).get("max_abs"))
        s["psnr_vs_first"].append((r.get("vs_first") or {}).get("psnr_db"))
        s["vae_buf"].append(r.get("vae_buf"))
    for s in summ.values():
        s["decode_med"] = med(s["decode_s"])
    out["summary"] = summ
    out["probe_minutes"] = round((time.time() - T0) / 60, 1)
    return out


def main() -> int:
    global WIN
    ap = argparse.ArgumentParser()
    ap.add_argument("--os", choices = ("linux", "windows"), default = "linux")
    ap.add_argument("--work", type = Path, required = True)
    ap.add_argument("--out", type = Path, required = True)
    ap.add_argument("--diff-dir", default = str(Path(__file__).resolve().parent))
    ap.add_argument("--arms", default = "base,head")
    ap.add_argument("--order", default = "base,head,head,base")
    ap.add_argument("--sizes", default = "1536,2048,1024")
    ap.add_argument("--prompts", type = int, default = 2)
    ap.add_argument("--steps", type = int, default = 4)
    ap.add_argument("--budget-min", type = int, default = 240)
    ap.add_argument("--run-timeout", type = int, default = 2400)
    a = ap.parse_args()
    a.backend = "vulkan"
    a.arms = a.arms.split(",")
    WIN = a.os == "windows"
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
