#!/usr/bin/env python3
"""Probe: unslothai/stable-diffusion.cpp f22ff38d (Studio pin uf22ff38) vs the upstream #2476 MiniMax-H3 VAE ports,
one sd-cli build per arm from ONE source tree (base, then each cumulative diff applied and rebuilt incrementally).

  a = base + last-frame padding into one allocation (host code, exact)
  b = a + encoder padding kernel and fused frame GroupNorm + SiLU (CUDA / HIP), batched GroupNorm elsewhere
  c = b + Vulkan padding / frame norm / decoder bias + SwiGLU shaders

Workload: MiniMax-H3 Ref2VA (unsloth/MiniMax-H3-GGUF ref2va Q4_K + Qwen3-VL Q4_K_M), one multi-frame reference
video (synthetic PNG frames, 124 frames at 864x480 by default), plain (untiled) decode, Studio's sd-cli argv
(--offload-to-cpu --diffusion-fa --max-vram -1), raw lossless AVI output. Per render: rc, wall, every stage time the
CLI logs, the reference-encode window (Ref2VA line to the last encode chunk), the encode chunk sum, decode, peak RSS
of sd-cli, md5 of the AVI; frame PSNR (and LPIPS where torch + lpips import) vs the first render of the reference
arm. Writes only under --work and --out. No token or secret is read or sent: secret-looking env vars are dropped
from every child and downloads are anonymous (public repo).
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
import struct
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path

FORK = "https://github.com/unslothai/stable-diffusion.cpp.git"
FORK_SHA = "f22ff38d31774356414b2461d6a925fa06daee7b"
HF = "https://huggingface.co"
H3_REPO = "unsloth/MiniMax-H3-GGUF"
H3_REV = "babc040eff0084465460ead58fdb8ec44296f8dd"
FILES = {"dit": "minimax_h3_ref2va_pruned-Q4_K.gguf", "llm": "qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
         "vae": "vae/minimax_h3_video_vae_fp16.safetensors", "audio_vae": "vae/minimax_h3_audio_vae_fp32.safetensors"}
VK_VER = "1.4.363.1"
W64DEVKIT = "https://github.com/skeeto/w64devkit/releases/download/v2.11.0/w64devkit-x64-2.11.0.7z.exe"
PROMPT = "the person in the reference video walks through a sunny park, cinematic, natural light"
SECRET = ("TOKEN", "API_KEY", "HF_AUTH", "SECRET", "PASSWORD")
RX = {"sampling_s": r"\bsampling completed, taking ([0-9.]+)s", "decode_s": r"decode_first_stage completed, taking ([0-9.]+)s",
      "cond_s": r"get_learned_condition completed, taking ([0-9.]+)s", "load_s": r"loading tensors completed, taking ([0-9.]+)s",
      "latent_s": r"generating latent video completed, taking ([0-9.]+)s",
      "audio_decode_s": r"decoding audio latent completed, taking ([0-9.]+)s", "total_s": r"generate_video completed in ([0-9.]+)s"}
ENC_RX = re.compile(r"computing vae encode graph completed, taking ([0-9.]+)s")
KEEP_RX = re.compile(r"Ref2VA|reference|vae|VAE|encode|decode|completed|taking|sampling|error|Error|ERROR|assert|lost|"
                     r"ggml_vulkan: \d|pipeline stats for sd\.|CUDA0|Device 0|offload|budget", re.I)
BAD_RX = re.compile(r"VK_ERROR|ErrorDeviceLost|device lost|pipeline creation failed|GGML_ASSERT|Segmentation|"
                    r"CUDA error|illegal memory|exception", re.I)
WIN = False
T0 = time.time()


def say(msg: str) -> None:
    print(f"[r17vae {time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:.1f}m] {msg}", flush = True)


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
        subs = ["ggml"] + (["thirdparty/cutlass"] if a.backend == "cuda" else [])
        for cmd in (g + ["init", "-q"], g + ["remote", "add", "origin", FORK],
                    g + ["fetch", "-q", "--depth", "1", "origin", FORK_SHA], g + ["checkout", "-q", "FETCH_HEAD"],
                    g + ["submodule", "update", "--init", "--depth", "1", *subs]):
            r = sh(cmd, timeout = 1800, cwd = src, env = env, log = log)
            if r["rc"] != 0:
                out["error"] = f"{r['cmd']} rc={r['rc']}"
                return out
        fails = [p.name for p in sorted((src / "scripts" / "unsloth" / "ggml-patches").glob("*.patch"))
                 if sh(g + ["-C", src / "ggml", "apply", f"../scripts/unsloth/ggml-patches/{p.name}"],
                       env = env, log = log)["rc"] != 0]
        out["series_failures"] = fails
        if fails:
            out["error"] = "ggml series did not apply"
            return out
    out["head"] = sh(g + ["rev-parse", "HEAD"], cwd = src, env = env)["out"].strip()
    applied: list = []
    for arm in a.arms:
        if arm != "base":
            # cumulative: a, then b on a, then c on b
            for step in "abc"[: "abc".index(arm) + 1]:
                if step in applied:
                    continue
                d = Path(a.diff_dir) / f"arm_{step}.diff"
                out[f"diff_{step}_sha256"] = sha(d)
                r = sh(g + ["apply", "--verbose", d.resolve()], cwd = src, env = env, log = log)
                if r["rc"] != 0:
                    out["error"] = f"arm {step} diff did not apply: {r['out'][-800:]}"
                    return out
                applied.append(step)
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


# ---------------------------------------------------------------- inputs
def png_bytes(w: int, h: int, rgb: bytes) -> bytes:
    raw = b"".join(b"\x00" + rgb[y * w * 3:(y + 1) * w * 3] for y in range(h))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)  # noqa: E731
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


def make_reference(d: Path, w: int, h: int, n: int) -> dict:
    """A moving, textured scene (sliding gradient, a drifting disc, a little fixed-seed noise)."""
    d.mkdir(parents = True, exist_ok = True)
    if len(list(d.glob("*.png"))) == n:
        return {"cached": True, "frames": n}
    try:
        import numpy as np
        rng = np.random.default_rng(1234)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        noise = rng.integers(0, 12, size = (h, w, 3), dtype = np.int16)
        for t in range(n):
            r = 128 + 100 * np.sin(0.012 * xx + 0.08 * t)
            gch = 128 + 90 * np.sin(0.017 * yy - 0.05 * t + 1.0)
            bch = 128 + 80 * np.sin(0.009 * (xx + yy) + 0.11 * t + 2.0)
            img = np.stack([r, gch, bch], -1)
            cx, cy = w * (0.2 + 0.6 * t / max(1, n - 1)), h * (0.5 + 0.25 * math.sin(0.1 * t))
            disc = ((xx - cx) ** 2 + (yy - cy) ** 2) < (0.12 * h) ** 2
            img[disc] = (230, 200, 60)
            img = np.clip(img + noise - 6, 0, 255).astype(np.uint8)
            (d / f"{t:04d}.png").write_bytes(png_bytes(w, h, img.tobytes()))
    except ImportError:
        for t in range(n):
            rows = bytearray()
            for y in range(h):
                for x in range(w):
                    rows += bytes(((x * 2 + t * 3) & 255, (y * 2 - t * 2) & 255, ((x + y) + t * 5) & 255))
            (d / f"{t:04d}.png").write_bytes(png_bytes(w, h, bytes(rows)))
    return {"frames": n, "w": w, "h": h}


# ---------------------------------------------------------------- AVI frames / metrics
def avi_frames(path: Path):
    data = path.read_bytes()
    w = h = bpp = 0
    i = data.find(b"strf")
    if i >= 0:
        _, w, h, _, bpp = struct.unpack("<IiiHH", data[i + 8:i + 24])
    frames, pos = [], 12
    stack = [(12, len(data))]
    while stack:
        pos, end = stack.pop()
        while pos + 8 <= end:
            fourcc, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
            if fourcc in (b"LIST", b"RIFF"):
                stack.append((pos + 12, pos + 8 + size))
            elif fourcc[2:] in (b"db", b"dc"):
                frames.append((pos + 8, size))
            pos += 8 + size + (size & 1)
    return {"w": w, "h": abs(h), "bpp": bpp}, frames, data


def frame_psnr(p1: Path, p2: Path) -> dict:
    try:
        import numpy as np
    except ImportError:
        np = None
    m1, f1, d1 = avi_frames(p1)
    m2, f2, d2 = avi_frames(p2)
    if (m1["w"], m1["h"]) != (m2["w"], m2["h"]) or len(f1) != len(f2) or not f1:
        return {"error": f"shape mismatch {m1} {len(f1)} vs {m2} {len(f2)}"}
    vals = []
    for (o1, s1), (o2, s2) in zip(f1, f2):
        if np is not None:
            a = np.frombuffer(d1, np.uint8, s1, o1).astype(np.int32)
            b = np.frombuffer(d2, np.uint8, s2, o2).astype(np.int32)
            mse = float(((a - b) ** 2).mean())
        else:
            mse = sum((x - y) ** 2 for x, y in zip(d1[o1:o1 + s1], d2[o2:o2 + s2])) / s1
        vals.append(float("inf") if mse == 0 else 10 * math.log10(255 ** 2 / mse))
    fin = [v for v in vals if v != float("inf")]
    return {"frames": len(vals), "identical_frames": len(vals) - len(fin),
            "min_db": round(min(vals), 3) if vals else None,
            "mean_db": round(statistics.mean(fin), 3) if fin else "inf"}


def frame_lpips(p1: Path, p2: Path, n: int = 16) -> dict:
    try:
        import lpips
        import numpy as np
        import torch
    except Exception as e:  # noqa: BLE001
        return {"skipped": f"{type(e).__name__}: {e}"[:200]}
    m1, f1, d1 = avi_frames(p1)
    m2, f2, d2 = avi_frames(p2)
    if len(f1) != len(f2) or not f1:
        return {"error": "frame count mismatch"}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = lpips.LPIPS(net = "alex", verbose = False).to(dev)
    idx = sorted({round(i * (len(f1) - 1) / (n - 1)) for i in range(n)})
    w, h = m1["w"], m1["h"]
    stride = (w * 3 + 3) & ~3

    def tens(d, o):
        a = np.frombuffer(d, np.uint8, stride * h, o).reshape(h, stride)[:, :w * 3].reshape(h, w, 3)[::-1, :, ::-1]
        return torch.from_numpy(a.copy()).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(dev)

    vals = []
    with torch.no_grad():
        for i in idx:
            vals.append(float(net(tens(d1, f1[i][0]), tens(d2, f2[i][0])).item()))
    return {"n": len(vals), "mean": round(statistics.mean(vals), 5), "max": round(max(vals), 5), "frames": idx}


# ---------------------------------------------------------------- renders
def argv(a, exe: str, models: dict, ref_dir: Path, out_avi: Path, steps: int) -> list:
    return [exe, "--mode", "vid_gen", "--diffusion-model", models["dit"], "--vae", models["vae"], "--audio-vae",
            models["audio_vae"], "--llm", models["llm"], "--ref-video", str(ref_dir), "--prompt", PROMPT,
            "--cfg-scale", "1", "--width", str(a.w), "--height", str(a.h), "--rng", "cpu", "--fps", "24",
            "--video-frames", str(a.frames), "--steps", str(steps), "--flow-shift", "12", "--seed", "42",
            "--output", str(out_avi), "--lossless-video", "--offload-to-cpu", "--diffusion-fa", "--max-vram", "-1", "-v"]


def peak_rss_windows(handle) -> int | None:
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                               "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                                               "PagefileUsage", "PeakPagefileUsage")]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        ok = ctypes.WinDLL("psapi").GetProcessMemoryInfo(wintypes.HANDLE(int(handle)), ctypes.byref(c), c.cb)
        return int(c.PeakWorkingSetSize) if ok else None
    except Exception:  # noqa: BLE001
        return None


def render(a, exe: str, models: dict, ref_dir: Path, runs: Path, label: str, extra_env: dict, work: Path,
           steps: int | None = None) -> dict:
    avi, logp = runs / f"{label}.avi", runs / f"{label}.log"
    avi.unlink(missing_ok = True)
    env = clean_env({"MESA_SHADER_CACHE_DIR": str(work / "shader_cache"), "XDG_CACHE_HOME": str(work / "cache"), **extra_env})
    rec: dict = {"label": label}
    lines: list = []
    t0 = time.time()
    p = subprocess.Popen(argv(a, exe, models, ref_dir, avi, steps or a.steps), stdout = subprocess.PIPE, stderr = subprocess.STDOUT,
                         env = env, cwd = runs, text = True, errors = "replace", bufsize = 1)

    def reader():
        for ln in p.stdout:
            lines.append((time.time() - t0, ln.rstrip("\n")))

    th = threading.Thread(target = reader, daemon = True)
    th.start()
    timed_out = False
    if WIN:
        try:
            p.wait(timeout = a.run_timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            timed_out = True
        rec["peak_rss_mib"] = (lambda v: round(v / 2**20, 1) if v else None)(peak_rss_windows(p._handle))
    else:
        killer = threading.Timer(a.run_timeout, p.kill)
        killer.start()
        _, status, ru = os.wait4(p.pid, 0)
        killer.cancel()
        p.returncode = os.waitstatus_to_exitcode(status)
        timed_out = time.time() - t0 >= a.run_timeout
        rec["peak_rss_mib"] = round(ru.ru_maxrss / 1024, 1)
    th.join(timeout = 30)
    rec["wall_s"] = round(time.time() - t0, 2)
    rec["rc"] = "timeout" if timed_out else p.returncode
    text = "\n".join(ln for _, ln in lines)
    with open(logp, "w", encoding = "utf-8", errors = "replace") as fh:
        for t, ln in lines:
            if KEEP_RX.search(ln) and not re.search(r"\|\s*\d+/\d+", ln):
                fh.write(f"[{t:9.3f}] {ln[:400]}\n")
    for k, rx in RX.items():
        v = re.findall(rx, text)
        rec[k] = float(v[-1]) if v else None
    t_ref = next((t for t, ln in lines if "MiniMax-H3 Ref2VA:" in ln), None)
    enc = [(t, float(m.group(1))) for t, ln in lines if (m := ENC_RX.search(ln))]
    if t_ref is not None:
        after = [e for e in enc if e[0] >= t_ref]
        rec["ref_encode_chunks"] = len(after)
        rec["ref_encode_chunk_sum_s"] = round(sum(s for _, s in after), 3)
        rec["ref_window_s"] = round(after[-1][0] - t_ref, 3) if after else None
    rec["bad_lines"] = list(dict.fromkeys(ln.strip()[:250] for _, ln in lines if BAD_RX.search(ln)))[:12]
    rec["pipeline_stats_sd"] = sorted({m.group(1) for _, ln in lines if (m := re.search(r"pipeline stats for (sd\.\S+?):", ln))})
    rec["md5"] = sha(avi, "md5") if rec["rc"] == 0 and avi.is_file() else None
    rec["avi"] = str(avi) if avi.is_file() else None
    if rec["rc"] != 0:
        rec["tail"] = text[-2500:]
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
    pool = cf.ThreadPoolExecutor(max_workers = 4)
    futs = {k: pool.submit(fetch, f"{HF}/{H3_REPO}/resolve/{H3_REV}/{f}", work / "models" / f, log) for k, f in FILES.items()}
    out["reference"] = make_reference(work / "ref", a.ref_w, a.ref_h, a.ref_frames)
    say("toolchain")
    out["toolchain"], env = toolchain(a, work, log)
    if a.backend == "vulkan":
        path = (env or os.environ).get("PATH")
        vk = shutil.which("vulkaninfo", path = path) or shutil.which("vulkaninfoSDK", path = path)
        out["vulkaninfo"] = sh([vk, "--summary"], timeout = 60, env = env)["out"][-2000:] if vk else "vulkaninfo not found"
    if env is None:
        out["skipped"] = "toolchain missing: " + "; ".join(out["toolchain"]["missing"])
        pool.shutdown(wait = False, cancel_futures = True)
        return out
    out["bin"] = binaries(a, work, env, out["toolchain"], log)
    say(f"binaries: { {k: v for k, v in out['bin'].items() if k.startswith('build_') or k == 'error'} }")
    out["model_fetch"] = {k: f.result() for k, f in futs.items()}
    pool.shutdown()
    b = out["bin"]
    if any(arm not in b for arm in a.arms) or any("error" in v for v in out["model_fetch"].values()):
        out["skipped"] = "binaries or models missing"
        out["build_log_tail"] = log.read_text(encoding = "utf-8", errors = "replace")[-4000:]
        return out
    models = {k: str(work / "models" / f) for k, f in FILES.items()}
    runs = work / "runs"
    runs.mkdir(parents = True, exist_ok = True)
    if a.backend == "vulkan" and a.engagement:
        # untimed: pipeline names of the sd.* shaders (drivers with VK_KHR_pipeline_executable_properties only)
        out["engagement"] = {}
        for arm in a.arms:
            if arm in ("c",):
                say(f"engagement {arm}")
                r = render(a, b[arm], models, work / "ref", runs, f"eng_{arm}", {"GGML_VK_PIPELINE_STATS": "sd."}, work, steps = 1)
                out["engagement"][arm] = {k: r.get(k) for k in ("rc", "wall_s", "pipeline_stats_sd", "bad_lines", "md5")}
                Path(r["avi"]).unlink(missing_ok = True) if r.get("avi") else None
    out["renders"] = []
    keep_avi: dict = {}
    for i, arm in enumerate(a.order.split(",")):
        say(f"render {i} {arm}")
        r = render(a, b[arm], models, work / "ref", runs, f"r{i}_{arm}", {}, work)
        r.update(i = i, arm = arm)
        out["renders"].append(r)
        say(f"  rc={r['rc']} wall={r['wall_s']} total={r.get('total_s')} ref_window={r.get('ref_window_s')} "
            f"enc_sum={r.get('ref_encode_chunk_sum_s')} decode={r.get('decode_s')} rss={r.get('peak_rss_mib')} md5={r['md5']}")
        if r.get("avi"):
            if arm not in keep_avi:
                keep_avi[arm] = Path(r["avi"])
            else:
                r["psnr_vs_first_same_arm"] = frame_psnr(keep_avi[arm], Path(r["avi"]))
                Path(r["avi"]).unlink(missing_ok = True)
        (a.out.parent / "partial.json").write_text(json.dumps(out, indent = 1, default = str), encoding = "utf-8")
    ref_arm = a.order.split(",")[0]
    quality = {}
    for arm, pth in keep_avi.items():
        if arm == ref_arm:
            continue
        quality[f"{arm}_vs_{ref_arm}"] = {"psnr": frame_psnr(keep_avi[ref_arm], pth), "lpips": frame_lpips(keep_avi[ref_arm], pth)}
    for x, y in (("b", "a"), ("c", "a"), ("c", "b")):
        if x in keep_avi and y in keep_avi:
            quality[f"{x}_vs_{y}"] = {"psnr": frame_psnr(keep_avi[y], keep_avi[x]), "lpips": frame_lpips(keep_avi[y], keep_avi[x])}
    out["quality"] = quality
    summ = {}
    for arm in dict.fromkeys(a.order.split(",")):
        rs = [r for r in out["renders"] if r["arm"] == arm]
        summ[arm] = {"n": len(rs), "rc": [r["rc"] for r in rs], "md5": [r["md5"] for r in rs]}
        for k in ("wall_s", "total_s", "sampling_s", "decode_s", "cond_s", "ref_window_s", "ref_encode_chunk_sum_s",
                  "peak_rss_mib", "audio_decode_s"):
            summ[arm][k] = med([r.get(k) for r in rs])
            summ[arm][k + "_all"] = [r.get(k) for r in rs]
    out["summary"] = summ
    out["probe_minutes"] = round((time.time() - T0) / 60, 1)
    return out


def main() -> int:
    global WIN
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices = ("cuda", "vulkan"), required = True)
    ap.add_argument("--os", choices = ("linux", "windows"), default = "linux")
    ap.add_argument("--work", type = Path, required = True)
    ap.add_argument("--out", type = Path, required = True)
    ap.add_argument("--diff-dir", default = str(Path(__file__).resolve().parent))
    ap.add_argument("--arms", default = "base,a,b")
    ap.add_argument("--order", default = "base,a,b,b,a,base")
    ap.add_argument("--w", type = int, default = 864)
    ap.add_argument("--h", type = int, default = 480)
    ap.add_argument("--frames", type = int, default = 124)
    ap.add_argument("--ref-w", type = int, default = 864)
    ap.add_argument("--ref-h", type = int, default = 480)
    ap.add_argument("--ref-frames", type = int, default = 124)
    ap.add_argument("--steps", type = int, default = 8)
    ap.add_argument("--engagement", type = int, default = 1)
    ap.add_argument("--run-timeout", type = int, default = 3600)
    a = ap.parse_args()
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
