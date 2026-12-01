#!/usr/bin/env python3
"""Probe: unslothai/stable-diffusion.cpp fork master (626b0ccb) vs master + ggml patch 0076 (llama.cpp #32528, cm1
int8 MMQ accumulate folding + RDNA3 wave32 magic bias + uvec4 B tile), Z-Image-Turbo Q4_K_M 1024x1024 on Vulkan.
Also: test-backend-ops MUL_MAT / MUL_MAT_ID correctness per arm, perf MUL_MAT n=512 per arm (A B A B).

Observes only. Both arms are sd-cli builds from ONE source tree (base, then an incremental rebuild after applying
the patch to ggml, same flags). Per arm: one untimed warm-up / engagement render (GGML_VK_PERF_LOGGER counts
FLASH_ATTN_EXT dispatches, GGML_VK_PIPELINE_STATS names the FA pipelines built), then timed renders in ABBA order
(A B B A A B B A): rc, wall, sampling s, s/it, decode s, PNG; PSNR of each image vs the first A (and first B).
Writes only under --work (plus the driver's own shader cache on Windows); JSON only to --out. No token is read or
sent: every *TOKEN* / secret env var is dropped from children and downloads carry no auth header (public repos).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import functools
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
import time
import zlib
from pathlib import Path

FORK = "https://github.com/unslothai/stable-diffusion.cpp.git"
FORK_SHA = "626b0ccb69f07219f6c9284063a28e00c209f461"
HF = "https://huggingface.co"
# Studio's sd.cpp triple for Z-Image (diffusion_families.py): sd_cpp_vae = FLUX.1 ae.safetensors (unsloth/FLUX.1-schnell
# carries the byte-identical file, ungated), sd_cpp_text_encoders = Qwen3-4B-BF16.gguf as --llm.
MODELS = {"dit": ("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf"),
          "llm": ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf"),
          "vae": ("unsloth/FLUX.1-schnell", "ae.safetensors")}
VK_VER = "1.4.363.1"
VK_LINUX_SHA = "b7867d8ca658563813af666f34b93db87f1b1c7d9d69d97e924c210c7ba33eb8"  # recorded, not enforced
W64DEVKIT = "https://github.com/skeeto/w64devkit/releases/download/v2.11.0/w64devkit-x64-2.11.0.7z.exe"
PROMPT = "a red fox sitting in fresh snow at sunrise, detailed fur, photograph"
SECRET = ("TOKEN", "API_KEY", "HF_AUTH", "SECRET", "PASSWORD")
BAD_RX = re.compile(r"vkCreateComputePipelines|VK_ERROR|ErrorDeviceLost|device lost|pipeline creation failed"
                    r"|shader module creation failed|GGML_ASSERT|Segmentation|exception", re.I)
RX = {"sampling_s": r"sampling completed, taking ([0-9.]+)s", "decode_s": r"decode_first_stage completed, taking ([0-9.]+)s",
      "cond_s": r"get_learned_condition completed, taking ([0-9.]+)s", "load_s": r"loading tensors completed, taking ([0-9.]+)s",
      "total_s": r"generate_image completed in ([0-9.]+)s"}
WIN = False
T0 = time.time()


def say(msg: str) -> None:
    print(f"[sdvk {time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:.1f}m] {msg}", flush = True)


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


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path, log: Path) -> dict:
    dest.parent.mkdir(parents = True, exist_ok = True)
    if dest.is_file() and dest.stat().st_size > 0:
        return {"cached": True, "bytes": dest.stat().st_size}
    rcs = []
    for _ in range(3):  # no -H / -u: anonymous only
        r = sh(["curl.exe" if WIN else "curl", "-sS", "--fail", "-L", "--retry", "5", "--retry-delay", "5",
                "-o", str(dest) + ".part", url], timeout = 5400, log = log)
        rcs.append(r["rc"])
        if r["rc"] == 0:
            os.replace(str(dest) + ".part", dest)
            return {"url": url, "bytes": dest.stat().st_size, "s": r["s"]}
        time.sleep(10)
    return {"url": url, "error": f"curl rc={rcs}"}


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


def toolchain(work: Path, log: Path) -> tuple[dict, dict | None]:
    tc: dict = {"which": {t: shutil.which(t) for t in ("git", "curl", "cmake", "ninja", "c++", "cl", "glslc")}}
    env = clean_env()
    sep = os.pathsep
    tools = work / "pytools"  # cmake + ninja wheels into --work, never the job's site-packages
    if not (tools / "cmake" / "data" / "bin").is_dir():
        tc["pip"] = sh([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "--target", tools,
                        "cmake>=3.28", "ninja"], timeout = 900, log = log)
    # the wheels' own binaries (no console-script shim, so no PYTHONPATH needed)
    tool_bin = [str(tools / m / "data" / "bin") for m in ("cmake", "ninja")] + [str(tools / "bin"), str(tools / "Scripts")]
    sdk_root = work / "vulkan_sdk"
    if WIN:
        exe = work / "dl" / "vulkan_sdk.exe"
        if not (sdk_root / "Bin" / "glslc.exe").is_file():
            tc["sdk_fetch"] = fetch(f"https://sdk.lunarg.com/sdk/download/{VK_VER}/windows/vulkan_sdk.exe", exe, log)
            tc["sdk_install"] = sh([exe, "--root", sdk_root, "--accept-licenses", "--default-answer",
                                    "--confirm-command", "install", "copy_only=1"], timeout = 1800, log = log)
        sdk = sdk_root
        glslc = sdk / "Bin" / "glslc.exe"
    else:
        arc = work / "dl" / "vulkan_sdk.tar.xz"
        if not list(sdk_root.glob("*/x86_64/bin/glslc")):
            tc["sdk_fetch"] = fetch(f"https://sdk.lunarg.com/sdk/download/{VK_VER}/linux/vulkan_sdk.tar.xz", arc, log)
            if arc.is_file():
                tc["sdk_sha256"] = sha256(arc)
                tc["sdk_sha_matches_local_check"] = tc["sdk_sha256"] == VK_LINUX_SHA
                sdk_root.mkdir(parents = True, exist_ok = True)
                tc["sdk_untar"] = sh(["tar", "-xJf", arc, "-C", sdk_root], timeout = 1800, log = log)
                arc.unlink(missing_ok = True)
        c = sorted(sdk_root.glob("*/x86_64/bin/glslc"))
        sdk = c[0].parent.parent if c else sdk_root / VK_VER / "x86_64"
        glslc = sdk / "bin" / "glslc"
        sysvk = [p for p in ("/usr/lib/x86_64-linux-gnu/libvulkan.so.1", "/usr/lib64/libvulkan.so.1") if Path(p).is_file()]
        libs = sysvk + [str(p) for p in sorted(sdk.rglob("libvulkan.so*"))]
        tc["vulkan_library"] = libs[0] if libs else None
    tc["sdk"], tc["glslc"] = str(sdk), glslc.is_file()
    missing = []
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
                tc["compiler"] = "w64devkit (no MSVC via vswhere)"
            else:
                missing.append("C++ compiler: no MSVC via vswhere and w64devkit extract failed")
        env = {k.upper(): v for k, v in env.items()}
        bin_dir = sdk / "Bin"
    else:
        tc["compiler"] = shutil.which("c++") or shutil.which("g++")
        if not tc["compiler"]:
            missing.append("C++ compiler on PATH")
        bin_dir = sdk / "bin"
    env["PATH"] = sep.join([str(bin_dir), *tool_bin, env.get("PATH", "")])
    for k, cmd in (("cmake", ["cmake", "--version"]), ("ninja", ["ninja", "--version"]), ("glslc_v", [glslc, "--version"])):
        r = sh(cmd, timeout = 60, env = env)
        tc[k] = r["out"].strip().splitlines()[0][:100] if r["rc"] == 0 and r["out"].strip() else f"rc={r['rc']}"
        if r["rc"] != 0 and k != "glslc_v":
            missing.append(k)
    tc["missing"] = missing
    return tc, (None if missing else env)


def build(src: Path, env: dict, tc: dict, log: Path) -> dict:
    b = src / "build"
    rec: dict = {}
    if not (b / "CMakeCache.txt").is_file():
        flags = ["-DCMAKE_BUILD_TYPE=Release", "-DSD_VULKAN=ON", "-DSD_BUILD_EXAMPLES=ON", "-DSD_SERVER_BUILD_FRONTEND=OFF",
                 "-DSD_WEBP=OFF", "-DSD_WEBM=OFF", "-DGGML_NATIVE=OFF", "-DGGML_BUILD_TESTS=ON", "-DGGML_CCACHE=OFF", "-DBUILD_SHARED_LIBS=OFF"]
        if tc.get("vulkan_library"):
            flags.append(f"-DVulkan_LIBRARY={tc['vulkan_library']}")
        rec["configure"] = sh(["cmake", "-S", src, "-B", b, "-G", "Ninja", *flags], timeout = 900, env = env, log = log)
        rec["coopmat_glslc"] = bool(re.search(r"GL_KHR_cooperative_matrix supported by glslc",
                                              log.read_text(encoding = "utf-8", errors = "replace")))
    rec["build"] = sh(["cmake", "--build", b, "--config", "Release", "-j", str(os.cpu_count() or 8), "--target", "sd-cli"],
                      timeout = 5400, env = env, log = log)
    rec["build_tbo"] = sh(["cmake", "--build", b, "--config", "Release", "-j", str(os.cpu_count() or 8), "--target",
                           "test-backend-ops"], timeout = 3600, env = env, log = log, tail = 1500)
    exe = [p for p in b.rglob("sd-cli.exe" if WIN else "sd-cli") if p.is_file()]
    rec["exe"] = str(exe[0]) if exe else None
    tbo = [p for p in b.rglob("test-backend-ops.exe" if WIN else "test-backend-ops") if p.is_file()]
    rec["tbo"] = str(tbo[0]) if tbo else None
    return rec


def binaries(work: Path, a, env: dict, tc: dict, log: Path) -> dict:
    out: dict = {"fork_sha": a.fork_sha}
    src = work / "src"
    g = ["git", "-c", "core.autocrlf=false", "-c", "advice.detachedHead=false"]
    if not (src / ".git").is_dir():
        src.mkdir(parents = True, exist_ok = True)
        for cmd in (g + ["init", "-q"], g + ["remote", "add", "origin", FORK],
                    g + ["fetch", "-q", "--depth", "1", "origin", a.fork_sha], g + ["checkout", "-q", "FETCH_HEAD"],
                    g + ["submodule", "update", "--init", "--depth", "1", "ggml"]):
            r = sh(cmd, timeout = 1800, cwd = src, env = env, log = log)
            if r["rc"] != 0:
                out["error"] = f"{r['cmd']} rc={r['rc']}"
                return out
        # exactly as .github/workflows/unsloth-sd-prebuilt.yml applies the series
        fails = [p.name for p in sorted((src / "scripts" / "unsloth" / "ggml-patches").glob("*.patch"))
                 if sh(g + ["-C", src / "ggml", "apply", f"../scripts/unsloth/ggml-patches/{p.name}"],
                       env = env, log = log)["rc"] != 0]
        out["series_failures"] = fails
        if fails:
            out["error"] = "ggml series did not apply"
            return out
    out["head"] = sh(["git", "rev-parse", "HEAD"], cwd = src, env = env)["out"].strip()
    cm1 = src / "ggml" / "src" / "ggml-vulkan" / "vulkan-shaders" / "mul_mmq_cm1.comp"
    patched = "shared uvec4 buf_b_qs" in cm1.read_text(encoding = "utf-8", errors = "replace")
    for arm in ("A", "B"):
        if arm == "B" and not patched:
            out["patch_sha256"] = sha256(Path(a.patch))
            out["patch_apply"] = sh(g + ["-C", src / "ggml", "apply", "--verbose", Path(a.patch).resolve()], env = env, log = log)
            if out["patch_apply"]["rc"] != 0:
                out["error"] = "patch did not apply"
                return out
            patched = True
        elif arm == "A" and patched:
            out["error"] = "work dir already patched; use a fresh --work"
            return out
        say(f"building {arm}")
        b = build(src, env, tc, log)
        out[f"build_{arm}"] = {k: v for k, v in b.items() if k != "configure"} | {"configure_rc": b.get("configure", {}).get("rc")}
        if b.get("tbo"):
            tdst = work / f"tbo_{arm}"
            tdst.mkdir(parents = True, exist_ok = True)
            shutil.copy2(b["tbo"], tdst / Path(b["tbo"]).name)
            out[f"tbo_{arm}"] = str(tdst / Path(b["tbo"]).name)
        if not b["exe"] or b["build"]["rc"] != 0:
            out["error"] = f"build {arm} failed: {b['build']['out'][-1500:]}"
            return out
        dst = work / f"bin_{arm}"
        shutil.rmtree(dst, ignore_errors = True)
        shutil.copytree(Path(b["exe"]).parent, dst)
        out[arm] = str(dst / Path(b["exe"]).name)
        out[f"{arm}_sha256"] = sha256(Path(out[arm]))
    out["B_cm1_patched_source"] = "shared uvec4 buf_b_qs" in cm1.read_text(encoding = "utf-8", errors = "replace")
    return out


def argv(exe: str, models: dict, a, out_png: Path, steps: int) -> list:
    return [exe, "--diffusion-model", models["dit"], "--llm", models["llm"], "--vae", models["vae"], "-p", PROMPT,
            "-W", str(a.size), "-H", str(a.size), "--steps", str(steps), "--cfg-scale", "1.0", "--scheduler", "simple",
            "--seed", "42", "--rng", "cpu", "--diffusion-fa", "-o", str(out_png), "-v"]


def render(exe: str, models: dict, a, runs: Path, label: str, steps: int, extra_env: dict, work: Path) -> dict:
    png, logp = runs / f"{label}.png", runs / f"{label}.log"
    png.unlink(missing_ok = True)
    env = clean_env({"MESA_SHADER_CACHE_DIR": str(work / "shader_cache"), "XDG_CACHE_HOME": str(work / "cache"),
                     **extra_env})
    t0 = time.time()
    rec: dict = {"label": label, "steps": steps}
    with open(logp, "w", encoding = "utf-8", errors = "replace") as fh:
        p = subprocess.Popen(argv(exe, models, a, png, steps), stdout = fh, stderr = subprocess.STDOUT, env = env,
                             cwd = runs)
        try:
            rec["rc"] = p.wait(timeout = a.run_timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            rec["rc"] = "timeout"
    rec["wall_s"] = round(time.time() - t0, 2)
    text = logp.read_text(encoding = "utf-8", errors = "replace")
    for k, rx in RX.items():
        v = re.findall(rx, text)
        rec[k] = float(v[-1]) if v else None
    if rec["sampling_s"] is not None:
        rec["s_per_it"] = round(rec["sampling_s"] / steps, 4)
    prog = re.findall(r"([0-9.]+)(s/it|it/s)", text)
    rec["progress_last"] = "".join(prog[-1]) if prog else None
    rec["bad_lines"] = list(dict.fromkeys(ln.strip()[:250] for ln in text.splitlines() if BAD_RX.search(ln)))[:20]
    rec["device_lines"] = list(dict.fromkeys(ln.strip()[:250] for ln in text.splitlines()
                                             if re.search(r"ggml_vulkan: \d+ =|matrix cores", ln)))[:4]
    rec["png"] = str(png) if png.is_file() else None
    if rec["rc"] != 0:
        rec["tail"] = text[-2000:]
    return rec


def engagement(rec: dict, runs: Path) -> dict:
    text = (runs / f"{rec['label']}.log").read_text(encoding = "utf-8", errors = "replace")
    mm = re.findall(r"^(MUL_MAT\S*) (\S+) (m=\d+ n=\d+ k=\d+[^:]*): (\d+) x ([0-9.]+) us", text, re.M)
    by_type: dict = {}
    for op, ty, shape, n, t in mm:
        d = by_type.setdefault(f"{op} {ty}", {"dispatches": 0, "us": 0.0})
        d["dispatches"] += int(n)
        d["us"] = round(d["us"] + int(n) * float(t), 1)
    tot = re.findall(r"^Total time: ([0-9.]+) us", text, re.M)
    pipes = sorted(set(re.findall(r"pipeline stats for (\S+?):", text)))
    return {"mul_mat_by_type": by_type, "mul_mat_us_total": round(sum(d["us"] for d in by_type.values()), 1),
            "all_ops_us_total": round(sum(float(x) for x in tot), 1),
            "top_mm_shapes": sorted({f"{op} {ty} {sh}" for op, ty, sh, _, _ in mm})[:16],
            "q8_1_pipelines_built": pipes, "mmq_pipeline_built": any("q8_1" in p for p in pipes),
            "pipeline_stats_available": bool(pipes) or "pipeline stats for" in text}


def backend_ops(work: Path, b: dict, a) -> dict:
    res: dict = {}
    env = clean_env({"MESA_SHADER_CACHE_DIR": str(work / "shader_cache"), "XDG_CACHE_HOME": str(work / "cache")})
    for arm in "AB":
        exe = b.get(f"tbo_{arm}")
        if not exe:
            res[arm] = {"error": "test-backend-ops not built"}
            continue
        r: dict = {}
        for op in ("MUL_MAT", "MUL_MAT_ID"):
            say(f"backend-ops test {op} {arm}")
            flt = ["-p", "type_a=q4_K"] if a.smoke else []
            x = sh([exe, "test", "-o", op, "-b", "Vulkan0", *flt], timeout = 3600, env = env, tail = 10**7)
            txt = x["out"]
            fails = sorted({ln.strip()[:300] for ln in txt.splitlines() if re.search(r"\bFAIL\b", ln) and op in ln})
            m = re.findall(r"(\d+)/(\d+) tests passed", txt)
            r[op] = {"rc": x["rc"], "passed": m[-1] if m else None, "fail_ids": fails[:200], "n_fail": len(fails),
                     "s": x["s"], "tail": txt[-600:]}
        res[arm] = r
    # perf: A B A B, n=512 k=14336 all types
    res["perf"] = {}
    for i, arm in enumerate("AB" if a.smoke else "ABAB"):
        exe = b.get(f"tbo_{arm}")
        if not exe:
            continue
        say(f"backend-ops perf {i} {arm}")
        x = sh([exe, "perf", "-o", "MUL_MAT", "-b", "Vulkan0", "-p", "n=512,k=14336"], timeout = 1800, env = env, tail = 10**7)
        rows = {}
        for ln in x["out"].splitlines():
            mm = re.search(r"MUL_MAT\((type_a=[^,]+),.*?\):\s+\d+ runs -\s+([0-9.]+) us/run.*?([0-9.]+) (G|T)FLOPS", ln)
            if mm:
                rows[mm.group(1)] = float(mm.group(2))
        res["perf"].setdefault(arm, []).append({"rc": x["rc"], "us_per_run": rows, "s": x["s"]})
    return res


@functools.lru_cache(maxsize = 2)
def png_rgb(path: Path) -> tuple[int, int, int, bytes]:
    data = Path(path).read_bytes()
    pos, idat, w = 8, b"", 0
    while pos < len(data):
        n, typ = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        if typ == b"IHDR":
            w, h, depth, ctype, _, _, interlace = struct.unpack(">IIBBBBB", body)
            assert depth == 8 and ctype in (2, 6) and interlace == 0, "unsupported PNG"
            bpp = 3 if ctype == 2 else 4
        elif typ == b"IDAT":
            idat += body
        pos += 12 + n
    raw, stride, prev, out = zlib.decompress(idat), w * bpp, bytearray(w * bpp), bytearray()
    for y in range(h):
        f, line = raw[y * (stride + 1)], bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for i in range(stride):
            left = line[i - bpp] if i >= bpp else 0
            up, ul = prev[i], (prev[i - bpp] if i >= bpp else 0)
            if f == 1:
                line[i] = (line[i] + left) & 255
            elif f == 2:
                line[i] = (line[i] + up) & 255
            elif f == 3:
                line[i] = (line[i] + ((left + up) >> 1)) & 255
            elif f == 4:
                pa, pb, pc = abs(up - ul), abs(left - ul), abs(left + up - 2 * ul)
                line[i] = (line[i] + (left if pa <= pb and pa <= pc else up if pb <= pc else ul)) & 255
        out += line if bpp == 3 else bytes(v for j, v in enumerate(line) if j % 4 != 3)
        prev = line
    return w, h, 3, bytes(out)


def psnr(p1: str, p2: str) -> float | None:
    try:
        w1, h1, _, a = png_rgb(Path(p1))
        w2, h2, _, b = png_rgb(Path(p2))
        if (w1, h1) != (w2, h2):
            return None
        mse = sum((x - y) ** 2 for x, y in zip(a, b)) / len(a)
        return "inf" if mse == 0 else round(10 * math.log10(255 ** 2 / mse), 3)
    except Exception as e:  # noqa: BLE001
        return f"error: {e}"  # type: ignore[return-value]


def med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(statistics.median(xs), 4) if xs else None


def run(a) -> dict:
    work: Path = a.work
    work.mkdir(parents = True, exist_ok = True)
    log = work / "build.log"
    out: dict = {"args": {k: str(v) for k, v in vars(a).items()}, "os": a.os, "runner": os.environ.get("RUNNER_NAME"),
                 "python": sys.version.split()[0], "nproc": os.cpu_count(),
                 "disk_free_gb": round(shutil.disk_usage(work).free / 1e9, 1)}
    pool = cf.ThreadPoolExecutor(max_workers = 3)
    futs = {k: pool.submit(fetch, f"{HF}/{r}/resolve/main/{f}", work / "models" / f, log) for k, (r, f) in MODELS.items()}
    say("toolchain")
    out["toolchain"], env = toolchain(work, log)
    path = (env or os.environ).get("PATH")
    vk = shutil.which("vulkaninfo", path = path) or shutil.which("vulkaninfoSDK", path = path)
    out["vulkaninfo"] = sh([vk, "--summary"], timeout = 60, env = env)["out"][-2000:] if vk else "vulkaninfo not found"
    if env is None:
        out["skipped"] = "toolchain missing: " + "; ".join(out["toolchain"]["missing"])
        for f in futs.values():
            f.cancel()
        pool.shutdown(wait = False, cancel_futures = True)
        return out
    out["bin"] = binaries(work, a, env, out["toolchain"], log)
    out["build_log_tail"] = log.read_text(encoding = "utf-8", errors = "replace")[-3000:]
    out["model_fetch"] = {k: f.result() for k, f in futs.items()}
    pool.shutdown()
    b = out["bin"]
    if not (b.get("A") and b.get("B")) or any("error" in v for v in out["model_fetch"].values()):
        out["skipped"] = "binaries or models missing"
        return out
    out["backend_ops"] = backend_ops(work, b, a)
    models = {k: str(work / "models" / f) for k, (_, f) in MODELS.items()}
    runs = work / "runs"
    runs.mkdir(parents = True, exist_ok = True)
    # warm-up = engagement render per arm (perf logger syncs per op, so it is never timed); also warms shader caches
    out["engagement"] = {}
    for arm in ("A", "B"):
        say(f"engagement {arm}")
        r = render(b[arm], models, a, runs, f"eng_{arm}", 1,
                   {"GGML_VK_PERF_LOGGER": "1", "GGML_VK_PIPELINE_STATS": "q8_1"}, work)
        r.update(engagement(r, runs))
        out["engagement"][arm] = r
    out["renders"] = []
    for i, arm in enumerate(a.order):
        say(f"render {i} {arm}")
        r = render(b[arm], models, a, runs, f"r{i}_{arm}", a.steps, {}, work)
        r.update(i = i, arm = arm)
        out["renders"].append(r)
        say(f"  rc={r['rc']} sampling={r['sampling_s']} s/it={r.get('s_per_it')} wall={r['wall_s']}")
    ok = [r for r in out["renders"] if r["rc"] == 0 and r["png"]]
    first = {arm: next((r["png"] for r in ok if r["arm"] == arm), None) for arm in "AB"}
    for r in ok:
        if first["A"]:
            r["psnr_vs_first_A"] = psnr(first["A"], r["png"]) if r["png"] != first["A"] else None
        if first["B"] and r["arm"] == "B" and r["png"] != first["B"]:
            r["psnr_vs_first_B"] = psnr(first["B"], r["png"])
    summ = {}
    for arm in "AB":
        rs = [r for r in out["renders"] if r["arm"] == arm]
        summ[arm] = {"n": len(rs), "rc": [r["rc"] for r in rs], "sampling_s_median": med([r["sampling_s"] for r in rs]),
                     "s_per_it_median": med([r.get("s_per_it") for r in rs]), "wall_s_median": med([r["wall_s"] for r in rs]),
                     "decode_s_median": med([r["decode_s"] for r in rs]),
                     "sampling_s_all": [r["sampling_s"] for r in rs],
                     "psnr_vs_first_A": [r.get("psnr_vs_first_A") for r in rs if r.get("psnr_vs_first_A") is not None],
                     "bad_lines": sorted({x for r in rs for x in r["bad_lines"]})[:20]}
    if summ["A"]["sampling_s_median"] and summ["B"]["sampling_s_median"]:
        summ["sampling_speedup_A_over_B"] = round(summ["A"]["sampling_s_median"] / summ["B"]["sampling_s_median"], 4)
    e = out["engagement"]
    summ["mmq_pipeline_built"] = {arm: (e[arm]["mmq_pipeline_built"] if e[arm]["pipeline_stats_available"]
                                       else "unproven: no pipeline stats on this driver") for arm in "AB"}
    summ["engagement_mul_mat_us"] = {arm: e[arm]["mul_mat_us_total"] for arm in "AB"}
    summ["engagement_all_ops_us"] = {arm: e[arm]["all_ops_us_total"] for arm in "AB"}
    # A/A: A renders split by alternation (1st, 3rd, ... A vs 2nd, 4th, ... A)
    sa = [r["sampling_s"] for r in out["renders"] if r["arm"] == "A" and isinstance(r["sampling_s"], (int, float))]
    sb = [r["sampling_s"] for r in out["renders"] if r["arm"] == "B" and isinstance(r["sampling_s"], (int, float))]
    if len(sa) >= 4:
        summ["aa_delta_pct"] = round(100 * (statistics.median(sa[0::2]) / statistics.median(sa[1::2]) - 1), 3)
    if len(sb) >= 4:
        summ["bb_delta_pct"] = round(100 * (statistics.median(sb[0::2]) / statistics.median(sb[1::2]) - 1), 3)
    if sa and sb:
        summ["sampling_gain_pct"] = round(100 * (statistics.median(sa) / statistics.median(sb) - 1), 3)
        summ["spread_pct"] = {"A": round(100 * (max(sa) - min(sa)) / statistics.median(sa), 3),
                              "B": round(100 * (max(sb) - min(sb)) / statistics.median(sb), 3)}
    out["summary"] = summ
    out["probe_minutes"] = round((time.time() - T0) / 60, 1)
    return out


def main() -> int:
    global WIN
    ap = argparse.ArgumentParser()
    ap.add_argument("--os", choices = ("linux", "windows"), required = True)
    ap.add_argument("--work", type = Path, required = True)
    ap.add_argument("--out", type = Path, required = True)
    ap.add_argument("--patch", required = True)
    ap.add_argument("--fork-sha", default = FORK_SHA)
    ap.add_argument("--size", type = int, default = 1024)
    ap.add_argument("--steps", type = int, default = 8)
    ap.add_argument("--order", default = "ABBAABBAABBA")
    ap.add_argument("--run-timeout", type = int, default = 1800)
    ap.add_argument("--smoke", action = "store_true")
    a = ap.parse_args()
    WIN = a.os == "windows"
    a.work = a.work.resolve()
    try:
        obs = run(a)
    except Exception as e:  # noqa: BLE001
        import traceback
        obs = {"error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-3000:]}
    a.out.parent.mkdir(parents = True, exist_ok = True)
    tmp = a.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
    os.replace(tmp, a.out)
    say(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
