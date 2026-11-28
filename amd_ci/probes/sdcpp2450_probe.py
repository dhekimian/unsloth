#!/usr/bin/env python3
"""Probe: unslothai/stable-diffusion.cpp master vs master + upstream #2450 (Vulkan --offload-to-cpu weights in
pageable RAM instead of the device host buffer type), MiniMax-H3 Q4_K text-to-video on gfx1151 Vulkan.

Observes only; criteria/sdcpp2450.py judges. The two arms are two sd-cli builds from ONE source tree on this runner
(same toolchain, same flags; the "after" build is an incremental rebuild after `git apply` of the cherry-pick), so
the measurement is done once into --shared and both differential states carry it (base = before, head = after).

Per render (fresh sd-cli, Studio's own Auto argv for H3 plus -v and --lossless-video to a raw AVI):
rc, wall, sampling s, s/it (= sampling s / steps), decode s, total s, baseline + peak sysfs mem_info_gtt_used and
mem_info_vram_used (0.25 s sampler), peak child VmRSS, min MemAvailable, the "prepared params backend buffers" lines
(which buffer type the offloaded weights landed in), and the md5 of the AVI (raw frames, same writer both arms).
No token is read or sent: every *TOKEN* env var is dropped from child processes; the H3 files are public.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

G = 1024**3
FORK = "https://github.com/unslothai/stable-diffusion.cpp.git"
HF = "https://huggingface.co"
H3_REPO = "unsloth/MiniMax-H3-GGUF"
H3_REV = "babc040eff0084465460ead58fdb8ec44296f8dd"
FILES = {
    "dit": "minimax_h3_fl2va_pruned-Q4_K.gguf",
    "llm": "qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
    "vae": "vae/minimax_h3_video_vae_fp16.safetensors",
    "audio_vae": "vae/minimax_h3_audio_vae_fp32.safetensors",
}
VK_VER = "1.4.328.1"
VK_SHA = "241e75b56c91c0d210ed07a7c638ec05a3e5b0e4c66ba9f0ba0f102d823ad6bf"
PROMPT = "a red fox running through snow, cinematic"
T0 = time.time()
KEEP: list = []
RX_S = {
    "sampling_s": re.compile(r"\bsampling completed, taking ([0-9.]+)s"),
    "decode_s": re.compile(r"decode_first_stage completed, taking ([0-9.]+)s"),
    "latent_s": re.compile(r"generating latent video completed, taking ([0-9.]+)s"),
    "cond_s": re.compile(r"get_learned_condition completed, taking ([0-9.]+)s"),
    "audio_decode_s": re.compile(r"decoding audio latent completed, taking ([0-9.]+)s"),
    "total_s": re.compile(r"generate_video completed in ([0-9.]+)s"),
    "load_s": re.compile(r"loading tensors completed, taking ([0-9.]+)s"),
}
BUF_RX = re.compile(r"params backend buffer|buffer size|host buffer|Vulkan_Host|pinned|device lost|ErrorOutOfDeviceMemory"
                    r"|cannot make enough memory|failed to allocate|alloc", re.I)


def say(msg: str) -> None:
    print(f"[sdcpp2450 {time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:.1f}m] {msg}", flush = True)


def wjson(path: Path, obj) -> None:
    path.parent.mkdir(parents = True, exist_ok = True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent = 1, default = str), encoding = "utf-8")
    os.replace(tmp, path)
    if KEEP and path.name == "partial.json":
        shutil.copy2(path, KEEP[0] / "partial_shared.json")


def notoken_env(extra: dict | None = None) -> dict:
    env = {k: v for k, v in os.environ.items() if "TOKEN" not in k.upper()}
    env.update(extra or {})
    return env


def sh(cmd, timeout = 600, cwd = None, env = None, tail = 3000) -> dict:
    t0 = time.time()
    try:
        p = subprocess.run([str(c) for c in cmd], capture_output = True, text = True, errors = "replace",
                           timeout = timeout, cwd = cwd, env = env or notoken_env())
        return {"cmd": " ".join(map(str, cmd))[:300], "rc": p.returncode, "s": round(time.time() - t0, 1),
                "out": (p.stdout + p.stderr)[-tail:]}
    except subprocess.TimeoutExpired as e:
        return {"cmd": " ".join(map(str, cmd))[:300], "rc": "timeout", "s": round(time.time() - t0, 1),
                "out": str(e.stdout or "")[-1500:]}
    except FileNotFoundError as e:
        return {"cmd": " ".join(map(str, cmd))[:300], "rc": "missing", "out": str(e)}


def sha_file(path: Path, algo = "sha256") -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def sysfs_sum(name: str) -> int:
    tot = 0
    for p in glob.glob(f"/sys/class/drm/card*/device/{name}"):
        try:
            tot += int(Path(p).read_text(encoding = "utf-8").strip())
        except (OSError, ValueError):
            pass
    return tot


def meminfo(key: str) -> int:
    try:
        for line in Path("/proc/meminfo").read_text(encoding = "utf-8").splitlines():
            if line.startswith(key + ":"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def readings() -> dict:
    return {"gtt_total_gib": round(sysfs_sum("mem_info_gtt_total") / G, 3),
            "gtt_used_gib": round(sysfs_sum("mem_info_gtt_used") / G, 3),
            "vram_total_gib": round(sysfs_sum("mem_info_vram_total") / G, 3),
            "vram_used_gib": round(sysfs_sum("mem_info_vram_used") / G, 3),
            "mem_total_gib": round(meminfo("MemTotal") / G, 2), "mem_avail_gib": round(meminfo("MemAvailable") / G, 2),
            "swap_free_gib": round(meminfo("SwapFree") / G, 2)}


def fetch(url: str, dest: Path) -> dict:
    dest.parent.mkdir(parents = True, exist_ok = True)
    if dest.is_file() and dest.stat().st_size > 0:
        return {"url": url, "cached": True, "bytes": dest.stat().st_size}
    t0 = time.time()
    r = sh(["curl", "-sS", "--fail", "-L", "--retry", "5", "--retry-delay", "5", "-o", str(dest) + ".part", url],
           timeout = 5400)
    if r["rc"] != 0:
        return {"url": url, "error": f"curl rc={r['rc']} {r['out'][-300:]}"}
    os.replace(str(dest) + ".part", dest)
    return {"url": url, "bytes": dest.stat().st_size, "seconds": round(time.time() - t0, 1)}


def toolchain(shared: Path) -> dict:
    tc: dict = {"which": {t: shutil.which(t) for t in ("git", "curl", "cmake", "ninja", "c++", "g++", "gcc", "glslc",
                                                          "vulkaninfo", "xz", "tar")}}
    tc["cxx_version"] = sh([tc["which"]["c++"] or "g++", "--version"], timeout = 30).get("out", "")[:200]
    env_path = os.environ.get("PATH", "")
    # cmake / ninja: the runner's, else a private venv's (no root here)
    if not tc["which"]["cmake"] or not tc["which"]["ninja"]:
        venv = shared / "toolvenv"
        if not (venv / "bin" / "python").is_file():
            tc["venv"] = sh([sys.executable, "-m", "venv", str(venv)], timeout = 300)
        tc["pip"] = sh([venv / "bin" / "python", "-m", "pip", "install", "-q", "--disable-pip-version-check",
                        "cmake", "ninja"], timeout = 900)
        env_path = f"{venv / 'bin'}:{env_path}"
    sdk_root = shared / "vulkansdk"
    if not (sdk_root / "x86_64" / "bin" / "glslc").is_file():
        arc = shared / "vulkansdk.tar.xz"
        tc["sdk_fetch"] = fetch(f"https://sdk.lunarg.com/sdk/download/{VK_VER}/linux/vulkansdk-linux-x86_64-{VK_VER}.tar.xz",
                                arc)
        if "error" not in tc["sdk_fetch"]:
            tc["sdk_sha_ok"] = sha_file(arc) == VK_SHA
            if tc["sdk_sha_ok"]:
                sdk_root.mkdir(parents = True, exist_ok = True)
                tc["sdk_untar"] = sh(["tar", "-xJf", arc, "-C", sdk_root, "--strip-components=1"], timeout = 900)
            arc.unlink(missing_ok = True)
    sdk = sdk_root / "x86_64"
    tc["sdk_ok"] = (sdk / "bin" / "glslc").is_file()
    env = notoken_env({"PATH": f"{sdk / 'bin'}:{env_path}", "VULKAN_SDK": str(sdk)})
    tc["env"] = {"PATH": env["PATH"][:400], "VULKAN_SDK": env["VULKAN_SDK"]}
    tc["cmake_version"] = sh(["cmake", "--version"], timeout = 30, env = env).get("out", "")[:80]
    return tc, env


def build(src: Path, bdir: Path, env: dict, tag: str) -> dict:
    nproc = str(os.cpu_count() or 8)
    steps = []
    if not (bdir / "CMakeCache.txt").is_file():
        steps.append(sh(["cmake", "-S", src, "-B", bdir, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DSD_VULKAN=ON",
                         "-DSD_BUILD_EXAMPLES=ON", "-DSD_SERVER_BUILD_FRONTEND=OFF", "-DSD_WEBP=OFF", "-DSD_WEBM=OFF",
                         "-DGGML_NATIVE=OFF", "-DGIT_EXE=", f"-DSDCPP_BUILD_VERSION=r13-{tag}",
                         "-DSDCPP_BUILD_COMMIT=" + tag], timeout = 900, env = env))
    steps.append(sh(["cmake", "--build", bdir, "--config", "Release", "-j", nproc, "--target", "sd-cli"],
                    timeout = 5400, env = env, tail = 4000))
    clis = [c for c in bdir.rglob("sd-cli") if c.is_file() and os.access(c, os.X_OK)]
    return {"steps": steps, "binary": str(clis[0]) if clis else None}


def get_binaries(shared: Path, a, env: dict) -> dict:
    out: dict = {"fork_sha": a.fork_sha}
    src = shared / "src"
    steps = out.setdefault("src_steps", [])
    if not (src / ".git").is_dir():
        src.mkdir(parents = True, exist_ok = True)
        steps.append(sh(["git", "init", "-q"], cwd = src))
        steps.append(sh(["git", "remote", "add", "origin", FORK], cwd = src))
        steps.append(sh(["git", "fetch", "-q", "--depth", "1", "origin", a.fork_sha], timeout = 900, cwd = src))
        steps.append(sh(["git", "checkout", "-q", "FETCH_HEAD"], cwd = src))
        steps.append(sh(["git", "submodule", "update", "--init", "--recursive", "--depth", "1", "ggml"], timeout = 1800,
                        cwd = src))
        for p in sorted((src / "scripts" / "unsloth" / "ggml-patches").glob("*.patch")):
            steps.append(sh(["git", "-C", src / "ggml", "apply", f"../scripts/unsloth/ggml-patches/{p.name}"],
                            cwd = src))
    out["head"] = sh(["git", "rev-parse", "HEAD"], cwd = src).get("out", "").strip()
    out["ggml_patch_failures"] = [s["cmd"] for s in steps if "ggml apply" in s.get("cmd", "") and s.get("rc") != 0]
    model_mgr = src / "src" / "model_manager.cpp"
    out["guard_before"] = "!sd_backend_is(state.compute_backend, \"Vulkan\")" in model_mgr.read_text(encoding = "utf-8")
    say("building BEFORE (fork master)")
    bdir = src / "build"
    b = build(src, bdir, env, a.fork_sha[:9])
    out["before_build"] = b
    if not b["binary"]:
        return out
    dst = shared / "bin_before"
    dst.mkdir(parents = True, exist_ok = True)
    shutil.copy2(b["binary"], dst / "sd-cli")
    out["before"] = str(dst / "sd-cli")
    out["before_sha256"] = sha_file(dst / "sd-cli")
    patch = Path(a.patch)
    out["patch_sha256"] = sha_file(patch)
    out["patch_apply"] = sh(["git", "apply", "--verbose", patch.resolve()], cwd = src)
    out["guard_after"] = "!sd_backend_is(state.compute_backend, \"Vulkan\")" in model_mgr.read_text(encoding = "utf-8")
    out["diff_stat"] = sh(["git", "diff", "--stat"], cwd = src).get("out", "")
    if out["patch_apply"]["rc"] != 0 or not out["guard_after"]:
        return out
    say("building AFTER (fork master + #2450), incremental")
    b2 = build(src, bdir, env, a.fork_sha[:9] + "+2450")
    out["after_build"] = b2
    if not b2["binary"]:
        return out
    dst = shared / "bin_after"
    dst.mkdir(parents = True, exist_ok = True)
    shutil.copy2(b2["binary"], dst / "sd-cli")
    out["after"] = str(dst / "sd-cli")
    out["after_sha256"] = sha_file(dst / "sd-cli")
    for arm in ("before", "after"):
        r = sh([out[arm], "--list-devices"], timeout = 120)
        r["gpu_listed"] = r["rc"] == 0 and bool(re.search(r"Vulkan\d|Radeon|gfx11", r.get("out", "")))
        out[f"{arm}_list_devices"] = r
    return out


def argv(binary: str, models: dict, a, out_file: Path) -> list:
    # Studio's Auto argv for H3 (build_sd_cpp_video_command + offload_flags("group") + GRAPH_CUT_VRAM_FLAGS,
    # unsloth main d6e60250e2), output switched to a raw AVI so the frames hash, plus -v.
    return [binary, "--mode", "vid_gen", "--diffusion-model", models["dit"], "--vae", models["vae"], "--audio-vae",
            models["audio_vae"], "--llm", models["llm"], "--prompt", PROMPT, "--cfg-scale", "1", "--width", str(a.w),
            "--height", str(a.h), "--rng", "cpu", "--fps", "24", "--video-frames", str(a.frames), "--steps",
            str(a.steps), "--seed", "1", "--output", str(out_file), "--lossless-video", "--offload-to-cpu",
            "--diffusion-fa", "--max-vram", "-1", "-v"]


def settle(base_gtt: int, timeout = 90) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout and sysfs_sum("mem_info_gtt_used") > base_gtt + (1 << 30):
        time.sleep(2)
    return round(time.time() - t0, 1)


def render(binary: str, models: dict, a, runs: Path, label: str, idle_gtt: int) -> dict:
    rec: dict = {"label": label, "settle_s": settle(idle_gtt)}
    time.sleep(3)
    rec["before"] = readings()
    out_file = runs / f"{label}.avi"
    out_file.unlink(missing_ok = True)
    log_path = runs / f"{label}.log"
    peak = {"gtt": 0, "vram": 0, "rss": 0, "avail_min": meminfo("MemAvailable"), "gtt_t": 0.0}
    stop = threading.Event()
    pid_box: list = []
    t0 = time.time()

    def sample() -> None:
        while not stop.is_set():
            g = sysfs_sum("mem_info_gtt_used")
            if g > peak["gtt"]:
                peak["gtt"], peak["gtt_t"] = g, time.time() - t0
            peak["vram"] = max(peak["vram"], sysfs_sum("mem_info_vram_used"))
            peak["avail_min"] = min(peak["avail_min"], meminfo("MemAvailable"))
            if pid_box:
                try:
                    for ln in Path(f"/proc/{pid_box[0]}/status").read_text(encoding = "utf-8").splitlines():
                        if ln.startswith("VmRSS:"):
                            peak["rss"] = max(peak["rss"], int(ln.split()[1]) * 1024)
                except OSError:
                    pass
            time.sleep(0.25)

    th = threading.Thread(target = sample, daemon = True)
    th.start()
    timed_out = False
    with open(log_path, "w", encoding = "utf-8", errors = "replace") as fh:
        p = subprocess.Popen(argv(binary, models, a, out_file), stdout = fh, stderr = subprocess.STDOUT,
                             env = notoken_env())
        pid_box.append(p.pid)
        try:
            p.wait(timeout = a.run_timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            p.kill()
            p.wait()
    rec["wall_s"] = round(time.time() - t0, 2)
    stop.set()
    th.join()
    rec["rc"] = "timeout" if timed_out else p.returncode
    b = rec["before"]
    rec["peak_gtt_used_gib"] = round(peak["gtt"] / G, 3)
    rec["peak_gtt_delta_gib"] = round(peak["gtt"] / G - b["gtt_used_gib"], 3)
    rec["peak_gtt_at_s"] = round(peak["gtt_t"], 1)
    rec["peak_vram_used_gib"] = round(peak["vram"] / G, 3)
    rec["peak_rss_gib"] = round(peak["rss"] / G, 3)
    rec["min_mem_avail_gib"] = round(peak["avail_min"] / G, 2)
    text = log_path.read_text(encoding = "utf-8", errors = "replace")
    for key, rx in RX_S.items():
        vals = [float(m) for m in rx.findall(text)]
        rec[key] = vals[-1] if vals else None
    sits = re.findall(r"([0-9.]+)(s/it|it/s)", text)
    rec["progress_last"] = "".join(sits[-1]) if sits else None
    if isinstance(rec.get("sampling_s"), float):
        rec["s_per_it"] = round(rec["sampling_s"] / a.steps, 4)
    lines = text.splitlines()
    rec["buffer_lines"] = list(dict.fromkeys(ln.strip()[:300] for ln in lines if BUF_RX.search(ln)))[:60]
    rec["md5"] = sha_file(out_file, "md5") if rec["rc"] == 0 and out_file.is_file() else None
    rec["out_bytes"] = out_file.stat().st_size if out_file.is_file() else 0
    rec["tail"] = text[-2500:] if rec["rc"] != 0 else text[-600:]
    rec["after"] = readings()
    out_file.unlink(missing_ok = True)  # 150+ MB raw AVI; the md5 is the evidence
    return rec


def shared_half(a) -> dict:
    shared: Path = a.shared
    done = shared / "shared.json"
    if done.is_file():
        return json.loads(done.read_text(encoding = "utf-8"))
    shared.mkdir(parents = True, exist_ok = True)
    deadline = T0 + a.budget_min * 60
    out: dict = {"args": {k: str(v) for k, v in vars(a).items()}, "host": readings(), "nproc": os.cpu_count(),
                 "runner": os.environ.get("RUNNER_NAME"), "disk_free_gb": round(shutil.disk_usage(shared).free / 1e9, 1)}
    out["vulkaninfo"] = sh(["vulkaninfo", "--summary"], timeout = 60).get("out", "")[-2500:]
    out["ttm_pages_limit"] = sh(["cat", "/sys/module/ttm/parameters/pages_limit"], timeout = 10).get("out", "").strip()
    out["amdgpu_gttsize"] = sh(["cat", "/sys/module/amdgpu/parameters/gttsize"], timeout = 10).get("out", "").strip()
    wjson(shared / "partial.json", out)
    # models download in the background while the toolchain + builds run
    pool = cf.ThreadPoolExecutor(max_workers = 4)
    futs = {k: pool.submit(fetch, f"{HF}/{H3_REPO}/resolve/{H3_REV}/{f}", shared / "models" / f) for k, f in FILES.items()}
    say("toolchain")
    out["toolchain"], env = toolchain(shared)
    wjson(shared / "partial.json", out)
    if out["toolchain"].get("sdk_ok"):
        out["bin"] = get_binaries(shared, a, env)
    else:
        out["bin"] = {"error": "Vulkan SDK unavailable"}
    wjson(shared / "partial.json", out)
    out["model_fetch"] = {k: f.result() for k, f in futs.items()}
    pool.shutdown()
    wjson(shared / "partial.json", out)
    b = out["bin"]
    if not (b.get("before") and b.get("after")) or any("error" in v for v in out["model_fetch"].values()):
        out["skipped"] = "binaries or models missing"
        wjson(done, out)
        return out
    models = {k: str(shared / "models" / f) for k, f in FILES.items()}
    runs = (KEEP[0] if KEEP else shared) / "sdcpp2450_runs"
    runs.mkdir(parents = True, exist_ok = True)
    idle = sysfs_sum("mem_info_gtt_used")
    out["idle_gtt_gib"] = round(idle / G, 3)
    out["renders"] = []
    for i, arm in enumerate(a.order.split(",")):
        if time.time() > deadline:
            out["renders"].append({"arm": arm, "i": i, "rc": "skipped", "why": "probe time budget exhausted"})
            continue
        say(f"render {i} {arm}")
        rec = render(b[arm], models, a, runs, f"r{i}_{arm}", idle)
        rec.update(arm = arm, i = i, binary_sha256 = b[f"{arm}_sha256"])
        out["renders"].append(rec)
        say(f"  rc={rec['rc']} wall={rec['wall_s']} s/it={rec.get('s_per_it')} peakGTT={rec['peak_gtt_used_gib']} "
            f"(delta {rec['peak_gtt_delta_gib']}) md5={rec['md5']}")
        wjson(shared / "partial.json", out)
    out["probe_minutes"] = round((time.time() - T0) / 60, 1)
    wjson(done, out)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--shared", required = True, type = Path)
    ap.add_argument("--fork-sha", default = "9e6e020f5a766eb7c778a98864637b67cb318fae")
    ap.add_argument("--patch", default = str(Path(__file__).resolve().parent.parent / "patches" / "sdcpp_2450.patch"))
    ap.add_argument("--w", type = int, default = 864)
    ap.add_argument("--h", type = int, default = 480)
    ap.add_argument("--frames", type = int, default = 124)
    ap.add_argument("--steps", type = int, default = 8)
    ap.add_argument("--order", default = "before,after,before,after")
    ap.add_argument("--budget-min", type = float, default = 270.0)
    ap.add_argument("--run-timeout", type = int, default = 3000)
    a = ap.parse_args()
    a.out.parent.mkdir(parents = True, exist_ok = True)
    KEEP.append(a.out.parent)
    obs: dict = {"state": a.state}
    try:
        obs["shared"] = shared_half(a)
    except Exception as e:  # noqa: BLE001
        import traceback
        obs["shared"] = {"error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-2000:]}
        p = a.shared / "partial.json"
        if p.is_file():
            obs["shared"]["partial"] = json.loads(p.read_text(encoding = "utf-8"))
    wjson(a.out, obs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
