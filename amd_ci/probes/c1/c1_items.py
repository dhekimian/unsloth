"""Items for probes/c1_probe.py (observes only; criteria/c1_measure.py judges).

pe16k  R9-AMD-PE16K: the Qwen3-VL patch-embed Conv3d (N, 3, 2, 16, 16) -> 1024 ch, bf16, N = 16384, on this job's
       Studio install (main). Run 45985198549 failed every dtype at N >= 16384 in its FIRST sweep only (MIOpen logged
       `[EvaluateInvokers] ... Failed to launch kernel: invalid argument`, the Find step) and passed every case in
       the second sweep, which reused the first sweep's user db. Each arm is a fresh process with its OWN user db /
       kernel cache dir, so cold vs warm is the only variable:
         cold        default MIOpen find mode, empty db, MIOPEN_LOG_LEVEL=6 (names the solver whose launch failed)
         warm        the same db again (does the failed Find still leave a usable record?)
         cold_fast   empty db, MIOPEN_FIND_MODE=FAST (no Find: find-db hit or immediate fallback)
         cold_4032   empty db, N = 4032 (the size Qwen-Image-Edit-class inputs hit; control)
         linear      empty db, Studio main's patch_conv_as_linear form (F.linear), the CUDA-only workaround on main
h3gtt  carbon0#1a: MiniMax-H3 Q4_K (unsloth/MiniMax-H3-GGUF fl2va_pruned-Q4_K + Qwen3-VL-32B Q4_K_M), the Studio
       sd.cpp Vulkan route, old pin master-982-0518b34-u9455ee1 (installed by the BASE tree's own
       studio/install_sd_cpp_prebuilt.py) vs new pin -u6bc0f39 (HEAD tree = main). argv from Studio's own builders
       (build_sd_cpp_video_command + offload_flags("group") + GRAPH_CUT flags, i.e. Auto with the text encoder on the
       GPU), 864x480 x 124 frames (Studio's smallest H3 clip), steps reduced to --steps (GTT peak is per step, not per
       run), lossless AVI so the frames hash. Renders: old, new, new, old with no holder (peak GTT, md5), then with a
       GTT holder leaving --free-gib free (a pool where main's h3_native_memory_fit refuses or caps), new, then old.
       Main's own decision (h3_native_live_fit on live sysfs readings) is recorded with and without the holder.
No token is read or passed: child envs drop every *TOKEN* / *KEY* / *SECRET* var; HF files are public unsloth/* via
plain HTTPS resolve URLs at a pinned revision."""
from __future__ import annotations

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

HERE = Path(__file__).resolve().parent
G = 1024**3
HF = "https://huggingface.co"
H3_REPO = "unsloth/MiniMax-H3-GGUF"
H3_REV = "babc040eff0084465460ead58fdb8ec44296f8dd"
H3_FILES = {
    "dit": "minimax_h3_fl2va_pruned-Q4_K.gguf",
    "llm": "qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
    "vae": "vae/official/minimax_h3_video_vae_fp16.safetensors",
    "audio_vae": "vae/official/minimax_h3_audio_vae_fp32.safetensors",
}
PROMPT = "a red fox running through snow, cinematic"
SECRET_HINTS = ("TOKEN", "SECRET", "PASSWORD", "API_KEY", "_KEY")


def child_env(extra: dict | None = None) -> dict:
    env = {k: v for k, v in os.environ.items() if not any(h in k.upper() for h in SECRET_HINTS)}
    for k, v in (extra or {}).items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = str(v)
    return env


def sh(cmd, timeout = 600, cwd = None, env = None, tail = 3000) -> dict:
    t0 = time.time()
    try:
        p = subprocess.run([str(c) for c in cmd], capture_output = True, text = True, errors = "replace",
                           timeout = timeout, cwd = cwd, env = env or child_env())
        return {"cmd": " ".join(map(str, cmd))[:400], "rc": p.returncode, "s": round(time.time() - t0, 1),
                "out": (p.stdout + p.stderr)[-tail:]}
    except subprocess.TimeoutExpired as e:
        return {"cmd": " ".join(map(str, cmd))[:400], "rc": "timeout", "s": round(time.time() - t0, 1),
                "out": str(e.stdout or "")[-1500:]}
    except FileNotFoundError as e:
        return {"cmd": " ".join(map(str, cmd))[:400], "rc": "missing", "out": str(e)}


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


def run_child(ctx, args: list, out: Path, timeout: int, extra_env: dict | None, tag: str) -> dict:
    t = time.time()
    with open(ctx["log"], "ab") as fh:
        fh.write(f"\n=== [{tag}] {' '.join(map(str, args))} env+={sorted((extra_env or {}).items())}\n".encode())
        fh.flush()
        try:
            rc = subprocess.run([ctx["py"], "-u", *map(str, args)], stdout = fh, stderr = subprocess.STDOUT,
                                env = child_env(extra_env), timeout = timeout).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    res = {"rc": rc, "wall_s": round(time.time() - t, 1), "tag": tag}
    if out.is_file():
        try:
            res.update(json.loads(out.read_text(encoding = "utf-8")))
        except Exception as exc:  # noqa: BLE001
            res["parse_error"] = repr(exc)
    else:
        res["missing"] = True
    return res


# --------------------------------------------------------------------------------------------------------- smoke
def item_smoke(ctx, obs):
    code = ("import json,sys,time,torch\np=torch.cuda.get_device_properties(0)\nx=torch.randn(4096,4096,device='cuda')\n"
            "torch.cuda.synchronize();t=time.time();[x@x for _ in range(10)];torch.cuda.synchronize()\n"
            "json.dump({'arch':p.gcnArchName,'total_gib':round(p.total_memory/2**30,1),'torch':torch.__version__,"
            "'hip':torch.version.hip,'tflops':round(10*2*4096**3/(time.time()-t)/1e12,2)},open(sys.argv[1],'w'))\n")
    o = Path(ctx["work"]) / "smoke.json"
    r = sh([ctx["py"], "-c", code, o], timeout = 300)
    obs["smoke"] = json.loads(o.read_text(encoding = "utf-8")) if o.is_file() else {"error": r}
    obs["smoke"]["host"] = readings()
    obs["smoke_ok"] = str(obs["smoke"].get("arch", "")).startswith("gfx1151")
    if not obs["smoke_ok"]:
        raise RuntimeError(f"smoke failed: {obs['smoke']}")


# --------------------------------------------------------------------------------------------------------- pe16k
MIOPEN_RX = re.compile(r"MIOpen\(HIP\): (Error|Warning|Info2?)\s*\[(EvaluateInvokers|FindSolutionImpl|Find|"
                       r"SearchForAllSolutions|FindConvolution|FindSolutionsImpl|GetSolutions?|CompileSolution|"
                       r"PrepareInvoker|LoadBinary)\][^\n]{0,300}")


def item_pe16k(ctx, obs):
    res: dict = {"arms": []}
    obs["pe16k"] = res
    od = Path(ctx["work"]) / "pe16k"
    od.mkdir(parents = True, exist_ok = True)
    dbs = Path(ctx["scratch"]) / "pe16k_db"
    arms = [  # (name, n, db, extra env, extra args)
        ("cold", 16384, "A", {"MIOPEN_ENABLE_LOGGING": "1", "MIOPEN_LOG_LEVEL": "6"}, []),
        ("warm", 16384, "A", {}, []),
        ("cold_fast", 16384, "B", {"MIOPEN_FIND_MODE": "FAST"}, []),
        ("cold_4032", 4032, "C", {}, []),
        ("linear", 16384, "D", {}, ["--skip-conv"]),
        ("cold_rep", 16384, "E", {}, []),
    ]
    for name, n, db, env, extra in arms:
        d = dbs / db
        (d / "user").mkdir(parents = True, exist_ok = True)
        (d / "cache").mkdir(parents = True, exist_ok = True)
        e = {"MIOPEN_USER_DB_PATH": str(d / "user"), "MIOPEN_CUSTOM_CACHE_DIR": str(d / "cache"),
             "MIOPEN_FIND_MODE": None, "MIOPEN_FIND_ENFORCE": None, **env}
        o = od / f"{name}.json"
        logf = od / f"{name}.log"
        t = time.time()
        with open(logf, "wb") as fh:
            try:
                rc = subprocess.run([ctx["py"], "-u", str(HERE / "c63_conv3d.py"), "crash", "--n", str(n), "--dtype",
                                     "bf16", "--channels", "1024", "--out", str(o), *extra], stdout = fh,
                                    stderr = subprocess.STDOUT, env = child_env(e), timeout = 1200).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        r: dict = {"arm": name, "n": n, "db": db, "env": {k: v for k, v in env.items()}, "rc": rc,
                   "wall_s": round(time.time() - t, 1)}
        if o.is_file():
            j = json.loads(o.read_text(encoding = "utf-8"))
            r.update(verdict = j.get("verdict"), error = (j.get("error") or "")[-600:],
                     calls = [{k: c.get(k) for k in ("i", "wall_ms", "finite", "maxabs_vs_linear", "allclose_linear",
                                                     "maxabs_conv_vs_cpu64")} for c in j.get("calls", [])],
                     torch = j.get("torch"), hip = j.get("hip"))
        text = logf.read_text(encoding = "utf-8", errors = "replace")
        r["miopen_lines"] = list(dict.fromkeys(m.group(0)[:300] for m in MIOPEN_RX.finditer(text)))[:80]
        r["launch_fail_lines"] = [ln[:400] for ln in text.splitlines() if "Failed to launch" in ln][:10]
        # the solver MIOpen was evaluating when the launch failed: the nearest preceding line naming a solver
        lines = text.splitlines()
        ctxlines = []
        for i, ln in enumerate(lines):
            if "Failed to launch kernel" in ln:
                ctxlines.append([x[:300] for x in lines[max(0, i - 6): i + 2]])
        r["launch_fail_context"] = ctxlines[:3]
        r["user_db_files"] = sorted(str(p.relative_to(d)) + f" {p.stat().st_size}" for p in d.rglob("*") if p.is_file())[:20]
        r["log_bytes"] = len(text)
        if name == "cold":
            shutil.copy2(logf, od / "cold_full.log")
        res["arms"].append(r)
        ctx["save"]()
    # keep the logs small in the artifact: the cold one is kept whole (capped) for the solver names
    for p in od.glob("*.log"):
        if p.name != "cold_full.log" and p.stat().st_size > (2 << 20):
            p.write_text(p.read_text(encoding = "utf-8", errors = "replace")[-(1 << 20):], encoding = "utf-8")
    full = od / "cold_full.log"
    if full.is_file() and full.stat().st_size > (40 << 20):
        txt = full.read_text(encoding = "utf-8", errors = "replace")
        keep = [ln for ln in txt.splitlines() if "EvaluateInvokers" in ln or "Failed" in ln or "Solver" in ln
                or "solver" in ln or "Error" in ln]
        full.write_text("\n".join(keep[-20000:]), encoding = "utf-8")


# --------------------------------------------------------------------------------------------------------- h3gtt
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


def start_h3_downloads(ctx) -> None:
    """Kick the 33 GB H3 download off before pe16k so the two overlap."""
    if ctx.get("h3_futs"):
        return
    models = Path(ctx["scratch"]) / "h3models"
    pool = cf.ThreadPoolExecutor(max_workers = 4)
    ctx["h3_pool"] = pool
    ctx["h3_futs"] = {k: pool.submit(fetch, f"{HF}/{H3_REPO}/resolve/{H3_REV}/{f}", models / f)
                      for k, f in H3_FILES.items()}
    ctx["h3_models"] = {k: str(models / f) for k, f in H3_FILES.items()}


def install_pin(ctx, tree: Path, dest: Path) -> dict:
    """The tree's own Studio installer (its DEFAULT_TAG), Linux Vulkan, into dest."""
    script = tree / "studio" / "install_sd_cpp_prebuilt.py"
    r = sh([ctx["py"], script, "--accelerator", "vulkan", "--install-dir", dest], timeout = 1800,
           env = child_env({"GITHUB_TOKEN": None, "GH_TOKEN": None}))
    clis = [c for c in dest.rglob("sd-cli") if c.is_file() and os.access(c, os.X_OK)]
    rec = {"install": {k: r[k] for k in ("rc", "s")}, "install_tail": r["out"][-1500:],
           "binary": str(clis[0]) if clis else None}
    m = re.search(r'^DEFAULT_TAG\s*=\s*"([^"]+)"', script.read_text(encoding = "utf-8"), re.M)
    rec["tree_default_tag"] = m.group(1) if m else None
    if clis:
        rec["sha256"] = sha_file(clis[0])
        lib = [p for p in dest.rglob("libstable-diffusion.so*") if p.is_file()]
        rec["libsd_sha256"] = sha_file(lib[0]) if lib else None
        ld = sh([clis[0], "--list-devices"], timeout = 120, env = child_env({"LD_LIBRARY_PATH": str(clis[0].parent)}))
        rec["list_devices"] = ld["out"][-1500:]
        rec["vulkan_listed"] = ld["rc"] == 0 and bool(re.search(r"Vulkan|RADV|Radeon", ld["out"]))
        for rf in dest.rglob("*.json"):
            if rf.stat().st_size < 20000:
                try:
                    j = json.loads(rf.read_text(encoding = "utf-8"))
                    if isinstance(j, dict) and ("tag" in j or "release_tag" in j):
                        rec["install_record"] = {k: j.get(k) for k in list(j)[:12]}
                        break
                except Exception:  # noqa: BLE001
                    pass
    return rec


STUDIO_FIT_CODE = r'''
import json, os, sys
backend, binary, out = sys.argv[1], sys.argv[2], sys.argv[3]
sizes = json.loads(sys.argv[4]); w, h, f, steps = map(int, sys.argv[5:9]); outfile = sys.argv[9]
sys.path.insert(0, backend)
from core.inference import video_minimax_h3 as H
from core.inference import sd_cpp_args as A
rec = {"module": H.__file__}
assert H.__file__.startswith(backend), H.__file__
try:
    from core.inference.sd_cpp_backend import sd_cpp_graph_cut_options, sd_cpp_vulkan_device_is_uma
    gco = sd_cpp_graph_cut_options(binary)
    rec["graph_cut_options"] = sorted(gco)
    try:
        rec["uma"] = sd_cpp_vulkan_device_is_uma(binary, None, probe = True)
    except TypeError:
        rec["uma"] = sd_cpp_vulkan_device_is_uma(binary, None)
except Exception as exc:
    gco = frozenset({"--max-vram"}); rec["gco_error"] = repr(exc)[:300]
# video.py's Auto policy for a GPU device: "group", no VAE on CPU, diffusion FA, H3 tile overlap, graph-cut flags
flags = list(A.with_h3_vae_tile_overlap(A.offload_flags("group", vae_tiling = False, diffusion_fa = True, vae_on_cpu = False)))
if "--max-vram" in gco:
    flags += list(A.GRAPH_CUT_VRAM_FLAGS)
    if "--offload-to-cpu" in flags and "--stream-layers" in gco:
        flags += list(A.GRAPH_CUT_STREAM_FLAGS)
rec["base_flags"] = flags
inputs = H.H3NativeFitInputs(base_flags = tuple(flags), accelerator = "vulkan", check_gtt = True, gtt_pci_slot = None,
                             dit_bytes = sizes["dit"], te_bytes = sizes["llm"], vae_bytes = sizes["vae"] + sizes["audio_vae"],
                             device_name = None, uma = bool(rec.get("uma", True)) if rec.get("uma") is not None else True)
compute = H.h3_native_compute_bytes(w, h, f)
fit = H.h3_native_live_fit(inputs, "auto", compute)
rec["compute_gib"] = round(compute / 2**30, 3)
rec["fit"] = {"flags": list(fit.flags), "note": fit.note, "refusal": fit.refusal, "max_vram": fit.max_vram}
rec["gtt_reading"] = list(H.amdgpu_gtt_reading(None))
rec["te_moved_to_cpu"] = "--clip-on-cpu" in fit.flags and "--clip-on-cpu" not in flags
files = A.SdCppModelFiles(diffusion_model = sizes["paths"]["dit"], vae = sizes["paths"]["vae"],
                          audio_vae = sizes["paths"]["audio_vae"], llm = sizes["paths"]["llm"])
params = A.SdCppVideoGenParams(prompt = sizes["prompt"], width = w, height = h, num_frames = f, fps = 24, steps = steps,
                               cfg_scale = 1.0, seed = 1, lossless_output = True)
rec["argv"] = A.build_sd_cpp_video_command(binary, files, params, output_path = outfile, offload = flags, verbose = True)
json.dump(rec, open(out, "w", encoding = "utf-8"), indent = 1, default = str)
'''


def studio_fit(ctx, binary: str, sizes: dict, a, tag: str) -> dict:
    o = Path(ctx["work"]) / "h3gtt" / f"fit_{tag}.json"
    outfile = Path(ctx["work"]) / "h3gtt" / "runs" / "OUT.avi"
    r = sh([ctx["py"], "-c", STUDIO_FIT_CODE, ctx["backend"], binary, o, json.dumps(sizes), a["w"], a["h"], a["frames"],
            a["steps"], outfile], timeout = 300, env = child_env({"LD_LIBRARY_PATH": str(Path(binary).parent)}))
    if o.is_file():
        return json.loads(o.read_text(encoding = "utf-8"))
    return {"error": r}


RX_S = {
    "sampling_s": re.compile(r"\bsampling completed, taking ([0-9.]+)s"),
    "decode_s": re.compile(r"decode_first_stage completed, taking ([0-9.]+)s"),
    "cond_s": re.compile(r"get_learned_condition completed, taking ([0-9.]+)s"),
    "audio_decode_s": re.compile(r"decoding audio latent completed, taking ([0-9.]+)s"),
    "total_s": re.compile(r"generate_video completed in ([0-9.]+)s"),
    "load_s": re.compile(r"loading tensors completed, taking ([0-9.]+)s"),
}
MARKS = [("cond_done", RX_S["cond_s"]), ("sampling_done", RX_S["sampling_s"]), ("decode_done", RX_S["decode_s"]),
         ("load_done", RX_S["load_s"])]
BUF_RX = re.compile(r"params backend buffer|buffer size|host buffer|Vulkan_Host|pinned|device lost|ErrorOutOfDeviceMemory"
                    r"|cannot make enough memory|failed to allocate|max.vram|budget|offload", re.I)


def render(ctx, argv: list, label: str, timeout: int) -> dict:
    runs = Path(ctx["work"]) / "h3gtt" / "runs"
    runs.mkdir(parents = True, exist_ok = True)
    out_file = runs / f"{label}.avi"
    out_file.unlink(missing_ok = True)
    argv = [str(out_file) if x.endswith("OUT.avi") else str(x) for x in argv]
    rec: dict = {"label": label, "before": readings()}
    log_path = runs / f"{label}.log"
    t0 = time.time()
    peak = {"gtt": 0, "vram": 0, "rss": 0, "avail_min": meminfo("MemAvailable"), "gtt_t": 0.0}
    timeline: list = []
    marks: dict = {}
    stop = threading.Event()
    pid_box: list = []

    def sample():
        last = 0.0
        while not stop.is_set():
            g = sysfs_sum("mem_info_gtt_used")
            now = time.time() - t0
            if g > peak["gtt"]:
                peak["gtt"], peak["gtt_t"] = g, now
            peak["vram"] = max(peak["vram"], sysfs_sum("mem_info_vram_used"))
            peak["avail_min"] = min(peak["avail_min"], meminfo("MemAvailable"))
            if pid_box:
                try:
                    for ln in Path(f"/proc/{pid_box[0]}/status").read_text(encoding = "utf-8").splitlines():
                        if ln.startswith("VmRSS:"):
                            peak["rss"] = max(peak["rss"], int(ln.split()[1]) * 1024)
                except OSError:
                    pass
            if now - last >= 2.0:
                timeline.append((round(now, 1), round(g / G, 3)))
                last = now
            time.sleep(0.25)

    th = threading.Thread(target = sample, daemon = True)
    th.start()
    timed_out = False
    with open(log_path, "w", encoding = "utf-8", errors = "replace") as fh:
        p = subprocess.Popen(argv, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace",
                             env = child_env({"LD_LIBRARY_PATH": str(Path(argv[0]).parent)}))
        pid_box.append(p.pid)
        killer = threading.Timer(timeout, lambda: (p.kill(), marks.setdefault("killed_at", round(time.time() - t0, 1))))
        killer.start()
        for line in p.stdout:
            fh.write(line)
            for k, rx in MARKS:
                if k not in marks and rx.search(line):
                    marks[k] = round(time.time() - t0, 1)
        p.wait()
        killer.cancel()
        timed_out = "killed_at" in marks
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
    rec["marks_s"] = marks
    # peak GTT delta per phase window (window ends at the phase's "completed" log line)
    bounds = [("load", 0.0, marks.get("load_done")), ("cond", marks.get("load_done"), marks.get("cond_done")),
              ("sampling", marks.get("cond_done"), marks.get("sampling_done")),
              ("decode+audio", marks.get("sampling_done"), None)]
    ph = {}
    for name, lo, hi in bounds:
        vals = [g for t, g in timeline if (lo is None or t >= lo) and (hi is None or t <= hi)]
        ph[name] = round(max(vals) - b["gtt_used_gib"], 3) if vals else None
    rec["phase_peak_gtt_delta_gib"] = ph
    rec["timeline_gib"] = timeline[:: max(1, len(timeline) // 400)]
    text = log_path.read_text(encoding = "utf-8", errors = "replace")
    for key, rx in RX_S.items():
        vals = [float(m) for m in rx.findall(text)]
        rec[key] = vals[-1] if vals else None
    lines = text.splitlines()
    rec["buffer_lines"] = list(dict.fromkeys(ln.strip()[:300] for ln in lines if BUF_RX.search(ln)))[:80]
    rec["md5"] = sha_file(out_file, "md5") if rec["rc"] == 0 and out_file.is_file() else None
    rec["out_bytes"] = out_file.stat().st_size if out_file.is_file() else 0
    rec["tail"] = text[-3000:] if rec["rc"] != 0 else text[-800:]
    rec["after"] = readings()
    out_file.unlink(missing_ok = True)
    return rec


def settle(base_gtt_gib: float, timeout = 120) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout and sysfs_sum("mem_info_gtt_used") / G > base_gtt_gib + 1.0:
        time.sleep(2)
    return round(time.time() - t0, 1)


def start_holder(ctx, free_gib: float) -> tuple:
    p = subprocess.Popen([ctx["py"], "-u", str(HERE / "gtt_holder.py"), "--free-gib", str(free_gib)],
                         stdin = subprocess.PIPE, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True,
                         env = child_env())
    rec = {"status": "NO_LINE"}
    t0 = time.time()
    while time.time() - t0 < 400:
        line = p.stdout.readline()
        if not line:
            break
        if line.startswith("HOLDER "):
            rec = json.loads(line[7:])
            break
    return p, rec


def stop_holder(p) -> None:
    if p is None:
        return
    try:
        p.stdin.close()
        p.wait(timeout = 60)
    except Exception:  # noqa: BLE001
        p.kill()
        p.wait()


def item_h3gtt(ctx, obs):
    a = ctx["h3gtt_args"]
    res: dict = {"args": a, "host": readings()}
    obs["h3gtt"] = res
    wd = Path(ctx["work"]) / "h3gtt"
    wd.mkdir(parents = True, exist_ok = True)
    res["ttm_pages_limit"] = sh(["cat", "/sys/module/ttm/parameters/pages_limit"], timeout = 10).get("out", "").strip()
    head = Path(ctx["head_tree"])
    base = Path(ctx["base_tree"])
    sd = Path(ctx["scratch"]) / "sdcpp"
    res["pins"] = {"old": install_pin(ctx, base, sd / "old"), "new": install_pin(ctx, head, sd / "new")}
    ctx["save"]()
    start_h3_downloads(ctx)
    res["model_fetch"] = {k: f.result() for k, f in ctx["h3_futs"].items()}
    ctx["h3_pool"].shutdown()
    ctx["save"]()
    pins = res["pins"]
    if not (pins["old"].get("binary") and pins["new"].get("binary")):
        res["skipped"] = "a pin did not install"
        return
    if any("error" in v for v in res["model_fetch"].values()):
        res["skipped"] = "model download failed"
        return
    paths = ctx["h3_models"]
    sizes = {k: os.path.getsize(v) for k, v in paths.items()}
    sizes.update(paths = paths, prompt = PROMPT)
    res["sizes_gib"] = {k: round(v / G, 3) for k, v in sizes.items() if isinstance(v, int)}
    fits = {}
    for arm in ("old", "new"):
        fits[f"{arm}_noholder"] = studio_fit(ctx, pins[arm]["binary"], sizes, a, f"{arm}_noholder")
    res["fit"] = fits
    ctx["save"]()
    argv = {arm: fits[f"{arm}_noholder"].get("argv") for arm in ("old", "new")}
    if not all(argv.values()):
        res["skipped"] = "Studio argv could not be built"
        return
    idle = sysfs_sum("mem_info_gtt_used") / G
    res["idle_gtt_gib"] = round(idle, 3)
    res["renders"] = []
    deadline = ctx["t0"] + a["budget_min"] * 60
    for i, arm in enumerate(a["order"].split(",")):
        if time.time() > deadline:
            res["renders"].append({"arm": arm, "i": i, "rc": "skipped", "why": "time budget"})
            continue
        st = settle(idle)
        rec = render(ctx, argv[arm], f"r{i}_{arm}", a["run_timeout"])
        rec.update(arm = arm, i = i, holder = None, settle_s = st)
        res["renders"].append(rec)
        ctx["save"]()
    # held pool: free GTT where main refuses (or caps) the Auto render
    for j, arm in enumerate(a["held_order"].split(",")):
        if not arm:
            continue
        if time.time() > deadline:
            res["renders"].append({"arm": arm, "i": 100 + j, "rc": "skipped", "why": "time budget"})
            continue
        settle(idle)
        hp, hrec = start_holder(ctx, a["free_gib"])
        try:
            fit_held = studio_fit(ctx, pins[arm]["binary"], sizes, a, f"{arm}_held")
            fits[f"{arm}_held"] = fit_held
            rec = {"arm": arm, "i": 100 + j, "holder": hrec, "rc": "not run"}
            if hrec.get("status") == "READY":
                rec = render(ctx, argv[arm], f"h{j}_{arm}", a["held_timeout"])
                rec.update(arm = arm, i = 100 + j, holder = hrec)
            res["renders"].append(rec)
        finally:
            stop_holder(hp)
        ctx["save"]()
    res["fit"] = fits


ITEMS = {"smoke": item_smoke, "pe16k": item_pe16k, "h3gtt": item_h3gtt}
