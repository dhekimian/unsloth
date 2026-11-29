#!/usr/bin/env python3
"""Probe H3VK: which stable-diffusion.cpp build Studio's Auto load of unsloth/MiniMax-H3-GGUF installs on gfx1151
Windows (ROCm torch), and whether it renders 864x480x124 at --vid-steps (observes only; criteria/h3vk.py judges).

Both states, same job, same Studio venv (installed from the head tree), same HF cache. Per state, children in order:
  smoke     (10 min)   torch / ROCm reading, Studio imports, device target, the sd.cpp accelerator the image path asks
  prefetch  (90 min)   base state only: an Auto load with no render, so the 33 GB GGUF download is not billed to a state
  h3vid     (150 min)  VideoBackend Auto load + one render, after the managed sd.cpp tree is wiped so the state
                       installs its own pick
After each child the managed install record (.unsloth-sd-cpp-install.json: repo, tag, asset, accelerator) is read, and
every process left under the job root is killed. No token is read or passed (child envs drop every *TOKEN* / *SECRET*
/ *API_KEY*; HF_HUB_DISABLE_IMPLICIT_TOKEN=1), public unsloth/* repos only.

  python h3vk_probe.py --state base|head --checkout <tree> --out obs.json [--vid-steps 2]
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

HERE = Path(__file__).resolve().parent / "h3vk"
sys.path.insert(0, str(HERE))
from common import child_env, kill_under  # noqa: E402

TIMEOUTS = {"smoke": 600, "prefetch": 90 * 60, "h3vid": int(os.environ.get("H3VK_VID_TIMEOUT_MIN", "170")) * 60}
LOG_KEYS = ("lacks the MiniMax-H3", "falling back to", "sd-cli: source", "downloading sd-", "verified sd-",
            "installed sd-cli", "h3_mirror_vulkan", "windows_rocm_skipped", "accelerator_fallback",
            "recorded_fallback", "unrunnable_build", "h3_native", "memory_fit", "Vulkan", "ROCm0", "vulkan",
            "device lost", "ErrorDeviceLost", "DEVICE_LOST", "out of memory", "OutOfDeviceMemory", "OutOfHostMemory",
            "failed to allocate", "hipError", "exit code", "returncode", "H3NativeMemoryRefusal", "WARNING", "ERROR", "Traceback")


def _kill_tree(pid: int) -> list:
    out = []
    try:
        import psutil
        p = psutil.Process(pid)
        for k in p.children(recursive = True) + [p]:
            try:
                out.append(f"{k.pid}:{k.name()}")
                k.kill()
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass
    return out


def sd_root() -> Path | None:
    home = (os.environ.get("UNSLOTH_STUDIO_HOME") or "").strip()
    if len(home) < 4:
        return None
    return Path(home).resolve() / "stable-diffusion.cpp"


def install_record() -> dict | None:
    root = sd_root()
    p = root / ".unsloth-sd-cpp-install.json" if root else None
    if not p or not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding = "utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {"unreadable": repr(exc)}


def wipe_sd_tree() -> str:
    root = sd_root()
    if root is None or root.name != "stable-diffusion.cpp":
        return "no managed root"
    if not root.exists():
        return f"absent {root}"
    shutil.rmtree(root, ignore_errors = True)
    return f"wiped {root} (exists after: {root.exists()})"


def run_child(name: str, args: list, rec_path: Path, log: Path, env: dict, timeout: int) -> dict:
    t = time.time()
    res: dict = {"name": name}
    with open(log, "w", encoding = "utf-8", errors = "replace") as fh:
        fh.write(f"=== {name}: {' '.join(map(str, args))}\n")
        fh.flush()
        p = subprocess.Popen([sys.executable, "-u", *map(str, args)], stdout = fh, stderr = subprocess.STDOUT, env = env)
        try:
            res["rc"] = p.wait(timeout = timeout)
        except subprocess.TimeoutExpired:
            res["rc"] = "timeout"
            res["killed_on_timeout"] = _kill_tree(p.pid)
            try:
                p.wait(timeout = 60)
            except Exception:  # noqa: BLE001
                pass
    res["wall_s"] = round(time.time() - t, 1)
    res["timeout_s"] = timeout
    res["record"] = None
    if rec_path.is_file():
        try:
            res["record"] = json.loads(rec_path.read_text(encoding = "utf-8"))
        except Exception as exc:  # noqa: BLE001
            res["record_error"] = repr(exc)
    try:
        lines = log.read_text(encoding = "utf-8", errors = "replace").splitlines()
        res["log_tail"] = lines[-60:]
        res["log_hits"] = [ln[:400] for ln in lines if any(k in ln for k in LOG_KEYS)][-150:]
        res["lacks_h3_fixes_warning"] = any(ln.startswith("warning: ") and "lacks the MiniMax-H3 fixes" in ln
                                            for ln in lines)
        res["install_lines"] = [ln[:400] for ln in lines if ln.startswith(
            ("falling back to", "warning: ", "sd-cli: source", "downloading sd-", "verified sd-", "installed sd-"))]
    except OSError:
        pass
    res["install_record"] = install_record()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--vid-steps", type = int, default = 2)
    ap.add_argument("--vid-width", type = int, default = 864)
    ap.add_argument("--vid-height", type = int, default = 480)
    ap.add_argument("--vid-frames", type = int, default = 124)
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents = True, exist_ok = True)
    obs: dict = {"state": a.state, "args": {"vid_steps": a.vid_steps, "width": a.vid_width, "height": a.vid_height,
                                             "frames": a.vid_frames}}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    tree = Path(a.checkout).resolve()
    backend = tree / "studio" / "backend"
    job_root = out.resolve().parents[2]  # $AMD_CI_WORK
    work = out.parent / f"h3vk_{a.state}"
    work.mkdir(parents = True, exist_ok = True)
    hf_home = job_root / "h3vk_hf_home"  # shared by both states: one download
    hf_home.mkdir(parents = True, exist_ok = True)
    env = child_env({"HF_HOME": str(hf_home), "HF_XET_HIGH_PERFORMANCE": "1",
                     "TORCHINDUCTOR_CACHE_DIR": str(job_root / "h3vk_inductor")})
    for k in ("UNSLOTH_SD_CPP_TAG", "UNSLOTH_SD_CPP_REPO", "UNSLOTH_SD_CPP_WINDOWS_ROCM", "SD_CLI_PATH",
              "UNSLOTH_SD_CPP_PATH", "UNSLOTH_DIFFUSION_SD_CPP_VULKAN_FALLBACK"):
        env.pop(k, None)
    obs["env"] = {"runner": os.environ.get("RUNNER_NAME") or os.environ.get("COMPUTERNAME"), "platform": sys.platform,
                  "python": sys.version.split()[0], "studio_home": os.environ.get("UNSLOTH_STUDIO_HOME"),
                  "backend_exists": backend.is_dir(), "checkout": str(tree)}
    roots = [str(job_root), os.environ.get("UNSLOTH_STUDIO_HOME") or ""]
    save()
    items = ["smoke"] + (["prefetch"] if a.state == "base" else []) + ["h3vid"]
    obs["items"] = items
    for item in items:
        od = work / item
        od.mkdir(parents = True, exist_ok = True)
        if item == "smoke":
            args = [HERE / "smoke.py", "--root", backend, "--out", od / "record.json"]
        elif item == "prefetch":
            args = [HERE / "h3vid_arm.py", "--root", backend, "--out", od, "--load-only"]
        else:
            obs["wipe_before_h3vid"] = wipe_sd_tree()
            args = [HERE / "h3vid_arm.py", "--root", backend, "--out", od, "--steps", a.vid_steps, "--width", a.vid_width,
                    "--height", a.vid_height, "--frames", a.vid_frames]
        print(f"[h3vk] {a.state} {time.strftime('%H:%M:%S')} start {item}", flush = True)
        res = run_child(item, args, od / "record.json", od / f"{item}.log", env, TIMEOUTS[item])
        res["leftovers_killed"] = kill_under(roots)
        obs[item] = res
        rec = res.get("record") or {}
        print(f"[h3vk] {a.state} {item} rc={res['rc']} wall={res['wall_s']} verdict={rec.get('verdict')} "
              f"record={res.get('install_record')} err={str(rec.get('error'))[:200]}", flush = True)
        save()
        if item == "smoke" and rec.get("verdict") != "ok":
            obs["stopped"] = "smoke failed: Studio did not import; heavy children not run"
            save()
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
