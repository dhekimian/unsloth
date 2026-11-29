#!/usr/bin/env python3
"""Probe O1: MiniMax-H3-Image and MiniMax-H3 video through Studio's own Auto load on gfx1151 Windows (observes only;
criteria/o1_measure.py gates that each child ran and recorded a render, a refusal or an exception).

Head state only (head = main tip of a --merged job). Children, each a fresh process with its own timeout, in order:
  smoke  (10 min)   torch / ROCm reading, Studio imports, device target, sd.cpp accelerator, Studio's default GGUFs
  h3img  (90 min)   o1/h3img_arm.py: DiffusionBackend Auto load of unsloth/MiniMax-H3-Image-GGUF + one render
  h3vid  (150 min)  o1/h3vid_arm.py: route precheck of both H3 forms, VideoBackend Auto load of
                    unsloth/MiniMax-H3-GGUF + one smallest render (864x480x124, --vid-steps)
A failed smoke (no Studio import) stops before the heavy children. After every child, every process left under the
job root (an idle sd-server) is killed and named. No token is read or passed: child envs drop every *TOKEN* /
*SECRET* / *API_KEY* variable, HF_HUB_DISABLE_IMPLICIT_TOKEN=1, public unsloth/* repos only.

  python o1_probe.py --state head --checkout <tree> --out obs.json [--items smoke,h3img,h3vid]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent / "o1"
sys.path.insert(0, str(HERE))
from common import child_env, kill_under  # noqa: E402

TIMEOUTS = {"smoke": 600, "h3img": 90 * 60, "h3vid": 150 * 60}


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
    if rec_path.is_file():
        try:
            res["record"] = json.loads(rec_path.read_text(encoding = "utf-8"))
        except Exception as exc:  # noqa: BLE001
            res["record_error"] = repr(exc)
    else:
        res["record"] = None
    try:
        lines = log.read_text(encoding = "utf-8", errors = "replace").splitlines()
        res["log_tail"] = lines[-60:]
        keys = ("h3_native", "memory_fit", "sd_cpp", "accelerator", "refus", "route", "offload", "torchao", "fp8",
                "Vulkan", "ROCm", "WARNING", "ERROR", "Traceback")
        res["log_hits"] = [ln[:400] for ln in lines if any(k in ln for k in keys)][-120:]
    except OSError:
        pass
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--items", default = "smoke,h3img,h3vid")
    ap.add_argument("--img-size", type = int, default = 512)
    ap.add_argument("--img-steps", type = int, default = 4)
    ap.add_argument("--vid-steps", type = int, default = 2)
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents = True, exist_ok = True)
    obs: dict = {"state": a.state, "args": {"items": a.items, "img_size": a.img_size, "img_steps": a.img_steps,
                                            "vid_steps": a.vid_steps}}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    if a.state != "head":
        obs["skipped"] = "measured on the head state only (head = main tip; nothing is compared between states)"
        save()
        return 0
    head = Path(a.checkout).resolve()
    backend = head / "studio" / "backend"
    job_root = out.resolve().parents[2]  # $AMD_CI_WORK; out/ (uploaded) stays small
    work = out.parent / "o1work"
    work.mkdir(parents = True, exist_ok = True)
    hf_home = job_root / "o1_hf_home"
    hf_home.mkdir(parents = True, exist_ok = True)
    env = child_env({"HF_HOME": str(hf_home), "HF_XET_HIGH_PERFORMANCE": "1",
                     "TORCHINDUCTOR_CACHE_DIR": str(job_root / "o1_inductor")})
    obs["env"] = {"runner": os.environ.get("RUNNER_NAME") or os.environ.get("COMPUTERNAME"), "platform": sys.platform,
                  "python": sys.version.split()[0], "studio_home": os.environ.get("UNSLOTH_STUDIO_HOME"),
                  "backend_exists": backend.is_dir()}
    roots = [str(job_root), os.environ.get("UNSLOTH_STUDIO_HOME") or ""]
    save()
    for item in [x for x in a.items.split(",") if x]:
        od = work / item
        od.mkdir(parents = True, exist_ok = True)
        if item == "smoke":
            args = [HERE / "smoke.py", "--root", backend, "--out", od / "record.json"]
        elif item == "h3img":
            args = [HERE / "h3img_arm.py", "--root", backend, "--out", od, "--width", a.img_size, "--height",
                    a.img_size, "--steps", a.img_steps]
        elif item == "h3vid":
            args = [HERE / "h3vid_arm.py", "--root", backend, "--out", od, "--steps", a.vid_steps]
        else:
            obs[item] = {"error": "unknown item"}
            save()
            continue
        print(f"[o1] {time.strftime('%H:%M:%S')} start {item}", flush = True)
        res = run_child(item, args, od / "record.json", od / f"{item}.log", env, TIMEOUTS[item])
        res["leftovers_killed"] = kill_under(roots)
        obs[item] = res
        rec = res.get("record") or {}
        print(f"[o1] {item} rc={res['rc']} wall={res['wall_s']} verdict={rec.get('verdict')} "
              f"err={str(rec.get('error'))[:200]}", flush = True)
        save()
        if item == "smoke" and rec.get("verdict") != "ok":
            obs["stopped"] = "smoke failed: Studio did not import; heavy children not run"
            save()
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
