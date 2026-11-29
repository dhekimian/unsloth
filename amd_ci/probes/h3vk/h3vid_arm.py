#!/usr/bin/env python3
"""O1 MiniMax-H3 video arm (observes only), one fresh process.

  1. route precheck, both H3 forms, the way routes/video.py runs it before a load (no weights): validate_load_request
     + assert_video_precision_available with memory_mode None (Auto), for the Diffusers repo unsloth/MiniMax-H3 (the
     Nov 25 refusal: FP8 unreadable without torchao, bf16 too big) and the GGUF repo with Studio's default pick.
  2. Studio VideoBackend Auto load (memory_mode None) of unsloth/MiniMax-H3-GGUF + Studio's default gguf_filename,
     load progress every 30 s, then ONE render at the smallest preset (864x480, 124 frames = the family minimum) with
     --steps (default 2, recorded; Studio's default is 20).
Records the route (engine, device, offload flags, fit note / refusal, sd-cli binary), the exact refusal or exception
text + traceback, load s, render s, sha256 of the MP4, peak RAM of the process tree (sd-cli included), and Studio's
routing log lines. No token is read or passed.

  h3vid_arm.py --root <head>/studio/backend --out DIR [--steps 2]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MemSampler, kill_tree_of_self, scrub_self, studio_default_gguf, torch_info, wjson  # noqa: E402

GGUF_REPO = "unsloth/MiniMax-H3-GGUF"
DIFFUSERS_REPO = "unsloth/MiniMax-H3"
PROMPT = "A red fox trots across a snowy meadow at dawn, breath steaming, the camera tracking low beside it."


def _plain(d) -> dict:
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, (str, int, float, bool, type(None))):
            out[k] = v
        elif isinstance(v, (list, tuple)):
            out[k] = [x if isinstance(x, (str, int, float, bool, type(None))) else str(x) for x in v][:60]
        else:
            out[k] = str(v)[:600]
    return out


def precheck(repo: str, gguf: str | None) -> dict:
    from core.inference.video import assert_video_precision_available, get_video_backend, resolve_video_model_kind
    r: dict = {"repo": repo, "gguf_filename": gguf}
    try:
        kind = resolve_video_model_kind(gguf, None)
        r["kind"] = kind
        fam = get_video_backend().validate_load_request(repo, gguf_filename = gguf, model_kind = kind)
        r["family"] = getattr(fam, "name", None)
        assert_video_precision_available(fam, model_kind = kind, memory_mode = None, checkpoint_filename = gguf,
                                         checkpoint_repo = repo)
        r["verdict"] = "admitted"
    except Exception as exc:  # noqa: BLE001
        r["verdict"] = "refused"
        r["error"] = f"{type(exc).__name__}: {exc}"[:3000]
        r["traceback"] = traceback.format_exc()[-2500:]
    return r


def state_route(eng) -> dict:
    st = getattr(eng, "_state", None)
    out: dict = {}
    if st is None:
        return out
    for k in ("engine", "device", "dtype", "model_kind", "memory_mode", "offload_policy", "gguf_variant"):
        if hasattr(st, k):
            out[k] = str(getattr(st, k))[:300]
    rt = getattr(st, "native", None) or getattr(st, "runtime", None) or getattr(st, "pipe", None)
    for name in ("offload_flags", "offloaded_flags", "offload_refusal", "selected_card", "env"):
        if rt is not None and hasattr(rt, name):
            out[f"runtime_{name}"] = str(getattr(rt, name))[:1200]
    eng_obj = getattr(rt, "engine", None)
    if eng_obj is not None:
        for name in ("binary", "_binary", "binary_path"):
            if hasattr(eng_obj, name):
                out["sd_cli"] = str(getattr(eng_obj, name))
    out["state_type"] = type(st).__name__
    out["runtime_type"] = type(rt).__name__ if rt is not None else None
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--width", type = int, default = 864)
    ap.add_argument("--height", type = int, default = 480)
    ap.add_argument("--frames", type = int, default = 124)
    ap.add_argument("--steps", type = int, default = 2)
    ap.add_argument("--load-deadline-s", type = float, default = 6000)
    ap.add_argument("--load-only", action = "store_true", help = "prefetch: load, record, unload (no render)")
    a = ap.parse_args()
    scrub_self()
    logging.basicConfig(level = logging.INFO, stream = sys.stdout,
                        format = "%(asctime)s %(levelname)s %(name)s: %(message)s")
    od = Path(a.out)
    od.mkdir(parents = True, exist_ok = True)
    recp = od / "record.json"
    rec: dict = {"arm": "h3vid", "repo": GGUF_REPO, "verdict": "running", "phase_log": [], "params": vars(a)}
    mem = MemSampler().start()

    def save():
        rec["mem"] = mem.snapshot()
        wjson(recp, rec)

    rec["torch"] = torch_info()
    root = str(Path(a.root).resolve())
    sys.path.insert(0, root)
    stage = "import"
    eng = None
    try:
        from core.inference import video as V
        rec["tree_ok"] = str(Path(V.__file__).resolve()).lower().startswith(root.lower())
        stage = "default_pick"
        pick = studio_default_gguf(GGUF_REPO)
        rec["default_pick"] = pick["pick"]
        stage = "precheck"
        rec["precheck"] = [precheck(DIFFUSERS_REPO, None), precheck(GGUF_REPO, pick["pick"])]
        save()
        load_kw = {"gguf_filename": pick["pick"], "local_files_only": False}
        rec["load_kwargs"] = load_kw
        eng = V.get_video_backend()
        stage = "load"
        t0 = time.perf_counter()
        eng.begin_load(GGUF_REPO, **load_kw)
        last_phase, last_log = object(), 0.0
        while True:
            p = eng.load_progress() or {}
            now = time.perf_counter() - t0
            if p.get("phase") != last_phase or time.time() - last_log >= 30:
                last_phase, last_log = p.get("phase"), time.time()
                row = {"t_s": round(now, 1), **_plain(p)}
                rec["phase_log"].append(row)
                print("LOAD_PHASE", json.dumps(row, default = str)[:500], flush = True)
                save()
            if p.get("phase") == "ready":
                break
            if p.get("phase") == "error" or p.get("error"):
                raise RuntimeError(f"load failed: {p.get('error')} (code {p.get('error_code')})")
            if now > a.load_deadline_s:
                raise TimeoutError(f"load still {p.get('phase')} after {now:.0f} s: {json.dumps(_plain(p))[:400]}")
            time.sleep(1.0)
        rec["load_s"] = round(time.perf_counter() - t0, 1)
        rec["status"] = _plain(eng.status())
        rec["route"] = state_route(eng)
        save()
        if a.load_only:
            rec["verdict"] = "loaded"
            raise SystemExit(0)
        stage = "render"
        t = time.perf_counter()
        out = eng.generate(prompt = PROMPT, width = a.width, height = a.height, num_frames = a.frames, steps = a.steps,
                           seed = 1234)
        rec["render_wall_s"] = round(time.perf_counter() - t, 2)
        mp4 = (out or {}).get("mp4_bytes") or b""
        if not mp4 and isinstance(out, dict) and out.get("path"):
            try:
                mp4 = Path(out["path"]).read_bytes()
            except OSError:
                pass
        if mp4:
            (od / "h3vid.mp4").write_bytes(mp4)
        rec["render"] = {"mp4_sha256": hashlib.sha256(mp4).hexdigest() if mp4 else None, "mp4_len": len(mp4),
                         "result": {k: v for k, v in _plain(out).items() if k != "mp4_bytes"}}
        if mp4:
            try:  # first decoded frame: a content hash independent of the MP4 container bytes
                import imageio.v3 as iio
                import numpy as np
                fr = np.asarray(iio.imread(od / "h3vid.mp4", index = 0))
                rec["render"]["frame0_sha256"] = hashlib.sha256(fr.tobytes()).hexdigest()
                rec["render"]["frame0_shape"] = list(fr.shape)
                rec["render"]["frame0_mean"] = round(float(fr.mean()), 3)
                rec["render"]["frame0_std"] = round(float(fr.std()), 3)
                iio.imwrite(od / "frame0.png", fr)
            except Exception as exc:  # noqa: BLE001
                rec["render"]["frame0_error"] = repr(exc)[:300]
        rec["route_after"] = state_route(eng)
        rec["status_after"] = _plain(eng.status())
        rec["verdict"] = "ok" if mp4 else "error"
        if not mp4:
            rec["error"] = "render returned no MP4 bytes"
    except SystemExit:
        pass
    except BaseException as exc:  # noqa: BLE001
        rec["verdict"] = "refused" if stage == "load" and isinstance(exc, RuntimeError) else "error"
        rec["stage"] = stage
        rec["error"] = f"{type(exc).__name__}: {exc}"[:3000]
        rec["traceback"] = traceback.format_exc()[-6000:]
        print(rec["traceback"], flush = True)
        if eng is not None:
            try:
                rec["status_at_error"] = _plain(eng.status())
            except Exception:  # noqa: BLE001
                pass
    try:
        if eng is not None and getattr(eng, "unload", None):
            eng.unload()
    except Exception as exc:  # noqa: BLE001
        rec["unload_error"] = repr(exc)[:300]
    rec["killed_children"] = kill_tree_of_self()
    mem.stop()
    save()
    print("ARM_DONE h3vid", rec["verdict"], flush = True)
    os._exit(0)


if __name__ == "__main__":
    main()
