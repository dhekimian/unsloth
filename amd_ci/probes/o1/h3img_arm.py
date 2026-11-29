#!/usr/bin/env python3
"""O1 MiniMax-H3-Image arm (observes only), one fresh process: Studio DiffusionBackend Auto load (memory_mode None,
gguf_filename = the file Studio's picker defaults to) of unsloth/MiniMax-H3-Image-GGUF, then one render. Records the
default pick, load progress every 30 s (so a stall is visible), load s, the resolved status (engine, device, flags),
the exact error + traceback on a refusal or crash, render wall s, sha256 of the PNG, peak RAM of the process tree,
and Studio's own log lines about routing. No token is read or passed.

  h3img_arm.py --root <head>/studio/backend --out DIR [--width 512 --height 512 --steps 4]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MemSampler, kill_tree_of_self, scrub_self, studio_default_gguf, torch_info, wjson  # noqa: E402

REPO = "unsloth/MiniMax-H3-Image-GGUF"
PROMPT = "a red fox sitting in fresh snow at golden hour, detailed fur, shallow depth of field"
SEED = 20261128


def _plain(d) -> dict:
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, (str, int, float, bool, type(None))):
            out[k] = v
        elif isinstance(v, (list, tuple)):
            out[k] = [x if isinstance(x, (str, int, float, bool, type(None))) else str(x) for x in v][:40]
        else:
            out[k] = str(v)[:400]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--width", type = int, default = 512)
    ap.add_argument("--height", type = int, default = 512)
    ap.add_argument("--steps", type = int, default = 4)
    ap.add_argument("--load-deadline-s", type = float, default = 4800)
    a = ap.parse_args()
    scrub_self()
    logging.basicConfig(level = logging.INFO, stream = sys.stdout,
                        format = "%(asctime)s %(levelname)s %(name)s: %(message)s")
    od = Path(a.out)
    od.mkdir(parents = True, exist_ok = True)
    recp = od / "record.json"
    rec: dict = {"arm": "h3img", "repo": REPO, "verdict": "running", "phase_log": [], "params": vars(a)}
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
        from core.inference.diffusion import DiffusionBackend
        import core.inference.diffusion as D
        rec["tree_ok"] = str(Path(D.__file__).resolve()).lower().startswith(root.lower())
        stage = "default_pick"
        pick = studio_default_gguf(REPO)
        rec["default_pick"] = pick["pick"]
        save()
        load_kw = {"gguf_filename": pick["pick"]}
        rec["load_kwargs"] = load_kw
        eng = DiffusionBackend()
        stage = "load"
        t0 = time.perf_counter()
        eng.begin_load(REPO, **load_kw)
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
        save()
        stage = "render"
        t = time.perf_counter()
        # What the /images route fills in when a request omits steps / guidance (routes/inference.py
        # _image_generation_defaults): the status's diffusers recipe, else the family table. Run 46227761105 called
        # generate() without guidance (the backend's own default is 0.0) and H3-Image refused it: harness, not Studio.
        from core.inference.diffusion_content import content_variant_hint
        from core.inference.diffusion_families import default_generation_params
        st_ = eng.status() or {}
        gd = st_.get("generation_defaults")
        if isinstance(gd, dict) and gd.get("steps"):
            d_steps, d_guid = int(gd["steps"]), float(gd["guidance"])
        else:
            d_steps, d_guid = default_generation_params(
                st_.get("gguf_filename"), content_variant_hint(st_.get("repo_id"), st_.get("gguf_filename")),
                st_.get("repo_id"), st_.get("base_repo"))
        rec["route_defaults"] = {"steps": d_steps, "guidance": d_guid, "steps_used": a.steps or d_steps}
        save()
        res = eng.generate(prompt = PROMPT, seed = SEED, width = a.width, height = a.height,
                           steps = a.steps or int(d_steps), guidance = float(d_guid))
        rec["render_wall_s"] = round(time.perf_counter() - t, 2)
        img = res["images"][0].convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format = "PNG")
        png = buf.getvalue()
        (od / "h3img.png").write_bytes(png)
        import numpy as np
        arr = np.asarray(img, dtype = np.uint8)
        rec["render"] = {"png_sha256": hashlib.sha256(png).hexdigest(), "pixels_sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
                         "shape": list(arr.shape), "pix_mean": float(arr.mean()), "pix_std": float(arr.std()),
                         "result_keys": sorted(k for k in res if k != "images") if isinstance(res, dict) else None,
                         "steps_reported": res.get("steps") if isinstance(res, dict) else None}
        rec["status_after"] = _plain(eng.status())
        rec["verdict"] = "ok"
    except BaseException as exc:  # noqa: BLE001
        rec["verdict"] = "refused" if stage == "load" and isinstance(exc, RuntimeError) else "error"
        rec["stage"] = stage
        rec["error"] = f"{type(exc).__name__}: {exc}"[:3000]
        rec["traceback"] = traceback.format_exc()[-6000:]
        print(rec["traceback"], flush = True)
    try:
        if eng is not None and getattr(eng, "unload", None):
            eng.unload()
    except Exception as exc:  # noqa: BLE001
        rec["unload_error"] = repr(exc)[:300]
    rec["killed_children"] = kill_tree_of_self()
    mem.stop()
    save()
    print("ARM_DONE h3img", rec["verdict"], flush = True)
    os._exit(0)


if __name__ == "__main__":
    main()
