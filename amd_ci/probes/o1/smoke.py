#!/usr/bin/env python3
"""O1 smoke (observes only): torch / ROCm reading, Studio imports, the diffusion device target Studio resolves and
the sd.cpp accelerator it would install for it, plus Studio's default GGUF pick for both repos.

  smoke.py --root <head>/studio/backend --out smoke.json
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import scrub_self, studio_default_gguf, torch_info, wjson  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required = True)
    ap.add_argument("--out", required = True)
    a = ap.parse_args()
    scrub_self()
    out = Path(a.out)
    rec: dict = {"verdict": "running", "t0": time.time()}
    rec["torch"] = torch_info()
    wjson(out, rec)
    root = str(Path(a.root).resolve())
    sys.path.insert(0, root)
    steps = {}
    try:
        t = time.time()
        from core.inference import diffusion as D  # noqa: F401
        from core.inference import video as V
        steps["imports_s"] = round(time.time() - t, 1)
        rec["video_module"] = V.__file__
        rec["tree_ok"] = str(Path(V.__file__).resolve()).lower().startswith(root.lower())
        try:
            from utils.hardware import hardware as hw
            rec["hw_detect"] = str(hw.detect_hardware())[:200]
            rec["hw"] = {k: str(getattr(hw, k, None))[:200] for k in ("DEVICE", "IS_ROCM")}
        except Exception as exc:  # noqa: BLE001
            rec["hw_error"] = repr(exc)[:400]
        try:
            from core.inference.diffusion_device import resolve_diffusion_device_target
            from core.inference.diffusion_engine_router import _install_accelerator_for
            tgt = resolve_diffusion_device_target()
            rec["device_target"] = {k: str(getattr(tgt, k, None)) for k in ("device", "backend", "vendor", "ordinal", "dtype")}
            rec["sd_cpp_install_accelerator"] = _install_accelerator_for(tgt.backend)
        except Exception as exc:  # noqa: BLE001
            rec["device_target_error"] = traceback.format_exc()[-1500:]
        for repo in ("unsloth/MiniMax-H3-Image-GGUF", "unsloth/MiniMax-H3-GGUF"):
            try:
                rec.setdefault("default_gguf", {})[repo] = studio_default_gguf(repo)
            except Exception as exc:  # noqa: BLE001
                rec.setdefault("default_gguf", {})[repo] = {"error": repr(exc)[:500]}
        rec["verdict"] = "ok"
    except Exception:  # noqa: BLE001
        rec["verdict"] = "error"
        rec["traceback"] = traceback.format_exc()[-4000:]
    rec["steps"] = steps
    wjson(out, rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
