#!/usr/bin/env python3
"""Does a Studio diffusion process exit after its last line? (Windows ROCm exit hang investigation)

  exit_probe.py --backend <tree>/studio/backend --out-dir D --mode exit|os_exit|raise [--load 0|1] [--unload 0|1]

Loads OpenMOSS-Team/MOSS-Image-SFT through DiffusionBackend at Auto (public unsloth/* weights), renders once,
then exits the way --mode says. Before exiting it records: live threads (name, daemon, stack), the atexit callback
count, every descendant process (pid, exe, cmdline, create time). Markers in D/markers.txt show how far interpreter
shutdown got: 'pre_exit' (last Python line), 'atexit_first' (atexit began: every non-daemon thread joined),
'atexit_last' (all atexit callbacks ran). faulthandler dumps every Python stack to D/faulthandler.txt each 30 s
after pre_exit, so a shutdown stuck in Python shows where. Observes only."""
from __future__ import annotations

import argparse
import atexit
import faulthandler
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required = True)
    ap.add_argument("--out-dir", required = True)
    ap.add_argument("--mode", choices = ("exit", "os_exit", "raise", "terminate"), default = "exit")
    ap.add_argument("--load", type = int, default = 1)
    ap.add_argument("--unload", type = int, default = 0)
    ap.add_argument("--steps", type = int, default = 8)
    ap.add_argument("--size", type = int, default = 768)
    ap.add_argument("--renders", type = int, default = 1)
    ap.add_argument("--sync", type = int, default = 0)
    ap.add_argument("--pending", type = int, default = 0, help = "bf16 8192^2 matmuls left unsynchronized at exit")
    ap.add_argument("--exit-via", choices = ("os_exit", "studio_run", "studio_worker"), default = "os_exit")
    a = ap.parse_args()
    for k in [k for k in os.environ if "TOKEN" in k]:
        os.environ.pop(k, None)
    out = Path(a.out_dir)
    out.mkdir(parents = True, exist_ok = True)
    markers = open(out / "markers.txt", "a", encoding = "utf-8", buffering = 1)

    def mark(s: str) -> None:
        markers.write(f"{time.time():.3f} {s}\n")
        markers.flush()
        os.fsync(markers.fileno())

    atexit.register(mark, "atexit_last")  # registered first, runs last
    mark(f"start pid={os.getpid()} ppid={os.getppid()}")
    sys.path.insert(0, os.path.abspath(a.backend))
    rec: dict = {"args": vars(a), "pid": os.getpid(),
                 "env": {k: v for k, v in os.environ.items() if k.startswith(("UNSLOTH_", "TORCHINDUCTOR"))}}

    def save():
        (out / "record.json").write_text(json.dumps(rec, indent = 1, default = str), encoding = "utf-8")
    eng = None
    try:
        import torch

        rec["torch"], rec["hip"] = torch.__version__, torch.version.hip
        torch.zeros(1, device = "cuda").add_(1)
        torch.cuda.synchronize()
        from core.inference.diffusion import DiffusionBackend

        eng = DiffusionBackend()
        if a.load:
            t0 = time.perf_counter()
            eng.begin_load("OpenMOSS-Team/MOSS-Image-SFT")
            deadline = time.time() + 3600
            while True:
                p = eng.load_progress() or {}
                if p.get("phase") == "ready":
                    break
                if p.get("phase") == "error" or p.get("error"):
                    raise RuntimeError(f"load failed: {p.get('error')}")
                if time.time() > deadline:
                    raise TimeoutError(str(p))
                time.sleep(0.5)
            rec["load_s"] = round(time.perf_counter() - t0, 1)
            prompts = ["a red fox sitting in fresh snow at golden hour",
                       "a cluttered watchmaker's workbench under a desk lamp, brass gears, macro photo"]
            rec["renders"] = []
            for r in range(a.renders):
                t = time.perf_counter()
                try:
                    res = eng.generate(prompt = prompts[r % 2], seed = 20261201, width = a.size, height = a.size,
                                       steps = a.steps, guidance = 2.5)
                    torch.cuda.synchronize()
                    rec["renders"].append({"r": r, "ok": bool(res.get("images")), "s": round(time.perf_counter() - t, 1)})
                except Exception as exc:  # noqa: BLE001 - the stride assert of the hung runs is caught like theirs
                    rec["renders"].append({"r": r, "ok": False, "error": repr(exc)[:300]})
                print("RENDER", json.dumps(rec["renders"][-1]), flush = True)
            rec["render_ok"] = all(x["ok"] for x in rec["renders"])
            if a.unload:
                t = time.perf_counter()
                eng.unload()
                rec["unload_s"] = round(time.perf_counter() - t, 1)
    except BaseException as exc:  # noqa: BLE001
        rec["error"] = repr(exc)[:600]
        rec["tb"] = traceback.format_exc()[-3000:]

    # Snapshot of what could keep the process alive.
    frames = sys._current_frames()
    rec["threads"] = [{"name": t.name, "daemon": t.daemon, "alive": t.is_alive(), "ident": t.ident,
                       "target": repr(getattr(t, "_target", None))[:160],
                       "stack": "".join(traceback.format_stack(frames[t.ident])[-4:]) if t.ident in frames else None}
                      for t in threading.enumerate()]
    rec["non_daemon_threads"] = [t["name"] for t in rec["threads"]
                                 if not t["daemon"] and t["name"] != "MainThread"]
    try:
        rec["atexit_callbacks"] = atexit._ncallbacks()
    except Exception:  # noqa: BLE001
        pass
    try:
        import psutil

        kids = []
        for c in psutil.Process().children(recursive = True):
            try:
                kids.append({"pid": c.pid, "ppid": c.ppid(), "name": c.name(), "exe": c.exe(),
                             "cmdline": " ".join(c.cmdline())[:400], "create_time": c.create_time()})
            except Exception as exc:  # noqa: BLE001
                kids.append({"pid": c.pid, "error": repr(exc)})
        rec["children"] = kids
    except Exception as exc:  # noqa: BLE001
        rec["children_error"] = repr(exc)
    rec["pre_exit_time"] = time.time()
    save()
    print("SNAP", json.dumps({"non_daemon_threads": rec["non_daemon_threads"], "children": rec.get("children"),
                              "atexit_callbacks": rec.get("atexit_callbacks"), "error": rec.get("error")},
                             default = str)[:3000], flush = True)
    fh = open(out / "faulthandler.txt", "w", encoding = "utf-8")
    faulthandler.dump_traceback_later(30, repeat = True, file = fh)
    atexit.register(mark, "atexit_first")  # registered last, runs first
    mark("pre_exit")
    if a.sync:
        try:
            import torch

            torch.cuda.synchronize()
            mark("synced")
        except Exception as exc:  # noqa: BLE001
            mark(f"sync_failed {exc!r}"[:200])
    if a.pending:
        import torch

        x = torch.randn(8192, 8192, device = "cuda", dtype = torch.bfloat16)
        for _ in range(a.pending):
            y = x @ x  # noqa: F841 - queued work, never synchronized
        mark(f"pending_enqueued {a.pending}")
    import importlib.util as _ilu

    rec["gpu_exit_drain_present"] = _ilu.find_spec("utils.gpu_exit_drain") is not None
    mark(f"drain_module_present={rec['gpu_exit_drain_present']}")
    print("DONE", a.mode, a.exit_via, flush = True)
    if a.mode == "os_exit" and a.exit_via == "studio_run":
        import run

        run._exit_without_finalizing()
    if a.mode == "os_exit" and a.exit_via == "studio_worker":
        from core.inference import worker

        class _Q:
            def close(self):
                pass

            def join_thread(self):
                pass
        worker._exit_after_shutdown(_Q())
    if a.mode == "terminate" and sys.platform == "win32":
        import ctypes

        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        k32.TerminateProcess(k32.GetCurrentProcess(), 0)
    if a.mode == "os_exit":
        os._exit(0)
    if a.mode == "raise":
        raise RuntimeError("exit_probe: deliberate uncaught exception after the render")
    sys.exit(0)


if __name__ == "__main__":
    main()
