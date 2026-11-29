"""Shared helpers for the O1 Windows arms (observe only): secret-free env, a process-tree memory sampler, the
default GGUF pick Studio's model picker makes, and killing every process an arm left behind."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

SECRET_HINTS = ("TOKEN", "SECRET", "PASSWORD", "API_KEY", "CREDENTIAL")


def child_env(extra: dict | None = None) -> dict:
    env = {k: v for k, v in os.environ.items() if not any(h in k.upper() for h in SECRET_HINTS)}
    env.update({"HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DOWNLOAD_TIMEOUT": "300", "HF_HUB_ETAG_TIMEOUT": "60",
                "UNSLOTH_DISABLE_AUTO_UPDATES": "1", "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"})
    env.pop("HF_ENDPOINT", None)
    env.update(extra or {})
    return env


def scrub_self() -> None:
    """Drop any secret from this process's own env before Studio is imported (it reads HF_TOKEN itself)."""
    for k in list(os.environ):
        if any(h in k.upper() for h in SECRET_HINTS):
            os.environ.pop(k, None)
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"


def wjson(path: Path, obj) -> None:
    path.parent.mkdir(parents = True, exist_ok = True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent = 1, default = str), encoding = "utf-8")
    os.replace(tmp, path)


class MemSampler:
    """Peak RSS of this process plus every descendant (sd-cli / sd-server included), min system available RAM."""

    def __init__(self, period: float = 1.0):
        self.peak_tree = 0
        self.peak_self = 0
        self.min_avail = None
        self.max_children = []
        self._stop = threading.Event()
        self._period = period
        self._t = threading.Thread(target = self._run, daemon = True)

    def start(self):
        self._t.start()
        return self

    def _run(self):
        try:
            import psutil
        except Exception:  # noqa: BLE001
            return
        me = psutil.Process()
        while not self._stop.is_set():
            try:
                rss = me.memory_info().rss
                kids = me.children(recursive = True)
                tot = rss
                names = []
                for k in kids:
                    try:
                        tot += k.memory_info().rss
                        names.append(k.name())
                    except Exception:  # noqa: BLE001
                        pass
                self.peak_self = max(self.peak_self, rss)
                if tot > self.peak_tree:
                    self.peak_tree = tot
                    self.max_children = sorted(set(names))
                av = psutil.virtual_memory().available
                self.min_avail = av if self.min_avail is None else min(self.min_avail, av)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(self._period)

    def snapshot(self) -> dict:
        g = 2 ** 30
        return {"peak_tree_rss_gib": round(self.peak_tree / g, 2), "peak_self_rss_gib": round(self.peak_self / g, 2),
                "min_sys_avail_gib": round((self.min_avail or 0) / g, 2), "children_at_peak": self.max_children}

    def stop(self):
        self._stop.set()


def studio_default_gguf(repo: str) -> dict:
    """The file Studio's picker defaults to (gguf_variants._default_variant_key: pick_best_gguf over
    default_gguf_scope), computed with the head tree's own functions from the public listing (token=False)."""
    from types import SimpleNamespace

    from huggingface_hub import HfApi

    from hub.utils.gguf import default_gguf_scope, extract_quant_label, pick_best_gguf

    files = [s.rfilename for s in HfApi().model_info(repo, files_metadata = False, token = False).siblings
             if s.rfilename.lower().endswith(".gguf")]
    vs = [SimpleNamespace(filename = f, quant = extract_quant_label(f)) for f in files]
    scope = [v.filename for v in default_gguf_scope(vs, repo, key = lambda v: v.quant)]
    return {"files": files, "scope": scope, "pick": pick_best_gguf(scope)}


def kill_tree_of_self() -> list:
    """Kill every descendant of this process (an idle sd-server outlives its Python parent on Windows)."""
    out = []
    try:
        import psutil
        for k in psutil.Process().children(recursive = True):
            try:
                out.append(f"{k.pid}:{k.name()}")
                k.kill()
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass
    return out


def kill_under(roots: list) -> list:
    """Kill any process whose executable lives under one of ``roots`` (job dirs), except this one."""
    out = []
    try:
        import psutil
        roots = [str(Path(r).resolve()).lower() for r in roots if r and len(str(r)) > 3]
        for p in psutil.process_iter(["pid", "exe", "name"]):
            try:
                exe = (p.info.get("exe") or "").lower()
                if p.pid == os.getpid() or not exe or "python" in Path(exe).name:
                    continue
                if any(exe.startswith(r) for r in roots):
                    out.append(f"{p.pid}:{p.info.get('name')}")
                    p.kill()
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass
    return out


def torch_info() -> dict:
    out: dict = {"platform": sys.platform}
    try:
        import torch
        out.update(torch = torch.__version__, hip = getattr(torch.version, "hip", None),
                   cuda_avail = bool(torch.cuda.is_available()))
        if out["cuda_avail"]:
            p = torch.cuda.get_device_properties(0)
            out.update(gpu = torch.cuda.get_device_name(0), arch = getattr(p, "gcnArchName", None),
                       total_gib = round(p.total_memory / 2 ** 30, 2))
    except Exception as exc:  # noqa: BLE001
        out["torch_error"] = repr(exc)[:500]
    return out
