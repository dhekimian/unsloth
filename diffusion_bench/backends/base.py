"""The contract every backend implements. ``run_cell.py`` owns the timing protocol, so a backend only knows
how to load a model, render one prompt, and report what it engaged; it never times itself end to end.

A backend is constructed with the merged cell dict and its output directory, then:

    status = backend.load()            # dict: what actually engaged (quant, offload, attention, compile, ...)
    result = backend.render(row, steps) # Render: media plus optional per-render facts
    backend.status()                   # optional, re-read after the renders (a lever can disengage mid-run)
    backend.close()                    # always called; must free the device and kill any child process

``render`` must not return before the device work is finished (synchronise), so wall time is honest.

Per-step timing: a backend that can see progress calls ``self.mark_step(step, total)`` as each denoise step
completes (BlineUI's websocket ``progress`` events, Studio's generate-progress poll, the fake backend's loop) and
``self.mark_phase(name)`` at phase boundaries (``denoise_start``, ``denoise_end``); run_cell turns those into
step_s[], first_step_s and the TE / denoise / VAE split. Timestamps are time.time() (wall clock, comparable across
processes); a backend that cannot see steps leaves them empty and the record says so.

Concurrent clients (run_cell options.concurrency): ``handle = backend.submit(row, steps)`` then
``backend.wait(handle)`` from N client threads at once. A backend whose ``concurrent`` is True keeps every
per-request fact on the Handle (thread-local while it runs), never on ``self``; ``mark_step`` / ``mark_phase`` /
``request_facts`` called inside ``wait`` land on that request's handle. ``t_start`` is the server-side start of the
request when the stack exposes it (the queue wait is t_start - t_submit). A backend that cannot be driven
concurrently keeps ``concurrent = False`` and run_cell records the cell NOT_RUN instead of serialising it in the
harness. ``NotSupported`` raised from ``load`` (an engine that has no mapping for the model) is NOT_RUN as well.

Engagement: ``lever_evidence(name, expected)`` answers whether a lever the cell asked for engaged: True / False with
evidence, or None (no evidence, which run_cell treats as a silent fallback: VOID).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


class NotSupported(RuntimeError):
    """The stack has no path for this model / mode: the cell is NOT_RUN with this reason, never BROKEN."""


@dataclass
class Render:
    """One render. ``image`` for image cells (PIL / array / base64 / path), ``frames`` for video cells."""

    image: Any = None
    frames: Any = None
    fps: Optional[int] = None
    step_s: Optional[float] = None  # the backend's own per-step figure, when it reports one (BlineUI, sd.cpp)
    peak_alloc_gib: Optional[float] = None  # torch allocator peak for this render, in-process backends only
    extra: dict = field(default_factory = dict)
    deferred: Any = None  # a back-to-back render whose media the backend reads later (fetch_deferred)
    # options.request_batch = B: the images after the first of one B-image request, in the stack's order (``image``
    # stays image 0, the one rendered from the request's own seed)
    more: list = field(default_factory = list)


@dataclass
class Handle:
    """One in-flight request of the concurrent mode. Everything per request lives here, never on the backend."""

    row: dict
    steps: int
    t_submit: float = 0.0
    t_start: Optional[float] = None   # server-side start (dequeued / executing) when the stack exposes it
    t_done: Optional[float] = None
    state: dict = field(default_factory = dict)        # backend-private (prompt id, graph, client, ...)
    step_events: list = field(default_factory = list)  # (step, total, t)
    phase_events: dict = field(default_factory = dict)
    facts: dict = field(default_factory = dict)        # request facts (bline execution counts, server_s, ...)


class Backend:
    name = "base"
    #: in-process backends import torch in this process, so torch peak / host RSS are this model's own
    in_process = False
    #: submit() / wait() may be called from several client threads at once (options.concurrency)
    concurrent = False

    def __init__(self, cell: dict, out: Path):
        # absolute: work dirs under it are passed to stack servers that run with their own cwd
        self.cell, self.out = cell, Path(out).resolve()
        self.opts = dict(cell.get("options") or {})
        self.step_events: list = []   # (step, total, t) for the current render
        self.phase_events: dict = {}  # name -> t for the current render
        self.request_facts: dict = {}  # per-render facts for the v2 request (bline execution counts, ...)
        self.server_env: dict = {}    # extra env for a stack server this backend launches (budget, parity shim)
        self._tls = threading.local()  # the Handle a client thread is waiting on (concurrent mode)

    # ------------------------------------------------------------------------------------------ progress
    def begin_render(self) -> None:
        self.step_events, self.phase_events, self.request_facts = [], {}, {}

    def _handle(self) -> Optional[Handle]:
        return getattr(self._tls, "handle", None)

    def mark_step(self, step: int, total: Optional[int] = None, t: Optional[float] = None) -> None:
        h = self._handle()
        (h.step_events if h is not None else self.step_events).append((int(step), total,
                                                                         t if t is not None else time.time()))

    def mark_phase(self, name: str, t: Optional[float] = None) -> None:
        h = self._handle()
        (h.phase_events if h is not None else self.phase_events).setdefault(name, t if t is not None else time.time())

    def facts_target(self) -> dict:
        """Where this thread's request facts go: its Handle in concurrent mode, else self.request_facts."""
        h = self._handle()
        return h.facts if h is not None else self.request_facts

    # ------------------------------------------------------------------------------------------ concurrent mode
    #: server-log lines that mean a compile / autotune ran (a first-time batch shape) when seen inside a window
    COMPILE_RE = None

    def log_file(self) -> Optional[str]:
        """The launched server's log, when there is one (window evidence reads it between two byte offsets)."""
        return None

    def log_mark(self) -> Optional[int]:
        f = self.log_file()
        if not f:
            return None
        try:
            return Path(f).stat().st_size
        except OSError:
            return 0  # not written yet: everything it gets later is after this mark

    def log_between(self, a: Optional[int], b: Optional[int]) -> str:
        f = self.log_file()
        if not f or a is None:
            return ""
        try:
            with open(f, "rb") as fh:
                fh.seek(a)
                data = fh.read(None if b is None else max(0, b - a))
            return data.decode(errors = "replace")
        except OSError:
            return ""

    def window_facts(self, text: str, steps: int) -> dict:
        """What the server log says about a concurrent window: {"batch_max", "batch_source", "batch_lines",
        "compile_lines", "settings", "problems"}. Default: nothing known (None, never 1)."""
        out: dict = {"batch_max": None, "batch_source": None}
        if self.COMPILE_RE is not None and text:
            out["compile_lines"] = [ln.strip()[:240] for ln in text.splitlines() if self.COMPILE_RE.search(ln)][:8]
        return out

    def submit(self, row: dict, steps: int) -> Handle:
        """Send one request without waiting for it (a server queue takes it). Default: nothing is sent until
        wait() (a blocking HTTP request then IS the submit); t_submit is stamped here either way."""
        return Handle(row = row, steps = int(steps), t_submit = time.time())

    def wait(self, handle: Handle) -> Render:
        """Block until ``handle``'s request is done and return its media. Default: render() with this thread's
        handle active, so mark_step / facts land on it. Only valid for backends with ``concurrent = True`` (whose
        render() keeps per-request state off ``self``) or from a single client thread."""
        self._tls.handle = handle
        try:
            result = self.render(handle.row, handle.steps)
            self.sync()
        finally:
            self._tls.handle = None
        handle.t_done = time.time()
        return result

    def lever_evidence(self, name: str, expected) -> tuple:
        """(engaged: True | False | None, evidence str). Default: look the lever up in the last status()."""
        return lever_from_status(getattr(self, "last_status", None) or {}, name, expected)

    def resolved_settings(self) -> dict:
        """What this stack actually ran with (steps, cfg, sampler, scheduler, shift, size, frames), for parity."""
        return {}

    def precision(self) -> dict:
        """Component -> dtype as loaded (transformer, text_encoder, vae), for parity."""
        return {}

    # ------------------------------------------------------------------------------------------ lifecycle
    def load(self) -> dict:
        raise NotImplementedError

    def render(self, row: dict, steps: int) -> Render:
        raise NotImplementedError

    def status(self) -> dict:
        return {}

    def close(self) -> None:
        pass

    # ------------------------------------------------------------------------------------------ helpers
    def extra_pids(self) -> list:
        """Processes outside this one's tree whose VRAM belongs to the cell (e.g. an attached or re-parented
        Studio server). Children of this process are counted already."""
        return []

    def trees(self) -> dict:
        """Source trees to fingerprint (git revision) in the record."""
        return {}

    def sync(self) -> None:
        """Wait for queued device work; a no-op without torch."""
        import sys

        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.synchronize()
        elif _mps(torch):
            torch.mps.synchronize()

    #: where own_vram_mib() reads from (memory.vram_source in the record when the sampler used it)
    vram_source = "mps_driver"

    def own_vram_mib(self) -> Optional[float]:
        """This process's Metal memory (torch.mps.driver_allocated_memory: everything the MPS allocator holds from
        the driver) for an in-process backend on Apple Silicon, where NVML / SMI see nothing; None otherwise."""
        import sys

        torch = sys.modules.get("torch")
        if not self.in_process or not _mps(torch):
            return None
        try:
            return torch.mps.driver_allocated_memory() / 2**20
        except Exception:  # noqa: BLE001 - unknown, not 0.0
            return None

    def reset_peak(self) -> None:
        import sys

        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def peak_alloc_gib(self) -> Optional[float]:
        import sys

        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 2**30, 3)
        return None


def _mps(torch) -> bool:
    """torch is imported, has no CUDA and its MPS backend is up (Apple Silicon)."""
    try:
        return torch is not None and not torch.cuda.is_available() and torch.backends.mps.is_available() and \
            hasattr(torch, "mps")
    except Exception:  # noqa: BLE001
        return False


def _norm(v):
    if isinstance(v, str):
        return v.strip().lower().replace("torch.", "")
    return v


def lever_from_status(status: dict, name: str, expected) -> tuple:
    """Find ``name`` in a status dict (top level, under engaged / speed_optims / resolved) and compare it with
    ``expected`` (True = any truthy value; otherwise equality, case-insensitive for strings)."""
    if not isinstance(status, dict):
        return None, "no status"
    places = [("status", status)]
    for key in ("engaged", "speed_optims", "resolved", "facts"):
        sub = status.get(key)
        if isinstance(sub, dict):
            places.append((key, sub))
        elif isinstance(sub, (list, tuple)) and name in sub:
            return True, f"{key} lists {name}"
    for where, d in places:
        if name in d:
            val = d[name]
            if expected is True:
                ok = bool(val) and _norm(val) not in ("none", "off", "false", "disabled")
            else:
                ok = _norm(val) == _norm(expected)
            return ok, f"{where}.{name}={val!r}"
    return None, f"{name} not in status"


REGISTRY = {
    # name -> "module:Class", imported lazily so a backend's dependencies load only in its own venv
    "fake": "backends.fake:FakeBackend",
    "studio": "backends.studio_inproc:StudioBackend",
    "studio_http": "backends.studio_http:StudioHttpBackend",
    "diffusers": "backends.diffusers_ref:DiffusersBackend",
    "blineui": "backends.blineui:BlineUIBackend",
    "sdcpp": "backends.sdcpp:SdCppBackend",
    "vllm_omni": "backends.vllm_omni:VllmOmniBackend",
    "sglang_diffusion": "backends.sglang_diffusion:SglangDiffusionBackend",
}


def get_backend(name: str):
    import importlib

    if name not in REGISTRY:
        raise KeyError(f"unknown backend {name!r}; known: {sorted(REGISTRY)}")
    mod, _, cls = REGISTRY[name].partition(":")
    return getattr(importlib.import_module(mod), cls)
