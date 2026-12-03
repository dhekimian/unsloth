"""A backend with no model: deterministic noise images / clips from the seed, with an optional per-cell
perturbation. Exercises the whole driver, matrix, parity gate, scorer and reporter without a GPU (selftest.py).

Options (all optional):
  noise            gaussian perturbation added to the image (a "different quality" arm)
  step_delay_s     per denoise step (0.001); te_delay_s / vae_delay_s around it (0)
  fail_on_load     raise in load()
  exit_on_load     os._exit(3) in load(): the process dies before any record (a killed / OOM'd cell)
  emulate          "blineui" adds BlineUI-style per-request execution facts; with cache_hit true the timed requests
                   report 0 executed nodes and a cached sampler (the protocol bug the gate must catch)
  sigma_shift      perturb the dumped sigma schedule by this much (parity negative control)
  steps_offset     run this many more steps than asked (a "changed step count" negative control)
  cfg_batched      cond + uncond in one call (default true); denoiser items are counted either way
  noise_device     "cpu" (default) | "cuda": where the initial noise is said to be drawn
  dtype            component precision reported for parity ("bf16")
  downscale        render at size / k (default 1; > 1 is a canvas mismatch the parity gate must catch)
  engaged          {lever: value} reported in status()["engaged"] (levers not listed have no evidence)
  no_exec_facts    with emulate "blineui": attach no execution facts (progress feed down; the gate must flag it)
  report_precision {component: token} reported by precision() instead of dtype (a silent-fallback control)
  fake_server      {"batch_max": 1, "service_s": 0.05, "batch_scale": 0.25, "batch_delay_s": 0.0}: renders go through
                   an emulated serving queue (one GPU: a batch of b takes service_s * (1 + (b - 1) * batch_scale)), so
                   the concurrent mode's throughput / latency / queue-wait math has a known answer (selftest)
  cache_bust       "none" with emulate "blineui": a repeated (prompt, seed) is served from cache (the concurrent
                   scheduler's unique-request rule is what keeps it from happening)
"""

from __future__ import annotations

import hashlib
import queue
import threading
import time

from .base import Backend, Render


class FakeServer:
    """One emulated GPU with a request queue and optional batching (the engines' "on" arm, Studio's coalescing)."""

    def __init__(self, batch_max: int = 1, service_s: float = 0.05, batch_scale: float = 0.25,
                 batch_delay_s: float = 0.0):
        self.batch_max, self.service_s = max(1, int(batch_max)), float(service_s)
        self.batch_scale, self.batch_delay_s = float(batch_scale), float(batch_delay_s)
        self.q: queue.Queue = queue.Queue()
        self.batches: list = []
        self.alive = True
        threading.Thread(target = self._loop, name = "fake-server", daemon = True).start()

    def _loop(self) -> None:
        while self.alive:
            try:
                first = self.q.get(timeout = 0.05)
            except queue.Empty:
                continue
            batch = [first]
            if self.batch_delay_s:
                time.sleep(self.batch_delay_s)
            while len(batch) < self.batch_max:
                try:
                    batch.append(self.q.get_nowait())
                except queue.Empty:
                    break
            t0 = time.time()
            time.sleep(self.service_s * (1 + (len(batch) - 1) * self.batch_scale))
            t1 = time.time()
            self.batches.append(len(batch))
            for slot in batch:
                slot["t_start"], slot["t_end"] = t0, t1
                slot["batch"] = len(batch)
                slot["done"].set()

    def run(self) -> dict:
        slot = {"done": threading.Event()}
        self.q.put(slot)
        slot["done"].wait()
        return slot

    def stop(self) -> None:
        self.alive = False


class FakeBackend(Backend):
    name = "fake"
    concurrent = True  # per-request state on the handle; the counter under a lock
    import re as _re
    COMPILE_RE = _re.compile(r"AUTOTUNE|recompil")

    def log_file(self):
        """options.log_per_render: lines appended to a fake server log on every render after the first
        options.log_after renders (a compile inside the window: selftest)."""
        return str(self.out / "_fake_server.log") if self.opts.get("log_per_render") else None

    def load(self) -> dict:
        self.noise = float(self.opts.get("noise", 0.0))
        self.delay = float(self.opts.get("step_delay_s", 0.001))
        if self.opts.get("fail_on_load"):
            raise RuntimeError("fake backend asked to fail on load")
        if self.opts.get("exit_on_load"):
            import os

            os._exit(3)
        # studio_status: a Studio status to emulate (speed_mode, speed_optims, attention_backend, ...): selftests
        # transformer_quant as Studio reports it: the quantized DiT scheme that ran (None = a dense DiT)
        tw = str(self.precision().get("transformer") or "")
        tq = self.opts.get("transformer_quant") or (tw.split("_")[0] if tw.startswith(("int8", "fp8", "nvfp4")) else None)
        self.last_status = {"backend": "fake", "noise": self.noise, "engaged": dict(self.opts.get("engaged") or {}),
                            "transformer_quant": tq, **dict(self.opts.get("studio_status") or {})}
        self._evidence: dict = {}
        self.renders = 0
        self._lock = threading.Lock()
        self._seen: set = set()
        fs = self.opts.get("fake_server")
        self.server = FakeServer(**fs) if isinstance(fs, dict) else None
        if self.server is not None:
            self.last_status["batching"] = {"max_batch": self.server.batch_max}
        return dict(self.last_status)

    def close(self) -> None:
        if getattr(self, "server", None) is not None:
            self.server.stop()

    def status(self) -> dict:
        return dict(self.last_status)

    def lever_lines(self) -> list:
        """log_lines: Studio engagement log lines to emulate (the lever fingerprint's log census): selftests."""
        return [str(x) for x in self.opts.get("log_lines") or []]

    def _steps(self, steps: int) -> int:
        return int(steps) + int(self.opts.get("steps_offset") or 0)

    def render(self, row: dict, steps: int) -> Render:
        import numpy as np

        with self._lock:
            self.renders += 1
            k = self.renders
            key = (row.get("prompt"), row.get("seed"))
            dup = key in self._seen
            self._seen.add(key)
        o, c = self.opts, self.cell
        n = self._steps(steps)
        if o.get("log_per_render") and k > int(o.get("log_after") or 0):
            with open(self.log_file(), "a") as f:
                f.write("".join(f"{ln}\n" for ln in o["log_per_render"]))
        if o.get("reject_every") and k % int(o["reject_every"]) == 0:
            raise RuntimeError("POST /v1/images/generations -> HTTP 409: gpu_busy (another account is generating)")
        time.sleep(float(o.get("te_delay_s") or 0))
        if self.server is not None:
            slot = self.server.run()
            h = self._handle()
            if h is not None:
                h.t_start = slot["t_start"]
                h.facts["fake_batch"] = slot["batch"]
            self.mark_phase("denoise_start", slot["t_start"])
            for i in range(1, n + 1):
                self.mark_step(i, n, slot["t_start"] + (slot["t_end"] - slot["t_start"]) * i / n)
            self.mark_phase("denoise_end", slot["t_end"])
        else:
            self.mark_phase("denoise_start")
            for i in range(1, n + 1):
                time.sleep(self.delay)
                self.mark_step(i, n)
            self.mark_phase("denoise_end")
        time.sleep(float(o.get("vae_delay_s") or 0))
        cfg = float(o.get("cfg", c.get("guidance") or 1.0))
        batched = bool(o.get("cfg_batched", True))
        per = 2 if cfg > 1 else 1
        shift = float(o.get("sigma_shift") or 0.0)
        sig = [round(1.0 - i / n + (shift if 0 < i < n else 0.0), 7) for i in range(n + 1)]
        self._evidence = {"sigmas": sig, "denoiser_calls": n * (1 if batched else per), "denoiser_items": n * per,
                          "cfg_batched": batched,
                          "noise": {"device": o.get("noise_device", "cpu"), "dtype": "float32",
                                    "sha": hashlib.sha256(str(row["seed"]).encode()).hexdigest()[:16]}}
        if o.get("emulate") == "blineui" and not o.get("no_exec_facts"):
            hit = (bool(o.get("cache_hit")) and k > 1) or (dup and o.get("cache_bust") == "none")
            self.facts_target()["bline"] = {"executed_nodes": 0 if hit else 7, "cached_nodes": ["sampler"] if hit
                                           else [], "sampler_cached": hit}
        rng = np.random.default_rng(row["seed"])
        h, w = c["height"] // int(o.get("downscale", 1)), c["width"] // int(o.get("downscale", 1))
        shape = (c.get("frames") or 1, h, w, 3)
        base = rng.random(shape)
        if self.noise:
            base = np.clip(base + np.random.default_rng(row["seed"] + 1).normal(0, self.noise, shape), 0, 1)
        arr = (base * 255).astype("uint8")
        if c["kind"] == "video":
            return Render(frames = arr, fps = c.get("fps") or 8, step_s = self.delay)
        return Render(image = arr[0], step_s = self.delay)

    def parity_evidence(self) -> dict:
        return dict(self._evidence)

    def resolved_settings(self) -> dict:
        o, c = self.opts, self.cell
        return {"steps": self._steps(int(c["steps"])), "cfg": float(o.get("cfg", c.get("guidance") or 1.0)),
                "sampler": o.get("sampler", "euler"), "scheduler": o.get("scheduler", "simple"),
                "shift": o.get("shift"), "width": c["width"], "height": c["height"], "frames": c.get("frames")}

    def precision(self) -> dict:
        d = self.opts.get("dtype", "bf16")
        return {"transformer": d, "text_encoder": d, "vae": d, **(self.opts.get("report_precision") or {})}
