# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A serving engine (vLLM-Omni, SGLang Diffusion) over its OpenAI-compatible HTTP API: one server per cell, launched
from the engine's own venv (engines.ensure) or container, stopped in close().

Cell options (all optional):
  engine_batching   "max1" (default: one request per diffusion batch) | "on" (the engine's request batching up to
                    batch_max, default 16); both arms are recorded and labelled (record ``engine.batching``)
  batch_max / batch_delay_ms / step_execution   batching knobs (engines.batching_config)
  engine_compile    unset = the engine's own default (engines.ENGINE_COMPILE_DEFAULT: vLLM-Omni compiled, SGLang 0.5.23
                    eager) | true | false: vLLM-Omni without / with --enforce-eager, SGLang with / without
                    --enable-torch-compile. A compiled arm records its Inductor / Triton cache dirs and whether they
                    were already warm at launch (``compile_cache``): cache "returning" + cache_key shares one warm
                    compile cache across cells (fresh process each), so only the first such cell is a cold start
  attention_backend force one; otherwise the engine's auto pick, read back from the server log
  engine_args       extra server flags (string or list); engine_request: extra request-body keys
  engine_model      the repo the engine loads (else cell["model"]); engine_supported false + engine_reason: NOT_RUN
  engine_container  a docker image instead of the venv; engine_python: a specific venv python
  engine_offline    HF_HUB_OFFLINE=1 for the server (a VM that prefetched the repo); startup_timeout_s 1800,
                    render_timeout_s 3600, base_url: attach to a running server instead of launching one

Requests carry every setting explicitly (steps, guidance, size, seed, frames, fps, negative prompt) and never a step
cache. Images: POST /v1/images/generations (b64_json). Video: the OpenAI videos job API (POST /v1/videos, poll,
GET content). No per-step progress is exposed, so step_s[] stays empty and the record says so; per-request server
facts the response carries (timings, ids) go into the request record.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

from .base import Backend, Handle, NotSupported, Render

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import engines as E  # noqa: E402


def engine_pythonpath(value) -> "str | None":
    """The PYTHONPATH an engine server may keep: only per-lease memory-cap dirs (a lone sitecustomize.py: gpu_queue,
    the budget shim). Anything else is dropped: a workspace root holding a ``sglang`` / ``vllm`` clone would shadow
    the engine's own packages."""
    keep = [e for e in str(value or "").split(os.pathsep)
            if e and (Path(e) / "sitecustomize.py").is_file()
            and not any((Path(e) / n).exists() for n in ("sglang", "vllm", "vllm_omni", "diffusers", "torch"))]
    return os.pathsep.join(keep) or None


def engine_env(environ, server_env, env_add, opt_server_env) -> dict:
    """The engine server's environment: this process's, then run_cell's server_env (built from os.environ, so it
    carries the unfiltered PYTHONPATH again), the launch additions and options.server_env; PYTHONPATH is filtered
    AFTER every merge (engine_pythonpath), so no layer can bring a workspace package back."""
    env = dict(environ)
    env.update(server_env or {})
    env.update(env_add or {})
    env.update({str(k): str(v) for k, v in (opt_server_env or {}).items()})
    pp = engine_pythonpath(env.pop("PYTHONPATH", None))
    if pp:
        env["PYTHONPATH"] = pp
    return env


# "dynamic batch" = the merged-forward path; "native grouped batch of" = pipelines that take the grouped request list
# (FLUX.3); "native grouped batch sequentially:" runs each request alone and never matches
SGLANG_BATCH_RE = re.compile(r"Processed (?:dynamic|native grouped) batch of (\d+)/(\d+) request")
SAMPLING_KEYS = ("width", "height", "num_frames", "fps", "seed", "infer_steps", "guidance_scale", "flow_shift",
                 "embedded_guidance_scale")


def sglang_sampling_blocks(text: str) -> list:
    """SGLang's per-request "Sampling params:" blocks as dicts (the settings the server resolved)."""
    out, cur = [], None
    for ln in text.splitlines():
        if "Sampling params:" in ln:
            cur = {}
            out.append(cur)
            continue
        if cur is None:
            continue
        m = re.match(r"\s+([a-z_]+):\s*(.*)$", ln)
        if not m:
            cur = None
            continue
        if m.group(1) in SAMPLING_KEYS:
            v = m.group(2).strip()
            try:
                v = json.loads(v.lower()) if v.lower() not in ("none",) else None
            except ValueError:
                pass
            cur[m.group(1)] = v
    return out


BCG_ENABLED_RE = re.compile(r"\[Diffusion BCG\] enabled by default for (\w+)")
BCG_CAPTURED_RE = re.compile(r"\[Diffusion BCG\] captured (\d+) segment")
BCG_MISS_RE = re.compile(r"quality=(\S+) has no captured breakable CUDA graphs")
BCG_ARG_RE = re.compile(r'"enable_breakable_cuda_graph":\s*(true|false)')
WARMUP_REQ_RE = re.compile(r"server warmup req \((\d+x\d+)[^)]*\)")


def sglang_served_path(server_log: str, window: str) -> dict:
    """Which SGLang execution path served the window (sgl-project/sglang#53312): BCG on / off as resolved in the
    server_args dump, the graphs the warmup captured, the shapes its warmup ran, and any request level that found no
    captured graph (it ran eager). A BCG-enabled server whose warmup captured nothing, or a window line saying a
    request had no captured graph, is a problem: the cell ran another path than the one its record would claim."""
    arg = BCG_ARG_RE.findall(server_log)
    on = (arg[-1] == "true") if arg else bool(BCG_ENABLED_RE.search(server_log))
    captured = sum(int(x) for x in BCG_CAPTURED_RE.findall(server_log))
    misses = sorted(set(BCG_MISS_RE.findall(server_log + "\n" + window)))
    out = {"bcg": on, "bcg_source": "server_args dump" if arg else ("BCG enabled line" if on else "no BCG line"),
           "bcg_segments_captured": captured, "warmup_shapes": sorted(set(WARMUP_REQ_RE.findall(server_log))),
           "path": ("breakable CUDA graphs" if on and captured and not misses else "eager"), "problems": []}
    if on and not captured:
        out["problems"].append("SGLang BCG is on but its warmup captured no graph: the window ran eager (#53312)")
    if misses:
        out["problems"].append(f"SGLang quality level(s) {misses} had no captured breakable CUDA graph: those requests "
                               "ran eager while the warmup's capture is in the log (#53312)")
    return out


class EngineBackend(Backend):
    name = "engine"
    engine = ""
    in_process = False
    concurrent = True
    COMPILE_RE = re.compile(r"AUTOTUNE|Autotune Choices|Compiling transformer|recompil|torch\._dynamo hit")

    def log_text_all(self) -> str:
        """The whole server log so far (startup lines included), '' when unreadable."""
        p = self.log_file()
        try:
            return Path(p).read_text(errors = "replace") if p else ""
        except OSError:
            return ""

    def log_file(self):
        p = getattr(self, "logp", None)
        if self.logf:
            self.logf.flush()
        return str(p) if p else None

    def window_facts(self, text: str, steps: int) -> dict:
        out = super().window_facts(text, steps)
        probs = []
        if self.engine == "sglang":
            sizes = [int(m.group(1)) for m in SGLANG_BATCH_RE.finditer(text)]
            out["batch_lines"] = len(sizes)
            out["batch_sizes"] = {str(k): sizes.count(k) for k in sorted(set(sizes))}
            if sizes:
                out.update({"batch_max": max(sizes), "batch_source": "SGLang 'Processed dynamic / native grouped batch' lines"})
            elif (self.launch or {}).get("batching", {}).get("max_batch") == 1:
                out.update({"batch_max": 1, "batch_source": "server launched with batch max 1"})
            blocks = sglang_sampling_blocks(text)
            out["settings"] = {"requests_logged": len(blocks),
                               "distinct": sorted({json.dumps({k: b.get(k) for k in ("infer_steps", "guidance_scale",
                                                                                     "flow_shift", "width", "height",
                                                                                     "num_frames")}, sort_keys = True)
                                                   for b in blocks})[:4]}
            bad = sorted({b.get("infer_steps") for b in blocks if b.get("infer_steps") not in (None, int(steps))},
                         key = str)
            if bad:
                probs.append(f"SGLang ran infer_steps {bad}, the request asked {steps}")
            path = sglang_served_path(self.log_text_all(), text)
            out["served_path"] = path
            probs += path["problems"]
        else:
            bm = (self.launch or {}).get("batching", {}).get("max_batch")
            if bm == 1:
                out.update({"batch_max": 1, "batch_source": "server launched with --max-num-seqs 1"})
            out["settings"] = {"requests_logged": None, "note": "vLLM-Omni logs no per-request sampling block"}
        out["problems"] = probs
        return out

    def __init__(self, cell: dict, out: Path):
        super().__init__(cell, out)
        self.kind = cell.get("kind", "image")
        self.srv: Optional[subprocess.Popen] = None
        self.logf = None
        self.base_url: Optional[str] = None
        self.info: dict = {}
        self.launch: dict = {}
        self._clients = threading.local()
        self._last: dict = {}
        self.work = self.out / "_engine"

    # ------------------------------------------------------------------------------------------ lifecycle
    def model(self) -> str:
        return str(self.opts.get("engine_model") or self.cell.get("model") or "")

    def load(self) -> dict:
        o = self.opts
        if o.get("engine_supported") is False:
            raise NotSupported(o.get("engine_reason") or f"{E.ENGINES[self.engine]['label']} has no path for "
                                                        f"{self.cell.get('card') or self.model()}")
        if not self.model():
            raise NotSupported(f"no {self.engine} model mapping for this cell")
        if self.kind not in ("image", "video"):
            raise NotSupported(f"{self.engine}: kind {self.kind!r} is not benchmarked (image / video only)")
        if self.kind == "video" and E.request_batch(o) > 1:
            raise NotSupported("options.request_batch: video cells take no request_batch: a request is one clip on every stack here (Studio's /v1/videos job request has no clip count)")
        self.work.mkdir(parents = True, exist_ok = True)
        t0 = time.perf_counter()
        if o.get("base_url"):
            self.base_url = str(o["base_url"]).rstrip("/")
            self.launch = {"attached": True, "batching": E.batching_config(self.engine, o)}
        else:
            self._launch()
        st = {"engine": self.engine, "label": E.ENGINES[self.engine]["label"], "model": self.model(),
              "base_url": self.base_url, "server_start_s": round(time.perf_counter() - t0, 2),
              "batching": self.launch.get("batching"), "compile": self.launch.get("compile"),
              "step_cache": "off", "versions": (self.info or {}).get("versions"),
              "cmdline": self.launch.get("cmdline"), "attached": bool(self.launch.get("attached"))}
        st.update(self._log_facts())
        text = self.log_text()
        st["compile_source"] = self.launch.get("compile_source")
        if self.launch.get("compile_cache"):
            st["compile_cache"] = self.launch["compile_cache"]
        if self.engine == "sglang" and not self.launch.get("attached"):
            st["residency"] = self.launch.get("residency")
            st["offload_evidence"] = E.offload_evidence(self.engine, text)
            if st["residency"] == "resident" and st["offload_evidence"]:
                # the resident arm must not be timed with a streamed encoder / DiT: the other stacks keep it all on
                # the GPU, so a silent fallback would compare different memory layouts
                raise RuntimeError(f"{self.engine}: launched GPU-resident ({' '.join(E.SGLANG_RESIDENT_FLAGS)}) but "
                                   f"its log shows offloaded weights: {st['offload_evidence'][:3]}")
        st["pipeline_lines"] = [ln.strip()[:240] for ln in text.splitlines()
                                if re.search(r"(?i)pipeline_class|_class_name|model.class.name|Pipeline\b.*(load|select|resolv)",
                                             ln) and "server_args" not in ln][:6]
        want = o.get("engine_pipeline_expect")
        if want:
            # e.g. LTX-2.5: the two-stage distilled recipe must be what the engine loaded (one-stage is not comparable)
            hit = re.search(str(want), text)
            st["pipeline_proof"] = {"expect": want, "found": hit.group(0)[:160] if hit else None}
        self.last_status = st
        return dict(st)

    def _launch(self) -> None:
        o = self.opts
        image = o.get("engine_container")
        if not image:
            if o.get("engine_python"):
                os.environ[f"DIFFUSION_BENCH_{E.ENGINES[self.engine]['env_prefix']}_PYTHON"] = str(o["engine_python"])
            self.info = E.ensure(self.engine)
        bin_dir = Path(self.info.get("python") or "x").parent
        from setup_studio import free_port

        ports = {"http": free_port(), "aux1": free_port(19800, 20800), "aux2": free_port(20800, 21800)}
        c = self.cell
        # the shape every timed request sends: SGLang's server warmup is pinned to it (engines.sglang_path_flags)
        timed = {"width": c.get("width"), "height": c.get("height"),
                 "frames": c.get("frames") if self.kind == "video" else None, "steps": c.get("steps"),
                 "guidance": c.get("guidance")}
        argv, env_add, facts = E.server_command(self.engine, bin_dir, self.model(), ports, {**o, "timed_shape": timed})
        env = engine_env(os.environ, self.server_env, env_add, o.get("server_env"))
        if not image:
            # the venv's bin leads PATH: SGLang JIT-builds kernels with the venv's ninja on first use (absent from
            # PATH it failed every request on the G4 trial: "No such file or directory: 'ninja'")
            env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
            env["VIRTUAL_ENV"] = str(bin_dir.parent)
        if o.get("engine_offline"):
            env["HF_HUB_OFFLINE"] = "1"
        if image:
            argv = E.container_command(str(image), argv, env_add, os.environ.get("CUDA_VISIBLE_DEVICES"),
                                       env.get("HF_HOME"))
        self.logp = self.work / "server.log"
        self.logf = open(self.logp, "ab")
        import shlex

        self.launch = {**facts, "cmdline": shlex.join(argv), "ports": ports, "container": image or None,
                       "env": {k: env[k] for k in sorted(env_add)}}
        if facts.get("compile"):
            ind = env.get("TORCHINDUCTOR_CACHE_DIR")
            warm = bool(ind and Path(ind).is_dir() and any(p.is_file() for p in Path(ind).rglob("*")))
            self.launch["compile_cache"] = {"mode": o.get("cache") or "fresh", "key": o.get("cache_key"),
                                            "inductor_dir": ind, "triton_dir": env.get("TRITON_CACHE_DIR"),
                                            "warm_at_launch": warm}
        self.srv = subprocess.Popen(argv, stdout = self.logf, stderr = subprocess.STDOUT, env = env,
                                    cwd = str(self.work), start_new_session = True)
        self.base_url = f"http://127.0.0.1:{ports['http']}"
        client = E.MediaClient(self.base_url)
        deadline = time.time() + float(o.get("startup_timeout_s", 1800))
        while not client.healthy(E.ENGINES[self.engine]["health"]):
            if self.srv.poll() is not None:
                why = unsupported_reason(self.log_text())
                if why:  # the engine itself refuses this model / batching mode: NOT_RUN with its words
                    raise NotSupported(f"{E.ENGINES[self.engine]['label']}: {why}")
                raise RuntimeError(f"{self.engine} server exited {self.srv.returncode} during startup:\n{self.tail(40)}")
            if time.time() > deadline:
                raise TimeoutError(f"{self.engine} server not healthy in {o.get('startup_timeout_s', 1800)} s:\n"
                                   f"{self.tail(30)}")
            time.sleep(1.0)

    def log_text(self) -> str:
        p = getattr(self, "logp", None)
        return p.read_text(errors = "replace") if p and p.exists() else ""

    def tail(self, n: int = 30) -> str:
        return "\n".join(self.log_text().splitlines()[-n:])

    def _log_facts(self) -> dict:
        ev = E.log_evidence(self.log_text())
        return {"attention_backend": ev.pop("attention_backend"), "log_evidence": ev}

    def client(self) -> "E.MediaClient":
        """One client per worker thread."""
        c = getattr(self._clients, "c", None)
        if c is None:
            c = self._clients.c = E.MediaClient(self.base_url, timeout = float(self.opts.get("render_timeout_s", 3600)))
        return c

    # ------------------------------------------------------------------------------------------ requests
    def render(self, row: dict, steps: int) -> Render:
        if self.srv is not None and self.srv.poll() is not None:
            raise RuntimeError(f"{self.engine} server is not running (exit {self.srv.returncode}):\n{self.tail(25)}")
        facts = self.facts_target()
        t0 = time.time()
        if self.kind == "video":
            fields = E.video_fields(self.engine, self.cell, row, steps)
            frames, fps, job, t_start = self.client().video(fields, timeout = float(self.opts.get("render_timeout_s",
                                                                                                   3600)))
            h = self._handle()
            if h is not None and t_start is not None:
                h.t_start = t_start
            facts["engine"] = {"server_s": round(time.time() - t0, 3), "job": _slim(job)}
            self._last = {"steps": steps, "request": fields}
            return Render(frames = frames, fps = int(round(fps)) if fps else self.cell.get("fps"),
                          extra = {"server_s": round(time.time() - t0, 3)})
        body = E.image_body(self.engine, self.cell, row, steps)
        try:
            imgs, meta = self.client().images(body)
            img = imgs[0]
        except E.EngineHTTPError as exc:
            if exc.status >= 500:  # the reason is in the server log, not the HTTP body
                raise RuntimeError(f"{exc}\n--- {self.engine} server log tail ---\n{self.tail(60)}") from None
            raise
        t1 = time.time()
        facts["engine"] = {"server_s": round(t1 - t0, 3), "response": _slim(meta)}
        inf = meta.get("inference_time_s")
        h = self._handle()
        if h is not None and isinstance(inf, (int, float)) and 0 < inf <= t1 - t0 + 0.5:
            # the server's own processing time (SGLang): its start = done - inference time, so the queue wait
            # (and a batch's shared start) is visible; labelled, never mixed with a stack's real start stamp
            h.t_start = t1 - float(inf)
            facts["t_start_source"] = "t_done - server inference_time_s"
        qw = (((meta.get("metrics") or {}).get("stage_durations") or {}) if isinstance(meta, dict) else {}).get(
            "queue_wait_ms")
        if h is not None and inf is None and isinstance(qw, (int, float)) and 0 <= qw / 1000.0 <= t1 - t0 + 0.5:
            # vLLM-Omni reports no inference time and logs no batch line, but its own queue wait per request:
            # start = submit + queue wait, so the members of one request batch share a start (run_cell groups them)
            h.t_start = t0 + float(qw) / 1000.0
            facts["t_start_source"] = "t_submit + server metrics.stage_durations.queue_wait_ms"
        self._last = {"steps": steps, "request": {k: v for k, v in body.items() if k != "prompt"}}
        extra = {"server_s": round(time.time() - t0, 3)}
        extra.update(E.client_decode_extra(getattr(self.client(), "last_decode", None) or [],
                                           E.png_pin(self.engine, body, self.opts)
                                           if str(body.get("output_format")) == "png" else None))
        if len(imgs) > 1:
            # num_outputs_per_prompt consecutive seeds from the request's own (SGLang request_utils.py:39); vLLM-Omni
            # draws the batch from one generator seeded with it
            extra["batch"] = len(imgs)
        return Render(image = img, more = list(imgs[1:]), extra = extra)

    def status(self) -> dict:
        st = dict(getattr(self, "last_status", None) or {})
        st.update(self._log_facts())
        st["server_alive"] = bool(self.srv is None or self.srv.poll() is None)
        return st

    def resolved_settings(self) -> dict:
        req = self._last.get("request") or {}
        if self.engine == "sglang":
            blocks = sglang_sampling_blocks(self.log_text())
            if blocks:
                b = blocks[-1]
                return {"steps": b.get("infer_steps"), "cfg": b.get("guidance_scale"), "shift": b.get("flow_shift"),
                        "embedded_guidance": b.get("embedded_guidance_scale"), "width": b.get("width"),
                        "height": b.get("height"), "frames": b.get("num_frames"), "fps": b.get("fps"),
                        "sampler": None, "scheduler": self._scheduler_from_log(), "step_cache": "off",
                        "batching": (self.launch or {}).get("batching"),
                        "source": "SGLang server log 'Sampling params' (what the server resolved)"}
        c = self.cell
        return {"steps": req.get("num_inference_steps", self._last.get("steps")), "cfg": req.get("guidance_scale"),
                "sampler": None, "scheduler": None, "shift": None, "width": c.get("width"), "height": c.get("height"),
                "frames": c.get("frames"), "fps": c.get("fps"), "negative": req.get("negative_prompt"),
                "seed_sent": True, "step_cache": "off", "batching": (self.launch or {}).get("batching"),
                "source": f"{self.engine} request body (the engine does not echo its resolved sampler)"}

    def _scheduler_from_log(self):
        m = re.search(r"Loaded scheduler:\s*([A-Za-z0-9_]+)", self.log_text())
        return m.group(1) if m else None

    def precision(self) -> dict:
        prec = self.opts.get("engine_precision") or {}
        if prec:
            return dict(prec)
        return {"transformer": "bf16", "text_encoder": "bf16", "vae": "bf16"}

    def lever_evidence(self, name: str, expected) -> tuple:
        if name == "batching":
            bc = (self.launch or {}).get("batching") or {}
            got = bc.get("arm")
            return (got == expected if expected is not True else bool(got)), f"launch batching {bc}"
        return super().lever_evidence(name, expected)

    def extra_pids(self) -> list:
        return [self.srv.pid] if self.srv is not None and self.srv.poll() is None else []

    def trees(self) -> dict:
        return {}

    def close(self) -> None:
        if self.srv is not None and self.srv.poll() is None:
            import common as C

            C.kill_tree(self.srv, timeout = 30)
        if self.logf:
            self.logf.close()
            self.logf = None

    def sync(self) -> None:
        return None

    def reset_peak(self) -> None:
        return None

    def peak_alloc_gib(self) -> Optional[float]:
        return None


# Server-log lines where the engine refuses the model or the batching mode (NOT_RUN, not BROKEN)
UNSUPPORTED_RE = re.compile(r"(?i)(does not support request-level batching[^\n]*|is not supported[^\n]{0,160}|"
                            r"no (?:registered )?pipeline (?:class )?(?:found )?for[^\n]{0,160}|"
                            r"unsupported model[^\n]{0,160}|model architecture[^\n]{0,80}not supported[^\n]{0,80})")


def unsupported_reason(text: str) -> Optional[str]:
    m = UNSUPPORTED_RE.search(text or "")
    if not m:
        return None
    line = next((ln for ln in text.splitlines() if m.group(0) in ln), m.group(0))
    return line.strip()[-400:]


def _slim(d) -> dict:
    """A response / job record without payloads (base64, urls of local files), for the request record."""
    if not isinstance(d, dict):
        return {}
    out = {}
    for k, v in d.items():
        if k in ("b64_json", "data") or (isinstance(v, str) and len(v) > 400):
            continue
        out[k] = _slim(v) if isinstance(v, dict) else v
    return out


__all__ = ["EngineBackend", "Handle"]
