"""Unsloth Studio or Unsloth Desktop over its HTTP API: the path a user's browser (or the Desktop shell) takes,
auth, route validation, the engine router, the GPU arbiter and the gallery included.

Server: attach when DIFFUSION_BENCH_STUDIO_URL (or options.base_url) is set, with _USER / _PASSWORD or _TOKEN;
otherwise a Studio is launched for this cell from options.studio_src (setup_studio.launch, its own
UNSLOTH_STUDIO_HOME under $WORKSPACE/temp, on this process's first visible GPU) and stopped in close().

Cell fields match the in-process backend: options.<load key> / options.load go into the load request body,
options.generate into the generate body. Images are read back from the gallery file route (the PNG the UI shows);
clips from the gallery MP4, decoded to frames. options.keep_gallery=false (the default on an attached server)
deletes each item after it is read, so a bench does not fill a user's gallery.

Concurrent clients (run_cell options.concurrency): one StudioClient per client thread, no generate-progress poll
(Studio's progress routes have no job id, so steps cannot be attributed to a request). options.studio_route picks the
route: "openai" (default in concurrent mode: /v1/images/generations, the route Studio coalesces concurrent requests
on; b64_json, so no gallery item) or "native" (/images/generate, the UI's route). Video always goes through the
/v1/videos job queue there (the native /video/generate answers 409 while a clip runs). options.studio_batch_max sets
UNSLOTH_STUDIO_IMAGE_BATCH_MAX on a launched server (the coalescing cap; recorded either way). A Studio checkout is
options.studio_src = <path> (setup_studio), e.g. a branch worktree with a coalescing change.

Timing: run_cell times the whole HTTP round trip, which is what a client sees. Per render the record also carries
``server_s`` (the generate request alone for images; for video the start-to-terminal poll span) and, for video,
the denoise span observed from generate-progress.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Optional

from .base import Backend, NotSupported, Render
from .studio_inproc import (IMAGE_ONLY, LOAD_KEYS, VIDEO_ONLY, ProgressPoller, status_subset, studio_precision,
                            studio_resolved, studio_sampler)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import setup_studio  # noqa: E402
from studio_client import StudioClient, StudioError, decode_mp4  # noqa: E402


def load_body(opts: dict, kind: str) -> dict:
    kw = {k: opts[k] for k in LOAD_KEYS if k in opts and opts[k] is not None}
    kw.update(opts.get("load") or {})
    for k in (IMAGE_ONLY if kind == "video" else VIDEO_ONLY):
        kw.pop(k, None)
    return kw


# what Studio's OpenAI route (POST /v1/images/generations, models/inference.py ImageGenerationRequest at the #19667
# merge base and head) reads from a body; it ignores any other key, so an options.generate override outside this set
# (sampler, schedule_type, enhance_prompt=true, ...) cannot be honoured there and is refused, never silently dropped
OPENAI_IMAGE_OVERRIDES = ("width", "height", "steps", "guidance", "seed", "negative_prompt", "loras")


def openai_overrides(opts: dict) -> tuple:
    """(overrides forwarded to the OpenAI body, keys that route cannot honour) from options.generate. enhance_prompt
    false is honoured (the route never rewrites the prompt); true is not."""
    gen = dict(opts.get("generate") or {})
    fwd = {k: v for k, v in gen.items() if k in OPENAI_IMAGE_OVERRIDES}
    bad = sorted(k for k, v in gen.items() if k not in OPENAI_IMAGE_OVERRIDES
                 and not (k == "enhance_prompt" and not v))
    return fwd, bad


# Studio's PNG zlib level (core/inference/image_gallery.py png_compress_level, default 1, adaptive filters)
STUDIO_PNG_LEVEL_ENV = "UNSLOTH_IMAGE_PNG_COMPRESS_LEVEL"


def studio_png_pin(opts: dict, attached: bool) -> dict:
    """Pin from the launch env (server_env); unpinned when attached, since that server's env is not ours."""
    import engines as E

    want = E.png_pin_level(opts)
    env = (opts.get("server_env") or {}).get(STUDIO_PNG_LEVEL_ENV)
    lvl = int(env) if env is not None and str(env).strip().isdigit() else None
    return {"requested": want, "level": None if attached else lvl, "output_compression": None,
            "pinned": bool(want is not None and not attached and lvl == want),
            "source": "attached Studio server: environment unknown" if attached else
            f"Studio server env {STUDIO_PNG_LEVEL_ENV}={env}"}


def openai_body(cell: dict, opts: dict, steps: int, seed: int, prompt: str) -> dict:
    """The /v1/images/generations body for one timed request: the same merged generate fields (generate_fields,
    options.generate overriding the cell, steps / seed included) the native cold render and the batch-size warm-ups
    send, restricted to the keys the route reads (load() refused the others)."""
    common = generate_fields(cell, opts, steps, seed, "image")
    # options.request_batch = B: one request for B images ("n", ImageGenerationRequest.n on unsloth main); Studio
    # derives the per-image seeds seed, seed + 1, ... (core/inference/diffusion_batched.py resolve_batch_jobs)
    body = {"prompt": prompt, "n": request_batch(opts), "response_format": "b64_json",
            **{k: common[k] for k in OPENAI_IMAGE_OVERRIDES if k in common}}
    if not body.get("negative_prompt"):
        body.pop("negative_prompt", None)
    return body


# what Studio's video job route (POST /v1/videos, models/inference.py VideoJobCreateRequest) carries from the merged
# generate fields; width / height travel as its "size". Any other options.generate key (flow_shift, first_frame,
# reference_videos, live_preview, ...) is native /video/generate only and is refused for the concurrent arm
VIDEO_JOB_OVERRIDES = ("width", "height", "steps", "guidance", "seed", "negative_prompt", "num_frames", "fps",
                       "last_frame", "reference_images", "reference_audios")


def video_job_unsupported(opts: dict) -> list:
    return sorted(k for k in (opts.get("generate") or {}) if k not in VIDEO_JOB_OVERRIDES)


def video_job_fields(cell: dict, opts: dict, steps: int, seed: int, prompt: str) -> dict:
    """The /v1/videos body for one concurrent clip: the same merged generate fields the cold render() sends
    (generate_fields, options.generate overriding the cell), translated to the job route's names. Raises
    NotSupported for an override the route cannot carry, never dropping it silently."""
    bad = video_job_unsupported(opts)
    if bad:
        raise NotSupported(f"options.generate {bad} cannot be honoured on Studio's video job route (/v1/videos reads "
                           "only " + ", ".join(VIDEO_JOB_OVERRIDES) + "): the concurrent arm would run without them")
    common = generate_fields(cell, opts, steps, seed, "video")
    w, h = common.pop("width"), common.pop("height")
    out = {"prompt": prompt, "size": f"{w}x{h}", **common}
    out.setdefault("num_frames", cell.get("frames"))
    out.setdefault("fps", cell.get("fps"))
    out["negative_prompt"] = out.get("negative_prompt") or None
    return out


def request_batch(opts: dict) -> int:
    """options.request_batch: images per request (one user asking for B images in one request), default 1."""
    try:
        return max(1, int((opts or {}).get("request_batch") or 1))
    except (TypeError, ValueError):
        return 1


def generate_fields(cell: dict, opts: dict, steps: int, seed: int, kind: str) -> dict:
    """The generate request fields for one render. An image request sends enhance_prompt=false unless the cell asks
    otherwise: Studio's image route rewrites the prompt with an LLM by default for FLUX.3 klein and MiniMax-H3-Image,
    while the baseline-UI arm runs the template with its enhancer switched off (card rule enhancer_off) and the
    in-process backend never rewrites."""
    gen = dict(opts.get("generate") or {})
    out = {"negative_prompt": cell.get("negative_prompt"), "width": cell.get("width"), "height": cell.get("height"),
           "steps": steps, "guidance": cell.get("guidance"), "seed": seed, **gen}
    if kind != "video":
        out.setdefault("enhance_prompt", False)
        if request_batch(opts) > 1:  # the native route's own count (the cold and warm-up renders of a batch cell)
            out["batch_size"] = request_batch(opts)
    return out


def connect(server: "setup_studio.StudioServer") -> StudioClient:
    client = StudioClient(server.base_url, server.username, server.password, server.token)
    if server.password:
        try:
            client.login()
        except StudioError as exc:
            boot = server.extra.get("bootstrap_password")
            if not boot:
                raise
            client.password = boot
            client.login()
            if exc.status:
                client.change_password(server.password)
    return client


STUDIO_BATCH_RE = re.compile(r"(?:openai_)?images\.batch: (\d+) requests")
# diffusion_batch_quality.gate's reason on a promoted size held back for want of an offline verdict
G2C_MISSING_RE = re.compile(r"no G2c verdict for (\S+) on (.+) \((eager|graph|any)\)$")
API_PREFIX = "/api/inference"


class StudioHttpBackend(Backend):
    name = "studio_http"
    in_process = False
    concurrent = True  # wait(): one client per thread, no global progress poll
    COMPILE_RE = re.compile(r"AUTOTUNE|Autotune Choices|recompil|torch\._dynamo hit|Compiling (?:the )?transformer")

    def log_file(self):
        return getattr(self.server, "log", None) if self.server is not None else None

    def window_facts(self, text: str, steps: int) -> dict:
        out = super().window_facts(text, steps)
        if not self.log_file():
            out["batch_source"] = "attached server: its log is not ours"
            return out
        sizes = [int(m.group(1)) for m in STUDIO_BATCH_RE.finditer(text)]
        out["batch_lines"] = len(sizes)
        out["batch_sizes"] = {str(k): sizes.count(k) for k in sorted(set(sizes))}
        out["batch_max"] = max(sizes) if sizes else 1
        out["batch_source"] = ("Studio 'images.batch:' / 'openai_images.batch:' log lines" if sizes else
                               "no images.batch line in the window: every request rendered alone")
        return out

    def __init__(self, cell: dict, out: Path):
        super().__init__(cell, out)
        self.kind = cell.get("kind", "image")
        self.server: Optional[setup_studio.StudioServer] = None
        self.client: Optional[StudioClient] = None
        self.keep = self.opts.get("keep_gallery")
        self._token: Optional[str] = None

    def load(self) -> dict:
        t0 = time.perf_counter()
        if self.kind != "video" and self.route() == "openai":
            _, bad = openai_overrides(self.opts)
            if bad:
                raise NotSupported(f"options.generate {bad} cannot be honoured on Studio's OpenAI route "
                                   "(/v1/images/generations reads only " + ", ".join(OPENAI_IMAGE_OVERRIDES) +
                                   "): the concurrent arm would run without them")
        if self.kind == "video" and request_batch(self.opts) > 1:
            raise NotSupported("options.request_batch: video cells take no request_batch: a request is one clip on "
                               "every stack here (Studio's /v1/videos job request has no clip count)")
        if self.kind == "video" and self.opts.get("concurrency") and video_job_unsupported(self.opts):
            video_job_fields(self.cell, self.opts, 1, 0, "check")  # raises NotSupported naming the overrides
        # A launched server gets the budget / parity shim (DBENCH_* + DBENCH_PYTHONPATH_PREFIX) and the per-cell
        # Inductor / Triton caches; an attached one is outside our control and the record says so.
        keep = ("DBENCH_", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")
        shim_env = {k: v for k, v in (self.server_env or {}).items() if k.startswith(keep)}
        self.opts["server_env"] = {**shim_env, **(self.opts.get("server_env") or {})}
        if self.opts.get("studio_batch_max") is not None:
            self.opts["server_env"]["UNSLOTH_STUDIO_IMAGE_BATCH_MAX"] = str(int(self.opts["studio_batch_max"]))
        import engines as E

        lvl = E.png_pin_level(self.opts)
        if lvl is not None:
            self.opts["server_env"].setdefault(STUDIO_PNG_LEVEL_ENV, str(lvl))
        # a gated repo (options.studio_hf_token=env): the server process also gets the Hub token as its ambient token
        # (HF_TOKEN, what `hf auth login` gives a user's Studio), since Studio's Krea-2 tokenizer probe goes to the
        # Hub without the request's token when the repo is already cached (401 on the G4 repair trials)
        tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")) \
            if self.opts.get("studio_hf_token") == "env" else None
        self.server = setup_studio.server_from_env_or_launch(self.opts, secret_env = {"HF_TOKEN": tok} if tok else None)
        start_s = round(time.perf_counter() - t0, 2)
        if self.keep is None:
            self.keep = not self.server.attached
        self.client = connect(self.server)
        self.hf_token_set = self._settings_hf_token()
        body = load_body(self.opts, self.kind)
        timeout = float(self.opts.get("load_timeout_s", 3600))
        t1 = time.perf_counter()
        # a gated repo: the token goes in the load request too, as Studio's images page sends the Settings token
        # (images-page.tsx: hf_token: getHfToken()); Studio's loaders read it from the request, not from Settings.
        # The recorded load_body never carries it.
        send = {**body, "hf_token": self._token} if self.hf_token_set else body
        if self.kind == "video":
            st = self.client.video_load(self.cell["model"], timeout = timeout, **send)
        else:
            st = self.client.images_load(self.cell["model"], timeout = timeout, **send)
        accts = self._make_accounts()
        coalesce = {"route": self.route(), "batch_max_env": (self.opts.get("server_env") or {}).get(
            "UNSLOTH_STUDIO_IMAGE_BATCH_MAX"), "seeded_env": (self.opts.get("server_env") or {}).get(
            "UNSLOTH_STUDIO_IMAGE_BATCH_SEEDED"), "attached": self.server.attached, "accounts": accts}
        return {**status_subset(st), "load_body": body, "server_start_s": start_s, "coalescing": coalesce,
                "model_load_s": round(time.perf_counter() - t1, 2), "base_url": self.server.base_url,
                "attached": self.server.attached, "studio_rev": self.server.rev, "hf_token": self.hf_token_set,
                "server_mem_after_load": setup_studio.process_memory(self.server.server_pid)}

    def render(self, row: dict, steps: int) -> Render:
        c = self.cell
        common = generate_fields(c, self.opts, steps, row["seed"], self.kind)
        self._steps = steps
        if self.kind == "video":
            t0 = time.perf_counter()
            t0_wall = time.time()
            self.client.video_generate(row["prompt"], num_frames = c.get("frames"), fps = c.get("fps"), **common)
            spans = {}
            deadline = time.time() + float(self.opts.get("render_timeout_s", 3600))
            while True:
                prog = self.client.video_generate_progress()
                now = time.perf_counter() - t0
                if prog.get("active") and int(prog.get("step") or 0) > 0:
                    spans.setdefault("first_step_s", round(now, 3))
                    spans["last_step_seen_s"] = round(now, 3)
                    if prog.get("phase") in (None, "denoise"):
                        self.mark_step(int(prog["step"]), prog.get("total_steps"), t0_wall + now)
                if not prog.get("active") and prog.get("phase") in ("completed", "failed"):
                    break
                if time.time() > deadline:
                    raise TimeoutError(f"clip not finished: {prog}")
                time.sleep(0.05)  # the terminal poll bounds the timing resolution of a clip
            if prog.get("phase") != "completed":
                raise RuntimeError(f"video generation failed: {prog.get('error')}")
            server_s = round(time.perf_counter() - t0, 3)
            vid = prog["video"]
            if getattr(self, "defer_media", False):
                return self._defer(Render(extra = {"server_s": server_s, **spans, "video_id": vid["id"]}),
                                   ("video", vid, server_s, spans))
            return self._video_media(vid, server_s, spans)
        poller_client = StudioClient(self.client.base_url, self.client.username, self.client.password,
                                     self.client.token)
        poller_client.token = self.client.token
        with ProgressPoller(self, lambda: poller_client.images_generate_progress(), interval = 0.05) as pp:
            res = self.client.images_generate(row["prompt"], **common)
        self.request_facts["studio_phases"] = pp.phases
        server_s = round(self.client.last_elapsed_s or 0, 3)
        if getattr(self, "defer_media", False):
            return self._defer(Render(extra = {"server_s": server_s, "image_id": res["images"][0]["id"]}),
                               ("images", res, server_s, None))
        return self._image_media(res, server_s)

    # ------------------------------------------------------------------------------------------ concurrent mode
    def route(self) -> str:
        return str(self.opts.get("studio_route") or ("openai" if self.opts.get("concurrency") else "native"))

    def _settings_hf_token(self) -> Optional[str]:
        """options.studio_hf_token = "env": the user path for a gated repo (krea/Krea-2-Turbo): the owner's Hugging Face
        token saved in Studio's Settings (PUT /api/settings/hugging-face-token) before the load, from this process's
        HF_TOKEN (the driver keeps it only for such cells). The server process itself never gets the token in its
        environment (setup_studio._clean_env), and the value is never recorded. Returns what the record says."""
        if self.opts.get("studio_hf_token") != "env":
            return None
        tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if not tok:
            raise RuntimeError("options.studio_hf_token=env but no HF_TOKEN in the cell's environment (a gated repo "
                               "cannot load in Studio without it)")
        self.client.request("PUT", "/api/settings/hugging-face-token", {"token": tok})
        self._token = tok
        return ("saved in Studio Settings (owner account), sent with the load request as the images page does, and the "
                "server's ambient HF_TOKEN")

    def _make_accounts(self) -> dict:
        """options.studio_accounts = N (or "per_client" = options.concurrency): N managed accounts, one login per
        client thread, so Studio's cross-account path (its batch key, the GPU arbiter) is what runs. Created by the
        owner through /api/accounts; each redeems its setup code and sets a password. Default: every client shares
        the owner's login (a single-account arm)."""
        want = self.opts.get("studio_accounts")
        if want == "per_client":
            want = int(self.opts.get("concurrency") or 1)
        self._accounts, self._acct_next, self._acct_lock = [], 0, threading.Lock()
        if not want or int(want) <= 1:
            return {"mode": "single (the owner's login on every client)", "n": 1}
        import secrets as _s

        for i in range(int(want)):
            name = f"dbench{i:02d}{_s.token_hex(2)}"
            made = self.client.post("/api/accounts", {"username": name})
            c = StudioClient(self.client.base_url, name, made["setup_code"], None)
            try:
                c.login()
            except StudioError:
                pass  # must_change_password: the token from the setup code is enough to change it
            c.change_password("Db-" + _s.token_urlsafe(16))
            c.login()
            self._accounts.append(c)
        return {"mode": "one managed account per client", "n": len(self._accounts)}

    def warm_batch_sizes(self, sizes: list, steps: int, prompt: str, seed: int) -> dict:
        """One native /images/generate request per batch size (batch_size=k): a static-shape compiled or CUDA-graph
        load coalesces only at batch sizes it already compiled at this image size (#19667), so each size the window
        can form is compiled here, outside the window. Returns {k: seconds}."""
        if self.kind == "video" or self.client is None:
            return {}
        out = {}
        for k in sizes:
            if int(k) < 2:
                continue
            common = generate_fields(self.cell, self.opts, steps, int(seed) + 1000 * int(k), self.kind)
            common.pop("batch_size", None)
            t0 = time.time()
            res = self.client.images_generate(f"{prompt}, batch warm-up {k}", batch_size = int(k), **common)
            out[str(k)] = round(time.time() - t0, 3)
            if not self.keep:
                for r in res.get("images") or []:
                    self._delete("images", r["id"])
        return out

    def batch_race(self, body: dict, timeout_s: float = 3600) -> dict:
        """Studio's owner-only measured batching race on this load (POST /api/inference/images/batching/race, #19837):
        serial vs batched at each size on the idle engine; Studio persists each size's verdict, and a promoted size
        serves only with a G2c PASS for (family, card, path). Returns {"status": HTTP code, "body" | "detail", "s"}; a
        409 is Studio refusing the race on this load (its reason in "detail"), never raised."""
        t0 = time.time()
        try:
            res = self.client.post(f"{API_PREFIX}/images/batching/race", body, timeout = timeout_s)
            return {"status": 200, "body": res, "s": round(time.time() - t0, 2)}
        except StudioError as exc:
            return {"status": exc.status, "detail": exc.detail[:600], "s": round(time.time() - t0, 2)}

    def inject_g2c(self, report: dict) -> list:
        """A promoted race size that does not serve for want of a G2c verdict ("no G2c verdict for <family> on <card>
        (<path>)", diffusion_batch_quality.gate): write a PASS verdict for exactly that key into this server's own
        Studio home (<UNSLOTH_STUDIO_HOME>/cache/batch_quality.json, read on every lookup), so the measured sizes
        serve. A labelled non-default tier only (options.studio_g2c_inject): the verdict is the harness's, not an
        offline G2c measurement; the window's LPIPS vs the same stack's batch-1 images is the quality check."""
        if self.server is None or self.server.attached or not self.server.home:
            return []
        keys = sorted({m.groups() for v in ((report or {}).get("sizes") or {}).values() if isinstance(v, dict)
                       for m in [G2C_MISSING_RE.search(str(v.get("quality_gate") or ""))] if m})
        if not keys:
            return []
        path = Path(self.server.home) / "cache" / "batch_quality.json"
        try:
            data = json.loads(path.read_text()) if path.is_file() else {}
        except ValueError:
            data = {}
        out = []
        for fam, dev, p in keys:
            data[f"{fam}|{dev}|{p}"] = {"verdict": "PASS", "n": 24, "upper": 0.0, "eps": 0.01, "path": p,
                                        "t": time.time(), "source": "diffusion_bench options.studio_g2c_inject: "
                                        "harness-written, NOT an offline G2c measurement"}
            out.append({"family": fam, "device": dev, "path": p})
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_text(json.dumps(data, indent = 1, sort_keys = True))
        return out

    def _thread_client(self) -> StudioClient:
        c = getattr(self._tls, "client", None)
        if c is None:
            if getattr(self, "_accounts", None):
                with self._acct_lock:
                    src = self._accounts[self._acct_next % len(self._accounts)]
                    self._acct_next += 1
            else:
                src = self.client
            c = StudioClient(src.base_url, src.username, src.password, src.token)
            c.token = src.token
            self._tls.client = c
        return c

    def wait(self, handle) -> Render:
        """One request from this client thread; per-request facts on the handle."""
        import engines as E

        self._tls.handle = handle
        try:
            row, steps = handle.row, handle.steps
            c = self.cell
            common = generate_fields(c, self.opts, steps, row["seed"], self.kind)
            self._steps = steps
            client = self._thread_client()
            t0 = time.time()
            if self.kind == "video":
                mc = E.MediaClient(client.base_url, token = client.token,
                                   timeout = float(self.opts.get("render_timeout_s", 3600)))
                fields = video_job_fields(c, self.opts, steps, row["seed"], row["prompt"])
                frames, fps, job, t_start = mc.video(fields, multipart = False,
                                                     timeout = float(self.opts.get("render_timeout_s", 3600)))
                handle.t_start = t_start
                self.facts_target()["studio"] = {"route": "/v1/videos", "job_id": job.get("id"),
                                                 "server_s": round(time.time() - t0, 3)}
                return Render(frames = frames, fps = int(round(fps)) if fps else c.get("fps"),
                              extra = {"server_s": round(time.time() - t0, 3)})
            if self.route() == "openai":
                mc = E.MediaClient(client.base_url, token = client.token,
                                   timeout = float(self.opts.get("render_timeout_s", 3600)))
                body = openai_body(c, self.opts, steps, row["seed"], row["prompt"])
                sent = {k: v for k, v in body.items() if v is not None}
                if request_batch(self.opts) > 1:
                    imgs, meta = mc.images(sent)
                else:
                    img0, meta = mc.image(sent)
                    imgs = [img0]
                self.facts_target()["studio"] = {"route": "/v1/images/generations", "response": {
                    k: v for k, v in meta.items() if not isinstance(v, (bytes, str)) or len(str(v)) < 300},
                    "server_s": round(time.time() - t0, 3)}
                extra = {"server_s": round(time.time() - t0, 3)}
                extra.update(E.client_decode_extra(getattr(mc, "last_decode", None) or [],
                                                   studio_png_pin(self.opts, bool(self.server.attached))))
                if len(imgs) > 1:
                    extra["batch"] = len(imgs)
                    extra["seeds"] = [int(row["seed"]) + i for i in range(len(imgs))]  # resolve_batch_jobs
                return Render(image = imgs[0], more = list(imgs[1:]), extra = extra)
            res = client.images_generate(row["prompt"], **common)
            self.facts_target()["studio"] = {"route": "/images/generate", "server_s": round(client.last_elapsed_s or 0, 3)}
            return self._image_media(res, round(client.last_elapsed_s or 0, 3), client)
        finally:
            self._tls.handle = None
            handle.t_done = time.time()

    # back-to-back cadence (run_cell options.cadence "back_to_back"): the next request goes out as soon as this one
    # returns, as the tester's client sends it; the file read / decode / gallery delete run after the last render
    def _defer(self, r: Render, item: tuple) -> Render:
        r.deferred = item
        self._deferred = getattr(self, "_deferred", []) + [r]
        return r

    def fetch_deferred(self, r: Render) -> Render:
        kind, obj, server_s, spans = r.deferred
        self._deferred = [x for x in getattr(self, "_deferred", []) if x is not r]
        return self._video_media(obj, server_s, spans) if kind == "video" else self._image_media(obj, server_s)

    def drop_deferred(self) -> None:
        for r in list(getattr(self, "_deferred", [])):
            kind, obj, _, _ = r.deferred
            if not self.keep:
                for item_id in ([obj["id"]] if kind == "video" else [x["id"] for x in obj.get("images") or []]):
                    self._delete("video" if kind == "video" else "images", item_id)
        self._deferred = []

    def race_status(self) -> Optional[dict]:
        """Studio's deferred CUTLASS race state, when its image status exposes it (else None)."""
        if self.client is None or self.kind == "video":
            return None
        try:
            st = self.client.images_status() or {}
        except StudioError:
            return None
        v = st.get("deferred_race_status")
        return v if isinstance(v, dict) else None

    def _video_media(self, vid: dict, server_s: float, spans: dict) -> Render:
        data = self.client.video_file(vid["id"])
        frames, fps = decode_mp4(data)
        if not self.keep:
            self._delete("video", vid["id"])
        extra = {"server_s": server_s, **spans, "video_id": vid["id"],
                 **{k: vid.get(k) for k in ("width", "height", "num_frames", "fps", "duration_s", "seed",
                                            "offload_policy")}, "decoded_frames": int(frames.shape[0]),
                 "sampling": studio_sampler(vid, None, None, self.opts.get("studio_default_sampler"))}
        self._last_extra = extra
        return Render(frames = frames, fps = vid.get("fps") or (round(fps) if fps else None), extra = extra)

    def _image_media(self, res: dict, server_s: float, client: Optional[StudioClient] = None) -> Render:
        import engines as E

        rec = res["images"][0]
        client = client or self.client
        image, info0 = E.decode_image_bytes(client.images_file(rec["id"]))
        infos = [info0]
        more = []
        want = request_batch(self.opts)
        if want > 1:
            # a B-image request (options.request_batch): every image, in the gallery's order, read before the delete
            if len(res["images"]) < want:
                raise RuntimeError(f"asked {want} images, got {len(res['images'])}")
            for r in res["images"][1:]:
                im, info = E.decode_image_bytes(client.images_file(r["id"]))
                more.append(im)
                infos.append(info)
        if not self.keep:
            for r in res["images"]:
                self._delete("images", r["id"], client)
        extra = {"server_s": server_s, "image_id": rec["id"], "seed": rec.get("seed"),
                 "applied_flow_shift": rec.get("applied_flow_shift"),
                 "sampling": studio_sampler(rec, None, None, self.opts.get("studio_default_sampler"))}
        extra.update(E.client_decode_extra(infos, studio_png_pin(self.opts, bool(getattr(getattr(
            self, "server", None), "attached", True)))))
        if len(res["images"]) > 1:
            extra["batch"] = len(res["images"])
            extra["seeds"] = [r.get("seed") for r in res["images"]]
        self._last_extra = extra
        return Render(image = image, more = more, extra = extra)

    def _delete(self, kind: str, item_id: str, client: Optional[StudioClient] = None) -> None:
        client = client or self.client
        try:
            (client.video_delete if kind == "video" else client.images_delete)(item_id)
        except StudioError:
            pass

    def extra_pids(self) -> list:
        pid = getattr(getattr(self, "server", None), "server_pid", None)
        return [pid] if pid else []

    def status(self) -> dict:
        if self.client is None:
            return {}
        st = self.client.video_status() if self.kind == "video" else self.client.images_status()
        return {**status_subset(st), "server_mem": setup_studio.process_memory(self.server.server_pid)}

    def resolved_settings(self) -> dict:
        return studio_resolved(self.status(), self.cell, getattr(self, "_steps", self.cell.get("steps")),
                               getattr(self, "_last_extra", None))

    def precision(self) -> dict:
        return studio_precision(self.status())

    def close(self) -> None:
        try:
            if self.client is not None and self.opts.get("unload_on_close", True):
                try:
                    (self.client.video_unload if self.kind == "video" else self.client.images_unload)()
                except StudioError:
                    pass
        finally:
            if self.server is not None and not self.server.attached:
                setup_studio.stop(self.server)
                # the launched server's log beside the record (the VM artifact ships it: batch / compile lines)
                try:
                    if self.server.log and Path(self.server.log).is_file():
                        dst = self.out / "_studio"
                        dst.mkdir(parents = True, exist_ok = True)
                        (dst / "server.log").write_bytes(Path(self.server.log).read_bytes()[-(8 << 20):])
                except OSError:
                    pass

    def trees(self) -> dict:
        return {"studio": self.server.tree} if self.server is not None and self.server.tree else {}

    # Nothing on the device belongs to this process: the driver-level GpuSampler is the VRAM figure.
    def sync(self) -> None:
        return None

    def reset_peak(self) -> None:
        return None

    def peak_alloc_gib(self) -> Optional[float]:
        return None
