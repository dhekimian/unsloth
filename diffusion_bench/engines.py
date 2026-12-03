#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Serving engines (vLLM-Omni, SGLang Diffusion) for the ``vllm_omni`` / ``sglang_diffusion`` backends: their own
venv (or container), the server command line, the OpenAI-style media client, and the evidence their logs give.

Each engine pins its own torch (vLLM 0.34 = torch 2.14.0 cu130, SGLang 0.5.23 = torch 2.14.1 cu130), so it NEVER
shares Studio's or the baseline UI's environment: ``ensure()`` builds one venv per (engine, python, pins) under
$WORKSPACE/temp/diffusion_bench/venvs/ and refuses a target interpreter that is Studio's
(DIFFUSION_BENCH_STUDIO_PYTHON) or the one this harness runs in. Reuse instead of building:
DIFFUSION_BENCH_VLLM_OMNI_PYTHON / DIFFUSION_BENCH_SGLANG_PYTHON = an existing engine venv's python. A container
instead of a venv: options.engine_container = image (docker; not on Colab).

Fairness defaults (every engine, every arm): step caches off (vLLM-Omni ``--cache-backend none``, SGLang
``SGLANG_CACHE_DIT_ENABLED=0`` and ``enable_teacache: false`` per request), explicit steps / guidance / size / seed /
frames on every request, the batching arm named by options.engine_batching: "max1" (one request per diffusion
batch) or "on" (vLLM-Omni ``--max-num-seqs B``, SGLang ``--batching-mode dynamic --batching-max-size B
--batching-delay-ms D``; B = options.batch_max, default 16), every component GPU-resident (SGLang
``--performance-mode speed --offload-during-compile false``; a server log that still shows an offloaded component
fails the cell, see SGLANG_RESIDENT_FLAGS), torch.compile at each engine's own default unless options.engine_compile
says otherwise (ENGINE_COMPILE_DEFAULT: SGLang eager, vLLM-Omni compiled).

CLI (setup_vllm_omni.py / setup_sglang.py wrap it):
  python diffusion_bench/engines.py ensure vllm_omni [--dry-run]
  python diffusion_bench/engines.py command sglang --model krea/Krea-2-Turbo --batching on
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402

VENVS = C.WS / "temp" / "diffusion_bench" / "venvs"

# Pins (2026-11-25): vllm-omni 0.34.0 GA on PyPI (needs vllm 0.34.0, torch 2.14.0 + cu130); sglang 0.5.23 (torch
# 2.14.1, flashinfer cu13). DIFFUSION_BENCH_<ENGINE>_PACKAGES (space separated) overrides the package list, e.g. a
# git main for a model the release lacks; the override is part of the venv key.
ENGINES = {
    "vllm_omni": {
        "label": "vLLM-Omni", "python": "3.12", "torch_backend": "cu130", "torch_expect": "2.14.0",
        "packages": ["vllm==0.34.0", "vllm-omni==0.34.0"], "uv_args": [],
        "probe": ["vllm", "vllm_omni"], "dists": ["vllm", "vllm-omni", "torch", "diffusers", "transformers",
                                                   "flashinfer-python"],
        "health": "/health", "env_prefix": "VLLM_OMNI",
    },
    "sglang": {
        "label": "SGLang Diffusion", "python": "3.12", "torch_backend": "cu130", "torch_expect": "2.14.1",
        "packages": ["sglang[diffusion]==0.5.23"], "uv_args": ["--prerelease=allow"],
        "probe": ["sglang", "sglang.multimodal_gen"], "dists": ["sglang", "torch", "diffusers", "transformers",
                                                                 "flashinfer-python", "sglang-kernel"],
        "health": "/health", "env_prefix": "SGLANG",
    },
}
BACKEND_ENGINE = {"vllm_omni": "vllm_omni", "sglang_diffusion": "sglang"}
BATCHING_ARMS = ("max1", "on")
DEFAULT_BATCH_MAX = 16
_VIDEO_FAILED = ("failed", "error", "cancelled", "canceled")
SGLANG_BATCH_DELAY_MS = 5.0
# SGLang 0.5.23's default --performance-mode auto keeps only the DiT and VAE of an image model on the GPU and streams
# the text / image encoders layer by layer from pinned host memory on every request (server log: "Auto memory policy
# ... selects layerwise offload for text_encoder, image_encoder", "Layerwise offload summary: text_encoder (vram:
# 0.92 GB, host pinned: 6.77 GB)" for FLUX.2 klein 4B even with 177 GiB free), and offload_during_compile layerwise-
# offloads the DiT for its compile warmup, then dynamo.reset()s and recompiles on the first real request. The other
# stacks keep every component resident, so the resident arm asks SGLang for the same: ``--performance-mode speed``
# (its documented GPU-resident preset; explicit flags still win) and ``--offload-during-compile false``.
# options.engine_residency "auto" = the engine's own default placement (A/B only).
SGLANG_RESIDENT_FLAGS = ("--performance-mode", "speed", "--offload-during-compile", "false")
# torch.compile per engine when options.engine_compile is unset = the engine's own default. SGLang 0.5.23:
# ServerArgs.enable_torch_compile = False, and --performance-mode speed turns it on only for a model whose
# ModelDeploymentConfig sets speed_mode_enable_torch_compile_by_default (none does, FLUX.2 klein and Krea-2 included),
# so its default AND its speed preset are eager. Compiled (mode max-autotune-no-cudagraphs, dynamic=None hard-coded in
# runtime/utils/torch_compile.build_torch_compile_kwargs, no flag for dynamic shapes) is a labelled non-default tier:
# it specialises on the text length of models that do not pad the prompt (Krea-2: a new GEMM autotune set per new
# prompt length, 55 autotunes per cell up to dynamo's recompile limit). vLLM-Omni's default compiles (no
# --enforce-eager).
ENGINE_COMPILE_DEFAULT = {"sglang": False, "vllm_omni": True}
COMPILE_CACHE_MODES = ("fresh", "shared")
RESIDENCY_ARMS = ("resident", "auto")
# server-log lines that prove a component's weights live off the GPU (or are streamed) while serving
SGLANG_OFFLOAD_RE = re.compile(r"(?i)(Layerwise offload summary:[^\n]*|Layerwise offload ready for[^\n]*|"
                               r"Auto memory policy[^\n]*selects layerwise offload[^\n]*|"
                               r"Using layerwise offload components:[^\n]*|"
                               r"\b(?:dit|text_encoder|image_encoder|vae)_cpu_offload=True[^\n]*)")


def log(msg: str) -> None:
    # stderr: stdout of `engines.py ensure` is the JSON result (vm_setup.sh also reads it from --out)
    print(f"[diffusion_bench {time.strftime('%H:%M:%S')}] [engines] {msg}", file = sys.stderr, flush = True)


def spec(engine: str) -> dict:
    if engine not in ENGINES:
        raise KeyError(f"unknown engine {engine!r}; known: {sorted(ENGINES)}")
    e = dict(ENGINES[engine])
    over = os.environ.get(f"DIFFUSION_BENCH_{e['env_prefix']}_PACKAGES")
    if over:
        e["packages"] = over.split()
    return e


def venv_key(engine: str, python: str, packages: list, torch_backend: str) -> str:
    raw = json.dumps([engine, python, sorted(packages), torch_backend])
    return hashlib.sha1(raw.encode()).hexdigest()[:10]


def venv_dir(engine: str, python: Optional[str] = None) -> Path:
    e = spec(engine)
    py = python or e["python"]
    return VENVS / f"{engine}-py{py}-{venv_key(engine, py, e['packages'], e['torch_backend'])}"


def _bin(path: Path, name: str) -> Path:
    return path / ("Scripts" if os.name == "nt" else "bin") / (name + (".exe" if os.name == "nt" else ""))


def _foreign_python(py: str) -> Optional[str]:
    """Why ``py`` must not receive an engine install (Studio's venv, the baseline UI's, this harness's own), else
    None. An engine pins its own torch; installing it into another stack's venv would change what that stack runs."""
    # compare venv paths, never resolved interpreters: every uv venv's python is a symlink to one base python, so
    # resolve() made the engine venv "equal" to the baseline UI's (G4 trial, Nov 26)
    target = Path(os.path.abspath(py))
    for var in ("DIFFUSION_BENCH_STUDIO_PYTHON", "DIFFUSION_BENCH_BLINE_PYTHON"):
        v = os.environ.get(var)
        if v and Path(os.path.abspath(v)) == target:
            return f"{py} is {var} (another stack's venv)"
    if target == Path(os.path.abspath(sys.executable)):
        return f"{py} is the harness's own interpreter"
    if any(p.startswith(("studio-", "blineui-")) for p in target.parts):
        return f"{py} sits in a Studio / baseline-UI venv"
    return None


def install_commands(engine: str, path: Path, python: Optional[str] = None) -> list:
    e = spec(engine)
    uvx = shutil.which("uv") or "uv"
    py = _bin(path, "python")
    return [[uvx, "venv", "--seed", "--python", python or e["python"], str(path)],
            [uvx, "pip", "install", "--python", str(py), "--torch-backend", e["torch_backend"], *e["uv_args"],
             *e["packages"]]]


def probe(py: str, engine: str) -> dict:
    """Versions of the engine's packages and torch / CUDA inside its venv (no GPU needed)."""
    e = spec(engine)
    code = ("import json, importlib, importlib.metadata as m\n"
            f"mods = {e['probe']!r}\nfor x in mods: importlib.import_module(x)\n"
            "import torch\nout = {'torch': torch.__version__, 'torch_cuda': torch.version.cuda, 'dists': {}}\n"
            f"for d in {e['dists']!r}:\n"
            "    try: out['dists'][d] = m.version(d)\n    except Exception: out['dists'][d] = None\n"
            "print(json.dumps(out))")
    r = subprocess.run([py, "-c", code], capture_output = True, text = True, timeout = 600)
    if r.returncode != 0:
        raise RuntimeError(f"{engine} venv probe failed: {r.stderr.strip()[-1200:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def ensure(engine: str, python: Optional[str] = None, dry_run: bool = False, **_) -> dict:
    """{"engine", "python", "venv", "bin", "versions", ...}: the engine's own venv, built once and reused."""
    e = spec(engine)
    reuse = os.environ.get(f"DIFFUSION_BENCH_{e['env_prefix']}_PYTHON")
    if reuse:
        why = _foreign_python(reuse)
        if why:
            raise RuntimeError(f"refusing {engine} python {reuse}: {why}")
        path = Path(reuse).parent.parent
        marker = path / ".diffusion_bench.json"
        if marker.exists():  # built by ensure() (vm_setup.sh): its recorded versions, no import probe per cell
            return {**json.loads(marker.read_text()), "python": reuse, "reused": True}
        info = {"engine": engine, "python": reuse, "venv": str(path), "reused": True, "packages": e["packages"]}
        if not dry_run:
            info["versions"] = probe(reuse, engine)
        return info
    path = venv_dir(engine, python)
    py = _bin(path, "python")
    marker = path / ".diffusion_bench.json"
    cmds = install_commands(engine, path, python)
    if dry_run:
        return {"engine": engine, "python": str(py), "venv": str(path), "dry_run": True, "exists": marker.exists(),
                "packages": e["packages"], "torch_backend": e["torch_backend"], "torch_expect": e["torch_expect"],
                "commands": [shlex.join(c) for c in cmds]}
    if py.exists() and marker.exists():
        info = json.loads(marker.read_text())
        if subprocess.run([str(py), "-c", "import torch"], capture_output = True).returncode == 0:
            return info
    VENVS.mkdir(parents = True, exist_ok = True)
    env = {**os.environ, "VIRTUAL_ENV": str(path)}
    env.pop("UV_EXCLUDE_NEWER", None)
    for i, cmd in enumerate(cmds):
        if i == 0 and py.exists():
            continue
        log("$ " + shlex.join(cmd))
        subprocess.run(cmd, check = True, env = env, stdout = sys.stderr)  # uv's install log never reaches stdout
    versions = probe(str(py), engine)
    if not str(versions.get("torch", "")).startswith(e["torch_expect"]):
        log(f"WARNING: {engine} resolved torch {versions.get('torch')} (pin {e['torch_expect']})")
    info = {"engine": engine, "python": str(py), "venv": str(path), "packages": e["packages"],
            "torch_backend": e["torch_backend"], "versions": versions, "built": time.strftime("%FT%TZ", time.gmtime())}
    marker.write_text(json.dumps(info, indent = 1))
    return info


# ---------------------------------------------------------------------------------------------- server command
def batching_config(engine: str, opts: dict) -> dict:
    """The batching arm this cell runs: {"arm", "max_batch", "flags", ...}. "max1" = one request per diffusion
    batch; "on" = the engine's own request batching up to options.batch_max."""
    arm = str(opts.get("engine_batching") or "max1")
    if arm not in BATCHING_ARMS:
        raise ValueError(f"options.engine_batching must be one of {BATCHING_ARMS}, got {arm!r}")
    bmax = 1 if arm == "max1" else int(opts.get("batch_max") or DEFAULT_BATCH_MAX)
    if engine == "vllm_omni":
        flags = ["--max-num-seqs", str(bmax)]
        if arm == "on" and opts.get("step_execution"):
            flags.append("--step-execution")
        return {"arm": arm, "max_batch": bmax, "flags": flags, "step_execution": bool(opts.get("step_execution"))}
    delay = 0.0 if bmax == 1 else float(opts.get("batch_delay_ms", SGLANG_BATCH_DELAY_MS))
    flags = ["--batching-mode", "dynamic", "--batching-max-size", str(bmax)]
    if bmax > 1:
        flags += ["--batching-delay-ms", f"{delay:g}"]
    return {"arm": arm, "max_batch": bmax, "flags": flags, "delay_ms": delay}


def server_command(engine: str, bin_dir: Path, model: str, ports: dict, opts: dict) -> tuple:
    """(argv, env additions, resolved launch facts) for one engine server. ``ports`` = {"http", "aux1", "aux2"}."""
    bc = batching_config(engine, opts)
    compile_opt = opts.get("engine_compile")
    compile_on = ENGINE_COMPILE_DEFAULT[engine] if compile_opt is None else compile_opt is not False
    attn = opts.get("attention_backend")
    extra = opts.get("engine_args") or []
    extra = shlex.split(extra) if isinstance(extra, str) else [str(x) for x in extra]
    env = {"SGLANG_CACHE_DIT_ENABLED": "0"} if engine == "sglang" else {}
    residency = str(opts.get("engine_residency") or "resident")
    if residency not in RESIDENCY_ARMS:
        raise ValueError(f"options.engine_residency must be one of {RESIDENCY_ARMS}, got {residency!r}")
    if engine == "vllm_omni":
        argv = [str(bin_dir / "vllm"), "serve", model, "--omni", "--host", "127.0.0.1", "--port", str(ports["http"]),
                "--cache-backend", "none", *bc["flags"]]
        if not compile_on:
            argv.append("--enforce-eager")
        if attn:
            argv += ["--diffusion-attention-backend", str(attn)]
    else:
        argv = [str(bin_dir / "sglang"), "serve", "--model-path", model, "--num-gpus", "1", "--host", "127.0.0.1",
                "--port", str(ports["http"]), "--master-port", str(ports["aux1"]), "--scheduler-port",
                str(ports["aux2"]), *bc["flags"]]
        if compile_on:
            argv.append("--enable-torch-compile")  # StoreBoolean with nargs="?": the bare flag is True
        if residency == "resident":
            # --offload-during-compile only matters with compile on; passed either way so the argv is one shape
            argv += list(SGLANG_RESIDENT_FLAGS)
        if attn:
            argv += ["--attention-backend", str(attn)]
        argv += sglang_path_flags(opts, compile_on)
    argv += extra
    facts = {"engine": engine, "model": model, "batching": bc, "compile": compile_on,
             **({"bcg_requested": opts.get("engine_bcg"), "warmup": sglang_warmup_of(argv)} if engine == "sglang"
                else {}),
             "compile_source": "engine default" if compile_opt is None else "options.engine_compile",
             "attention_backend_requested": attn, "step_cache": "off", "extra_args": extra}
    if engine == "sglang":
        facts["residency"] = residency
    return argv, env, facts


def sglang_path_flags(opts: dict, compile_on: bool) -> list:
    """SGLang's own server warmup, pinned to EXACTLY the timed shape (sgl-project/sglang#53312: breakable CUDA graphs
    are captured only at the warmup request's resolution, frame count and quality level, and a request of another
    shape runs eager while the log still shows a capture). In sglang 0.5.23 `sglang serve` defaults warmup_mode to
    "server" (entrypoints/cli/serve.py:41) and its synthetic request takes the model's default size and steps (the Nov
    26-27 klein cells warmed at 1024x1024, 2/4 steps); BCG resolves on by default for LTX2TwoStagePipeline on a resident
    >=130 GiB card at batch max 1 (server_args.py:868-904) and captures that default warmup shape only (:773-800,
    :918-943). So every cell keeps SGLang's default path (BCG left to SGLang unless options.engine_bcg pins it) and
    warms at the timed width x height, frames and steps / guidance (options.timed_shape); the window then reads which
    path served (EngineBackend.window_facts)."""
    out = ["--warmup-mode", "server"]
    if opts.get("engine_bcg") is not None:
        out += ["--enable-breakable-cuda-graph", "true" if opts["engine_bcg"] else "false"]
    ts = opts.get("timed_shape") or {}
    if ts.get("width") and ts.get("height"):
        out += ["--warmup-resolutions", f"{int(ts['width'])}x{int(ts['height'])}"]
    if ts.get("frames"):
        out += ["--warmup-num-frames", str(int(ts["frames"]))]
    sp = {k: v for k, v in (("num_inference_steps", ts.get("steps")), ("guidance_scale", ts.get("guidance")))
          if v is not None}
    if sp:
        out += ["--warmup-sampling-params", json.dumps(sp, sort_keys = True)]
    return out


def sglang_warmup_of(argv: list) -> dict:
    """The warmup / BCG flags an SGLang argv carries (the record states what was asked)."""
    keys = ("--enable-breakable-cuda-graph", "--warmup-mode", "--warmup-resolutions", "--warmup-num-frames",
            "--warmup-sampling-params")
    return {k.lstrip("-"): argv[i + 1] for i, k in enumerate(argv[:-1]) if k in keys}


def container_command(image: str, argv: list, env: dict, gpu: Optional[str], hf_home: Optional[str]) -> list:
    """docker run wrapper for the same server argv (the engine binary inside the image is on PATH)."""
    cmd = ["docker", "run", "--rm", "--network", "host", "--ipc", "host",
           "--gpus", f"device={gpu}" if gpu not in (None, "") else "all"]
    for k, v in env.items():
        cmd += ["-e", f"{k}={v}"]
    if hf_home:
        cmd += ["-v", f"{hf_home}:/root/.cache/huggingface", "-e", "HF_HOME=/root/.cache/huggingface"]
    return cmd + [image, Path(argv[0]).name, *argv[1:]]


# ---------------------------------------------------------------------------------------------- log evidence
# attention backend, most specific first: a per-component line for the DiT, a "Using X attention backend" line, a
# vLLM-Omni selector line; the server_args dump ("attention_backend": null) is never a pick
ATTN_RE = [re.compile(r"(?i)attention backends? for (?:the )?(?:transformer|dit|denoiser)\s*[:=]\s*([A-Za-z0-9_]+)"),
           re.compile(r"(?i)\busing\s+([A-Za-z0-9_]+)\s+attention backend"),
           re.compile(r"(?i)resolved diffusion attention backend\s*'([A-Za-z0-9_]+)'"),  # vLLM-Omni selector
           re.compile(r"(?i)selected_backend\s*=\s*['\"]?([A-Za-z0-9_]+)"),
           re.compile(r"(?i)(?:using|selected|chose|picked)[^\n]{0,40}?attention backend\s*[:=]?\s*([A-Za-z][A-Za-z0-9_]+)")]
LOG_FACTS = {"compile": re.compile(r"(?i)(torch\.compile|regional compil|enable_torch_compile)[^\n]{0,120}"),
             "cache": re.compile(r"(?i)(teacache|cache[-_ ]dit|cache_backend)[^\n]{0,120}"),
             "batching": re.compile(r"(?i)(max_num_seqs|batching[_ -](mode|max[_ ]size|delay))[^\n]{0,120}"),
             "offload": re.compile(r"(?i)(cpu[_ ]offload|layerwise[_ ]offload)[^\n]{0,120}"),
             "dtype": re.compile(r"(?i)\b(dtype|precision)\b[^\n]{0,80}(bfloat16|bf16|float16|fp8|nvfp4|int8)"),
             # SGLang breakable CUDA graphs: enabled / captured / a request level with no captured graph (#53312)
             "bcg": re.compile(r"\[Diffusion BCG\][^\n]{0,160}|has no captured breakable CUDA graphs[^\n]{0,80}")}


def offload_evidence(engine: str, text: str) -> list:
    """Server-log lines saying a component is offloaded / streamed from host memory (SGLang only; [] = all resident
    as far as the log says)."""
    if engine != "sglang":
        return []
    return [m.group(0).strip()[:240] for m in SGLANG_OFFLOAD_RE.finditer(text)][:8]


def log_evidence(text: str) -> dict:
    """Attention backend and engine settings as the server log states them (first matching lines kept)."""
    out: dict = {"attention_backend": None, "attention_lines": []}
    lines = [ln for ln in text.splitlines() if "attention" in ln.lower() and "backend" in ln.lower()
             and "server_args" not in ln]
    out["attention_lines"] = [ln.strip()[:300] for ln in lines[:6]]
    for rx in ATTN_RE:
        hit = next((m.group(1) for ln in lines for m in [rx.search(ln)] if m and m.group(1).lower() not in
                    ("for", "the", "to", "is", "none", "null", "config")), None)
        if hit:
            out["attention_backend"] = hit
            break
    for key, rx in LOG_FACTS.items():
        hits = [m.group(0).strip()[:200] for m in rx.finditer(text)][:4]
        if hits:
            out[f"{key}_lines"] = hits
    return out


# ---------------------------------------------------------------------------------------------- OpenAI media client
# PNG encode parity: stack defaults differ (vLLM-Omni 0.34.0 / SGLang 0.5.23 -> 0 stored, Studio 1, baseline UI
# SaveImage 4), and a 2048^2 level-1 PNG adds ~0.13 s per image to the wall clock vs a stored one, so all are pinned.
PNG_LEVEL_DEFAULT = 1


def vllm_omni_png_level(output_compression) -> int:
    """vLLM-Omni 0.34.0's PNG compress_level for a request's output_compression (field default 100)."""
    oc = 100 if output_compression is None else int(output_compression)
    return max(0, min(9, 9 - oc // 11))


def sglang_png_level(output_compression) -> int:
    """SGLang Diffusion 0.5.23's PNG compress_level for a request's output_compression (None and 75 = 0)."""
    if output_compression is None or int(output_compression) == 75:
        return 0
    return max(0, min(9, round(int(output_compression) / 100 * 9)))


ENGINE_PNG_LEVEL = {"vllm_omni": vllm_omni_png_level, "sglang": sglang_png_level}


def png_pin_level(opts: dict) -> Optional[int]:
    """The zlib level every stack is asked to write (options.png_compress_level), None = engine defaults."""
    v = (opts or {}).get("png_compress_level", PNG_LEVEL_DEFAULT)
    if v is None or str(v).lower() in ("engine", "default", "none"):
        return None
    lvl = int(v)
    if not 0 <= lvl <= 9:
        raise ValueError(f"options.png_compress_level {v!r} is not a zlib level 0-9")
    return lvl


def png_compression_for(engine: str, level: int) -> Optional[int]:
    """Middle output_compression mapping to ``level`` (robust to upstream edge rounding); None = no mapping."""
    f = ENGINE_PNG_LEVEL.get(engine)
    if f is None:
        return None
    hits = [oc for oc in range(101) if f(oc) == level]
    return hits[len(hits) // 2] if hits else None


def png_pin(engine: str, body: dict, opts: dict) -> dict:
    """What the final body asks ``engine`` to write; read from the body so an engine_request override is caught."""
    want = png_pin_level(opts)
    f = ENGINE_PNG_LEVEL.get(engine)
    oc = body.get("output_compression")
    lvl = f(oc) if f is not None else None
    return {"requested": want, "level": lvl, "output_compression": oc,
            "pinned": bool(want is not None and lvl == want),
            "source": f"{engine} output_compression={oc} -> compress_level {lvl}" if f else f"{engine}: no mapping"}


# zlib header FLEVEL (RFC 1950) -> the levels zlib writes it for; 0 is split by the first deflate block's type
_ZLIB_FLEVEL = {0: "0-1", 1: "2-5", 2: 6, 3: "7-9"}
_PNG_FILTERS = ("none", "sub", "up", "average", "paeth")
_PNG_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}


def png_facts(data: bytes, rows: int = 16) -> Optional[dict]:
    """PNG encoding from its header + first rows: level is an int or an unsplittable class ("0-1", "2-5", "7-9").
    None = not a PNG."""
    import struct
    import zlib

    if not data or data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos, ihdr, idat = 8, None, bytearray()
    need = None
    while pos + 8 <= len(data):
        n, tag = struct.unpack(">I4s", data[pos: pos + 8])
        chunk = data[pos + 8: pos + 8 + n]
        if tag == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", chunk[:13])
        elif tag == b"IDAT":
            idat += chunk
            if need is not None and len(idat) >= need:
                break
            need = 1 << 16
        elif tag == b"IEND":
            break
        pos += 12 + n
    if ihdr is None or len(idat) < 3:
        return {"level": None, "reason": "no IHDR / IDAT"}
    w, _h, depth, ctype, _comp, _filt, interlace = ihdr
    flevel = idat[1] >> 6
    btype = (idat[2] >> 1) & 3
    # a stored first block is level 0, or level 1 on data deflate cannot shrink (zlib stores such blocks): "0-1"
    level = ("0-1" if btype == 0 else 1) if flevel == 0 else _ZLIB_FLEVEL[flevel]
    out = {"level": level, "flevel": flevel, "first_block": ("stored", "fixed", "dynamic", "reserved")[btype],
           "bytes": len(data)}
    if not interlace and ctype in _PNG_CHANNELS:
        stride = 1 + (w * _PNG_CHANNELS[ctype] * depth + 7) // 8
        try:
            raw = zlib.decompressobj().decompress(bytes(idat), stride * rows)
        except zlib.error:
            raw = b""
        counts: dict = {}
        for i in range(0, len(raw) - stride + 1, stride):
            name = _PNG_FILTERS[raw[i]] if raw[i] < 5 else str(raw[i])
            counts[name] = counts.get(name, 0) + 1
        out["filters_head"] = counts
    return out


def decode_image_bytes(data: bytes) -> tuple:
    """(PIL image, {"decode_s", "png"}): client decode timed apart from the request wall clock."""
    from studio_client import decode_png

    facts = png_facts(data)
    t = time.perf_counter()
    img = decode_png(data)
    return img, {"decode_s": time.perf_counter() - t, "png": facts}


def client_decode_extra(infos: list, pin: Optional[dict] = None) -> dict:
    """Render.extra: summed decode_s, and image 0's png facts + the request's pin."""
    if not infos:
        return {}
    out = {"decode_s": round(sum(float(i.get("decode_s") or 0.0) for i in infos), 4)}
    png = dict(infos[0].get("png") or {}) if infos[0].get("png") else None
    if png is not None:
        if pin is not None:
            png["pin"] = pin
        levels = sorted({str(i["png"].get("level")) for i in infos if i.get("png")})
        if len(levels) > 1:
            png["levels_in_response"] = levels
        out["png"] = png
    return out


class EngineHTTPError(RuntimeError):
    def __init__(self, method: str, url: str, status: int, body: str):
        super().__init__(f"{method} {url} -> HTTP {status}: {body[:800]}")
        self.status, self.body = status, body


def _multipart(fields: dict) -> tuple:
    boundary = "dbench" + uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        if v is None:
            continue
        val = json.dumps(v) if isinstance(v, (dict, list)) else (str(v).lower() if isinstance(v, bool) else str(v))
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{val}\r\n")
    body = ("".join(parts) + f"--{boundary}--\r\n").encode()
    return body, f"multipart/form-data; boundary={boundary}"


class MediaClient:
    """One client per worker thread (urllib opens a connection per request; nothing shared across threads)."""

    def __init__(self, base_url: str, token: Optional[str] = None, timeout: float = 3600):
        self.base_url, self.token, self.timeout = base_url.rstrip("/"), token, timeout

    def request(self, method: str, path: str, body=None, raw: bool = False, timeout: Optional[float] = None,
                content_type: str = "application/json"):
        data = None
        headers = {}
        if body is not None:
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            headers["Content-Type"] = content_type
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        url = self.base_url + path
        req = urllib.request.Request(url, data = data, method = method, headers = headers)
        try:
            with urllib.request.urlopen(req, timeout = timeout or self.timeout) as r:
                payload = r.read()
        except urllib.error.HTTPError as exc:
            raise EngineHTTPError(method, url, exc.code, exc.read().decode(errors = "replace")) from None
        return payload if raw else (json.loads(payload) if payload else {})

    def healthy(self, path: str = "/health") -> bool:
        try:
            self.request("GET", path, raw = True, timeout = 5)
            return True
        except Exception:  # noqa: BLE001
            return False

    def image(self, body: dict) -> tuple:
        """(PIL image, response without the base64 payload) from POST /v1/images/generations."""
        imgs, meta = self.images(body)
        return imgs[0], meta

    def images(self, body: dict) -> tuple:
        """([PIL image, ...] in data[] order, response without the base64 payloads). A body with "n": B must come
        back with B images (request_batch): fewer is an error, never a smaller batch counted as B."""
        res = self.request("POST", "/v1/images/generations", body)
        data = res.get("data") or [{}]
        out, infos = [], []
        for d in data:
            b64 = d.get("b64_json")
            if not b64:
                raise RuntimeError(f"image response without b64_json: {json.dumps(res)[:400]}")
            t = time.perf_counter()
            raw = base64.b64decode(b64)
            b64_s = time.perf_counter() - t
            img, info = decode_image_bytes(raw)
            info["decode_s"] += b64_s
            out.append(img)
            infos.append(info)
        self.last_decode = infos
        want = int(body.get("n") or 1)
        if len(out) < want:
            raise RuntimeError(f"asked {want} images, got {len(out)}")
        meta = {k: v for k, v in res.items() if k != "data"}
        meta["item"] = {k: v for k, v in data[0].items() if k != "b64_json"}
        if len(data) > 1:
            meta["items"] = [{k: v for k, v in d.items() if k != "b64_json"} for d in data]
        return out, meta

    def video(self, fields: dict, poll_s: float = 0.25, timeout: float = 7200, multipart: bool = True) -> tuple:
        """(frames uint8 [T,H,W,3], fps, job record, t_start) from the OpenAI videos job API: POST /v1/videos, poll
        GET /v1/videos/{id} to a terminal status, GET /v1/videos/{id}/content. t_start = first poll that saw the job
        leave "queued" for a running status (None when never observed executing)."""
        if multipart:
            body, ctype = _multipart(fields)
            job = self.request("POST", "/v1/videos", body, content_type = ctype)
        else:
            job = self.request("POST", "/v1/videos", {k: v for k, v in fields.items() if v is not None})
        vid = job.get("id")
        if not vid:
            raise RuntimeError(f"video job without id: {json.dumps(job)[:400]}")
        deadline, t_start = time.time() + timeout, None
        while True:
            job = self.request("GET", f"/v1/videos/{vid}", timeout = 60)
            st = str(job.get("status") or "").lower()
            done = st in ("completed", "succeeded", "success", "done")
            # only a poll that saw it executing dates the start: queued -> completed between polls stays unknown
            if t_start is None and not done and st not in ("", "queued", "pending", *_VIDEO_FAILED):
                t_start = time.time()
            if done:
                break
            if st in _VIDEO_FAILED:
                raise RuntimeError(f"video job {vid} {st}: {json.dumps(job.get('error') or job)[:600]}")
            if time.time() > deadline:
                raise TimeoutError(f"video job {vid} not finished in {timeout}s: {st}")
            time.sleep(poll_s)
        from studio_client import decode_mp4

        frames, fps = decode_mp4(self.request("GET", f"/v1/videos/{vid}/content", raw = True, timeout = 600))
        return frames, fps, job, t_start


def request_batch(opts: dict) -> int:
    """options.request_batch: images per request (one user asking for B images in one request), default 1."""
    try:
        return max(1, int((opts or {}).get("request_batch") or 1))
    except (TypeError, ValueError):
        return 1


def image_body(engine: str, cell: dict, row: dict, steps: int) -> dict:
    """The /v1/images/generations body: every setting explicit (never the engine default)."""
    w, h = int(cell.get("width") or 1024), int(cell.get("height") or 1024)
    opts = cell.get("options") or {}
    # options.request_batch = B: one request for B images from one seed. SGLang maps n to num_outputs_per_prompt
    # (sglang 0.5.23 runtime/entrypoints/openai/image_api.py:321, seeds base + i: pipelines_core/request_utils.py:39)
    # and returns every image in data[] (image_api.py:375); vLLM-Omni likewise (vllm_omni 0.34.0
    # entrypoints/openai/api_server.py:2490 num_outputs_per_prompt = request.n, data[] per image :2330-2341)
    body = {"prompt": row["prompt"], "n": request_batch(opts), "size": f"{w}x{h}", "response_format": "b64_json",
            "num_inference_steps": int(steps), "guidance_scale": float(cell.get("guidance") or 0.0),
            "seed": int(row["seed"])}
    if cell.get("negative_prompt"):
        body["negative_prompt"] = cell["negative_prompt"]
    # One encoding for every stack: engines default to different ones (PNG vs JPEG q75), which moves
    # the server encode and client decode cost between arms. PNG unless the cell asks otherwise, so
    # LPIPS still scores lossless pixels.
    fmt = str(cell.get("output_format") or opts.get("output_format") or "png").lower()
    body["output_format"] = fmt
    if fmt != "png":
        q = cell.get("output_compression", opts.get("output_compression"))
        body["output_compression"] = 75 if q is None else int(q)
    else:
        # pin the PNG zlib level (see png_pin)
        lvl = png_pin_level(opts)
        oc = png_compression_for(engine, lvl) if lvl is not None else None
        if oc is not None:
            body["output_compression"] = oc
    if engine == "sglang":
        body.update({"width": w, "height": h, "enable_teacache": False})
    body.update(dict(opts.get("engine_request") or {}))
    # a card's engine "request": {"guidance_scale": null} drops the field (vLLM-Omni's FLUX.3 flow-map pipeline
    # answers 400 to any guidance_scale, even 1.0)
    return {k: v for k, v in body.items() if v is not None}


def video_fields(engine: str, cell: dict, row: dict, steps: int) -> dict:
    w, h = int(cell.get("width") or 1280), int(cell.get("height") or 704)
    opts = cell.get("options") or {}
    out = {"prompt": row["prompt"], "size": f"{w}x{h}", "width": w, "height": h, "num_frames": cell.get("frames"),
           "fps": cell.get("fps"), "num_inference_steps": int(steps),
           "guidance_scale": float(cell.get("guidance") or 0.0), "seed": int(row["seed"]),
           "negative_prompt": cell.get("negative_prompt") or None}
    if engine == "sglang":
        out["enable_teacache"] = False
    ar = opts.get("engine_aspect_ratio")
    if ar:
        out["aspect_ratio"] = nearest_aspect_ratio(w, h, ar.get("names") or [])
    out.update(dict(opts.get("engine_request") or {}))
    return {k: v for k, v in out.items() if v is not None}


def nearest_aspect_ratio(w: int, h: int, names: list) -> "str | None":
    """Named ratio closest to w:h in log space; vLLM-Omni t2va needs one, but width/height still set the canvas."""
    import math

    def val(n):
        a, b = str(n).split(":")
        return float(a) / float(b)

    return min(names, key = lambda n: abs(math.log(val(n)) - math.log(w / h))) if names and w and h else None


def main() -> int:
    ap = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest = "cmd", required = True)
    e = sub.add_parser("ensure")
    e.add_argument("engine", choices = sorted(ENGINES))
    e.add_argument("--python", default = None)
    e.add_argument("--dry-run", action = "store_true", help = "print the venv path and install commands; build nothing")
    e.add_argument("--out", help = "also write the JSON here (stdout carries the install log too)")
    c = sub.add_parser("command")
    c.add_argument("engine", choices = sorted(ENGINES))
    c.add_argument("--model", required = True)
    c.add_argument("--batching", choices = BATCHING_ARMS, default = "max1")
    c.add_argument("--batch-max", type = int, default = DEFAULT_BATCH_MAX)
    c.add_argument("--port", type = int, default = 30000)
    args = ap.parse_args()
    if args.cmd == "ensure":
        info = ensure(args.engine, python = args.python, dry_run = args.dry_run)
        if args.out:
            Path(args.out).write_text(json.dumps(info, indent = 1))
        print(json.dumps(info, indent = 1))
        return 0
    path = venv_dir(args.engine)
    argv, env, facts = server_command(args.engine, _bin(path, "python").parent, args.model,
                                      {"http": args.port, "aux1": args.port + 5, "aux2": args.port + 7},
                                      {"engine_batching": args.batching, "batch_max": args.batch_max})
    print(json.dumps({"argv": argv, "cmdline": shlex.join(argv), "env": env, "facts": facts}, indent = 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
