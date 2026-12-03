#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Build a run plan from models x arms x targets: per-VM ABBA blocks, A/A pairs, trial cells, lanes, estimates.

  python diffusion_bench/plan.py REQUEST.json --out PLAN.json [--dry-run] [--cards-dir DIR]
  python diffusion_bench/plan.py REQUEST.json --dry-run          # list only, writes nothing

REQUEST.json:
  {
    "name": "validation_r1",
    "revisions": {"unsloth_sha": "<40 hex>", "bline_ref": "v0.45.4"},     # required for remote targets
    "models": ["qwen-image-2.1", {"family": "flux3-klein", "formats": ["int8"], "n": 3},
               {"family": "wan2.2-5b", "frames": 41}],                     # frames: a short clip on every arm
    "arms": [{"stack": "studio", "format": "int8", "tier": "default"},
             {"stack": "blineui", "format": "int8"},
             {"stack": "studio", "format": "int8", "budget_gib": 12}],     # budget arms pair with same-budget arms
    "targets": ["colab:L4", {"name": "kaggle:T4x2", "lane_mode": "same_stack"},
                {"name": "local:B200", "purpose": "quality"}, "amd:gfx1151-linux", "mac:macos-15", "cpu"],
    "repeats": 3,               # timed runs per arm, at least 3 (rounded up to whole ABBA blocks)
    "n": 5, "warmup": 1,        # renders per run (each a new prompt + seed), warm-ups outside the timed set
    "short_n": 1,               # same-prompt full / short-step render pairs per run (steady s/image, derived s/step)
    "negative_control": true,   # + one Studio parity probe with a changed step count per comparison: the gate must
                                # VOID it against the baseline probe (proves the gate can fail on real records)
    "account": "michael",       # Colab account (optional; launcher arg otherwise)
    "returning": true,          # + a returning-user set per arm (every stack): launch 1 primes one warm home and is
                                # discarded, launches 2 and 3 are recorded ({"launches": N} for more warm repeats);
                                # also per model entry
    "page_cache": "keep",       # or "drop": every cell drops its weight files' clean pages before its load (both
                                # stacks); either way each record says how much of them was cached (page_cache)
    "reference": "bf16"         # + one untimed bf16 reference run per stack per comparison (same prompts, seeds and
                                # settings as the timed runs, after them on the same VM): report.py scores every
                                # quantised arm against its OWN stack's reference (LPIPS / SSIM / PSNR) without a
                                # full timed bf16 pair. A card / target that cannot run bf16 is a NOT_RUN line
  }

Preflight (the external tester's matrix before a build is handed over: engagement + quick timing, Studio only):

  python diffusion_bench/plan.py --preflight <tester package dir> --base-sha <last tester-measured Studio> \
      --head-sha <build to hand over> [--cards colab:L4,colab:A100-40,colab:T4,colab:G4] [--workloads H1,K1] \
      [--set H1.frames=41] --out PLAN.json

  Reads the package's bench/configs.json (Studio load / generate bodies) and bench/bench.py WORKLOADS (read with
  ast, never imported), optionally a plans/*.txt (--tester-plan) for the cells it runs; one comparison per
  workload x card with a base and a head Studio arm (base = options.studio_src at --base-sha, run with the head
  install's venv; head = the VM's install at --head-sha), mirrored B H H B in fresh processes (2 runs per arm; the
  base arm's spread is the A/A band), the tester's render count per run (a cold render, its --n-warm warm-ups and
  its --n-new timed new-prompt renders, from the package plans, else TESTER_CADENCE; --warmup overrides the renders
  before the timed ones) sent back to back as its bench.py sends them (--cadence gapped: an idle spell before each
  render instead), every arm from an empty Studio home and verdict cache, the tester's load body as the load (its
  model_path, its other keys in options.load, no speed_mode, no transformer / encoder quant pin), loads online. report.py then prints the preflight table: lever fingerprint
  base vs head, the kernels that served the TIMED renders (timed_kernels.py: int8 GEMM CUTLASS vs a starved deferred
  race, INT8 attention modules and exact-start steps, from the server log between the first and last timed request)
  and steady new-prompt s/step per cell, flagged on a lost lever, a starved race, a gap in the cadence or a slowdown
  outside the A/A band.

Concurrent clients (the multi-user claim; run_cell options.concurrency, concurrency.py):

    "concurrency": [1, 4, 16],          # one comparison per level per model x target (id suffix _c<N>), ABBA per level
    "concurrency_aa": [1, 16],          # levels whose arms run twice (one mirrored block: the A/A band); others once
    "requests_per_client": {"image": 4, "video": 2}, "max_clients_video": 16, "max_requests_video": 16,
    "concurrency_warmup_rounds": 1,     # untimed N-request round before each window (first-time batch shapes)
    "cool_to_c": 45,                    # every cell cools to this before its load and again before its window
    "arms": [{"stack": "studio", "backend": "studio_http", "studio_src": "<checkout path>"},   # coalescing on
             {"stack": "blineui"},
             {"stack": "vllm_omni", "batching": "both"},   # "both" = a batch-max-1 arm and a batching-on arm
             {"stack": "sglang", "batching": "both"}]
    An arm's "levels": [4, 16] runs it at those levels only; "tier_label" names a non-default Studio tier.
    An arm's "aa_levels": [16] limits its A/A repeat to those levels (it runs once at the other A/A levels).
    An arm's "not_run_families": {family: reason} plans it NOT_RUN for those models with that reason (any stack).
    A card's engines.<stack>.not_run_targets {target: reason} plans the arm NOT_RUN on that target;
    not_run_targets_compiled does so only for an arm with options.engine_compile true (a compiled tier).

  The engines (vllm_omni, sglang) take their model from the card's ``engines.<stack>`` block (repo, formats,
  precision, request overrides); a card with no block or ``supported: false`` is NOT_RUN with the reason. Arms of
  every format share one comparison per level (the throughput table labels each arm's format); a Studio arm runs over
  HTTP (studio_http: the in-process backend has no concurrent path), its ``studio_src`` checkout path is passed as is
  on a local target and, on a remote one, resolved to its HEAD commit, which must equal revisions.unsloth_sha (the VM
  installs a pushed commit).

Scheduling rules (each one a past mistake):
  - every arm of a comparison (one family x budget on one target) runs on the SAME VM and the same lane (GPU);
    a pair across VMs is never valid, and a pair is valid only with clocks within 3% (the reporter checks);
  - arms run in mirrored blocks: S C C S for two stacks (A B C C B A for three), ceil(repeats / 2) blocks, a fresh
    process per run; inside every block each stack's two runs are its A/A pair (arm.aa_of names the first);
  - Kaggle T4x2: two lanes (one T4 + half the CPUs each). lane_mode "same_stack" (default) runs the two lanes in
    lockstep ONLY when their queues are mirrored (the same stack / format / arm / family sequence: every run's
    neighbour is a run of the same kind), else the VM falls back to serial (one cell at a time), so concurrency
    never differs between the arms of a comparison; "serial" never runs two cells at once. Each run records its
    neighbour (options.target.concurrent_with). A VM's packed work is capped as if serial;
  - a trial cell (n=1, untimed) first on every lane of every VM: if one fails the VM driver stops before any timed
    cell;
  - local:B200 is parity / quality only: a timing arm there is refused;
  - a format the target cannot run (fp8 on T4 / A100, nvfp4 off G4 / B200) is NOT_RUN with the reason. The dense
    "bf16" / "fp16" formats on an fp16-only card (T4, sm75) run at fp16 compute on BOTH stacks (the card's
    formats.<fmt>.planning.on_fp16_only, default "fp16"): options.dense_dtype = "fp16" on every arm, recorded and
    checked by the parity gate, never refused;
  - card hints per target: ``min_vram_gib`` refuses only a format never measured on the target's GPU (a measured
    est_s_per_render means it ran there); ``min_host_ram_gib`` is always held against THIS target's host RAM
    (Colab T4 12.7 GB is not Kaggle T4x2 29 GB);
  - a timed comparison left with one stack (every baseline arm blocked) is NOT_RUN, not timed alone (an arm with
    "solo": true is timed anyway).

Output: PLAN.json, and cases.json beside it (report.py's expected case set: every planned run but the trial
cells, with comparison, arm, block, repeat, prompt ids and seeds). PLAN.json = {"cells": [...run_cell cells with options.target / options.arm...], "vms": [...slots...],
"comparisons", "not_run", "estimate", "revisions"}. matrix.py --plan PLAN.json --vm ID runs one VM's cells in
order (single lane); targets/vm_driver.py runs them on a rented VM (lanes, trial gate, artifact).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common as C  # noqa: E402
import mirror  # noqa: E402
from targets import slug, target_info  # noqa: E402

STACK_ORDER = ("studio", "blineui", "sdcpp", "diffusers", "vllm_omni", "sglang")
STACK_SHORT = {"studio": "s", "blineui": "c", "sdcpp": "sd", "diffusers": "d", "vllm_omni": "vo", "sglang": "sg"}
# serving engines: stack -> (backend, label); their model mapping is the card's engines.<stack> block
ENGINE_STACKS = {"vllm_omni": ("vllm_omni", "vLLM-Omni"), "sglang": ("sglang_diffusion", "SGLang Diffusion")}
BATCHING_SHORT = {"max1": "bm1", "on": "bon"}
PURPOSES = ("timing", "quality", "parity")
# Format -> compute dtype it needs from the card (bf16 weights on a T4 run as fp16 on both stacks: no bf16 there).
FORMAT_DTYPE = {"bf16": "bf16", "fp16": "fp16", "int8": None, "fp8": "fp8", "nvfp4": "nvfp4", "gguf": None,
                "auto": None}  # auto: Studio's own default precision choice on that card (the record says what ran)
DENSE_FORMATS = ("bf16", "fp16")
MIN_COMPUTE_CAP = {"fp8": "8.9", "nvfp4": "10.0"}  # NVIDIA capability a format's kernels need (Ada / Blackwell)


def dense_dtype(card: dict, fmt: str, tinfo: dict) -> str | None:
    """The compute dtype a dense format runs at on this target when it differs from the format name: "fp16" for
    "bf16" on an fp16-only card (both stacks run the bf16 files at fp16 there), per the card's
    formats.<fmt>.planning.on_fp16_only (default "fp16"; null = the card refuses it). None = as named."""
    if fmt not in DENSE_FORMATS or "bf16" in (tinfo.get("dtypes") or []) or "fp16" not in (tinfo.get("dtypes") or []):
        return None
    plan = (((card.get("formats") or {}).get(fmt) or {}).get("planning") or {})
    return plan.get("on_fp16_only", "fp16")
# Rough render-time scale against an L4 (estimate only; the trial cell's timing is the real number).
SPEED_VS_L4 = {"colab:T4": 2.6, "colab:T4-HM": 2.6, "colab:L4": 1.0, "colab:A100-40": 0.45, "colab:A100-80": 0.42, "colab:G4": 0.3,
               "kaggle:T4x2": 2.6, "local:B200": 0.15, "amd:gfx1151-linux": 1.6, "amd:gfx1151-windows": 1.8,
               "mac:macos-15": 8.0, "cpu": 60.0}


# ------------------------------------------------------------------------------------------------ cards
def load_cards(families: list, cards_dir: str | None) -> dict:
    """family -> card. --cards-dir reads <dir>/<family>.json directly; otherwise diffusion_bench.models (agent A's
    module) is imported lazily, with a clear error when it is not merged yet."""
    out = {}
    if cards_dir:
        for fam in families:
            p = Path(cards_dir) / f"{fam}.json"
            if not p.exists():
                raise SystemExit(f"no model card {p}")
            out[fam] = json.loads(p.read_text())
        return out
    try:
        from models import load_card  # noqa: PLC0415 - optional until the model cards are merged
    except ImportError as exc:
        raise SystemExit(f"diffusion_bench/models is not importable ({exc}); merge the model cards or pass "
                         "--cards-dir DIR with <family>.json files") from exc
    for fam in families:
        out[fam] = load_card(fam)
    return out


def _files(fmt_entry: dict, stack: str) -> dict:
    block = fmt_entry.get("bline" if stack == "blineui" else stack) or {}
    return dict(block.get("files") or {})


# Card blocks that describe a side but are not load kwargs (models.studio_load strips the same two).
CARD_ONLY_KEYS = ("precision", "sources")
# Target -> the card's est_s_per_render key (cards carry T4 / L4 / A100-40 / G4 measurements only).
EST_KEY = {"colab:T4": "T4", "colab:T4-HM": "T4", "kaggle:T4x2": "T4", "colab:L4": "L4", "colab:A100-40": "A100-40",
           "colab:A100-80": "A100-40", "colab:G4": "G4", "local:B200": "B200"}


def est_key(tname: str) -> str | None:
    return EST_KEY.get(tname)


def file_sources(card: dict, fmt: str, stack: str = "blineui") -> tuple:
    """({file name: download / build entry}, [(file name, reason)]) for a format's baseline-UI (or sd.cpp) files from
    the card's ``formats.<fmt>.bline.sources``: a fetched file -> {"repo": fetch_repo or repo, "file", "sha256",
    "official_repo"}; a built file -> the whole entry (its "build" names the builders/ step); a file with no
    official route ({"source": null, "reason"}) -> listed in the second value."""
    fentry = ((card.get("formats") or {}).get(fmt) or {})
    block = fentry.get("bline" if stack == "blineui" else stack) or {}
    srcs = block.get("sources") or {}
    out, missing = {}, []
    for name in _flat_names(block.get("files") or {}):
        e = srcs.get(name)
        if not isinstance(e, dict):
            continue  # a card without sources: the plan's / request's downloads map, or a pre-staged file
        if "source" in e and e["source"] is None:
            missing.append((name, e.get("reason") or "no official route"))
        elif e.get("build"):
            out[name] = {**e, "official_repo": e.get("repo")}
        elif e.get("repo") and e.get("file"):
            out[name] = {"repo": e.get("fetch_repo") or e["repo"], "file": e["file"], "official_repo": e["repo"],
                         **({"sha256": e["sha256"]} if e.get("sha256") else {}),
                         # the VM driver builds it with this step when the hub refuses the gated official file
                         **({"alt_build": e["alt_build"]} if e.get("alt_build") else {})}
    return out, missing


def studio_main_repo(card: dict, fmt: str) -> str | None:
    """The repo a Studio cell of this card / format loads (card_to_cell's model_path resolution)."""
    fst = (((card.get("formats") or {}).get(fmt) or {}).get("studio") or {})
    load = ((card.get("studio") or {}).get("load") or {})
    return fst.get("model_path") or fst.get("model") or load.get("model_path") or load.get("model") or card.get("repo")


def studio_prefetch(card: dict, fmt: str, tname: str | None = None) -> dict:
    """{repo: {"repo", "file"}} Studio loads for a format (``formats.<fmt>.studio.sources``): fetched into the VM's
    HF cache before the cells, since a Studio cell runs with local_files_only (a timed load never downloads).
    An entry's ``dense_on`` (GPU keys) drops its ``ignore_patterns`` on those GPUs: Studio reads the dense weights
    there (a T4 builds FLUX.3 klein's INT8 from the dense transformer, and the offline load failed on the missing
    shards, val_nov21 T4 trial); the key then carries ":dense" so another target's entry is not overwritten."""
    srcs = (((card.get("formats") or {}).get(fmt) or {}).get("studio") or {}).get("sources") or {}
    gpu = est_key(tname) if tname else None
    out = {}
    for key, e in srcs.items():
        if not isinstance(e, dict) or not e.get("repo") or str(e.get("repo")).startswith("<"):
            continue
        f = e.get("file")
        ent = {"repo": e["repo"], "file": None if (not f or str(f).startswith("<")) else f}
        if e.get("alt_repo"):
            # fetched instead when the hub refuses ``repo`` (gated, no token: the AMD CI runners): the ungated
            # mirror Studio itself loads a gated base through when the base is not cached (prefer_ungated_mirror)
            ent["alt_repo"] = e["alt_repo"]
        dense = bool(gpu and gpu in (e.get("dense_on") or []))
        if not ent["file"] and e.get("ignore_patterns") and not dense:
            # weights the format never loads (the dense transformer an int8 format replaces with Studio's hosted
            # file): a whole Qwen-Image-2.1 snapshot was 28 files, tens of GB, for an arm that read none of them
            ent["ignore_patterns"] = list(e["ignore_patterns"])
        out[f"{e['repo']}:{f or '*'}" + (":dense" if dense and e.get("ignore_patterns") else "")] = ent
    return out


def _flat_names(files: dict) -> list:
    out = []
    for v in files.values():
        out += [v] if isinstance(v, str) else [x for x in (v or []) if isinstance(x, str)]
    return out


def card_to_cell(card: dict, arm: dict, n: int, warmup: int) -> dict:
    """One run_cell cell for (card, arm) from the card's effective defaults: the same settings on every stack, the
    stack-specific load / file mapping from the card. Raises KeyError when the card has no such format / stack."""
    d = card.get("defaults") or {}
    fmt = arm["format"]
    stack = arm["stack"]
    fentry = {} if stack in ENGINE_STACKS else (card.get("formats") or {})[fmt]
    kind = card.get("kind", "image")
    cell = {"backend": stack, "kind": kind, "width": d.get("width"), "height": d.get("height"),
            "steps": d.get("steps"), "guidance": d.get("cfg"), "negative_prompt": d.get("negative") or None,
            "prompts": arm.get("prompts") or ("video_3" if kind == "video" else "image_24"), "n": n, "warmup": warmup,
            "options": {}, "env": dict(arm.get("env") or {})}
    if kind == "video":
        cell.update({"frames": d.get("frames"), "fps": d.get("fps")})
    if stack in ENGINE_STACKS:
        return _engine_cell(card, arm, cell)
    bline = card.get("bline") or {}
    sched = {k: d.get(k) for k in ("sampler", "scheduler", "shift") if d.get(k) is not None}
    if bline.get("shift_in_graph") is False:
        sched.pop("shift", None)  # the shift is the model's own setting there: no ModelSampling node in the template
    if stack == "studio":
        st = card.get("studio") or {}
        load = dict(st.get("load") or {})
        if not fentry.get("studio"):
            raise KeyError(f"card {card.get('family')}: format {fmt} has no studio mapping")
        fst = {k: v for k, v in fentry["studio"].items() if k not in CARD_ONLY_KEYS}
        model = (fst.pop("model_path", None) or fst.pop("model", None) or load.pop("model_path", None)
                 or load.pop("model", None) or card.get("repo"))
        load.pop("model_path", None)
        load.pop("model", None)
        model = arm.get("model") or model  # an arm's own model (preflight: the tester's load body model_path)
        if not model:
            raise KeyError(f"card {card.get('family')}: no studio model_path")
        cell["model"] = model
        # card studio.gen: the request fields run_cell already passes (steps, guidance, size, frames, fps, negative)
        # become cell fields (Studio's own mapping wins for its cells); only the rest goes through options.generate,
        # so generate() never gets a keyword twice. Studio picks its own sampler / scheduler per family: the parity
        # gate compares what each stack resolved.
        gen = dict(st.get("gen") or {})
        for k_card, k_cell in (("steps", "steps"), ("guidance", "guidance"), ("width", "width"), ("height", "height"),
                               ("num_frames", "frames"), ("fps", "fps"), ("negative_prompt", "negative_prompt")):
            if k_card in gen:
                v = gen.pop(k_card)
                if v is not None and (kind == "video" or k_cell not in ("frames", "fps")):
                    cell[k_cell] = v
        cell["options"] = {**load, **fst, "generate": gen}
        if st.get("default_sampler"):  # what Studio's resident recipe runs when the record says "default"
            cell["options"]["studio_default_sampler"] = st["default_sampler"]
        if st.get("scheduler_map"):  # the baseline's names for this family's resident scheduler classes
            cell["options"]["studio_scheduler_map"] = st["scheduler_map"]
        if arm.get("tier"):
            cell["options"]["speed_mode"] = arm["tier"]
    elif stack in ("blineui", "sdcpp"):
        if not fentry.get("bline" if stack == "blineui" else stack):
            raise KeyError(f"card {card.get('family')}: format {fmt} has no {stack} files")
        cell["options"] = {"family": (card.get(stack) or {}).get("graph") or bline.get("graph") or card["family"],
                           "files": _files(fentry, stack), **sched}
        wd = fentry.get("bline_weight_dtype") or (fentry.get("bline") or {}).get("weight_dtype")
        if stack == "blineui" and wd:
            cell["options"]["weight_dtype"] = wd
        if d.get("guidance") is not None:
            cell["options"]["flux_guidance"] = d["guidance"]  # embedded guidance (FLUX.1-dev), not CFG
        if bline.get("graph_extra"):
            cell["options"]["graph_extra"] = dict(bline["graph_extra"])
        if stack == "blineui":
            cell["options"]["cache_bust"] = "sampler"
            if bline.get("template"):
                cell["options"]["template"] = bline["template"]
            if arm.get("bline_args"):
                cell["options"]["bline_args"] = arm["bline_args"]
    elif stack == "diffusers":
        cell["model"] = (card.get("diffusers") or {}).get("model") or card.get("repo")
        if not cell["model"]:
            raise KeyError(f"card {card.get('family')}: no diffusers model")
    else:
        raise KeyError(f"unknown stack {stack}")
    arm_opts = dict(arm.get("options") or {})
    if isinstance(arm_opts.get("generate"), dict) and isinstance(cell["options"].get("generate"), dict):
        # merged, not replaced: the card's generate keys stay unless the arm sets them
        arm_opts["generate"] = {**cell["options"]["generate"], **arm_opts["generate"]}
    cell["options"].update(arm_opts)
    _promote_generate(cell, kind)
    need_cc = MIN_COMPUTE_CAP.get(FORMAT_DTYPE.get(fmt) or "")
    if need_cc and not cell.get("min_compute_cap"):
        # run_cell / matrix gate on it: an fp8 / nvfp4 cell on a target that only names a label (tester:<label>)
        # is NOT_RUN unsupported on an older card instead of a crash or a silent cast
        cell["min_compute_cap"] = need_cc
    if arm.get("backend"):  # e.g. "fake" (CPU tests) or "studio_http": the backend that measures the stack
        cell["backend"] = arm["backend"]
    cell["variant"] = fmt  # parity / report group = (card family, format, target)
    cell["card"] = card.get("family")
    # matrix.py's venv (local / tester runs); the VM driver uses the VM's own Studio / BlineUI venvs instead
    cell["venv"] = arm.get("venv") or ({"profile": "studio"} if stack == "studio" else "bench")
    return {k: v for k, v in cell.items() if v is not None}


_GENERATE_CELL_FIELDS = (("steps", "steps"), ("guidance", "guidance"), ("width", "width"), ("height", "height"),
                         ("num_frames", "frames"), ("fps", "fps"), ("negative_prompt", "negative_prompt"))


def _promote_generate(cell: dict, kind: str) -> None:
    """Request fields in ``options.generate`` become cell fields: run_cell passes them itself (generate() never gets
    a keyword twice), and engine request builders read only cell fields."""
    gen = cell["options"].get("generate")
    if not isinstance(gen, dict):
        return
    # a copy: a shallow arm_opts copy shares the arm's own dict, and every later cell of that arm needs its overrides
    gen = cell["options"]["generate"] = dict(gen)
    for k_card, k_cell in _GENERATE_CELL_FIELDS:
        if k_card in gen:
            v = gen.pop(k_card)
            if v is not None and (kind == "video" or k_cell not in ("frames", "fps")):
                cell[k_cell] = v


def engine_entry(card: dict, stack: str, fmt: str | None = None) -> dict | None:
    """The card's engines.<stack> block; with ``fmt``, merged with its format_overrides.<fmt> (a quantized arm's own
    checkpoint, server flags and precision, e.g. vLLM-Omni's ModelOpt FP8 FLUX.2 klein repo)."""
    eng = (card.get("engines") or {}).get(stack)
    if eng is None or not fmt:
        return eng
    over = (eng.get("format_overrides") or {}).get(fmt)
    return {**eng, **over, "formats": [fmt]} if over else eng


def _engine_cell(card: dict, arm: dict, cell: dict) -> dict:
    """A vLLM-Omni / SGLang Diffusion cell from the card's engines.<stack> block: the repo the engine loads, the
    precision it runs, request overrides (steps / guidance the engine recipe needs, e.g. Krea-2-Turbo guidance 0),
    the batching arm. Every request still carries steps / guidance / size / seed / frames explicitly."""
    stack = arm["stack"]
    eng = engine_entry(card, stack, arm.get("format"))
    if not eng:
        raise KeyError(f"card {card.get('family')}: no engines.{stack} mapping")
    backend, _ = ENGINE_STACKS[stack]
    cell["backend"] = backend
    cell["model"] = eng.get("model") or card.get("repo")
    for k_card, k_cell in (("steps", "steps"), ("guidance", "guidance"), ("width", "width"), ("height", "height"),
                           ("num_frames", "frames"), ("fps", "fps"), ("negative_prompt", "negative_prompt")):
        if k_card in (eng.get("gen") or {}) and (cell["kind"] == "video" or k_cell not in ("frames", "fps")):
            cell[k_cell] = eng["gen"][k_card]
    cell["options"] = {"engine_model": cell["model"], "engine_batching": arm.get("batching") or "max1",
                       "engine_precision": {k: (v.get("weights") if isinstance(v, dict) else v)
                                            for k, v in (eng.get("precision") or {}).items()} or None,
                       **({"engine_request": dict(eng["request"])} if eng.get("request") else {}),
                       **({"engine_pipeline_expect": eng["pipeline_expect"]} if eng.get("pipeline_expect") else {}),
                       **({"engine_args": list(eng["server_args"])} if eng.get("server_args") else {})}
    if eng.get("supported") is False:
        cell["options"].update({"engine_supported": False, "engine_reason": eng.get("reason")})
    if eng.get("fixed_render"):  # the engine renders this workload whatever the cell says (e.g. SGLang H3's target)
        cell["options"]["engine_fixed_render"] = dict(eng["fixed_render"])
    if eng.get("aspect_ratio") and cell["kind"] == "video":
        cell["options"]["engine_aspect_ratio"] = {k: eng["aspect_ratio"][k] for k in ("names", "canvas_multiple")
                                                  if k in eng["aspect_ratio"]}
    arm_opts = dict(arm.get("options") or {})
    cell["options"].update(arm_opts)
    _promote_generate(cell, cell["kind"])
    cell["options"] = {k: v for k, v in cell["options"].items() if v is not None}
    cell["variant"] = arm["format"]
    cell["card"] = card.get("family")
    cell["venv"] = arm.get("venv") or "bench"  # the harness side is an HTTP client; the server has its own venv
    return {k: v for k, v in cell.items() if v is not None}


def request_n_refused(card: dict, arm: dict) -> str | None:
    """Why this engine arm cannot ask one request for B > 1 images of this card (engines.<stack>.request_n
    {"supported": false, "evidence"}), else None. Studio / baseline-UI arms are not judged here."""
    if arm.get("stack") not in ENGINE_STACKS:
        return None
    rn = (engine_entry(card, arm["stack"], arm.get("format")) or {}).get("request_n") or {}
    if rn.get("supported") is False:
        return (f"{ENGINE_STACKS[arm['stack']][1]} returns one image per request for {card.get('family')}: "
                f"{rn.get('evidence') or 'request_n.supported false'}")
    return None


def canvas_problem(card: dict, width: int, height: int) -> str | None:
    """Why ``width`` x ``height`` is a canvas some stack refuses for this card (its "canvas_limits": multiple,
    min_pixels, max_pixels, max_aspect, evidence), else None. A card without limits is not judged."""
    lim = card.get("canvas_limits") or {}
    if not lim:
        return None
    why = []
    mult = int(lim.get("multiple") or 1)
    if width % mult or height % mult:
        why.append(f"width and height must be multiples of {mult}")
    area = width * height
    if lim.get("min_pixels") and area < int(lim["min_pixels"]):
        why.append(f"{area:,} px is below the minimum {int(lim['min_pixels']):,}")
    if lim.get("max_pixels") and area > int(lim["max_pixels"]):
        why.append(f"{area:,} px is above the maximum {int(lim['max_pixels']):,}")
    if lim.get("max_aspect") and max(width, height) / max(1, min(width, height)) > float(lim["max_aspect"]) + 1e-9:
        why.append(f"aspect above {float(lim['max_aspect']):g}:1")
    if not why:
        return None
    return (f"canvas {width}x{height} is refused: {'; '.join(why)} ({lim.get('evidence') or 'card canvas_limits'}"
            + (f"; valid presets {', '.join(lim['presets'])}" if lim.get("presets") else "") + ")")


def engine_blocker(card: dict, fmt: str, tinfo: dict, stack: str, arm: dict | None = None) -> str | None:
    """Why a vLLM-Omni / SGLang Diffusion arm cannot run this card / format here, else None."""
    _, label = ENGINE_STACKS[stack]
    eng = engine_entry(card, stack, fmt)
    if not eng:
        return f"{label}: the card has no engines.{stack} mapping (unsupported or unverified model)"
    if eng.get("supported") is False:
        return f"{label} has no path for {card.get('family')}: {eng.get('reason') or 'unsupported'}"
    why_arm = ((arm or {}).get("not_run_families") or {}).get(card.get("family"))
    if why_arm:  # measured in this experiment (the request says where): the arm is NOT_RUN for that model
        return f"{label} for {card.get('family')}: {why_arm}"
    if (arm or {}).get("batching") == "on" and eng.get("request_batching") is False:
        return (f"{label} cannot batch requests for {card.get('family')} "
                f"({eng.get('request_batching_evidence') or 'request_batching: false'}): the batching-on arm is NOT_RUN")
    why_t = (eng.get("not_run_targets") or {}).get(tinfo.get("name"))
    if why_t:  # measured on that target: the arm cannot give a steady window there (evidence in the card)
        return f"{label} on {tinfo.get('name')} for {card.get('family')}: {why_t}"
    if ((arm or {}).get("options") or {}).get("engine_compile") is True:
        # the same, for a compiled (non-default) tier only: the engine's default arm still runs there
        why_c = (eng.get("not_run_targets_compiled") or {}).get(tinfo.get("name"))
        if why_c:
            return f"{label} compiled on {tinfo.get('name')} for {card.get('family')}: {why_c}"
    fmts = eng.get("formats") or ["bf16"]
    if fmt not in fmts:
        return f"{label} runs {'/'.join(fmts)} for {card.get('family')}, not {fmt}"
    need = FORMAT_DTYPE.get(fmt)
    if need and need not in (tinfo.get("dtypes") or []):
        return f"{tinfo['name']} has no {need} support ({'/'.join(tinfo.get('dtypes') or [])})"
    if tinfo.get("kind") in ("mac", "amd", "cpu"):
        return f"{label} arms run on NVIDIA targets only here (cu130 venv)"
    min_vram = eng.get("min_vram_gib")
    if min_vram and tinfo.get("vram_gb") and float(tinfo["vram_gb"]) < float(min_vram):
        return f"{label} needs {min_vram} GiB VRAM for {card.get('family')}, {tinfo['name']} has {tinfo['vram_gb']}"
    return None


def engine_prefetch(card: dict, stack: str, fmt: str | None = None) -> dict:
    """{key: {"repo", "file": None, ...}}: the engine's repo snapshot, fetched into the VM's hub cache before the
    cells (an engine cell runs with HF_HUB_OFFLINE=1 on a VM: a timed load never downloads)."""
    eng = engine_entry(card, stack, fmt) or {}
    repo = eng.get("model")
    if not repo or eng.get("supported") is False:
        return {}
    ent = {"repo": repo, "file": None}
    if eng.get("ignore_patterns"):
        ent["ignore_patterns"] = list(eng["ignore_patterns"])
    out = {f"{repo}:*" + (":engine" if eng.get("ignore_patterns") else ""): ent}
    # engines.<stack>.extra_prefetch [{repo, file, revision}]: a file the engine fetches from ANOTHER repo at its own
    # pinned revision (vLLM-Omni LTX-2.5's DiffVAE from Lightricks/LTX-2.5 @ 8a4ff96f): an offline server cannot
    # download it, so it is fetched with the engine's repo, outside any lease
    for x in eng.get("extra_prefetch") or []:
        key = f"{x['repo']}:{x['file']}" + (f"@{x['revision'][:12]}" if x.get("revision") else "")
        out[key] = {"repo": x["repo"], "file": x["file"], **({"revision": x["revision"]} if x.get("revision") else {})}
    # engines.<stack>.kernel_prefetch [{repo, version}]: a Hub kernel (repo_type "kernel") the engine loads with
    # kernels.get_kernel(repo, version=N) (vLLM-Omni LTX-2.5's DiffVAE: shi-labs/natten v1). Offline, kernels resolves
    # version N from <hub cache>/kernels--<org>--<name>/refs/vN only, so the VM driver fetches it online with the
    # ENGINE venv's python (the build variant matching that venv's torch / CUDA) into the cache the server reads
    for x in eng.get("kernel_prefetch") or []:
        out[f"kernel:{x['repo']}@v{int(x['version'])}:{stack}"] = {
            "repo": x["repo"], "kernel_version": int(x["version"]), "engine": stack}
    return out


def concurrency_levels(req: dict, card: dict) -> list:
    """[None] for a single-client plan, else the request's levels (video capped at max_clients_video)."""
    levels = req.get("concurrency")
    if not levels:
        return [None]
    levels = sorted({int(x) for x in (levels if isinstance(levels, list) else [levels])})
    if card.get("kind") == "video":
        cap = int(req.get("max_clients_video", 16))
        levels = sorted({min(x, cap) for x in levels})
    return levels


def concurrency_requests(req: dict, card: dict, level: int) -> int:
    """Requests per concurrent window: requests_per_client x N (4 images, 2 clips per client by default); clips
    are capped at max_requests_video (16: a 16-client LTX-2.5 window of 32 clips plus its warm-up round overran one
    G4 VM's session). A window of N requests for N clients has no steady part: report.py prints its overall rate,
    flagged."""
    per = req.get("requests_per_client") or {}
    video = card.get("kind") == "video"
    k = int(per.get("video", 2) if video else per.get("image", 4)) if isinstance(per, dict) else int(per)
    n = max(1, k) * int(level)
    if video:
        return min(n, int(req.get("max_requests_video", 16)))
    # at least ~30 outputs in the steady window (it starts after the first N completions)
    return max(n, int(level) + int(req.get("min_window_outputs", 30)))


def format_blocker(card: dict, fmt: str, tinfo: dict, arm: dict | None = None, staged: dict | None = None) -> str | None:
    """Why this target cannot run this format (for this arm), else None. Uses the card's planning hints:
    ``min_vram_gib`` against the target's VRAM (or the arm's budget), ``min_host_ram_gib`` against its host RAM
    when the format was never measured on this GPU (a measured est_s_per_render means it ran there),
    ``planning.studio_refused`` for Studio arms, and bline_graphs.GGUF_REFUSED for baseline-UI GGUF arms."""
    arm = arm or {}
    if arm.get("stack") in ENGINE_STACKS:
        return engine_blocker(card, fmt, tinfo, arm["stack"], arm)
    why_arm = (arm.get("not_run_families") or {}).get(card.get("family"))
    if why_arm:  # the request says why this (non-engine) arm cannot run that model, with its evidence
        return f"{arm_label(arm)} for {card.get('family')}: {why_arm}"
    need = FORMAT_DTYPE.get(fmt)
    fentry = (card.get("formats") or {}).get(fmt)
    if fentry is None:
        return f"card has no format {fmt}"
    gen = ((card.get("studio") or {}).get("gen") or {})
    if card.get("kind") == "edit" or any(isinstance(v, str) and v.startswith("<") for v in gen.values()):
        # "<image>" / "<reference width>" placeholders: no reference image is staged on either stack yet, and
        # Studio's generate() has no "reference" keyword
        return "edit benchmark: reference-image staging is not implemented on both stacks (card placeholders)"
    stack = arm.get("stack")
    if stack == "studio" and not fentry.get("studio"):
        return f"card format {fmt} has no Studio mapping"
    if stack == "diffusers" and not ((card.get("diffusers") or {}).get("model") or card.get("repo")):
        return "card has no diffusers model (diffusers.model / repo)"
    if stack in ("blineui", "sdcpp"):
        if stack == "blineui" and card.get("bline") is None:
            return f"no baseline-UI graph for {card.get('family')} ({card.get('bline_reason') or 'bline: null'})"
        if not ((fentry.get("bline" if stack == "blineui" else stack) or {}).get("files")):
            return f"card format {fmt} has no {'baseline-UI' if stack == 'blineui' else stack} files"
        _, missing = file_sources(card, fmt, stack)
        # a file with no official source may come from a mirror only when the request's entry verifies it against
        # the official checkpoint it repackages (mirror.py: a published hash, or tensor by tensor on the VM); an
        # unverified mirror entry (legacy staged_from_mirror, no verify block, a hash that does not match) is refused
        # (a staged entry for a file the card has no official source for IS a mirror copy, flagged or not, unless it
        # is a builder step from official weights)
        unverified = [(n, mirror.plan_problems((staged or {})[n], force = True)) for n, _ in missing
                      if isinstance((staged or {}).get(n), dict) and not (staged or {})[n].get("build")]
        unverified = [(n, p) for n, p in unverified if p]
        if unverified:
            return ("mirror-staged baseline file not verified against the official checkpoint: "
                    + "; ".join(f"{n} ({'; '.join(p)})" for n, p in unverified))
        missing = [(n, r) for n, r in missing if n not in (staged or {})]
        if missing:
            return ("no official source for " + "; ".join(f"{n} ({r})" for n, r in missing)
                    + " (a request \"downloads\" entry can stage a mirror copy verified against the official "
                    "checkpoint: mirror.py)")
    if need and need not in tinfo["dtypes"]:
        if not (fmt in DENSE_FORMATS and dense_dtype(card, fmt, tinfo)):
            return f"{tinfo['name']} has no {need} support ({'/'.join(tinfo['dtypes'])})"
    key = est_key(tinfo["name"])
    measured = key is not None and ((fentry.get("est_s_per_render") or {}).get(key) is not None)
    vram = arm.get("budget_gib") or tinfo.get("vram_gb")
    min_vram = fentry.get("min_vram_gib")
    # a measured time on this GPU means the format ran there (Studio offloads below the hint): not refused for VRAM;
    # a simulated budget below the hint is never waived (the hint is the smallest budget that ran)
    if vram and min_vram and float(vram) < float(min_vram) and (arm.get("budget_gib") or not measured):
        return (f"{fmt} needs {min_vram} GiB VRAM (card min_vram_gib), {tinfo['name']} "
                f"{'budget' if arm.get('budget_gib') else 'has'} {vram}")
    # disk: the card's peak (Studio's fetched files + the baseline's files and builds) against the VM's free disk
    disk, min_disk = tinfo.get("disk_gb"), fentry.get("min_disk_gib")
    if disk and min_disk and float(disk) < float(min_disk):
        return f"{fmt} needs {min_disk} GiB of disk (card min_disk_gib), {tinfo['name']} has about {disk}"
    # host RAM is the target's own (Colab T4 12.7 GB vs Kaggle T4x2 29 GB share the "T4" GPU key): never waived
    ram, min_ram = tinfo.get("ram_gb"), fentry.get("min_host_ram_gib")
    # ...except on a target NAMED in the card's host_ram_ran_on (a full-card run that measured fine on exactly that
    # target's VM shape, with its citation); a budget arm is still held to the floor
    ran_on = (fentry.get("host_ram_ran_on") or {}).get(tinfo.get("name"))
    if ran_on and not (arm or {}).get("budget_gib"):
        min_ram = None
    if ram and min_ram and float(ram) < float(min_ram):
        return f"{fmt} needs {min_ram} GiB host RAM (card min_host_ram_gib), {tinfo['name']} has {ram}"
    wcap = tinfo.get("write_cap_gb")
    if wcap and min_disk and float(wcap) < float(min_disk):
        return (f"{fmt} writes about {min_disk} GiB (card min_disk_gib), over {tinfo['name']}'s {wcap:g} GB per-VM "
                "write cap (Kaggle /tmp turns read-only past it)")
    if arm.get("stack") == "studio":
        for entry in (fentry.get("planning") or {}).get("studio_refused") or []:
            head = str(entry).split("(")[0]
            gpus = [g.strip() for g in head.split("/")]
            hit = (key and any(g == key or (g.startswith("A100") and key.startswith("A100")) for g in gpus)) or \
                (arm.get("budget_gib") and any("offloaded budget" in g for g in gpus))
            if hit:
                return f"Studio refuses {fmt} here (card planning.studio_refused: {entry})"
    if arm.get("stack") == "blineui" and fmt.startswith("gguf"):
        graph = ((card.get("bline") or {}).get("graph") or "")
        try:
            import bline_graphs as G  # noqa: PLC0415

            refused = graph and G.canonical(graph) in G.GGUF_REFUSED
        except Exception:  # noqa: BLE001
            refused = False
        if refused:
            return f"baseline UI cannot load {graph} GGUF (BlineUI-GGUF has no architecture entry; trap gguf_bline_refused)"
    if tinfo["kind"] == "mac" and fmt not in ("gguf", "bf16", "fp16"):
        return f"{fmt} has no MPS path"
    return None


# ------------------------------------------------------------------------------------------------ blocks
def arm_label(arm: dict) -> str:
    parts = [STACK_SHORT.get(arm["stack"], arm["stack"]), arm["format"]]
    if arm.get("tier") and arm["tier"] != "default":
        parts.append(arm["tier"])
    if arm.get("batching"):
        parts.append(BATCHING_SHORT.get(arm["batching"], arm["batching"]))
    if arm.get("label_suffix"):
        parts.append(arm["label_suffix"])
    if arm.get("budget_gib"):
        parts.append(f"b{arm['budget_gib']:g}")
    return "_".join(str(p) for p in parts)


def mirrored_order(arms: list) -> list:
    """A B ... B A over the arm list (S C C S for two)."""
    return list(arms) + list(reversed(arms))


def comparison_sequence(cmp_id: str, arms: list, repeats: int, once: bool = False, single_block: bool = False) -> list:
    """[(arm, block, pos, aa_of_tag)] in run order: ceil(repeats/2) mirrored blocks, so every arm gets
    >= repeats runs. Within each block an arm's second run is the A/A partner of its first. ``single_block``
    (preflight): one mirrored block, two runs per arm (B H H B)."""
    if once:  # quality / parity: one run per arm, same prompts and seeds, nothing timed
        blocks, order = 1, list(arms)
    elif single_block and len(arms) > 1:
        blocks, order = 1, mirrored_order(arms)
    elif len(arms) > 1:
        blocks, order = max(2, math.ceil(max(3, repeats) / 2)), mirrored_order(arms)
    else:  # a single arm (quality-only targets): one block of `repeats` back-to-back runs
        blocks, order = 1, list(arms) * max(3, repeats)
    seq = []
    for b in range(1, blocks + 1):
        first = {}
        for pos, arm in enumerate(order):
            tag = f"{cmp_id}__{arm_label(arm)}__k{b}p{pos}"
            aa = first.get(arm_label(arm))
            first.setdefault(arm_label(arm), tag)
            seq.append((arm, b, pos, tag, aa))
    return seq


# ------------------------------------------------------------------------------------------------ estimate
def render_s_estimate(card: dict, fmt: str | None, tname: str) -> tuple:
    """(s per render, basis) from the card's ``formats.<fmt>.est_s_per_render``: the target's own GPU when measured,
    else the L4 figure x a per-target factor, else a 12 s image / 150 s video default x the factor."""
    est = (((card.get("formats") or {}).get(fmt) or {}).get("est_s_per_render") or {}) if fmt else {}
    key = est_key(tname)
    if key and est.get(key) is not None:
        return float(est[key]), f"card {fmt} {key}"
    if est.get("L4") is not None:
        return float(est["L4"]) * SPEED_VS_L4.get(tname, 1.0), f"card {fmt} L4 x {SPEED_VS_L4.get(tname, 1.0)}"
    video = card.get("kind") == "video"
    return (150.0 if video else 12.0) * SPEED_VS_L4.get(tname, 1.0), "default"


def load_s_estimate(card: dict, fmt: str | None, tname: str, stack: str | None) -> tuple:
    """(s of per-run overhead beyond the steady renders, basis) from the card's ``formats.<fmt>.est_load_s``
    ({GPU key: {stack: s}}, measured by card_timings.py from real records: load + the first render's excess over a
    steady one, i.e. compile and warm-up): the target's GPU and the cell's stack, else that stack on any measured GPU
    (load is mostly disk and host work), else a 120 s image / 240 s video default."""
    est = (((card.get("formats") or {}).get(fmt) or {}).get("est_load_s") or {}) if fmt else {}
    key = est_key(tname)
    st = "blineui" if stack in ("blineui", "bline") else stack
    if key and isinstance(est.get(key), dict) and est[key].get(st) is not None:
        return float(est[key][st]), f"card {fmt} {key} {st}"
    other = [float(v[st]) for k, v in sorted(est.items()) if isinstance(v, dict) and v.get(st) is not None]
    if other:
        return max(other), f"card {fmt} {st} (largest measured GPU)"
    return (240.0 if card.get("kind") == "video" else 120.0), "default"


def est_cell_min(card: dict, tname: str, cell: dict) -> float:
    render_s, _ = render_s_estimate(card, cell.get("variant"), tname)
    d_frames = (card.get("defaults") or {}).get("frames")
    if card.get("kind") == "video" and d_frames and cell.get("frames") and int(cell["frames"]) != int(d_frames):
        render_s *= float(cell["frames"]) / float(d_frames)  # a request "frames" override: work ~ frames
    stack = ((cell.get("options") or {}).get("arm") or {}).get("stack") or cell.get("backend")
    load_s, _ = load_s_estimate(card, cell.get("variant"), tname, stack)
    conc = (cell.get("options") or {}).get("concurrency")
    if conc:
        # a serial stack renders every request back to back; a batching arm finishes sooner (estimate stays high)
        o = cell.get("options") or {}
        c = int(conc)
        b = min(c, int(o.get("studio_batch_max") or o.get("batch_max") or 16))
        # + the untimed warm-up: waves of 1..B for a batching arm (each wave about one batched render), N otherwise
        warm = (b if o.get("expect_batching") and c > 1 else (c if c > 1 else 0))
        renders = cell.get("warmup", 1) + int(o.get("requests") or 4 * c) + warm
        if o.get("request_batch"):
            # every request (cold and warm-up included) renders B images in one call: counted at 0.8 x B renders
            renders = (cell.get("warmup", 1) + int(o.get("requests") or 1) + 1) * 0.8 * int(o["request_batch"])
        if o.get("studio_race") and c > 1:
            # Studio's race (run_cell.studio_race): per size k, repeats x (k solo + one batch of k) on each arm (graph
            # and eager on a CUDA-graph load), about 4 x repeats x k render-equivalents, plus the neighbour checks
            spec = o["studio_race"] if isinstance(o["studio_race"], dict) else {}
            want = spec.get("sizes", "auto")
            top = min(c, int(o.get("studio_batch_max") or 8))
            ks = [k for k in (2, 4, 8) if k <= top] if want == "auto" else [int(k) for k in want]
            renders += 4 * int(spec.get("repeats", 3)) * sum(ks) + 12
    else:
        renders = cell.get("warmup", 1) + cell.get("n", 5) + 2 * cell.get("short_n", 0)
    return round((load_s + renders * render_s) / 60.0, 2)


# ------------------------------------------------------------------------------------------------ plan
def norm_target(t) -> dict:
    t = {"name": t} if isinstance(t, str) else dict(t)
    info = target_info(t["name"])
    if info["kind"] == "tester" and t.get("cc") and "dtypes" not in t:
        from targets import dtypes_for_cc  # noqa: PLC0415

        t["dtypes"] = dtypes_for_cc(t["cc"])  # the request names the tester card's capability
    t.setdefault("purpose", "timing" if info["timing"] else "quality")
    if t["purpose"] not in PURPOSES:
        raise SystemExit(f"target {t['name']}: purpose {t['purpose']!r} not in {PURPOSES}")
    if t["purpose"] == "timing" and not info["timing"] and not (info["kind"] == "local" and t.get("exclusive")):
        # an exclusive local lease (gpu_queue --exclusive --b200, one card to itself) is the host's timing path
        raise SystemExit(f"target {t['name']} refuses timing arms (shared local GPU: parity / quality only); "
                         "set \"purpose\": \"quality\" or \"parity\" for it")
    t.setdefault("lane_mode", "same_stack" if info["lanes"] > 1 else "single")
    if t["lane_mode"] not in ("single", "same_stack", "serial"):
        raise SystemExit(f"target {t['name']}: lane_mode {t['lane_mode']!r}")
    return {**info, **t}


def norm_model(m) -> dict:
    return {"family": m} if isinstance(m, str) else dict(m)


def studio_src_pins(req: dict, arms: list, targets: list) -> None:
    """A Studio arm's ``studio_src`` checkout path: passed as is on a local target; on a remote one the VM installs
    revisions.unsloth_sha, so the checkout's HEAD must be that commit (filled in when the request names none)."""
    import subprocess  # noqa: PLC0415

    remote = [t for t in targets if t["kind"] not in ("local", "cpu")]
    for a in arms:
        src = a.get("studio_src")
        if not src or not remote or not Path(str(src)).is_dir():
            continue
        try:
            head = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output = True, text = True,
                                  check = True).stdout.strip()
        except (OSError, subprocess.CalledProcessError) as exc:
            raise SystemExit(f"arm {a}: studio_src {src} is not a git checkout ({exc})") from None
        rev = req.setdefault("revisions", {})
        if not rev.get("unsloth_sha"):
            rev["unsloth_sha"] = head
        elif rev["unsloth_sha"] != head:
            raise SystemExit(f"arm {a}: studio_src {src} is at {head[:12]}, revisions.unsloth_sha is "
                             f"{rev['unsloth_sha'][:12]}: the VM installs the pinned commit (push the branch, pin it)")
        a.setdefault("options", {})["expect_studio_sha"] = head
        a["options"].pop("studio_src", None)  # the VM's own install at that commit; the path is local
        a["options"]["studio_src_path"] = str(src)


def build_plan(req: dict, cards: dict) -> dict:
    repeats = int(req.get("repeats", 3))
    preflight = bool(req.get("preflight"))
    if repeats < (2 if preflight else 3):
        raise SystemExit("repeats must be >= 3 (the A/A floor needs three runs per arm)")
    n, warmup = int(req.get("n", 5)), int(req.get("warmup", 1))
    targets = [norm_target(t) for t in req["targets"]]
    names = [t["name"] for t in targets]
    dup = sorted({x for x in names if names.count(x) > 1})
    if dup:
        raise SystemExit(f"target(s) {dup} listed twice: comparison ids and vm_ids are per target name "
                         "(list a target once; repeats / lanes set how often it runs)")
    models = [norm_model(m) for m in req["models"]]
    for m in models:  # a canvas a stack refuses (card canvas_limits) fails the plan, never one stack's HTTP 422 in a
        # lease (Nov 28 B200: LTX-2.5 832x448, below Studio's 393,216 px floor, 5 cells BROKEN after 8 h)
        if m.get("width") and m.get("height") and m.get("family") in cards:
            bad = canvas_problem(cards[m["family"]], int(m["width"]), int(m["height"]))
            if bad:
                raise SystemExit(f"model {m['family']}: {bad}")
    arms_all = []
    for a in [dict(a) for a in req["arms"]]:
        if a.get("stack") in ENGINE_STACKS and a.get("batching") == "both":
            arms_all += [{**a, "batching": "max1"}, {**a, "batching": "on"}]
        else:
            arms_all.append(a)
    conc_plan = bool(req.get("concurrency"))
    # "studio_repo_map": {upstream repo: mirror}: the repo every Studio cell loads (and the plan prefetches) instead
    # of the card's upstream id, e.g. {"krea/Krea-2-Turbo": "unsloth/Krea-2-Turbo"}; engine arms keep the card's id
    repo_map = dict(req.get("studio_repo_map") or {})
    for a in arms_all:
        if a.get("stack") not in STACK_ORDER:
            raise SystemExit(f"arm {a}: stack must be one of {STACK_ORDER}")
        a.setdefault("format", "bf16")
        a.setdefault("tier", "default" if a["stack"] == "studio" else None)
        if a["stack"] in ENGINE_STACKS:
            a.setdefault("batching", "max1")
            if a["batching"] not in BATCHING_SHORT:
                raise SystemExit(f"arm {a}: batching must be max1, on or both")
        elif a.get("batching"):
            raise SystemExit(f"arm {a}: batching applies to the engine stacks {sorted(ENGINE_STACKS)} only")
        if conc_plan and a["stack"] == "studio":
            a.setdefault("backend", "studio_http")  # the in-process backend has no concurrent client path
            if a["backend"] != "studio_http":
                raise SystemExit(f"arm {a}: a concurrent Studio arm runs over HTTP (backend studio_http)")
        if a.get("studio_src"):
            if a["stack"] != "studio":
                raise SystemExit(f"arm {a}: studio_src applies to Studio arms only")
            a.setdefault("options", {})["studio_src"] = a["studio_src"]
    studio_src_pins(req, arms_all, [norm_target(t) for t in req["targets"]])
    cells, comparisons, not_run = [], [], []
    downloads: dict = {}
    prefetch: dict = {}
    per_target_cmps: dict = {}
    for t in targets:
        for m in models:
            card = cards[m["family"]]
            fam = m["family"]
            if t.get("families") and fam not in t["families"]:
                continue
            want_fmts = set(m.get("formats") or [a["format"] for a in arms_all])
            arms = [a for a in arms_all if a["format"] in want_fmts and (not a.get("families") or fam in a["families"])]
            if t["kind"] == "mac":
                arms = [a for a in arms if a["stack"] in ("studio", "blineui", "sdcpp")]
            budgets = sorted({a.get("budget_gib") or 0 for a in arms})
            for bud in budgets:
                group = [a for a in arms if (a.get("budget_gib") or 0) == bud]
                ok = []
                for a in group:
                    why = format_blocker(card, a["format"], t, a, req.get("downloads"))
                    if not why and bud and t.get("vram_gb") and bud >= t["vram_gb"]:
                        why = f"budget {bud} GiB is not below {t['name']}'s {t['vram_gb']} GB"
                    if not why and t["kind"] == "local" and (a.get("purpose") or t["purpose"]) == "timing" \
                            and not t.get("exclusive"):
                        why = "local:B200 refuses timing arms"
                    if why:
                        not_run.append({"family": fam, "target": t["name"], "arm": arm_label(a), "reason": why})
                    else:
                        ok.append(a)
                ok.sort(key = lambda a: (STACK_ORDER.index(a["stack"]), arm_label(a)))
                if t["purpose"] == "timing" and len({a["stack"] for a in ok}) > 1 and not conc_plan:
                    # a timed arm with no other stack on its format has nothing to be compared with: it spends VM
                    # time on a number no ratio uses (an arm with "solo": true is timed anyway)
                    pair_fmts = {f for f in {a["format"] for a in ok}
                                 if len({a["stack"] for a in ok if a["format"] == f}) > 1}
                    for a in [a for a in ok if a["format"] not in pair_fmts and not a.get("solo")]:
                        not_run.append({"family": fam, "target": t["name"], "arm": arm_label(a),
                                        "reason": f"no other stack runs {a['format']} here: no pair to time "
                                                  "(\"solo\": true on the arm times it alone)"})
                        ok.remove(a)
                if not ok:
                    continue
                stacks = {a["stack"] for a in ok}
                if len(stacks) < 2 and len({a["stack"] for a in group}) > 1:
                    not_run.append({"family": fam, "target": t["name"], "arm": "comparison",
                                    "reason": f"only {sorted(stacks)} can run here: no cross-stack pair"
                                              + (" (not timed)" if t["purpose"] == "timing" else "")})
                    if t["purpose"] == "timing":
                        # every baseline arm is blocked: three back-to-back runs of one stack are a number no ratio
                        # uses (an arm with "solo": true is timed anyway)
                        ok = [a for a in ok if a.get("solo")]
                        if not ok:
                            continue
                frames_ovr = m.get("frames")
                if frames_ovr is not None and card.get("kind") != "video":
                    raise SystemExit(f"model {fam}: \"frames\" overrides a video card's clip length only")
                # a model entry's "width" / "height": one canvas on every arm (a short 480p clip on every stack), a
                # separate comparison id like "frames"; "requests_per_client" / "min_window_outputs" size its windows
                size_ovr = (int(m["width"]), int(m["height"])) if m.get("width") and m.get("height") else None
                req_m = {**req, **{k: m[k] for k in ("requests_per_client", "min_window_outputs", "concurrency",
                                                    "concurrency_aa") if k in m}}
                # a clip length / fps set on ONE arm (options.generate num_frames / fps) is a render setting of the
                # whole comparison: the baseline arm kept the card's 121 frames while Studio rendered 21 (Wan2.2 5B,
                # AMD Nov 21), and the parity gate voided the pair after a 24 min baseline render. Every arm gets it
                shared, clash = shared_arm_settings(ok, card)
                if clash is None and "frames" in shared:
                    if frames_ovr is not None and int(frames_ovr) != int(shared["frames"]):
                        clash = (f"model frames {frames_ovr} and an arm's generate.num_frames {shared['frames']} "
                                 "differ")
                    frames_ovr = int(shared.pop("frames"))
                if clash:
                    not_run.append({"family": fam, "target": t["name"], "arm": "comparison",
                                    "reason": f"arms would render different settings: {clash} (set it on the model "
                                              "entry, e.g. {\"family\": ..., \"frames\": 41}, or on every arm)"})
                    continue
                ok_base = list(ok)
                # single-user request batching ("request_batch": [4]): one client, every request asks for B images
                # with one seed, a comparison of its own (id suffix _c1_rb<B>) among the arms that list B in their
                # own "request_batch"; video has no clip-count request on Studio's job route, so none plans there
                rb_levels = ([] if card.get("kind") == "video" or not conc_plan
                             else [int(b) for b in (m.get("request_batch", req.get("request_batch")) or []) if int(b) > 1])
                for level, rb in [(lv, None) for lv in concurrency_levels(req_m, card)] + [(1, b) for b in rb_levels]:
                    # an arm may run at some levels only ("levels": [4, 16])
                    if rb:
                        ok = [a for a in ok_base if rb in [int(x) for x in (a.get("request_batch") or [])]]
                        # an arm's "request_batch_not_run": {family: reason}: that stack cannot ask one request for B
                        # images of this model (e.g. vLLM-Omni MiniMax-H3-Image refuses n > 1)
                        for a in [a for a in ok if fam in (a.get("request_batch_not_run") or {})]:
                            not_run.append({"family": fam, "target": t["name"], "arm": f"{arm_label(a)} B={rb}",
                                            "reason": a["request_batch_not_run"][fam]})
                        ok = [a for a in ok if fam not in (a.get("request_batch_not_run") or {})]
                        # the card's engines.<stack>.request_n.supported false: that engine returns / refuses fewer
                        # than B images for one request of this model (vLLM-Omni FLUX.3 refuses n > 1 with HTTP 500,
                        # SGLang Krea-2 silently renders 1): NOT_RUN at plan time, never BROKEN inside a lease
                        for a in [a for a in ok if request_n_refused(card, a)]:
                            not_run.append({"family": fam, "target": t["name"], "arm": f"{arm_label(a)} B={rb}",
                                            "reason": request_n_refused(card, a)})
                        ok = [a for a in ok if not request_n_refused(card, a)]
                    else:
                        # "request_batch_only": the arm runs its request_batch levels only (a tier of the in-request
                        # batched forward, e.g. MiniMax-H3-Image's opt-in batched path)
                        ok = [a for a in ok_base if not a.get("request_batch_only")
                              and (not level or not a.get("levels") or level in a["levels"])]
                    if not ok:
                        continue
                    cmp_id = (f"{slug(fam)}_{slug(t['name'])}" + (f"_b{bud:g}" if bud else "")
                              + (f"_f{int(frames_ovr)}" if frames_ovr is not None else "")
                              + (f"_s{size_ovr[0]}x{size_ovr[1]}" if size_ovr else "")
                              + (f"_c{level}" if level else "") + (f"_rb{rb}" if rb else ""))
                    if rb:
                        # a mirrored block (each arm twice: its own A/A pair): B images per request is a workload of
                        # its own, so a band from the 1-image levels says nothing about its noise
                        seq = comparison_sequence(cmp_id, ok, repeats, once = t["purpose"] != "timing",
                                                  single_block = True)
                    elif level:
                        # per level: one mirrored block (each arm twice: its A/A pair) at the A/A levels, else once
                        # an explicit "concurrency_aa": [] = no A/A level (every arm once); absent = lowest + highest
                        aa_levels = req_m.get("concurrency_aa")
                        if aa_levels is None:
                            aa_levels = [min(concurrency_levels(req_m, card)), max(concurrency_levels(req_m, card))]
                        aa_level = level in [int(x) for x in aa_levels]
                        seq = comparison_sequence(cmp_id, ok, repeats, once = not aa_level or t["purpose"] != "timing",
                                                  single_block = True)
                        # an arm's "aa_levels": [16] keeps its A/A repeat only at those levels (others run once at
                        # an A/A level: the mirrored block's second run of that arm is dropped)
                        seq = [x for x in seq if x[4] is None or x[0].get("aa_levels") is None
                               or level in [int(v) for v in x[0]["aa_levels"]]]
                    else:
                        seq = comparison_sequence(cmp_id, ok, repeats, once = t["purpose"] != "timing",
                                                  single_block = preflight)
                    ret = returning_spec(req, m) if t["purpose"] == "timing" and not level else None
                    ret_of: dict = {}
                    if ret:
                        for launch, arm, tag in returning_sequence(cmp_id, ok, ret["launches"]):
                            ret_of[tag] = launch
                            seq.append((arm, 0, launch, tag, None))
                    disk = [((card.get("formats") or {}).get(a["format"]) or {}).get("min_disk_gib") for a in ok]
                    cmp = {"id": cmp_id, "family": fam, "target": t["name"], "budget_gib": bud or None,
                           "disk_gib": max([float(x) for x in disk if x] or [0.0]) or None,
                           "purpose": t["purpose"], "arms": [arm_label(a) for a in ok], "runs": {}, "order": [], "aa_pairs": [],
                           "valid_if": "same vm_id and lane; SM clocks within 3% between the paired runs",
                           "est_min": 0.0, **({"concurrency": level} if level else {})}
                    pending, failed = [], None
                    for arm, block, pos, tag, aa in seq:
                        try:
                            cell = card_to_cell(card, arm, int(m.get("n", n)), int(m.get("warmup", warmup)))
                            if arm["stack"] == "studio" and cell.get("model") in repo_map:
                                # the request's Studio mirror (an unsloth/* copy of the upstream repo): what Studio
                                # loads; the upstream id is kept beside it for the record
                                cell["options"]["studio_model_upstream"] = cell["model"]
                                cell["model"] = repo_map[cell["model"]]
                            # same-prompt long / short pairs (steady s/image, derived s/step): one pair per run by
                            # default; the polled per-step time is the primary s/step on both stacks, and run_cell's
                            # own default (3 pairs) would add 6 renders to every run that the estimate never counted
                            cell["short_n"] = int(m.get("short_n", req.get("short_n", 1)))
                        except KeyError as exc:
                            failed = (arm_label(arm), str(exc))
                            break
                        if size_ovr is not None:
                            # one canvas on every stack: the cell fields every backend reads (Studio's generate,
                            # the baseline graph, the engine request); a card generate width / height is dropped
                            cell["width"], cell["height"] = size_ovr
                            gen_o = cell.get("options", {}).get("generate")
                            if isinstance(gen_o, dict):
                                gen_o.pop("width", None)
                                gen_o.pop("height", None)
                            cell.setdefault("options", {})["size_override"] = {
                                "width": size_ovr[0], "height": size_ovr[1],
                                "template": [(card.get("defaults") or {}).get("width"),
                                             (card.get("defaults") or {}).get("height")]}
                        if frames_ovr is not None:
                            # a short clip on BOTH stacks (same frames on every arm; a separate comparison id, never
                            # pooled with the template length); the parity gate still checks resolved == rendered
                            cell["frames"] = int(frames_ovr)
                            cell.setdefault("options", {})["frames_override"] = {
                                "frames": int(frames_ovr), "template": (card.get("defaults") or {}).get("frames")}
                        for k, v in shared.items():  # fps from one arm: every arm renders (and exports) at it
                            cell[k] = v
                        if req.get("page_cache") in ("drop", "keep"):  # every cell, both stacks: symmetric
                            cell["options"]["page_cache"] = req["page_cache"]
                        cell["tag"] = tag
                        cell["family"] = fam
                        if level:
                            # the concurrent window replaces the single-client new / short renders
                            cell["short_n"] = 0
                            cell["options"]["concurrency"] = level
                            cell["options"]["requests"] = concurrency_requests(req_m, card, level)
                            if rb:
                                # enough B-image requests that the steady window (after the first completion) holds
                                # request_batch_window_outputs images
                                want = int(req.get("request_batch_window_outputs", 24))
                                cell["options"]["request_batch"] = rb
                                cell["options"]["requests"] = -(-want // rb) + 1
                            if req.get("arrival"):
                                cell["options"]["arrival"] = dict(req["arrival"])
                            if req.get("cool_to_c") is not None:
                                cell["options"]["cool_to_c"] = req["cool_to_c"]
                            if req.get("concurrency_warmup_rounds") is not None:
                                cell["options"]["concurrency_warmup_rounds"] = int(req["concurrency_warmup_rounds"])
                            if (t["kind"] not in ("local", "cpu") or t.get("exclusive")) and arm["stack"] in ENGINE_STACKS:
                                cell["options"].setdefault("engine_offline", True)  # the VM prefetched the repo
                            # a batching arm must SHOW a batch > 1 in its window, else the cell is VOID (never a
                            # serial run labelled batching); Studio video has no coalescing, so it never claims it
                            if arm["stack"] in ENGINE_STACKS and arm.get("batching") == "on":
                                cell["options"]["expect_batching"] = True
                            if arm["stack"] == "studio" and card.get("kind") == "video":
                                cell["options"].pop("expect_batching", None)
                        cell["options"]["target"] = {"name": t["name"], "vm_id": None, "lane": None,
                                                     "account": req.get("account"),
                                                     "simulated_budget_gib": arm.get("budget_gib")}
                        cell["options"]["arm"] = {"stack": arm["stack"], "block": block, "order": "ABBA",
                                                  "aa_of": aa, "label": arm_label(arm), "comparison": cmp_id,
                                                  "purpose": arm.get("purpose") or t["purpose"], "format": arm["format"],
                                                  "tier": arm.get("tier")}
                        if arm.get("control"):  # e.g. "bf16_dit": a deliberate dense control under an int8 format
                            cell["options"]["arm"]["control"] = arm["control"]
                        if tag in ret_of:
                            # the returning-user arm (every stack, so the comparison stays symmetric): one warm home
                            # per arm; launch 1 primes it and is discarded, launches 2.. are recorded (2 is only half
                            # warm), the last one removes the home. report.py / card_timings.py key rows on the launch
                            launch = ret_of[tag]
                            cell["options"].update({"cache": "returning", "cache_key": f"{cmp_id}__{arm_label(arm)}",
                                                    "returning_launch": launch,
                                                    "returning_last": launch == ret["launches"]})
                            cell["options"]["arm"].update({"order": "returning", "block": 0,
                                                           "purpose": "warmup" if launch == 1 else
                                                           cell["options"]["arm"]["purpose"]})
                        dd = dense_dtype(card, arm["format"], t)
                        if dd:  # e.g. bf16 files on a T4: both stacks compute in fp16 (recorded; the gate checks it)
                            cell["options"]["dense_dtype"] = dd
                        if arm.get("budget_gib"):
                            cell["budget_gib"] = arm["budget_gib"]
                        cell["est_min"] = est_cell_min(card, t["name"], cell)
                        pending.append(cell)
                        if tag in ret_of:  # not a fresh repeat: its own list, never counted toward the A/A floor
                            cmp.setdefault("returning", {}).setdefault(arm_label(arm), []).append(tag)
                        else:
                            cmp["runs"].setdefault(arm_label(arm), []).append(tag)
                        cmp["order"].append(tag)
                        cmp["est_min"] += cell["est_min"]
                        if aa:
                            cmp["aa_pairs"].append([aa, tag])
                    refs = []
                    if not failed and req.get("reference") and t["purpose"] == "timing" and not level:
                        refs, ref_cells, ref_skip = reference_cells(cmp, card, ok, pending, t, req, fam)
                        not_run += ref_skip
                        pending += ref_cells
                        rd = [((card.get("formats") or {}).get(a["format"]) or {}).get("min_disk_gib") for a in refs]
                        if any(rd):  # the reference files land on the same VM (the Kaggle write cap counts them)
                            cmp["disk_gib"] = (cmp.get("disk_gib") or 0.0) + max(float(x) for x in rd if x)
                    if not failed:
                        for a in ok + refs:  # baseline-UI files -> download / build entries; Studio repos -> prefetch
                            if a["stack"] in ("blineui", "sdcpp"):
                                downloads.update(file_sources(card, a["format"], a["stack"])[0])
                            elif a["stack"] in ENGINE_STACKS:
                                pf = engine_prefetch(card, a["stack"], a.get("format"))
                                prefetch.update(pf)
                                cmp.setdefault("prefetch", [])
                                cmp["prefetch"] += [k for k in pf if k not in cmp["prefetch"]]
                            elif a["stack"] == "studio":
                                pf = studio_prefetch(card, a["format"], t["name"])
                                # the Studio cells load the mirror: prefetch it instead of the card's main repo. Only
                                # the main repo swaps: a companion entry (H3-Image reads its text encoder from
                                # MiniMaxAI/MiniMax-H3 by that id) keeps its upstream id
                                main = studio_main_repo(card, a["format"])
                                if main in repo_map:
                                    pf = {(k.replace(main, repo_map[main], 1) if e.get("repo") == main else k):
                                          ({**e, "repo": repo_map[main]} if e.get("repo") == main else e)
                                          for k, e in pf.items()}
                                prefetch.update(pf)
                                # which comparison needs which prefetch entry: each VM's export keeps only its own
                                # (common.plan_carry), never another VM's family snapshot
                                cmp.setdefault("prefetch", [])
                                cmp["prefetch"] += [k for k in pf if k not in cmp["prefetch"]]
                    if failed:
                        not_run.append({"family": fam, "target": t["name"], "arm": failed[0],
                                        "reason": f"card mapping: {failed[1]} (whole comparison dropped)"})
                        continue
                    differ = render_setting_mismatch(pending)
                    if differ:  # any other route to unequal canvases / clips: refused here, not after a render
                        not_run.append({"family": fam, "target": t["name"], "arm": "comparison",
                                        "reason": f"arms would render different settings: {differ}"})
                        continue
                    fixed = fixed_render_mismatch(pending)
                    if fixed:  # the cell would say one workload and the engine render another
                        not_run.append({"family": fam, "target": t["name"], "arm": "comparison",
                                        "reason": f"an engine cannot render these settings: {fixed}"})
                        continue
                    if t["purpose"] == "parity":
                        for c in pending:
                            c["options"]["parity_probe"] = True
                    elif req.get("parity", True) and (not level or (not rb and level in [
                            int(x) for x in (req.get("parity_levels") or [])])):
                        # "parity_levels": [1] probes the concurrent plan's N=1 comparison too; "parity_stacks"
                        # limits the probes to the stacks the gate can compare (the first arm of each)
                        p_arms = ok
                        if req.get("parity_stacks"):
                            seen_st: set = set()
                            p_arms = []
                            for a in ok:
                                if a["stack"] in req["parity_stacks"] and a["stack"] not in seen_st:
                                    seen_st.add(a["stack"])
                                    p_arms.append(a)
                        pending += parity_cells(cmp, card, p_arms, pending, fam, t, req, n, warmup)
                    cmp["parity_pairs"] = parity_pairs(cmp, ok, pending, t, req, fam)
                    cells += pending
                    cmp["est_min"] = round(cmp["est_min"], 1)
                    comparisons.append(cmp)
                    per_target_cmps.setdefault(t["name"], []).append(cmp)
    by_tag = {c["tag"]: c for c in cells}
    vms = []
    for t in targets:
        got, dropped = schedule_target(t, per_target_cmps.get(t["name"], []), by_tag, req)
        vms += got
        for cmp, why in dropped:
            comparisons.remove(cmp)
            gone = set(cmp["order"]) | set(cmp.get("parity_order") or [])
            cells = [c for c in cells if c["tag"] not in gone]
            not_run.append({"family": cmp["family"], "target": t["name"], "arm": "comparison", "reason": why})
    for c in list(by_tag.values()):
        if c["tag"].startswith("trial__"):
            cells.append(c)
    for card in cards.values():  # legacy per-card maps, then the request's own (staged / overridden files) win
        for src in (card.get("downloads"), (card.get("bline") or {}).get("downloads")):
            downloads.update(src or {})
    downloads.update(req.get("downloads") or {})
    plan = {"plan_version": 1, "name": req.get("name", "plan"), "downloads": downloads, "prefetch": prefetch,
            "created": time.strftime("%FT%TZ", time.gmtime()),
            "revisions": dict(req.get("revisions") or {}), "request": req, "cells": cells, "vms": vms,
            "comparisons": comparisons, "not_run": not_run}
    plan["estimate"] = estimate(plan)
    check_plan(plan)
    return plan


def returning_spec(req: dict, model: dict) -> dict | None:
    """{"launches": N} when the request (or the model entry) asks for returning-user arms: "returning": true (3
    launches: a discarded priming launch, launch 2, launch 3) or {"launches": N >= 3} (launches 3.. are the warm
    repeats, so 4+ gives the warm row an A/A band); None otherwise."""
    raw = model.get("returning", req.get("returning"))
    if not raw:
        return None
    launches = int(raw.get("launches", 3)) if isinstance(raw, dict) else 3
    if launches < 3:
        raise SystemExit("returning.launches must be >= 3 (launch 1 primes and is discarded, 2 is half warm)")
    return {"launches": launches}


def returning_sequence(cmp_id: str, arms: list, launches: int) -> list:
    """[(launch, arm, tag)] after the fresh ABBA blocks: launch by launch, the arms alternating in mirrored order
    (S C, C S, ...), so each stack's launch k follows the same amount of other-stack work."""
    out = []
    for launch in range(1, launches + 1):
        order = list(arms) if launch % 2 else list(reversed(arms))
        for arm in order:
            out.append((launch, arm, f"{cmp_id}__{arm_label(arm)}__r{launch}"))
    return out


SHARED_GENERATE = (("num_frames", "frames"), ("fps", "fps"))
RENDER_SETTINGS = ("width", "height", "frames", "fps", "steps")


def shared_arm_settings(arms: list, card: dict) -> tuple:
    """({cell key: value}, clash): the clip settings (options.generate num_frames / fps) any arm of a video
    comparison sets, which every arm then renders with; clash names arms that set different values (else None)."""
    if card.get("kind") != "video":
        return {}, None
    got: dict = {}
    for a in arms:
        gen = (a.get("options") or {}).get("generate") or {}
        for k_gen, k_cell in SHARED_GENERATE:
            if gen.get(k_gen) is not None:
                got.setdefault(k_cell, {})[arm_label(a)] = gen[k_gen]
    out = {}
    for k, by_arm in got.items():
        vals = {float(v) for v in by_arm.values()}
        if len(vals) > 1:
            return {}, f"{k} {by_arm}"
        v = next(iter(by_arm.values()))
        out[k] = int(v) if k == "frames" else v
    return out, None


def fixed_render_mismatch(cells: list) -> str | None:
    """'<arm>: frames 39 but the engine always renders 124, ...' when an engine cell's effective settings differ from
    the workload its engine always renders, or a canvas off the grid an aspect-ratio engine floors to, else None."""
    for c in cells:
        fixed = (c.get("options") or {}).get("engine_fixed_render") or {}
        off = [f"{k} {c.get(k)} but the engine always renders {v}" for k, v in fixed.items()
               if c.get(k) is not None and float(c[k]) != float(v)]
        mult = int(((c.get("options") or {}).get("engine_aspect_ratio") or {}).get("canvas_multiple") or 0)
        off += [f"{k} {c.get(k)} but the engine floors it to {int(c[k]) // mult * mult} (multiple of {mult})"
                for k in ("width", "height") if mult and isinstance(c.get(k), int) and c[k] % mult]
        if off:
            return f"{c['options']['arm']['label']}: " + ", ".join(off)
    return None


def render_setting_mismatch(cells: list) -> str | None:
    """'frames {arm: value, ...}' when the comparison's cells would render a different width / height / frames / fps /
    steps (numbers only: an edit card's reference-size placeholder is resolved at render time), else None."""
    for k in RENDER_SETTINGS:
        by_arm = {c["options"]["arm"]["label"]: c.get(k) for c in cells
                  if isinstance(c.get(k), (int, float)) and not isinstance(c.get(k), bool)}
        if len({float(v) for v in by_arm.values()}) > 1:
            return f"{k} {by_arm}"
    return None


REFERENCE_FORMATS = ("bf16",)
REF_DROP_OPTIONS = ("transformer_quant", "text_encoder_quant", "transformer_quant_fast_accum", "transformer_prequant_path",
                    "gguf_filename", "weight_dtype", "files", "dense_dtype", "control")
# render fields a reference run copies from its stack's timed run, so report.render_settings_diff finds nothing
REF_RENDER_FIELDS = ("kind", "width", "height", "steps", "guidance", "negative_prompt", "prompts", "n", "ids", "frames",
                     "fps", "budget_gib")


def reference_cells(cmp: dict, card: dict, arms: list, pending: list, t: dict, req: dict, fam: str) -> tuple:
    """(reference arms, cells, not_run entries) for request "reference": "bf16": per stack of the comparison whose
    arms are all quantised, one untimed bf16 run after the timed ones on the same VM and lane, rendering the same
    prompts, seeds and settings as that stack's timed runs (n new-prompt renders, no long / short pair). The record
    is purpose "reference": report.py never times it, it only scores the stack's quantised arms against it. A card
    or target that cannot run bf16 gives a NOT_RUN line (the LPIPS column then says why)."""
    fmt = str(req.get("reference") if req.get("reference") is not True else "bf16")
    if fmt not in REFERENCE_FORMATS:
        raise SystemExit(f"reference {fmt!r}: one of {REFERENCE_FORMATS}")
    first = {}
    for c in pending:
        arm = c["options"]["arm"]
        if arm.get("purpose") in ("timing", "quality") and c["options"].get("cache") != "returning":
            first.setdefault(arm["stack"], c)
    refs, cells, skip = [], [], []
    for stack, tmpl in first.items():
        if any(a["stack"] == stack and a["format"] in DENSE_FORMATS for a in arms):
            continue  # the stack already runs a dense arm here: that is its reference
        base = next(a for a in arms if a["stack"] == stack)
        ref = {k: v for k, v in base.items() if k not in ("format", "label_suffix", "solo", "purpose", "control")}
        # the arm's own quant / file / dtype options would make the "bf16" reference a quantised run (an int8 arm
        # scored against itself); its render options (generate: enhancer off, ...) stay
        ref["options"] = {k: v for k, v in (base.get("options") or {}).items() if k not in REF_DROP_OPTIONS}
        if isinstance(ref["options"].get("load"), dict):  # load_kwargs applies options.load last: strip it there too
            ref["options"]["load"] = {k: v for k, v in ref["options"]["load"].items() if k not in REF_DROP_OPTIONS}
        ref.update({"format": fmt, "label_suffix": "ref", "purpose": "reference"})
        if dense_dtype(card, fmt, t):
            # an fp16-only card (T4) computes the bf16 files in fp16: not the bf16 reference the score claims
            skip.append({"family": fam, "target": t["name"], "arm": arm_label(ref),
                         "reason": f"reference arm: {t['name']} has no bf16 compute (fp16-only card); no bf16 reference"})
            continue
        why = format_blocker(card, fmt, t, ref, req.get("downloads"))
        if why:
            skip.append({"family": fam, "target": t["name"], "arm": arm_label(ref), "reason": f"reference arm: {why}"})
            continue
        try:
            cell = card_to_cell(card, ref, int(tmpl.get("n") or 1), int(tmpl.get("warmup") or 1))
        except KeyError as exc:
            skip.append({"family": fam, "target": t["name"], "arm": arm_label(ref), "reason": f"reference arm: {exc}"})
            continue
        for k in REF_RENDER_FIELDS:
            if k in tmpl:
                cell[k] = copy.deepcopy(tmpl[k])
        cell["short_n"] = 0
        # untimed, so it loads online: the VM's prefetch skips a whole-repo snapshot an earlier online probe of the
        # QUANTISED format "fetched", which never pulled the dense transformer the reference reads (lpips_l4, Nov 24:
        # the Studio bf16 reference failed offline on the missing transformer shards)
        if stack == "studio":
            cell["options"]["local_files_only"] = False
        for k in ("frames_override", "page_cache", "precision_on"):
            if k in tmpl["options"] and k not in cell["options"]:
                cell["options"][k] = copy.deepcopy(tmpl["options"][k])
        label = arm_label(ref)
        cell["tag"] = f"{cmp['id']}__{label}"
        cell["family"] = fam
        cell["options"]["target"] = copy.deepcopy(tmpl["options"]["target"])
        cell["options"]["arm"] = {"stack": stack, "block": 0, "order": "reference", "aa_of": None, "label": label,
                                  "comparison": cmp["id"], "purpose": "reference", "format": fmt,
                                  "tier": ref.get("tier"), "reference_for": tmpl["options"]["arm"]["label"]}
        dd = dense_dtype(card, fmt, t)
        if dd:
            cell["options"]["dense_dtype"] = dd
        cell["est_min"] = est_cell_min(card, t["name"], cell)
        cmp["order"].append(cell["tag"])
        cmp.setdefault("references", {})[stack] = cell["tag"]
        cmp["est_min"] += cell["est_min"]
        refs.append(ref)
        cells.append(cell)
    return refs, cells, skip


# ------------------------------------------------------------------------------------------------ preflight
# The tester's workload ids -> our model cards (README "Comparing the outside tester's numbers") and the Studio
# config their plans pair them with (configs.json studio.<config>)
TESTER_WORKLOADS = {"Q1": ("qwen-image-2.1", "qwen"), "T1": ("qwen-image-2.1-turbo", "qwen_turbo"),
                    "Q3": ("qwen-image-2.1-edit", "qwen"), "K1": ("flux.3-klein", "klein"),
                    "KB": ("flux.3-klein-base", "klein_base"), "HI": ("minimax-h3-image", "h3_image"),
                    "H1": ("minimax-h3", "h3_video")}
PREFLIGHT_CARDS = ("colab:L4", "colab:A100-40", "colab:T4", "colab:G4")
PREFLIGHT_FORMAT = "int8"  # the card format whose files / prefetch the tester's default load resolves to
# generations before the timed one when --warmup is given without a tester cadence (cold + 2 warm-ups: Studio's
# deferred Auto compile engages on the third generation)
PREFLIGHT_WARMUP = 3
# The tester's bench.py cadence per workload when no plan line names it: (--n-warm, --n-new). bench.py sends a cold
# render, n_warm warm-ups and n_new timed new-prompt renders back to back (the next request 0.00-0.06 s after the last
# returns); its R7 / R8 plans run Klein base, H3-Image, edit and H3 video with one warm-up (H3 video: 2 timed clips)
TESTER_CADENCE_DEFAULT = (2, 3)
TESTER_CADENCE = {"KB": (1, 3), "HI": (1, 3), "Q3": (1, 3), "H1": (1, 2)}
# "back_to_back" (default): the tester's cadence, no idle gap between requests (media is fetched after the last
# render); "gapped": an idle spell of PREFLIGHT_GAP_S before every render after the first (Studio's idle-time work,
# e.g. the deferred CUTLASS race, runs in it), the cadence of a user who looks at each image
PREFLIGHT_CADENCES = ("back_to_back", "gapped")
PREFLIGHT_GAP_S = 3.0


def tester_package(path: str) -> dict:
    """{"configs", "bench", "plans"} paths of an external tester package (a dir holding bench/configs.json, or the
    configs.json itself). Read only: nothing in it is imported or run."""
    p = Path(path).expanduser()
    if p.is_file():
        cfg = p
    else:
        found = sorted(p.glob("**/bench/configs.json")) or sorted(p.glob("**/configs.json"))
        if not found:
            raise SystemExit(f"--preflight {path}: no bench/configs.json under it")
        cfg = found[0]
    bench = cfg.parent / "bench.py"
    plans = sorted((cfg.parent.parent / "plans").glob("*.txt")) if (cfg.parent.parent / "plans").is_dir() else []
    return {"configs": cfg, "bench": bench if bench.is_file() else None, "plans": plans}


def tester_workloads(bench_py) -> dict:
    """WORKLOADS from the tester's bench.py, by ast (literal dict(...) / {...} entries only; never executed)."""
    import ast  # noqa: PLC0415

    if not bench_py:
        return {}
    tree = ast.parse(Path(bench_py).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "WORKLOADS" for t in node.targets):
            out = {}
            for k, v in zip(node.value.keys, node.value.values):
                key = ast.literal_eval(k)
                if isinstance(v, ast.Call) and getattr(v.func, "id", None) == "dict":
                    out[key] = {kw.arg: ast.literal_eval(kw.value) for kw in v.keywords}
                else:
                    out[key] = ast.literal_eval(v)
            return out
    return {}


def _tester_plan_lines(plan_txt) -> list:
    """{argv flag: value} per Studio line of a tester plans/*.txt (one bench.py argv per line)."""
    out = []
    for ln in Path(plan_txt).read_text().splitlines():
        parts = ln.split()
        if not parts or parts[0].startswith("#") or "--stack" not in parts:
            continue
        kv = {parts[i]: parts[i + 1] for i in range(len(parts) - 1) if parts[i].startswith("--")}
        if kv.get("--stack") == "studio":
            out.append(kv)
    return out


def tester_plan_cells(plan_txt) -> list:
    """[(config, workload)] in first-seen order from a tester plans/*.txt (one bench.py argv per line)."""
    out = []
    for kv in _tester_plan_lines(plan_txt):
        pair = (kv.get("--config"), kv.get("--workload"))
        if pair not in out:
            out.append(pair)
    return out


def tester_cadence(plan_txts: list, workload: str) -> tuple:
    """(n_warm, n_new, source) the tester runs a workload with: the largest --n-warm / --n-new of its Studio lines in
    the given plans (the first plan that names the workload wins), else TESTER_CADENCE / bench.py's defaults."""
    for p in plan_txts:
        try:
            lines = [kv for kv in _tester_plan_lines(p) if kv.get("--workload") == workload]
        except OSError:
            continue
        if lines:
            dw, dn = TESTER_CADENCE_DEFAULT
            nw = max(int(kv.get("--n-warm", dw)) for kv in lines)
            nn = max(int(kv.get("--n-new", dn)) for kv in lines)
            return nw, nn, str(p)
    nw, nn = TESTER_CADENCE.get(workload, TESTER_CADENCE_DEFAULT)
    return nw, nn, "plan.TESTER_CADENCE"


def preflight_request(pkg: str, base_sha: str, head_sha: str, cards: list | None = None, workloads: list | None = None,
                      tester_plan: str | None = None, sets: list | None = None, zoo_sha: str | None = None,
                      bline_ref: str | None = None, account: str | None = None, name: str | None = None,
                      warmup: int | None = None, cadence: str = "back_to_back", gap_s: float | None = None) -> dict:
    """The request for the tester's matrix as an engagement + quick-timing pass (see the module docstring)."""
    if cadence not in PREFLIGHT_CADENCES:
        raise SystemExit(f"--cadence {cadence}: one of {PREFLIGHT_CADENCES}")
    info = tester_package(pkg)
    configs = json.loads(Path(info["configs"]).read_text())
    studio_cfg = configs.get("studio") or {}
    wls = tester_workloads(info["bench"])
    pairs = tester_plan_cells(tester_plan) if tester_plan else [(TESTER_WORKLOADS[w][1], w) for w in TESTER_WORKLOADS]
    if workloads:
        pairs = [x for x in pairs if x[1] in workloads] + [(TESTER_WORKLOADS[w][1], w) for w in workloads
                                                           if w in TESTER_WORKLOADS and w not in {y for _, y in pairs}]
    over: dict = {}
    for item in sets or []:  # "H1.frames=41": a smaller setting that still shows the lever
        k, _, v = item.partition("=")
        wid, _, field = k.partition(".")
        over.setdefault(wid, {})[field] = json.loads(v) if v[:1] in "0123456789-[{tf" else v
    models, arms, skipped = [], [], []
    seen_fam: dict = {}
    for cfg_name, wid in pairs:
        if wid in TESTER_WORKLOADS and TESTER_WORKLOADS[wid][0] in seen_fam:
            # one comparison per card family: a second (config, workload) on the same family would share its
            # comparison id and arm labels (duplicate tags); it is named, not run
            skipped.append({"workload": wid, "config": cfg_name,
                            "reason": f"family {TESTER_WORKLOADS[wid][0]} already runs as {seen_fam[TESTER_WORKLOADS[wid][0]]}"})
            continue
        if wid not in TESTER_WORKLOADS:
            skipped.append({"workload": wid, "reason": "no model card mapped (plan.TESTER_WORKLOADS)"})
            continue
        fam = TESTER_WORKLOADS[wid][0]
        wl = {**(wls.get(wid) or {}), **over.get(wid, {})}
        sc = studio_cfg.get(cfg_name) or {}
        if not wl or not sc:
            skipped.append({"workload": wid, "reason": f"package has no {'WORKLOADS entry' if not wl else 'studio config ' + str(cfg_name)}"})
            continue
        gen = {k: v for k, v in (sc.get("gen") or {}).items()}
        for src, dst in (("w", "width"), ("h", "height"), ("steps", "steps"), ("guidance", "guidance"),
                         ("frames", "num_frames"), ("fps", "fps")):
            if wl.get(src) is not None:
                gen[dst] = wl[src]
        load = dict(sc.get("load") or {})
        # the tester's /load body IS the load: its model_path replaces the card's model, every other key goes to
        # options.load (StudioBackend.load_kwargs applies it last), and no card quant pin is kept
        model = load.pop("model_path", None) or load.pop("model", None)
        # the tester's render count: cold + n_warm warm-ups + n_new timed renders (a --warmup override replaces the
        # renders before the timed ones; the timed count never drops below the tester's)
        plans = ([tester_plan] if tester_plan else []) + sorted((str(p) for p in info["plans"]), reverse = True)
        n_warm, n_new, cad_src = tester_cadence(plans, wid)
        cell_warmup = int(warmup) if warmup is not None else 1 + n_warm
        opts = {"generate": gen, "local_files_only": False, "transformer_quant": None, "text_encoder_quant": None,
                "load": load, "cadence": cadence,
                **({"gap_s": float(PREFLIGHT_GAP_S if gap_s is None else gap_s)} if cadence == "gapped" else {}),
                # every arm starts from an empty verdict cache (run_cell clears <studio home>/cache/diffusion_*)
                "clear_verdict_caches": True,
                "preflight": {"workload": wid, "config": cfg_name, "label": wl.get("label"),
                              "load": dict(sc.get("load") or {}), "n_warm": n_warm, "n_new": n_new,
                              "cadence_source": cad_src, "pre_renders": cell_warmup, "timed_renders": n_new,
                              "cadence": cadence}}
        for role, sha in (("base", base_sha), ("head", head_sha)):
            o = copy.deepcopy(opts)
            o["preflight_role"] = role
            if role == "base":
                o["studio_src"] = sha
                o["expect_studio_sha"] = sha
            # tier None: no speed_mode in the load, as the tester sends it (Studio's deferred Auto compile engages
            # only with speed_mode unset)
            arms.append({"stack": "studio", "format": PREFLIGHT_FORMAT, "tier": None, "label_suffix": role,
                         "solo": True, "families": [fam], "options": o, **({"model": model} if model else {})})
        models.append({"family": fam, "formats": [PREFLIGHT_FORMAT], "n": n_new, "warmup": cell_warmup, "short_n": 0})
        seen_fam[fam] = f"{wid} / {cfg_name}"
    if not models:
        raise SystemExit(f"--preflight: no workload left to run ({skipped})")
    pin = json.loads((HERE / "models" / "BLINE_PIN.json").read_text())
    req = {"name": name or f"preflight_{base_sha[:10]}_vs_{head_sha[:10]}",
           "preflight": {"package": str(info["configs"]), "tester_plan": tester_plan, "base": base_sha,
                         "head": head_sha, "workloads": [w for _, w in pairs if w in TESTER_WORKLOADS],
                         "skipped": skipped, "sets": list(sets or [])},
           "revisions": {"unsloth_sha": head_sha, "bline_ref": bline_ref or pin["tag"],
                         **({"zoo_sha": zoo_sha} if zoo_sha else {})},
           "models": models, "arms": arms, "targets": list(cards or PREFLIGHT_CARDS), "repeats": 2,
           "n": max(m["n"] for m in models), "warmup": max(m["warmup"] for m in models), "short_n": 0,
           "parity": False, "negative_control": False}
    if account:
        req["account"] = account
    return req


def parity_cells(cmp: dict, card: dict, arms: list, pending: list, fam: str, t: dict, req: dict, n: int,
                 warmup: int) -> list:
    """One untimed parity probe (run_cell --parity: sigmas, denoiser evaluations, noise, resolved settings,
    precision) per arm of every format two or more stacks run; they run after the VM's trial and before the
    comparison's timed cells, and parity.gate_plan turns a VOID group's timed cells into NOT_RUN."""
    by_fmt: dict = {}
    for a in arms:
        by_fmt.setdefault(a["format"], []).append(a)
    out = []
    # a fresh timed cell is the probe's template: a returning cell's warm home / launch fields stay off the probe
    first = {c["options"]["arm"]["label"]: c for c in pending if c["options"].get("cache") != "returning"}
    for fmt, fa in by_fmt.items():
        if len({a["stack"] for a in fa}) < 2:
            continue
        for a in fa:
            base = first.get(arm_label(a))
            if base is None:
                continue
            c = copy.deepcopy(base)
            c.update({"tag": f"{cmp['id']}__{arm_label(a)}__parity", "n": 1, "warmup": 1, "short_n": 0})
            c["options"]["parity_probe"] = True
            for k in C.CONCURRENT_OPTION_KEYS:  # a probe of a concurrent plan's cell is one single-client render
                c["options"].pop(k, None)
            if a["stack"] == "studio":
                # untimed, so this load may download: Studio fetches what IT resolves for the format (its hosted
                # prequant denoiser / text encoder files, which the card's sources do not list) into the VM's HF
                # cache, and every timed Studio cell after it loads offline (local_files_only) from that cache
                c["options"]["local_files_only"] = False
            c["options"]["arm"] = {**c["options"]["arm"], "order": "parity", "aa_of": None, "block": 0,
                                   "purpose": "parity"}
            c["est_min"] = round(base["est_min"] * 0.5, 2)
            cmp.setdefault("parity_order", []).append(c["tag"])
            cmp["est_min"] = round(cmp["est_min"] + c["est_min"], 2)
            out.append(c)
            if req.get("negative_control") and a["stack"] == "studio" and not any(
                    x["options"].get("negative_control") for x in out):
                # the gate must be able to FAIL on real records: the same Studio probe with one step fewer (more
                # when steps <= 2) is paired with the baseline probe and must come back VOID (parity.gate_plan)
                neg = copy.deepcopy(c)
                steps = int(neg.get("steps") or 2)
                neg["steps"] = steps - 1 if steps > 2 else steps + 1
                neg["tag"] = f"{cmp['id']}__{arm_label(a)}__parity_negctl"
                neg["options"]["negative_control"] = f"steps {steps} -> {neg['steps']}"
                cmp["parity_order"].append(neg["tag"])
                cmp["est_min"] = round(cmp["est_min"] + neg["est_min"], 2)
                out.append(neg)
    return out


def parity_pairs(cmp: dict, arms: list, cells: list, t: dict, req: dict, fam: str) -> list:
    """[{format, a: studio probe tag, b: other probe tag, quality, waive}] for parity.gate_plan."""
    tag_of, neg_of = {}, {}
    for c in cells:
        arm = c["options"]["arm"]
        if c["options"].get("negative_control"):
            neg_of.setdefault(arm["label"], c)
        elif c["options"].get("parity_probe"):
            tag_of.setdefault(arm["label"], c["tag"])
    waive = list((req.get("parity_waive") or {}).get(fam) or [])
    out = []
    for s in [a for a in arms if a["stack"] == "studio"]:
        for o in [a for a in arms if a["stack"] != "studio" and a["format"] == s["format"]]:
            ta, tb = tag_of.get(arm_label(s)), tag_of.get(arm_label(o))
            if ta and tb:
                out.append({"format": s["format"], "a": ta, "b": tb, "quality": t["purpose"] == "quality",
                            "waive": waive})
            neg = neg_of.get(arm_label(s))
            if neg is not None and tb and not any(x.get("expect") == "VOID" for x in out):
                out.append({"format": s["format"], "a": neg["tag"], "b": tb, "quality": t["purpose"] == "quality",
                            "waive": waive, "expect": "VOID", "negative_control": neg["options"]["negative_control"]})
    return out


def schedule_target(t: dict, cmps: list, by_tag: dict, req: dict) -> list:
    """Pack comparisons into VMs (first fit under max_vm_min) and lanes, then build each VM's slots."""
    dropped: list = []
    if not cmps:
        return [], dropped
    lanes = t["lanes"] if t["lane_mode"] != "single" else 1
    cap = float(t.get("max_vm_min") or 1e9) - float(t.get("setup_min") or 0)
    vms: list = []
    for cmp in sorted(cmps, key = lambda c: -c["est_min"]):
        if cmp["est_min"] > cap:
            dropped.append((cmp, f"needs ~{cmp['est_min']:.0f} min, over one {t['name']} VM's {cap:.0f} min: "
                                 "lower n / repeats or split the family's arms"))
            continue
        placed = False
        wcap = t.get("write_cap_gb")
        for vm in vms:
            if wcap and sum(c.get("disk_gib") or 0 for lc in vm["_lanes"] for c in lc) + (cmp.get("disk_gib") or 0) \
                    > float(wcap):
                continue  # the target's per-VM write cap (Kaggle /tmp): a fresh VM, a fresh /tmp
            loads = [sum(c["est_min"] for c in vm["_lanes"][i]) for i in range(lanes)]
            i = min(range(lanes), key = lambda k: loads[k])
            # same_stack may fall back to serial (lanes not mirrored) and serial runs one cell at a time: the VM's
            # wall is then the SUM of its lanes, so that is what the cap holds
            wall = sum(loads) if t["lane_mode"] in ("serial", "same_stack") else max(loads)
            if wall < cap and (sum(loads) if t["lane_mode"] in ("serial", "same_stack") else loads[i]) \
                    + cmp["est_min"] <= cap:
                vm["_lanes"][i].append(cmp)
                placed = True
                break
        if not placed:
            vms.append({"_lanes": [[cmp]] + [[] for _ in range(lanes - 1)]})
    out = []
    for k, vm in enumerate(vms):
        vm_id = f"{slug(t['name'])}-{k + 1}"
        queues = []
        for lane, lane_cmps in enumerate(vm["_lanes"]):
            q = []
            for cmp in lane_cmps:
                cmp["vm_id"], cmp["lane"] = vm_id, lane
                for tag in cmp.get("parity_order") or []:
                    c = by_tag[tag]
                    c["options"]["target"].update({"vm_id": vm_id, "lane": lane if lanes > 1 else None})
                    q.append({"tag": tag, "lane": lane, "stack": c["options"]["arm"]["stack"], "timed": False, "parity": True,
                              "comparison": cmp["id"], "family": cmp["family"], "est_min": c["est_min"]})
                for tag in cmp["order"]:
                    c = by_tag[tag]
                    c["options"]["target"].update({"vm_id": vm_id, "lane": lane if lanes > 1 else None})
                    q.append({"tag": tag, "lane": lane, "stack": c["options"]["arm"]["stack"],
                              "timed": t["purpose"] == "timing", "family": cmp["family"],
                              "comparison": cmp["id"], "est_min": c["est_min"]})
            queues.append(q)
        slots, effective = merge_lanes(queues, t["lane_mode"], req.get("max_parallel_studio"), with_mode = True)
        for slot in slots:  # each run records its neighbour: report / reviewers see who shared the host
            for it in slot:
                by_tag[it["tag"]]["options"]["target"]["concurrent_with"] = \
                    [o["tag"] for o in slot if o is not it] or None
        # one trial per lane (each lane's own GPU / CPU slice): a lane-1 fault surfaces before any timed cell
        trials = []
        for lane, q in enumerate(queues):
            if not q:
                continue
            # "trial_family": the trial copies that model's first timed cell (a cheap, well-trodden load), not the
            # biggest comparison's: a trial that fails stops every lease after it
            first = next((it for it in q if not it.get("parity") and req.get("trial_family")
                          and by_tag[it["tag"]].get("card") == req["trial_family"]), q[0])
            if t["kind"] in ("colab", "kaggle") and (first.get("parity") or req.get("preflight")):
                # the lane's first item is already an untimed one-render load of the same stack and model (a parity
                # probe): it IS the trial (the VM driver stops on it the same way), saving a whole Studio cold load
                # + compile per VM (162-585 s per VM in the validation round). Other targets keep a trial__ cell
                # (the AMD / Mac / tester runners key on that tag). Preflight has no parity probe, and a separate
                # trial load of H3 video would cost as much as a timed run: its first timed run is the trial (it
                # stays timed; a failure stops the VM)
                first["trial"] = True
                by_tag[first["tag"]]["options"]["arm"]["trial"] = True
                continue
            ttag = f"trial__{vm_id}" + (f"__l{lane}" if lane else "")
            trial = copy.deepcopy(by_tag[first["tag"]])
            trial.update({"tag": ttag, "n": 1, "warmup": 0, "short_n": 0, "est_min": 0.0})
            trial["options"].pop("parity_probe", None)
            # a trial is one single-client render (does the stack load and render here), never a concurrent window:
            # a copied concurrent cell would run its whole N-client window (16 x 4 requests) as the "trial"
            for k in C.CONCURRENT_OPTION_KEYS:
                trial["options"].pop(k, None)
            trial["options"]["arm"] = {**trial["options"]["arm"], "order": "trial", "aa_of": None, "block": 0,
                                       "purpose": "trial"}
            trial["options"]["target"].update({"lane": lane if lanes > 1 else None, "concurrent_with": None})
            trial["est_min"] = round(first["est_min"] * 0.5, 2)
            by_tag[ttag] = trial
            trials.append([{"tag": ttag, "lane": lane, "stack": trial["options"]["arm"]["stack"], "timed": False,
                            "comparison": None, "est_min": trial["est_min"], "trial": True}])
        slots = trials + slots
        wall = sum(max(it["est_min"] for it in s) for s in slots) + float(t.get("setup_min") or 0)
        out.append({"vm_id": vm_id, "target": t["name"], "kind": t["kind"], "gpu": t["gpu"], "lanes": lanes,
                    "lane_mode": t["lane_mode"], "lane_mode_effective": effective, "purpose": t["purpose"],
                    "exclusive": bool(t.get("exclusive")), "account": req.get("account"),
                    "comparisons": [c["id"] for lc in vm["_lanes"] for c in lc], "slots": slots,
                    "est_min": round(wall, 1),
                    "est_cu": round(wall / 60.0 * float(t.get("cu_per_h") or 0), 2)})
    return out, dropped


def lane_signature(q: list) -> list:
    """What a lane runs, slot by slot, for the mirrored-lanes test: (stack, family, arm label, timed, parity)."""
    return [(it["stack"], it.get("family"), (it["tag"].split("__")[1] if "__" in it["tag"] else it["tag"]),
             bool(it.get("timed")), bool(it.get("parity"))) for it in q]


def merge_lanes(queues: list, mode: str, max_parallel_studio=None, with_mode: bool = False):
    """Slots (lists of items run at the same time). One lane: one item per slot. serial: one item per slot,
    alternating lanes. same_stack: the lanes run in lockstep only when their queues are MIRRORED (the same stack /
    arm / timed-or-parity sequence, so every run's neighbour is a run of the same kind on the other GPU and the
    arms of a comparison all see the same concurrency); anything else falls back to serial. A Studio cap
    (max_parallel_studio) below the lane count also means serial. With ``with_mode`` returns (slots, mode run)."""
    queues = [list(q) for q in queues if q]
    effective = mode
    if len(queues) <= 1 or mode in ("single",):
        slots = [[it] for q in queues for it in q]
        effective = "single"
    elif mode == "same_stack" and len({len(q) for q in queues}) == 1 and \
            all(lane_signature(q) == lane_signature(queues[0]) for q in queues[1:]) and \
            not (max_parallel_studio is not None and any(it["stack"] == "studio" for it in queues[0])
                 and len(queues) > int(max_parallel_studio)):
        slots = [list(items) for items in zip(*queues)]
        effective = "same_stack (mirrored lanes, lockstep)"
    else:
        slots, i = [], 0
        while any(queues):
            q = queues[i % len(queues)]
            if q:
                slots.append([q.pop(0)])
            i += 1
        effective = "serial" if mode == "serial" else "serial (same_stack fallback: lanes not mirrored)"
    return (slots, effective) if with_mode else slots


def estimate(plan: dict) -> dict:
    per = {}
    for vm in plan["vms"]:
        p = per.setdefault(vm["target"], {"vms": 0, "wall_min": 0.0, "cu": 0.0, "timed_runs": 0, "runs": 0})
        p["vms"] += 1
        p["wall_min"] = round(p["wall_min"] + vm["est_min"], 1)
        p["cu"] = round(p["cu"] + vm["est_cu"], 2)
        p["timed_runs"] += sum(1 for s in vm["slots"] for it in s if it.get("timed"))
        p["runs"] += sum(1 for s in vm["slots"] for it in s if not it.get("trial"))
    return {"per_target": per, "total_cu": round(sum(p["cu"] for p in per.values()), 2),
            "total_vm_min": round(sum(p["wall_min"] for p in per.values()), 1),
            "note": "rough: render time from the card's formats.<fmt>.est_s_per_render for the target's GPU (else its L4 "
                    "figure x a per-target factor, else 12 s image / 150 s video); CU at cloud_pool.TIERS rates; the "
                    "trial cell's timing is the real number"}


def check_plan(plan: dict) -> None:
    """Assert the scheduling rules on the built plan (a bug here must never reach a VM)."""
    tags = [c["tag"] for c in plan["cells"]]
    dup = {t for t in tags if tags.count(t) > 1}
    assert not dup, f"duplicate tags {dup}"
    cell = {c["tag"]: c for c in plan["cells"]}
    vm_ids = [vm["vm_id"] for vm in plan["vms"]]
    assert len(set(vm_ids)) == len(vm_ids), f"duplicate vm_ids {sorted({v for v in vm_ids if vm_ids.count(v) > 1})}"
    for vm in plan["vms"]:
        assert vm["slots"] and vm["slots"][0][0].get("trial"), f"{vm['vm_id']}: trial cell is not first"
        for slot in vm["slots"]:
            timed = [it for it in slot if it.get("timed")]
            assert len({it["stack"] for it in timed}) <= 1, f"{vm['vm_id']}: mixed stacks side by side {slot}"
            assert len({it["lane"] for it in slot}) == len(slot), f"{vm['vm_id']}: two items on one lane {slot}"
            if vm["lane_mode"] == "serial" or str(vm.get("lane_mode_effective", "")).startswith("serial"):
                assert len(slot) <= 1, f"{vm['vm_id']}: two cells at once in a serial VM {slot}"
            if len(slot) > 1:
                assert len({(it["stack"], it.get("family"), it["tag"].split("__")[1] if "__" in it["tag"] else "")
                            for it in slot}) == 1, f"{vm['vm_id']}: side-by-side runs of different kinds {slot}"
    for cmp in plan["comparisons"]:
        every = [t for tl in list(cmp["runs"].values()) + list((cmp.get("returning") or {}).values()) for t in tl]
        vms = {cell[t]["options"]["target"]["vm_id"] for t in every}
        lanes = {cell[t]["options"]["target"]["lane"] for t in every}
        assert len(vms) == 1 and len(lanes) == 1, f"{cmp['id']} split across VMs / lanes {vms} {lanes}"
        if cmp["purpose"] == "timing" and not cmp.get("concurrency"):
            need = 2 if (plan.get("request") or {}).get("preflight") else 3
            for arm, tl in cmp["runs"].items():
                assert len(tl) >= need, f"{cmp['id']} {arm}: {len(tl)} runs < {need}"
            excl = any(v.get("exclusive") for v in plan["vms"] if v["vm_id"] in vms)  # local --exclusive --b200
            assert target_info(cmp["target"])["timing"] or excl, f"{cmp['id']}: timing on {cmp['target']}"
    json.dumps(plan, allow_nan = False)


def prompt_rows(cell: dict) -> list:
    """[{id, seed}] run_cell will render as kind "new" (common.load_prompts: the first n rows, or cell ids)."""
    try:
        import common as C  # noqa: PLC0415

        rows = C.load_prompts(cell.get("prompts") or "image_24", cell.get("n"), cell.get("ids"))
        return [{"id": r.get("id"), "seed": r.get("seed")} for r in rows]
    except Exception:  # noqa: BLE001 - an unreadable prompt set leaves the seeds to the record, not a crash
        return []


def cases_doc(plan: dict) -> dict:
    """report.py's expected case set (its expected_cases reads {"cases": [{"tag": ...}]}): every planned run but the
    untimed trial cells, with its comparison, arm, repeat, prompts and seeds; plus each comparison's arms and
    repeats so completeness can be judged per comparison."""
    cell = {c["tag"]: c for c in plan["cells"]}
    cases = []
    for cmp in plan["comparisons"]:
        for tag in cmp["order"]:
            c = cell[tag]
            arm = c["options"]["arm"]
            rows = prompt_rows(c)
            cases.append({"tag": tag, "comparison": cmp["id"], "family": cmp["family"], "target": cmp["target"],
                          "vm_id": c["options"]["target"]["vm_id"], "lane": c["options"]["target"]["lane"],
                          "stack": arm["stack"], "arm": arm.get("label"), "block": arm["block"],
                          "repeat": (cmp["runs"][arm["label"]].index(tag) + 1 if tag in cmp["runs"].get(arm["label"], [])
                                     else None), "aa_of": arm.get("aa_of"),
                          "cache": c["options"].get("cache") or "fresh",
                          "returning_launch": c["options"].get("returning_launch"),
                          "purpose": arm.get("purpose"), "prompts": c.get("prompts"), "n": c.get("n"),
                          "warmup": c.get("warmup"), "prompt_ids": [r["id"] for r in rows],
                          "seeds": [r["seed"] for r in rows],
                          "simulated_budget_gib": c["options"]["target"].get("simulated_budget_gib")})
    comps = [{"id": c["id"], "family": c["family"], "target": c["target"], "vm_id": c.get("vm_id"),
              "purpose": c["purpose"], "arms": c["arms"], "repeats": {a: len(t) for a, t in c["runs"].items()},
              "returning": {a: len(t) for a, t in (c.get("returning") or {}).items()},
              "budget_gib": c["budget_gib"]} for c in plan["comparisons"]]
    return {"plan": plan["name"], "created": plan["created"], "cases": cases, "comparisons": comps,
            "not_run": plan["not_run"]}


def listing(plan: dict) -> str:
    lines = [f"plan {plan['name']}: {len(plan['cells'])} cells, {len(plan['vms'])} VMs, "
             f"{len(plan['comparisons'])} comparisons, {len(plan['not_run'])} NOT_RUN"]
    for vm in plan["vms"]:
        lines.append(f"\n[{vm['vm_id']}] {vm['target']} lanes={vm['lanes']} ({vm['lane_mode']}) purpose={vm['purpose']} "
                     f"~{vm['est_min']:.0f} min ~{vm['est_cu']:.1f} CU")
        for i, slot in enumerate(vm["slots"]):
            lines.append(f"  {i:3d} " + "  ||  ".join(
                f"L{it['lane']} {'TRIAL ' if it.get('trial') else ''}{'PARITY ' if it.get('parity') else ''}{it['tag']} ({it['stack']}, ~{it['est_min']:.0f}m)"
                for it in slot))
    kern = {k: e for k, e in (plan.get("prefetch") or {}).items() if e.get("kernel_version") is not None}
    if kern:  # Hub kernels the VM driver fetches in the engine venv before any server starts offline
        lines.append("\nKERNEL_PREFETCH:")
        for k, e in kern.items():
            lines.append(f"  {e['repo']} version={e['kernel_version']} in the {e['engine']} venv ({k})")
    if plan["not_run"]:
        lines.append("\nNOT_RUN:")
        for r in plan["not_run"]:
            lines.append(f"  {r['family']} @ {r['target']} {r['arm']}: {r['reason']}")
    e = plan["estimate"]
    lines.append(f"\nestimate: {e['total_vm_min']:.0f} VM-min, {e['total_cu']:.1f} CU ({e['note']})")
    for t, p in e["per_target"].items():
        lines.append(f"  {t}: {p['vms']} VM, {p['runs']} runs ({p['timed_runs']} timed), ~{p['wall_min']:.0f} min, ~{p['cu']:.1f} CU")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    ap.add_argument("request", nargs = "?")
    ap.add_argument("--out", help = "PLAN.json to write")
    ap.add_argument("--dry-run", action = "store_true", help = "print the listing; with --out still writes")
    ap.add_argument("--cards-dir", help = "read <family>.json model cards from here instead of diffusion_bench.models")
    pf = ap.add_argument_group("preflight (the external tester's matrix, Studio base vs head; module docstring)")
    pf.add_argument("--preflight", metavar = "PKG", help = "tester package dir (bench/configs.json + bench.py)")
    pf.add_argument("--base-sha", help = "the last tester-measured Studio commit")
    pf.add_argument("--head-sha", help = "the build to hand over (the VM installs it)")
    pf.add_argument("--zoo-sha", help = "unsloth-zoo commit for the VM install (default: round.py resolves main)")
    pf.add_argument("--cards", default = ",".join(PREFLIGHT_CARDS), help = "comma-separated targets")
    pf.add_argument("--workloads", help = "comma-separated tester workload ids (default: every mapped one)")
    pf.add_argument("--tester-plan", help = "a package plans/*.txt: the (config, workload) cells it runs")
    pf.add_argument("--set", dest = "sets", action = "append", default = [],
                    help = "WORKLOAD.field=value (w, h, steps, frames, guidance): a smaller setting, recorded")
    pf.add_argument("--account", help = "Colab account")
    pf.add_argument("--warmup", type = int, default = None,
                    help = "generations before the timed ones, cold included (default: the tester's, 1 + its --n-warm)")
    pf.add_argument("--cadence", choices = PREFLIGHT_CADENCES, default = "back_to_back",
                    help = "back_to_back (default): no idle gap between requests, as the tester's bench.py sends them; "
                           "gapped: an idle spell (--gap-s) before every render after the first")
    pf.add_argument("--gap-s", type = float, default = None, help = f"gapped cadence idle seconds (default {PREFLIGHT_GAP_S})")
    pf.add_argument("--request-out", help = "also write the generated request here")
    a = ap.parse_args(argv)
    if a.preflight:
        if not (a.base_sha and a.head_sha):
            ap.error("--preflight needs --base-sha and --head-sha")
        req = preflight_request(a.preflight, a.base_sha, a.head_sha, [c for c in a.cards.split(",") if c],
                                [w for w in (a.workloads or "").split(",") if w] or None, a.tester_plan, a.sets,
                                a.zoo_sha, account = a.account, warmup = a.warmup, cadence = a.cadence,
                                gap_s = a.gap_s)
        if a.request_out:
            Path(a.request_out).parent.mkdir(parents = True, exist_ok = True)
            Path(a.request_out).write_text(json.dumps(req, indent = 1))
    elif a.request:
        req = json.loads(Path(a.request).read_text())
    else:
        ap.error("a REQUEST.json or --preflight PKG")
    cards = load_cards(sorted({norm_model(m)["family"] for m in req["models"]}), a.cards_dir)
    plan = build_plan(req, cards)
    if a.dry_run or not a.out:
        print(listing(plan))
    if a.out:
        Path(a.out).parent.mkdir(parents = True, exist_ok = True)
        Path(a.out).write_text(json.dumps(plan, indent = 1, allow_nan = False))
        cases = Path(a.out).parent / "cases.json"
        cases.write_text(json.dumps(cases_doc(plan), indent = 1, allow_nan = False))
        print(f"wrote {a.out} and {cases} (report.py's expected case set)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
