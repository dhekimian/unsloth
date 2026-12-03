# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Per-cell provenance, read after the run from what each cell already ships (record.json, the engine / Studio /
baseline UI server logs, the driver's per-cell log) plus the model card and, optionally, the HF API.

For every record: the engine SHA (Studio git SHA, the baseline UI tag / SHA, or the engine's PyPI wheel version, which
has no git SHA), the checkpoint repo + the revision the cell actually loaded (an HF cache ``snapshots/<sha>`` path in
its logs, else another cell's on the same VM, labelled), the weight files' sha256 (HF API LFS metadata at that
revision, or the card's pinned sha256), the loader, the per-component (text encoder / DiT / VAE) weights + compute
precision and attention backend, and the GEMM evidence (TF32 / reduced-precision / quant kernel lines). Every field
names its source; a fact no log or status gave is "not reported", never guessed. NVFP4 loads are only detected.

    python provenance.py RESULTS_DIR [RESULTS_DIR ...] [--hf-api] [--write] [--md OUT.md] [--json OUT.json]

``--write`` stores the block as record["provenance"] (source: "post-hoc"); the timing fields are never touched.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import sys
from pathlib import Path
from typing import Optional

COMPONENTS = ("text_encoder", "transformer", "vae")
SNAP_RE = re.compile(r"models--([A-Za-z0-9_.\-]+)--([A-Za-z0-9_.\-]+)/snapshots/([0-9a-f]{40})")
NVFP4_RE = re.compile(r"(?i)\b(nvfp4|mxfp4|fp4_e2m1|float4)\b")
SG_ATTN_RE = re.compile(r"Attention backends for (\w+): ([A-Za-z0-9_]+)")
SG_LOADED_RE = re.compile(r"Loaded (\w+): (\w+) \(sgl-diffusion version\)")
SG_DTYPE_RE = re.compile(r"Loading (\w+) from \d+ safetensors file\(s\) , param_dtype: torch\.(\w+)")
SG_OFFLOAD_RE = re.compile(r"Layerwise offload summary: (\w+) \(([^)]*)\)")
SG_PIPE_RE = re.compile(r"Using pipeline from model_index\.json: (\w+)|pipeline_class_name[^\w]+(\w+Pipeline)")
VO_ATTN_RE = re.compile(r"Resolved diffusion attention backend '(\w+)' for role='(\w+)'")
VO_PIPE_RE = re.compile(r"model_class_name='(\w+)'")
VO_DTYPE_RE = re.compile(r"dtype=torch\.(\w+)")
GEMM_RE = re.compile(r"(?i)(numerics policy[^\n]{0,160}|allow_tf32[^,\n]{0,40}|allow_bf16_reduced_precision_reduction"
                     r"\W+\w+|Using cublas ops|Enabled fp16 accumulation\.|Using mixed precision operations|"
                     r"quantization[\"']?\s*[:=]\s*[\"']?\w+)")
BLINE_ATTN = {"Using sage attention": "sage", "Using pytorch attention": "pytorch_sdpa",
              "Using Flash Attention": "flash", "Using xformers attention": "xformers"}
BLINE_DTYPE_RE = re.compile(r"model weight dtype (\S+), manual cast: (\S+)")
BLINE_LOADER = {"dit": "UNETLoader", "te": "CLIPLoader", "vae": "VAELoader"}
NR = "not reported"


def _read(p: Path) -> str:
    try:
        return p.read_text(errors = "replace")
    except OSError:
        return ""


def cell_logs(rec_path: Path) -> dict:
    """{name: text} of every log a cell ships: its server logs and the driver's per-cell log."""
    d = rec_path.parent
    out = {}
    for name in ("_engine/server.log", "_studio/server.log", "_bline/server.log"):
        t = _read(d / name)
        if t:
            out[name] = t
    t = _read(d.parent / "_logs" / f"{d.name}.log")
    if t:
        out["_logs"] = t
    return out


def _uniq(xs) -> list:
    seen, out = set(), []
    for x in xs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def snapshots(text: str) -> dict:
    """{repo: [sha, ...]} of every HF cache snapshot a log names."""
    out: dict = {}
    for org, name, sha in SNAP_RE.findall(text):
        out.setdefault(f"{org}/{name}", [])
        if sha not in out[f"{org}/{name}"]:
            out[f"{org}/{name}"].append(sha)
    return out


def _card(rec: dict) -> dict:
    try:
        import models

        return models.load_card((rec.get("cell") or {}).get("card") or (rec.get("cell") or {}).get("family") or "")
    except Exception:  # noqa: BLE001 - a card the scripts no longer carry: provenance from logs only
        return {}


def _fmt(rec: dict) -> Optional[str]:
    return (rec.get("arm") or {}).get("format") or (rec.get("cell") or {}).get("variant")


def _engine(card: dict, stack: str, rec: dict) -> dict:
    """The card's engines.<stack> block for THIS arm's format, merged with its format_overrides exactly as the
    planner builds the cell (plan.engine_entry: e.g. vLLM-Omni's FP8 arm loads a ModelOpt FP8 repo, not the base)."""
    from plan import engine_entry  # noqa: PLC0415

    return engine_entry(card, stack, _fmt(rec)) or {}


def _declared(rec: dict, card: dict, stack: str) -> dict:
    """The card's declared per-component precision for this stack + format (what the arm was meant to load)."""
    fmt = _fmt(rec)
    if stack in ("vllm_omni", "sglang"):
        return _engine(card, stack, rec).get("precision") or {}
    f = (card.get("formats") or {}).get(fmt) or {}
    side = f.get("bline" if stack == "blineui" else "studio") or {}
    return side.get("precision") or {}


def _stack(rec: dict) -> str:
    b = str(rec.get("backend") or "")
    return {"studio_http": "studio", "blineui": "blineui", "vllm_omni": "vllm_omni",
            "sglang_diffusion": "sglang"}.get(b, (rec.get("arm") or {}).get("stack") or b)


def _engine_sha(rec: dict, stack: str) -> dict:
    rv = rec.get("revisions") or {}
    st = rec.get("status") or {}
    if stack == "studio":
        trees = (rec.get("env") or {}).get("trees") or {}
        o = (rec.get("cell") or {}).get("options") or {}
        sha = o.get("expect_studio_sha") or trees.get("studio") or rv.get("studio")
        return {"sha": sha, "zoo": rv.get("zoo"), "source": "record env.trees / revisions (Studio git tree)"}
    if stack == "blineui":
        f = (st.get("facts") or {})
        return {"sha": rv.get("blineui_sha"), "tag": rv.get("blineui_tag") or f.get("blineui_version"),
                "source": "record revisions + BlineUI startup log"}
    dists = ((st.get("versions") or {}).get("dists") or {})
    main = {"vllm_omni": "vllm-omni", "sglang": "sglang"}[stack]
    return {"sha": None, "version": dists.get(main), "dists": dists, "torch": (st.get("versions") or {}).get("torch"),
            "source": f"PyPI wheel {main}=={dists.get(main)} (wheels carry no git SHA)"}


def _components_engine(stack: str, text: str, st: dict) -> dict:
    comp = {c: {} for c in COMPONENTS}
    if stack == "sglang":
        for c, b in SG_ATTN_RE.findall(text):
            comp.setdefault(c, {})["attention"] = b
        for c, cls in SG_LOADED_RE.findall(text):
            comp.setdefault(c, {})["loader"] = f"{cls} (sgl-diffusion)"
        for cls, dt in SG_DTYPE_RE.findall(text):
            for c in comp:
                if cls in (comp[c].get("loader") or "") or (c == "transformer" and "Transformer" in cls):
                    comp[c]["weights_dtype"] = dt
        for c, what in SG_OFFLOAD_RE.findall(text):
            comp.setdefault(c, {})["offload"] = f"layerwise: {what}"
    else:
        for b, role in VO_ATTN_RE.findall(text):
            comp["transformer"].setdefault("attention", b if role == "self" else comp["transformer"].get("attention"))
            comp["transformer"].setdefault("attention_roles", {})[role] = b
        dts = _uniq(VO_DTYPE_RE.findall(text))
        if dts:
            comp["transformer"]["weights_dtype"] = "/".join(dts) + " (vllm-omni runtime dtype)"
    if not comp["transformer"].get("attention") and st.get("attention_backend"):
        comp["transformer"]["attention"] = st["attention_backend"]
    return {c: v for c, v in comp.items() if v or c in COMPONENTS}


def _studio_attention(st: dict):
    """Studio's attention backend: status.attention_backend, else its resolved audit (resolved.attention_backend:
    engaged, else value), labelled; None when neither says."""
    if st.get("attention_backend"):
        return st["attention_backend"]
    ab = (st.get("resolved") or {}).get("attention_backend") if isinstance(st.get("resolved"), dict) else None
    if isinstance(ab, dict) and (ab.get("engaged") or ab.get("value")):
        return f"{ab.get('engaged') or ab.get('value')} (Studio resolved.attention_backend)"
    return None


def _components_studio(st: dict) -> dict:
    dt = st.get("dtype")
    comp = {"transformer": {"weights_dtype": (st.get("transformer_quant") or dt),
                            "quant": st.get("transformer_quant"), "attention": _studio_attention(st)},
            "text_encoder": {"weights_dtype": (st.get("text_encoder_quant") or dt), "quant": st.get("text_encoder_quant"),
                             "attention": NR},
            "vae": {"weights_dtype": dt, "attention": NR}}
    if "vae_fp16_decode" in (st.get("speed_optims") or []):
        comp["vae"]["compute"] = "fp16 decode"
    return comp


def _components_bline(text: str, st: dict) -> dict:
    eng = st.get("engaged") or {}
    attn = [v for k, v in BLINE_ATTN.items() if k in text] or [k.replace("_attention", "") for k, v in eng.items()
                                                               if k.endswith("_attention") and v]
    dts = BLINE_DTYPE_RE.findall(text)
    comp = {"transformer": {"attention": attn[0] if attn else NR}, "text_encoder": {"attention": attn[0] if attn else NR},
            "vae": {"attention": attn[0] if attn else NR}}
    if dts:
        comp["transformer"]["weights_dtype"] = f"{dts[0][0]} (manual cast {dts[0][1]})"
    for k, node in BLINE_LOADER.items():
        comp[{"dit": "transformer", "te": "text_encoder", "vae": "vae"}[k]]["loader"] = node
    return comp


def _loader(stack: str, text: str, st: dict) -> str:
    if stack == "studio":
        return f"Studio {st.get('engine') or '?'} {st.get('model_kind') or ''} ({st.get('family') or '?'})".strip()
    if stack == "blineui":
        return "baseline UI graph: UNETLoader + CLIPLoader + VAELoader"
    if stack == "sglang":
        m = SG_PIPE_RE.findall(text)
        cls = next((a or b for a, b in m if a or b), None)
        return f"sglang multimodal_gen {cls or NR}"
    m = VO_PIPE_RE.findall(text)
    return f"vllm-omni diffusers_loader {m[-1] if m else NR}"


def _weight_files(card: dict, rec: dict, stack: str) -> list:
    """[(repo, file or None, pinned sha256 or None)] the arm loads, from the card."""
    fmt = _fmt(rec)
    if stack in ("vllm_omni", "sglang"):
        # the repo the cell actually served (the planner wrote it into the cell), else the format-aware card entry
        cell = rec.get("cell") or {}
        model = (cell.get("options") or {}).get("engine_model") or cell.get("model") or \
            _engine(card, stack, rec).get("model")
        return [(model, None, None)]
    f = (card.get("formats") or {}).get(fmt) or {}
    side = f.get("bline" if stack == "blineui" else "studio") or {}
    out = []
    # a Studio cell may load a mirror of the card's main repo (plan studio_repo_map: cell.model, with the upstream id
    # in options.studio_model_upstream): the record names the repo it really loaded
    cell = rec.get("cell") or {}
    up = (cell.get("options") or {}).get("studio_model_upstream") if stack == "studio" else None
    for name, s in (side.get("sources") or {}).items():
        repo = cell.get("model") if up and s.get("repo") == up else s.get("repo")
        out.append((repo, s.get("file"), s.get("sha256")))
    return out or [((rec.get("status") or {}).get("repo_id"), None, None)]


_HF_CACHE: dict = {}


def hf_sha256(repo: str, revision: Optional[str], file: Optional[str], ignore: Optional[list] = None) -> dict:
    """{path: sha256} of the weight files at ``revision`` from the HF API's LFS metadata (no download). ``ignore``:
    the arm's own load layout (an engine's ignore_patterns), which decides what a whole-repo load reads."""
    key = (repo, revision)
    if key not in _HF_CACHE:
        try:
            from huggingface_hub import HfApi

            info = HfApi().model_info(repo, revision = revision, files_metadata = True)
            _HF_CACHE[key] = {"sha": info.sha, "files": {s.rfilename: (s.lfs.sha256 if s.lfs else None)
                                                         for s in info.siblings or []}}
        except Exception as e:  # noqa: BLE001 - gated / offline: say so in the record
            _HF_CACHE[key] = {"error": f"{type(e).__name__}: {str(e)[:160]}"}
    got = _HF_CACHE[key]
    if "error" in got:
        return got
    files = {p: h for p, h in got["files"].items() if h and p.endswith((".safetensors", ".gguf", ".bin"))}
    if file:
        files = {p: h for p, h in files.items() if p == file or p.startswith(file.rstrip("/") + "/")}
    elif ignore is not None:  # the arm's declared layout, e.g. a BFL package load reads the root DiT / VAE files
        files = {p: h for p, h in files.items() if not any(fnmatch.fnmatch(p, pat) for pat in ignore)}
    elif any("/" in p for p in files):  # a diffusers-folder load: the root single-file checkpoints are not read
        files = {p: h for p, h in files.items() if "/" in p}
    return {"api_sha": got["sha"], "sha256": files}


SUPPORTED_STACKS = ("studio", "blineui", "vllm_omni", "sglang")


def unsupported(stack: str) -> dict:
    """The provenance of a backend this module does not parse (sd.cpp, diffusers reference, ...): named as such, every
    field "not reported", so one such record never aborts a directory's provenance."""
    return {"source": f"not parsed: provenance.py reads only {', '.join(SUPPORTED_STACKS)} records", "stack": stack,
            "supported": False, "engine": {"sha": None, "version": None}, "checkpoint": [], "loader": NR,
            "components": {c: {"weights_dtype": NR, "attention": NR, "loader": NR, "declared": NR} for c in COMPONENTS},
            "coverage": {"quantised": [], "bf16_or_wider": []}, "other_snapshots": {}, "gemm_evidence": [NR],
            "nvfp4": NR, "logs_read": []}


HF_CACHES: list = []  # hub cache dirs the cells loaded from (--hf-cache; else HF_HUB_CACHE / HF_HOME/hub)
LOCAL_DL_SRC = "hf_hub_download local_dir metadata (.cache/huggingface/download/<file>.metadata commit_hash)"


def local_dir_revision(path) -> Optional[dict]:
    """{"revision", "etag", "local_dir", "file"} of a file ``hf_hub_download(..., local_dir=D)`` wrote (the baseline
    UI's files: targets/vm_driver.Files puts them in <root>/cm/<org>__<name>/<file>, outside any hub cache, so no
    snapshot path names their revision). huggingface_hub keeps the commit it resolved beside the download, in
    D/.cache/huggingface/download/<file>.metadata (commit_hash, etag, timestamp lines); a file modified after that
    timestamp is not the downloaded one (huggingface_hub._local_folder.read_download_metadata applies the same rule).
    None when the path has no such metadata (a built file, a hand-placed file)."""
    import os  # noqa: PLC0415

    p = Path(str(path))
    for d in p.parents:
        try:
            rel = p.relative_to(d).as_posix()
        except ValueError:
            continue
        meta = d / ".cache" / "huggingface" / "download" / (rel + ".metadata")
        if not meta.is_file():
            continue
        try:
            commit, etag, ts = (meta.read_text().splitlines() + ["", "", ""])[:3]
            commit, etag = commit.strip(), etag.strip()
            if not re.fullmatch(r"[0-9a-f]{40}", commit):
                return None
            if os.stat(p).st_mtime > float(ts) + 1.0:
                return None  # modified after the download: not the file that metadata describes
        except (OSError, ValueError):
            return None
        return {"revision": commit, "etag": etag.strip('"'), "local_dir": str(d), "file": rel}
    return None


def file_revisions(files: dict) -> list:
    """[{role, path, revision, etag, local_dir, file}] for every cell file (options.files: role -> path or [paths])
    that local_dir_revision can date; the baseline-UI backend records this at load (record status.file_revisions)."""
    out = []
    for role, v in (files or {}).items():
        for path in ([v] if isinstance(v, str) else [x for x in (v or []) if isinstance(x, str)]):
            got = local_dir_revision(path)
            if got:
                out.append({"role": role, "path": path, **got})
    return out


def _local_dl(rec: dict, repo: str, file: Optional[str]) -> Optional[dict]:
    """The download-metadata entry of ``repo``:``file`` for a baseline-UI record: what the backend recorded at load
    (status.file_revisions), else read now from the cell's file paths (an older record whose files are still on
    disk). The local dir must be the one targets/vm_driver.Files names after the repo (<org>__<name>)."""
    if not file:
        return None
    st = rec.get("status") or {}
    ents = st.get("file_revisions")
    if ents is None:
        ents = file_revisions(((rec.get("cell") or {}).get("options") or {}).get("files") or {})
        how = LOCAL_DL_SRC + ", read post hoc from the cell's file path"
    else:
        how = LOCAL_DL_SRC + ", recorded by the backend at load"
    for e in ents or []:
        if e.get("file") == file and Path(str(e.get("local_dir") or "")).name == repo.replace("/", "__"):
            return {**e, "source": how}
    return None


def cache_revision(repo: str) -> tuple:
    """(revision, source) of ``repo`` in the hub cache the offline cells read: the only snapshot there (an offline load
    can only have read that one), else refs/main labelled not proven; (None, None) when absent."""
    import os  # noqa: PLC0415

    dirs = list(HF_CACHES) or [d for d in (os.environ.get("HF_HUB_CACHE"),
                                           os.path.join(os.environ["HF_HOME"], "hub") if os.environ.get("HF_HOME")
                                           else None) if d]
    name = "models--" + repo.replace("/", "--")
    for d in dirs:
        base = Path(d) / name
        snaps = sorted(x.name for x in (base / "snapshots").glob("*") if x.is_dir()) if (base / "snapshots").is_dir() \
            else []
        if len(snaps) == 1:
            return snaps[0], f"HF cache {d}: the only snapshot of {repo} (what an offline load reads)"
        ref = base / "refs" / "main"
        if snaps and ref.is_file():
            return ref.read_text().strip(), f"HF cache {d} refs/main ({len(snaps)} snapshots: not proven for this cell)"
    return None, None


def build(rec: dict, rec_path: Path, vm_snaps: dict, hf_api: bool = False) -> dict:
    stack = _stack(rec)
    if stack not in SUPPORTED_STACKS:
        return unsupported(stack)
    st = rec.get("status") or {}
    logs = cell_logs(rec_path)
    text = "\n".join(logs.values()) + "\n" + json.dumps(st.get("log_evidence") or {})
    card = _card(rec)
    ckpts = []
    own = snapshots(text)
    for repo, file, pinned in _weight_files(card, rec, stack):
        if not repo:
            continue
        entry_sha_src = "model card pin"
        rev, src = None, None
        # the baseline UI reads hf_hub_download(local_dir=...) copies, never the hub cache: their own download
        # metadata names the commit; a hub-cache snapshot of the same repo (an engine's) says nothing about them
        dl = _local_dl(rec, repo, file) if stack == "blineui" else None
        if dl:
            rev, src = dl["revision"], dl["source"]
            if not pinned and re.fullmatch(r"[0-9a-f]{64}", dl.get("etag") or ""):
                pinned = dl["etag"]  # an LFS file's etag is its sha256
                entry_sha_src = "hf_hub_download local_dir metadata etag (LFS sha256)"
        elif own.get(repo):
            rev, src = own[repo][-1], "this cell's log (HF cache snapshot path)"
        elif vm_snaps.get(repo):
            rev, src = vm_snaps[repo][-1], "same VM HF cache (another cell's log); not proven for this cell"
        else:
            rev, src = cache_revision(repo)
        entry = {"repo": repo, "file": file, "revision": rev, "revision_source": src or NR}
        if pinned:
            entry["sha256"] = {file: pinned}
            entry["sha256_source"] = entry_sha_src
        elif hf_api:
            ignore = _engine(card, stack, rec).get("ignore_patterns") if stack in ("vllm_omni", "sglang") else None
            got = hf_sha256(repo, rev, file, ignore)
            entry.update({"sha256": got.get("sha256"), "sha256_source": (
                f"HF API LFS metadata at {rev or 'main (revision not in logs)'}" if "error" not in got else got["error"])})
            if not rev and got.get("api_sha"):
                entry["api_main_sha"] = got["api_sha"]
        ckpts.append(entry)
    if stack == "studio":
        comp = _components_studio(st)
    elif stack == "blineui":
        comp = _components_bline(text, st)
    else:
        comp = _components_engine(stack, text, st)
    declared = _declared(rec, card, stack)
    for c in COMPONENTS:
        d = declared.get(c) or {}
        comp.setdefault(c, {})["declared"] = {k: d.get(k) for k in ("weights", "compute")} if d else NR
        for k in ("weights_dtype", "attention", "loader"):
            comp[c].setdefault(k, NR)
    gemm = _uniq(m.strip() for m in GEMM_RE.findall(text))[:6]
    if stack == "studio":
        gemm += [f"speed_optims: {', '.join(st.get('speed_optims') or [])}"]
    quantised = [c for c in COMPONENTS if (comp[c].get("quant") or "") not in ("", None, "none")
                 or str((comp[c].get("declared") or {}).get("weights") if isinstance(comp[c].get("declared"), dict)
                        else "") not in ("bf16", "fp32", "fp16", "None", "")]
    nv = _uniq(NVFP4_RE.findall(text))
    return {"source": "post-hoc from the cell's record + shipped logs + model card", "stack": stack,
            "compile": compile_state(rec, stack, text),
            "engine": _engine_sha(rec, stack), "checkpoint": ckpts, "loader": _loader(stack, text, st),
            "components": comp, "coverage": {"quantised": quantised,
                                             "bf16_or_wider": [c for c in COMPONENTS if c not in quantised]},
            "other_snapshots": {k: v for k, v in own.items() if k not in {c["repo"] for c in ckpts}},
            "gemm_evidence": gemm or [NR], "nvfp4": ("loaded/mentioned: " + ", ".join(nv)) if nv else "none in logs",
            "logs_read": sorted(logs)}


BCG_ON_RE = re.compile(r'"enable_breakable_cuda_graph":\s*(true|false)')
BCG_CAP_RE = re.compile(r"\[Diffusion BCG\] captured (\d+) segment")


def compile_state(rec: dict, stack: str, text: str) -> dict:
    """What the cell's denoiser actually ran: torch.compile / CUDA graphs / SGLang breakable CUDA graphs, each with
    its source. Studio: its resolved tier (status speed_optims / resolved audit); the baseline UI: the record's
    status.compile; the engines: the launch facts (status.compile, from the argv) cross-checked with the server log
    (SGLang's resolved enable_breakable_cuda_graph and its capture lines, vLLM-Omni's --enforce-eager)."""
    st = rec.get("status") or {}
    if stack == "studio":
        tier = rec.get("resolved_tier") or {}
        if not tier and st.get("speed_optims") is not None:
            optims = [str(x) for x in st.get("speed_optims") or []]
            tier = {"compiled": "compiled" in optims, "cuda_graph": "cuda_graph" in optims}
        if not tier:
            return {"state": NR}
        return {"state": "compiled" if tier.get("compiled") else "eager", "cuda_graph": tier.get("cuda_graph"),
                "source": "Studio resolved tier (status speed_optims / resolved audit)"}
    if stack == "blineui":
        c = st.get("compile")
        return {"state": NR} if c is None else {"state": ("compiled" if c else "eager") if isinstance(c, bool)
                                                else str(c), "source": "record status.compile (baseline UI launch)"}
    c = st.get("compile")
    if c is None:
        return {"state": NR}
    out = {"state": "compiled" if c else "eager", "source": "launch facts (server argv) + server log"}
    if stack == "sglang":
        on = BCG_ON_RE.findall(text)
        cap = sum(int(x) for x in BCG_CAP_RE.findall(text))
        out["bcg"] = (on[-1] == "true") if on else NR
        out["bcg_segments_captured"] = cap
        if on and on[-1] == "true":
            out["state"] = ("breakable CUDA graphs" if cap else "eager (BCG on, nothing captured)") + \
                (" + compiled" if c else "")
    if stack == "vllm_omni":
        cmd = " ".join(str(x) for x in (st.get("cmdline") or [])) if isinstance(st.get("cmdline"), list) else \
            str(st.get("cmdline") or "")
        if cmd:
            out["enforce_eager"] = "--enforce-eager" in cmd
    return out


def missing(prov) -> list:
    """Why a record's provenance is not enough to compare it (scripts#951): the engine version / SHA, every model
    file's repo + revision + sha256, the denoiser's attention backend and its compile state must all be stated.
    [] = complete. A record with no provenance block at all is one reason."""
    if not isinstance(prov, dict) or not prov:
        return ["no provenance block (run provenance.py --write)"]
    if prov.get("supported") is False:
        return [f"provenance not supported for stack {prov.get('stack')}"]
    out = []
    eng = prov.get("engine") or {}
    if not (eng.get("sha") or eng.get("version") or eng.get("tag")):
        out.append("engine version / SHA not reported")
    ck = prov.get("checkpoint") or []
    if not ck:
        out.append("no model file / repo recorded")
    for c in ck:
        if not c.get("revision"):
            out.append(f"{c.get('repo')}{':' + c['file'] if c.get('file') else ''}: loaded revision not reported")
        sha = c.get("sha256")
        if not (isinstance(sha, dict) and sha and all(sha.values())):
            out.append(f"{c.get('repo')}{':' + c['file'] if c.get('file') else ''}: weight sha256 not reported")
    att = ((prov.get("components") or {}).get("transformer") or {}).get("attention")
    if att in (None, NR, ""):
        out.append("denoiser attention backend not reported")
    if ((prov.get("compile") or {}).get("state")) in (None, NR):
        out.append("compile state not reported")
    return out


def records(roots: list) -> list:
    out = []
    for root in roots:
        for p in sorted(Path(root).rglob("record.json")):
            try:
                out.append((p, json.loads(p.read_text())))
            except (OSError, ValueError):
                continue
    return out


def annotate(roots: list, hf_api: bool = False, write: bool = False) -> list:
    recs = records(roots)
    by_vm: dict = {}
    for p, r in recs:  # every snapshot any cell on a VM loaded (they share that VM's HF cache)
        vm = str(p.parent.parent)
        for repo, shas in snapshots("\n".join(cell_logs(p).values())).items():
            by_vm.setdefault(vm, {}).setdefault(repo, [])
            by_vm[vm][repo] += [s for s in shas if s not in by_vm[vm][repo]]
    out = []
    for p, r in recs:
        if not (r.get("cell") or {}).get("card"):
            continue
        if not isinstance(r.get("arm"), dict) or not r["arm"].get("label"):
            continue
        prov = build(r, p, by_vm.get(str(p.parent.parent), {}), hf_api = hf_api)
        out.append({"tag": r.get("tag") or p.parent.name, "model": (r.get("cell") or {}).get("card"),
                    "arm": (r.get("arm") or {}).get("label"), "verdict": r.get("verdict"), "provenance": prov})
        if write:
            r["provenance"] = prov
            p.write_text(json.dumps(r, indent = 1, default = str))
    return out


def markdown(rows: list) -> str:
    """One table per model, one row per arm (first record of the arm): latency / throughput / quality live in the
    throughput table; this one is provenance only."""
    L = []
    seen = set()
    for model in _uniq(r["model"] for r in rows):
        L += [f"### {model}", "", "| arm | engine | checkpoint @ revision | loader | TE | DiT | VAE | quantised | "
              "GEMM evidence | NVFP4 |", "|---|---|---|---|---|---|---|---|---|---|"]
        mine = sorted((r for r in rows if r["model"] == model), key = lambda r: (
            r.get("verdict") != "ok", r["provenance"]["engine"].get("sha") is None
            and r["provenance"]["engine"].get("version") is None))
        for r in mine:
            if (model, r["arm"]) in seen:
                continue
            seen.add((model, r["arm"]))
            p = r["provenance"]
            e = p["engine"]
            eng = e.get("sha") or e.get("version") or e.get("tag") or NR
            ck = "; ".join(f"{c['repo']}{'/' + c['file'] if c.get('file') else ''} @ "
                           f"{(c.get('revision') or NR)[:12]}" for c in p["checkpoint"]) or NR

            def comp(c):
                d = p["components"][c]
                return f"{d.get('weights_dtype')}; attn {d.get('attention')}"

            L.append(f"| {r['arm']} | {str(eng)[:12]} | {ck} | {p['loader']} | {comp('text_encoder')} | "
                     f"{comp('transformer')} | {comp('vae')} | {', '.join(p['coverage']['quantised']) or 'none'} | "
                     f"{'; '.join(p['gemm_evidence'])[:120]} | {p['nvfp4']} |")
        L.append("")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description = __doc__.splitlines()[0])
    ap.add_argument("roots", nargs = "+")
    ap.add_argument("--hf-api", action = "store_true", help = "sha256 from the HF API LFS metadata (no download)")
    ap.add_argument("--write", action = "store_true", help = "store record['provenance'] in each record.json")
    ap.add_argument("--hf-cache", action = "append", default = [],
                    help = "the hub cache dir the cells loaded from (revision of a repo no log names; repeatable)")
    ap.add_argument("--md")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    HF_CACHES[:] = list(a.hf_cache)
    rows = annotate(a.roots, hf_api = a.hf_api, write = a.write)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent = 1, default = str))
    md = markdown(rows)
    if a.md:
        Path(a.md).write_text(md)
    else:
        print(md)
    return 0 if rows else 1


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.exit(main())
