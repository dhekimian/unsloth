#!/usr/bin/env python3
"""G465: today's (2026-12-02) merged training changes on gfx1151, Linux ROCm or Windows. Observes only; JSON via --out.

Arms are pinned (unsloth SHA, unsloth-zoo SHA) pairs, checked out by this probe as worktrees, so the comparison
does not depend on what the state's checkout is:
  state base -> arm base (unsloth + zoo at the commit before today's first listed merge), cells run, gguf_pf twice (A/A)
  state head -> arms head (unsloth main + zoo main), then each open-PR arm (PR head + zoo main)
Per arm, one process per cell:
  gguf_pf  Qwen3-0.6B Q4_K_M gguf_packed LoRA SFT, padding-free (default), compile on, 20 steps, save + reload parity
  gguf_np  the same, padded batches (compiled blocks run)
  off0     g465_cell off, offload_layers unset: train / eval / no_grad train-mode / generate (reference)
  off2     the same with offload_layers=2, compared to off0's logits
  grpo     tiny Qwen3 GRPO, PrefixGrouper + top_entropy_quantile
then pytest of the listed unsloth tests (unsloth worktree) and zoo tests (zoo worktree), each as present in that arm.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train5_probe import build_env, run_pytest, sh, state_env, tail  # noqa: E402

REPO = "unsloth/Qwen3-0.6B-GGUF"
Q4 = "Qwen3-0.6B-Q4_K_M.gguf"
U_TESTS = ["tests/test_gguf_packed_offload_auto.py", "tests/test_gguf_packed_lfm2moe.py",
           "tests/test_gguf_packed_glm5_next.py", "tests/test_lora_gguf_moe_expert_lora.py",
           "tests/test_trl_async_distillation_peft_trainability.py", "tests/test_decode_graphs_memory.py",
           "tests/test_generic_decode_graphs.py", "tests/test_lora_fold_generate.py", "tests/test_ppo_fused_logprobs.py",
           "tests/test_ppo_sampled_logprobs.py", "tests/test_gguf_packed_shared_graph.py",
           "tests/test_dequant_cache_block_swap_slot.py", "tests/test_offload_layers_fast_path.py"]
Z_TESTS = ["tests/test_gguf_grouped_chunk_lifetime.py", "tests/test_block_swap.py",
           "tests/test_cross_entropy_module_head_flips.py", "tests/test_grpo_prefix_grouper_entropy.py",
           "tests/test_routing_replay_gemma4_deepseek_v4.py", "tests/test_cpu_sr_float32_moments.py",
           "tests/test_cpu_gguf_tokenizer.py", "tests/test_cpu_loader_prequantized_checkpoint.py"]


def git(cwd, *a):
    p = subprocess.run(["git", *a], cwd = cwd, capture_output = True, text = True, encoding = "utf-8", errors = "replace")
    return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()


def worktree(work: Path, name: str, url: str, sha: str, refs: list[str]) -> str:
    src = work / f"g465_src_{name}"
    if not src.exists():
        rc = subprocess.run(["git", "clone", "-q", "-c", "core.autocrlf=false", "--filter=blob:none", url, str(src)]).returncode
        if rc != 0:
            raise RuntimeError(f"clone {url} failed")
    wt = work / f"g465_wt_{name}_{sha[:12]}"
    if not wt.exists():
        git(src, "fetch", "-q", "origin", sha, *refs)
        rc, _, err = git(src, "-c", "core.autocrlf=false", "worktree", "add", "-q", "--detach", str(wt), sha)
        if rc != 0:
            raise RuntimeError(f"worktree {sha}: {err[-400:]}")
    return str(wt)


def run_json(cmd, log: Path, out: Path, env, cwd, timeout):
    rc = sh(cmd, log, timeout = timeout, env = env, cwd = cwd)
    rec: dict = {"rc": rc}
    if out.is_file():
        try:
            rec.update(json.loads(out.read_text(encoding = "utf-8")))
        except Exception as e:  # noqa: BLE001
            rec["parse_error"] = repr(e)
    else:
        rec["missing_output"] = True
    rec["log_tail"] = tail(log, 3000)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--venv", type = Path, default = None)
    ap.add_argument("--use-current", action = "store_true")
    ap.add_argument("--torch-spec", default = "torch==2.11.0+rocm7.13.0 torchvision==0.26.0+rocm7.13.0")
    ap.add_argument("--torch-index", default = "https://repo.amd.com/rocm/whl/gfx1151/")
    ap.add_argument("--transformers", default = "5.18.0")
    ap.add_argument("--trl", default = "1.15.0")
    ap.add_argument("--peft", default = "0.21.3")
    ap.add_argument("--extra-pip", nargs = "*", default = ["gguf>=0.17.0"])
    ap.add_argument("--arm", action = "append", default = [],
                    help = "name=state:unsloth_sha:zoo_sha[:unsloth_ref] (ref fetched too, e.g. pull/20990/head)")
    ap.add_argument("--cells", default = "gguf_pf,gguf_np,off0,off2,grpo")
    ap.add_argument("--aa", default = "gguf_pf,off0", help = "cells run twice at the base arm (A/A)")
    ap.add_argument("--force-uma0", action = "store_true",
                    help = "UNSLOTH_FORCE_UMA=0 for every cell and test: the APU is treated as discrete so offload_layers runs")
    ap.add_argument("--u-tests", nargs = "*", default = None)
    ap.add_argument("--z-tests", nargs = "*", default = None)
    ap.add_argument("--cell-timeout", type = int, default = 1800)
    ap.add_argument("--test-timeout", type = int, default = 1800)
    args = ap.parse_args()
    if bool(args.venv) == bool(args.use_current):
        raise SystemExit("exactly one of --venv / --use-current")
    args.out = args.out.resolve()
    work = args.out.parent
    obs: dict = {"state": args.state, "checkout": args.checkout, "platform": sys.platform, "arms": {},
                 "force_uma0": args.force_uma0}
    if args.force_uma0:
        os.environ["UNSLOTH_FORCE_UMA"] = "0"  # inherited by state_env (cells) and run_pytest (tests)
    u_tests = U_TESTS if args.u_tests is None else args.u_tests
    z_tests = Z_TESTS if args.z_tests is None else args.z_tests

    def dump():
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    arms = []
    for spec in args.arm:
        name, rest = spec.split("=", 1)
        parts = rest.split(":")
        if parts[0] == args.state:
            arms.append((name, parts[1], parts[2], parts[3] if len(parts) > 3 else None))
    obs["arm_specs"] = [a for a in args.arm]
    obs["env"] = build_env(args, work)
    dump()
    if obs["env"].get("error"):
        return 0
    py = obs["env"]["python"]
    hf_root = Path(os.environ.get("AMD_CI_WORK") or work.parent.parent)
    hf = {"HF_HOME": str(hf_root / "g465_hf_home"), "HF_HUB_DISABLE_XET": "1"}
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(k, None)
    dl_log = work / "g465_download.log"
    if not (work / "g465_download.ok").exists():
        code = ("from huggingface_hub import hf_hub_download as d, snapshot_download as s\n"
                f"print(d({REPO!r}, {Q4!r}))\nprint(s('trl-internal-testing/tiny-Qwen3ForCausalLM'))\n")
        rc = sh([py, "-c", code], dl_log, timeout = 1800, env = state_env([], hf))
        obs["download_rc"] = rc
        if rc == 0:
            (work / "g465_download.ok").write_text("ok", encoding = "utf-8")
    else:
        obs["download_rc"] = 0
    obs["download_tail"] = tail(dl_log, 600)
    dump()
    for name, u_sha, z_sha, u_ref in arms:
        a: dict = {"unsloth_sha": u_sha, "zoo_sha": z_sha, "unsloth_ref": u_ref, "cells": {}}
        obs["arms"][name] = a
        try:
            uck = worktree(work, "unsloth", "https://github.com/unslothai/unsloth", u_sha,
                           [f"+refs/{u_ref}:refs/remotes/origin/{u_ref}"] if u_ref else [])
            zck = worktree(work, "zoo", "https://github.com/unslothai/unsloth-zoo", z_sha, [])
        except Exception as e:  # noqa: BLE001
            a["error"] = repr(e)[:800]
            dump()
            continue
        a["unsloth_git_head"] = git(uck, "rev-parse", "HEAD")[1]
        a["zoo_git_head"] = git(zck, "rev-parse", "HEAD")[1]
        a["paths"] = {"unsloth": uck, "zoo": zck}
        paths = [uck, zck]
        cdir_root = work / f"g465_{args.state}_{name}"
        cdir_root.mkdir(parents = True, exist_ok = True)
        wanted = [c for c in args.cells.split(",") if c]
        runs = []
        for c in wanted:
            runs.append((c, c))
            if name == "base" and c in [x for x in args.aa.split(",") if x]:
                runs.append((c + "@aa", c))
        for tag, c in runs:
            cdir = cdir_root / f"run_{tag.replace('@', '_')}"
            cdir.mkdir(parents = True, exist_ok = True)
            o, log = cdir / "cell.json", cdir / "cell.log"
            env = state_env(paths, {**hf, "UNSLOTH_COMPILE_LOCATION": str(cdir / "unsloth_compiled_cache")})
            if c.startswith("gguf_"):
                cmd = [py, "-u", str(HERE / "g465_gguf.py"), "--model", REPO, "--gguf", Q4, "--out", str(o),
                       "--dtype", "bf16", "--steps", "20", "--compile", "1",
                       "--padding-free", "auto" if c == "gguf_pf" else "0"]
            elif c.startswith("off"):
                n = int(c[3:])
                cmd = [py, "-u", str(HERE / "g465_cell.py"), "--cell", "off", "--offload", str(n), "--out", str(o),
                       "--steps", "10"]
                ref = cdir_root / "run_off0" / "logits_off0.pt"
                if n and ref.is_file():
                    cmd += ["--ref", str(ref)]
            else:
                cmd = [py, "-u", str(HERE / "g465_cell.py"), "--cell", "grpo", "--out", str(o)]
            a["cells"][tag] = run_json(cmd, log, o, env, str(cdir), args.cell_timeout)
            dump()
        os.environ.pop("UNSLOTH_IS_PRESENT", None)
        a["pytest_u"] = run_pytest(py, uck, u_tests, paths, cdir_root, f"{name}_u", "", args.test_timeout)
        dump()
        os.environ["UNSLOTH_IS_PRESENT"] = "1"  # zoo's import guard; zoo tests import unsloth_zoo directly
        a["pytest_z"] = run_pytest(py, zck, z_tests, paths, cdir_root, f"{name}_z", "zoo:", args.test_timeout)
        os.environ.pop("UNSLOTH_IS_PRESENT", None)
        dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
