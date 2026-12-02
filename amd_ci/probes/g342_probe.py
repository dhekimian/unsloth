#!/usr/bin/env python3
"""G342: end-to-end Unsloth LoRA training step time on gfx1151, base vs head (Linux or Windows). Observes only.

Environment: train5_probe.build_env (Linux --venv: fresh venv + AMD gfx1151 ROCm torch; Windows --use-current).
unsloth-zoo: one pinned companion commit, the same at both states.

At the base state only the environment is built (and recorded). At the head state every arm runs, interleaved, one
process each, so base and head share the same stretch of host time:
  A1 B1 A2 B2 A3 B3   A* = base checkout, B* = head checkout, default env (import unsloth sets
                      TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1). A1..A3 spread = the A/A noise.
  M                   base checkout with TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=0 (flash off: SDPA math backend).
Each arm: g342_cell.py (Qwen3-0.6B, bf16 LoRA r16, bsz 1, gradient checkpointing "unsloth").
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
from train5_probe import build_env, companion, sh, state_env, tail  # noqa: E402

ARMS = [("A1", "base", {}), ("B1", "head", {}), ("A2", "base", {}), ("B2", "head", {}),
        ("A3", "base", {}), ("B3", "head", {}),
        ("M", "base", {"TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL": "0"}),
        ("M2", "base", {"TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL": "0"})]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--venv", type = Path, default = None)
    ap.add_argument("--use-current", action = "store_true")
    ap.add_argument("--torch-spec", default = "torch==2.11.0+rocm7.13.0 torchvision==0.26.0+rocm7.13.0")
    ap.add_argument("--torch-index", default = "https://repo.amd.com/rocm/whl/gfx1151/")
    ap.add_argument("--transformers", default = "5.17.0")
    ap.add_argument("--trl", default = "1.15.0")
    ap.add_argument("--peft", default = "0.21.3")
    ap.add_argument("--extra-pip", nargs = "*", default = [])
    ap.add_argument("--companion-repo", default = "https://github.com/unslothai/unsloth-zoo")
    ap.add_argument("--zoo-sha", required = True)
    ap.add_argument("--model", default = "unsloth/Qwen3-0.6B")
    ap.add_argument("--seqs", default = "2048,8192,p8192")
    ap.add_argument("--steps", default = "50,12,12")
    ap.add_argument("--arms", default = ",".join(a for a, _, _ in ARMS if a != "M2"))
    ap.add_argument("--cell-timeout", type = int, default = 2400)
    args = ap.parse_args()
    if bool(args.venv) == bool(args.use_current):
        raise SystemExit("exactly one of --venv / --use-current")
    args.companion_base = args.companion_head = args.zoo_sha
    args.out = args.out.resolve()
    work = args.out.parent
    obs: dict = {"state": args.state, "checkout": args.checkout, "platform": sys.platform}

    def dump():
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    obs["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = args.checkout, capture_output = True,
                                     text = True, encoding = "utf-8").stdout.strip()
    obs["env"] = build_env(args, work)
    dump()
    if obs["env"].get("error") or args.state != "head":
        obs["note"] = "environment only: every arm runs at the head state, interleaved"
        dump()
        return 0
    py = obs["env"]["python"]
    zoo = companion(args, work, "head")
    ck = {"head": args.checkout, "base": str(Path(args.checkout).parent / "base")}
    obs["checkouts"] = {**ck, "zoo": zoo}
    obs["base_git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = ck["base"], capture_output = True,
                                          text = True, encoding = "utf-8").stdout.strip()
    # Outside the uploaded out dir (the model is 1.2 GB).
    hf_root = Path(os.environ.get("AMD_CI_WORK") or work.parent.parent)
    hf = {"HF_HOME": str(hf_root / "g342_hf_home"), "HF_HUB_DISABLE_XET": "1"}
    out_dir = work / "g342_cells"
    out_dir.mkdir(parents = True, exist_ok = True)
    dl_log = out_dir / "download.log"
    obs["download_rc"] = sh([py, "-c", f"from huggingface_hub import snapshot_download as s; print(s({args.model!r}))"],
                            dl_log, timeout = 1800, env = state_env([], hf))
    obs["download_tail"] = tail(dl_log, 600)
    dump()
    obs["arms"] = {}
    table = {a: (st, ex) for a, st, ex in ARMS}
    for name in [a for a in args.arms.split(",") if a in table]:  # --arms order: interleave as listed
        state, extra = table[name]
        o, log = out_dir / f"cell_{name}.json", out_dir / f"cell_{name}.log"
        cdir = out_dir / f"run_{name}"
        cdir.mkdir(parents = True, exist_ok = True)
        # Own inductor cache per arm: a shared FX / AOTAutograd cache let the math arm replay the flash
        # arm's compiled blocks (the backend is picked at trace time, the env var is not in the cache key).
        env = state_env([ck[state], zoo], {**hf, "UNSLOTH_COMPILE_LOCATION": str(cdir / "unsloth_compiled_cache"),
                                           "TORCHINDUCTOR_CACHE_DIR": str(cdir / "inductor_cache"), **extra})
        if not extra:
            env.pop("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", None)
        rc = sh([py, "-u", str(HERE / "g342_cell.py"), "--out", str(o), "--model", args.model, "--seqs", args.seqs,
                 "--steps", args.steps, "--instrument"], log, timeout = args.cell_timeout, env = env, cwd = str(cdir))
        rec: dict = {"rc": rc, "state": state, "extra_env": extra}
        if o.is_file():
            try:
                rec.update(json.loads(o.read_text(encoding = "utf-8")))
            except Exception as e:  # noqa: BLE001
                rec["parse_error"] = repr(e)
        rec["log_tail"] = tail(log, 2500)
        obs["arms"][name] = rec
        dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
