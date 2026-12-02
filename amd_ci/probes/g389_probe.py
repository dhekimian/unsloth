#!/usr/bin/env python3
"""G389: GGUF LoRA finetuning with Unsloth's packed path (gguf_packed = True) on gfx1151, Linux or Windows.
Observes only; JSON via --out.

This is main-branch portability evidence, not a PR differential. states.py --merged resolves base = parent and
head = the pinned unsloth main commit; the base state only builds (and records) the environment, every cell runs
at the head state, against one pinned unsloth-zoo commit.

Environment: train5_probe.build_env (Linux --venv: fresh venv + AMD gfx1151 ROCm torch; Windows --use-current:
the workflow installed ROCm torch into the job venv and gated on it). Stack pins via --transformers / --trl /
--peft, gguf via --extra-pip.

Head cells, one process each (g389_train_gguf.py: load gguf_packed -> LoRA r16 q/k/v/o/gate/up/down -> SFTTrainer
-> loss / NaN -> adapter save -> reload logits parity; torch._dynamo graph-break counters):
  bf16_q4km_c1   bf16, Q4_K_M, compile on (default)
  bf16_q4km_c0   bf16, Q4_K_M, UNSLOTH_COMPILE_DISABLE=1
  fp16_q4km_c1   fp16, Q4_K_M, compile on
  bf16_q8_0_c1   bf16, Q8_0, compile on
  bf16_iq2xxs_c1 bf16, UD-IQ2_XXS, compile on
Then unsloth-zoo pytest: tests/test_gguf_kernels.py tests/test_gguf_kernels_rocm_routes.py (zoo checkout).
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
from train5_probe import build_env, companion, run_pytest, sh, state_env, tail  # noqa: E402

REPO = "unsloth/Qwen3-0.6B-GGUF"
QUANTS = {"q4km": "Qwen3-0.6B-Q4_K_M.gguf", "q8_0": "Qwen3-0.6B-Q8_0.gguf", "iq2xxs": "Qwen3-0.6B-UD-IQ2_XXS.gguf"}
CELLS = [  # name, dtype, quant, compile, steps, padding_free ("auto" = unset: Unsloth auto-enables it; "0" = padded)
    ("bf16_q4km_c1", "bf16", "q4km", 1, 30, "auto"),
    ("bf16_q4km_c0", "bf16", "q4km", 0, 30, "auto"),
    ("fp16_q4km_c1", "fp16", "q4km", 1, 30, "auto"),
    ("bf16_q8_0_c1", "bf16", "q8_0", 1, 20, "auto"),
    ("bf16_iq2xxs_c1", "bf16", "iq2xxs", 1, 20, "auto"),
    # padded batches: the compiled transformer blocks actually run (padding-free rows run them uncompiled)
    ("bf16_q4km_c1_np", "bf16", "q4km", 1, 30, "0"),
    ("bf16_q4km_c0_np", "bf16", "q4km", 0, 30, "0"),
    ("fp16_q4km_c1_np", "fp16", "q4km", 1, 30, "0"),
    ("bf16_q8_0_c1_np", "bf16", "q8_0", 1, 20, "0"),
]
ZOO_TESTS = ["tests/test_gguf_kernels.py", "tests/test_gguf_kernels_rocm_routes.py"]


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
    ap.add_argument("--companion-repo", default = "https://github.com/unslothai/unsloth-zoo")
    ap.add_argument("--zoo-sha", required = True)
    ap.add_argument("--expect-head", default = None, help = "full unsloth SHA the head state must be")
    ap.add_argument("--cells", default = ",".join(c[0] for c in CELLS))
    ap.add_argument("--cell-timeout", type = int, default = 2400)
    ap.add_argument("--test-timeout", type = int, default = 2400)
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
    obs["expect_head"] = args.expect_head
    obs["env"] = build_env(args, work)
    dump()
    if obs["env"].get("error") or args.state != "head":
        obs["note"] = "environment only: every cell runs at the head state"
        dump()
        return 0
    py = obs["env"]["python"]
    zoo = companion(args, work, "head")
    obs["zoo_checkout"] = zoo
    obs["zoo_git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = zoo, capture_output = True, text = True,
                                         encoding = "utf-8").stdout.strip()
    paths = [args.checkout, zoo]
    # HF cache outside the uploaded out dir; public repo, no token.
    hf_root = Path(os.environ.get("AMD_CI_WORK") or work.parent.parent)
    hf = {"HF_HOME": str(hf_root / "g389_hf_home"), "HF_HUB_DISABLE_XET": "1"}
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(k, None)
    out_dir = work / "g389_cells"
    out_dir.mkdir(parents = True, exist_ok = True)
    wanted = [c for c in CELLS if c[0] in set(args.cells.split(","))]
    files = sorted({QUANTS[c[2]] for c in wanted})
    dl_log = out_dir / "download.log"
    code = ("from huggingface_hub import hf_hub_download as d\n"
            + "".join(f"print(d({REPO!r}, {f!r}))\n" for f in files))
    obs["download_rc"] = sh([py, "-c", code], dl_log, timeout = 1800, env = state_env([], hf))
    obs["download_tail"] = tail(dl_log, 800)
    dump()
    obs["cells"] = {}
    for name, dtype, quant, comp, steps, pf in wanted:
        o, log = out_dir / f"cell_{name}.json", out_dir / f"cell_{name}.log"
        cdir = out_dir / f"run_{name}"
        cdir.mkdir(parents = True, exist_ok = True)
        env = state_env(paths, {**hf,
                                "UNSLOTH_COMPILE_LOCATION": str(cdir / "unsloth_compiled_cache")})
        cmd = [py, "-u", str(HERE / "g389_train_gguf.py"), "--model", REPO, "--gguf", QUANTS[quant], "--out", str(o),
               "--dtype", dtype, "--steps", str(steps), "--compile", str(comp), "--padding-free", pf]
        rc = sh(cmd, log, timeout = args.cell_timeout, env = env, cwd = str(cdir))
        rec: dict = {"rc": rc, "dtype": dtype, "quant": quant, "gguf": QUANTS[quant], "compile": comp, "steps": steps,
                     "padding_free": pf}
        if o.is_file():
            try:
                rec.update(json.loads(o.read_text(encoding = "utf-8")))
            except Exception as e:  # noqa: BLE001
                rec["parse_error"] = repr(e)
        else:
            rec["missing_output"] = True
        rec["log_tail"] = tail(log, 4000)
        obs["cells"][name] = rec
        dump()
    os.environ["UNSLOTH_IS_PRESENT"] = "1"  # zoo's import guard; the tests import unsloth_zoo directly
    obs["pytest_zoo"] = run_pytest(py, zoo, ZOO_TESTS, paths, out_dir, "head", "zoo:", args.test_timeout)
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
