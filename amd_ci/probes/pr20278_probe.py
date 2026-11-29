#!/usr/bin/env python3
"""Probe for unslothai/unsloth #20278 (merged 94560e0a00) on gfx1151, one checkout per call. Observes only; judged
by criteria/pr20278.py. Three children, each its own process (a crash or a hang in one cannot take the others):

  rdna_injected  probes/pr20278/rdna_oom.py --mode injected  HIP OOM raised at the Triton launch boundary
  rdna_real      probes/pr20278/rdna_oom.py --mode real      device filled with ballast, never-loaded kernel launched
  h3             probes/pr20278/h3_vae.py                    real-config H3 VAE decoder, max tier, flag sampled

No token is passed to any child; nothing is downloaded.

  python pr20278_probe.py --state base|head --checkout <tree> --out obs.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent / "pr20278"
TIMEOUTS = {"rdna_injected": 1200, "rdna_real": 1200, "h3": 2400}


def child_env() -> dict:
    env = {
        k: v
        for k, v in os.environ.items()
        if not any(s in k.upper() for s in ("TOKEN", "SECRET", "API_KEY", "PASSWORD"))
    }
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def run_child(name: str, cmd: list, out: Path) -> dict:
    out.unlink(missing_ok=True)
    log = out.with_suffix(".log")
    t0 = time.time()
    try:
        with open(log, "w", encoding="utf-8") as fh:
            r = subprocess.run(
                cmd,
                stdout=fh,
                stderr=subprocess.STDOUT,
                env=child_env(),
                timeout=TIMEOUTS[name],
            )
        rc = r.returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    res: dict = {}
    if out.is_file():
        try:
            res = json.loads(out.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            res = {"fatal": f"bad json: {exc}"}
    else:
        res = {"fatal": f"no observation (rc={rc})"}
    res["_rc"], res["_seconds"] = rc, round(time.time() - t0, 1)
    try:
        res["_log_tail"] = log.read_text(encoding="utf-8", errors="replace")[-2500:]
    except OSError:
        pass
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument(
        "--only",
        default="rdna_injected,rdna_real,h3",
        help="comma list of children to run",
    )
    args = ap.parse_args()
    only = set(args.only.split(","))
    obs_only = sorted(only)
    work = args.out.parent
    py = sys.executable
    obs: dict = {"state": args.state, "checkout": str(args.checkout)}
    try:
        import torch

        obs["torch"], obs["hip"] = (
            torch.__version__,
            getattr(torch.version, "hip", None),
        )
        obs["arch"] = getattr(
            torch.cuda.get_device_properties(0), "gcnArchName", ""
        ).split(":")[0]
    except Exception as exc:  # noqa: BLE001
        obs["torch_error"] = str(exc)
    co = str(args.checkout)
    obs["children"] = obs_only
    if "rdna_injected" in only:
        obs["rdna_injected"] = run_child(
            "rdna_injected",
            [
                py,
                str(HERE / "rdna_oom.py"),
                "--checkout",
                co,
                "--mode",
                "injected",
                "--out",
                str(work / f"rdna_inj_{args.state}.json"),
            ],
            work / f"rdna_inj_{args.state}.json",
        )
    if "rdna_real" in only:
        obs["rdna_real"] = run_child(
            "rdna_real",
            [
                py,
                str(HERE / "rdna_oom.py"),
                "--checkout",
                co,
                "--mode",
                "real",
                "--out",
                str(work / f"rdna_real_{args.state}.json"),
            ],
            work / f"rdna_real_{args.state}.json",
        )
    if "h3" in only:
        obs["h3"] = run_child(
            "h3",
            [
                py,
                str(HERE / "h3_vae.py"),
                "--checkout",
                co,
                "--state",
                args.state,
                "--out",
                str(work / f"h3_{args.state}.json"),
            ],
            work / f"h3_{args.state}.json",
        )
    args.out.write_text(json.dumps(obs, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
