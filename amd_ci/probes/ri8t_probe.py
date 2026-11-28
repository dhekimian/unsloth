#!/usr/bin/env python3
"""Probe: Triton INT8 GEMM tile race for the RDNA W8A8 path on gfx1151 (observes only; criteria/ri8t_measure.py
judges). Every arm is a fresh process; base-tree arms run from the sibling base checkout (origin/main), head-tree arms
from the head checkout (origin/main + patches/*.diff). No token is read or passed (fetches are token-free, child envs
drop every *TOKEN* / *SECRET* variable).

Items:
  smoke   pytest of --tests on the head tree (gates the rest when listed)
  bench   per-shape microbench (ri8t/bench.py) on --bench-tree: today's tile, a Triton tile sweep, comfy-kitchen #338
          HIP int8_gemm (Linux, when it builds); torch.equal per arm vs today, fp64 oracle for today
  q21     Qwen-Image-2.1 W8A8 1024^2 at Studio defaults, arms from --q21-plan
  klein   FLUX.3 klein 1024^2 at Studio defaults, arms from --klein-plan
  krea    Krea-2-Turbo 1024^2 8 steps at Studio defaults, arms from --krea-plan
Plans: comma list of TAG:TREE[:race] (race = ARM_TRITON_RACE on the bench result: the tile race prototype hook);
a W0 untimed base-tree warm arm runs first per family.

  python ri8t_probe.py --state head --checkout states/head --out obs_head.json --items bench,q21 ...
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RV = HERE / "ri8t"
sys.path.insert(0, str(HERE))
from i8auto_probe import arm_env, fetch  # noqa: E402

FAMILIES = {
    "q21": {"repo": "Qwen/Qwen-Image-2.1", "kind": "image", "ignore": ["*.png", "*.jpg", "*.webp", "assets/*"],
            "load": {"model_kind": "pipeline"}, "gen": {"width": 1024, "height": 1024}, "warmup": 2, "prompts": 3},
    "klein": {"repo": "unsloth/flux-3-image-klein", "kind": "image", "ignore": ["*.png", "*.jpg", "variants/*"],
              "load": {"model_kind": "pipeline"}, "gen": {"width": 1024, "height": 1024}, "warmup": 2, "prompts": 3},
    "krea": {"repo": "unsloth/Krea-2-Turbo", "kind": "image",
             "ignore": ["*.jpg", "*.png", "images/*", "turbo.safetensors", "*.pdf"],
             "load": {"model_kind": "pipeline"}, "gen": {"width": 1024, "height": 1024, "steps": 8}, "warmup": 2,
             "prompts": 3},
}
SMALL = {"q21": {"warmup": 1, "prompts": 1, "gen": {"width": 1024, "height": 1024, "steps": 2}},
         "klein": {"warmup": 1, "prompts": 1, "gen": {"width": 1024, "height": 1024, "steps": 2}},
         "krea": {"warmup": 1, "prompts": 1, "gen": {"width": 1024, "height": 1024, "steps": 2}}}
ENGAGE_KEYS = ("diffusion.speed", "transformer_quant", "W8A8", "native_quant", "int8 GEMM", "rdna", "RDNA",
               "diffusion.loaded", "tile race", "w8a8")
SECRET = ("TOKEN", "SECRET", "PASSWORD", "WANDB_API_KEY")


def child_env(extra = None) -> dict:
    env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in SECRET)}
    env.update(extra or {})
    return env


def run(args, out: Path, log: Path, env = None, timeout = 3600, cwd = None) -> dict:
    t = time.time()
    with open(log, "ab") as fh:
        fh.write(f"\n=== {' '.join(map(str, args))} env={env}\n".encode())
        fh.flush()
        try:
            rc = subprocess.run([sys.executable, *map(str, args)], stdout = fh, stderr = subprocess.STDOUT,
                                env = child_env(env), timeout = timeout, cwd = cwd).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    res = {"rc": rc, "wall_s": round(time.time() - t, 1)}
    if out.is_file():
        try:
            res.update(json.loads(out.read_text(encoding = "utf-8")))
        except Exception as exc:  # noqa: BLE001
            res["parse_error"] = repr(exc)
    else:
        res["missing"] = True
    return res


def run_arm(tree: Path, fam: str, tag: str, spec: dict, env_extra: dict, outdir: Path, hf_home: Path,
            timeout = 7200) -> dict:
    backend = tree / "studio" / "backend"
    cmd = [sys.executable, "-u", str(RV / "arm.py"), "--root", str(backend), "--kind", spec["kind"],
           "--model", spec["repo"], "--tag", f"{fam}_{tag}", "--out", str(outdir), "--load", json.dumps(spec["load"]),
           "--gen", json.dumps(spec["gen"]), "--prompts", str(spec["prompts"]), "--warmup", str(spec["warmup"]),
           "--tf", "none", "--prof-step", "-1"]
    log = outdir / f"{fam}_{tag}.log"
    t0 = time.time()
    try:
        with open(log, "w", encoding = "utf-8") as fh:
            rc = subprocess.run(cmd, cwd = backend, stdout = fh, stderr = subprocess.STDOUT,
                                env = arm_env(hf_home, env_extra), timeout = timeout).returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    try:
        rec = json.loads((outdir / f"{fam}_{tag}" / "record.json").read_text(encoding = "utf-8"))
    except Exception as exc:  # noqa: BLE001
        rec = {"verdict": "error", "error": f"no record: {exc}"[:300]}
    rec.update({"rc": rc, "arm_seconds": round(time.time() - t0, 1), "tree": tree.name, "env": env_extra})
    text = log.read_text(encoding = "utf-8", errors = "replace") if log.is_file() else ""
    rec["log_tail"] = text[-3000:]
    rec["engage_lines"] = [x[:700] for x in text.splitlines() if any(k in x for k in ENGAGE_KEYS)][:200]
    for k in ("proc_load", "proc_end", "proc_dropped", "shapes", "i8_log", "flags_load", "flags_end"):
        rec.pop(k, None)
    return rec


def parse_plan(raw: str) -> list:
    out = []
    for tok in [t for t in raw.split(",") if t]:
        parts = tok.split(":")
        out.append((parts[0], parts[1], parts[2:]))
    return out


def family(ctx, obs, fam, plan):
    trees = {"base": ctx["base_root"], "head": ctx["head_root"]}
    spec = dict(FAMILIES[fam])
    spec["load"] = dict(spec["load"], **(ctx["load_extra"].get(fam) or {}))
    if ctx["small"]:
        spec.update(SMALL[fam])
    hf_home = ctx["hf_home"]
    arms_dir = ctx["work"] / f"{fam}_arms"
    arms_dir.mkdir(parents = True, exist_ok = True)
    got = fetch(spec["repo"], spec["ignore"], hf_home, obs.setdefault(f"{fam}_fetch", []))
    if got["rc"] != 0:
        obs[f"{fam}_error"] = "fetch failed"
        return
    res = obs.setdefault(fam, {})
    if not ctx["small"]:
        w = run_arm(trees["base"], fam, "W0", dict(spec, prompts = 1, warmup = 1), {}, arms_dir, hf_home)
        w.pop("renders", None)
        obs[f"{fam}_warm"] = w
        ctx["save"]()
    for tag, tree, flags in plan:
        env = {}
        if "race" in flags:
            env["ARM_TRITON_RACE"] = str(ctx["bench_json"])
        if "norace" in flags:
            env["UNSLOTH_NATIVE_INT8_RDNA_TILE_RACE"] = "0"
        if "force" in flags:
            env["UNSLOTH_NATIVE_INT8_RDNA_TILE_RACE"] = "1"
        res[tag] = run_arm(trees[tree], fam, tag, spec, env, arms_dir, hf_home)
        res[tag]["arm"] = tag.rstrip("0123456789")
        obs[fam] = res
        ctx["save"]()
    obs[f"{fam}_shas"] = {tag: [r.get("sha") for r in (rec.get("renders") or [])] for tag, rec in res.items()}
    for p in list(arms_dir.glob(f"{fam}_*/r*.npz")):
        p.unlink()
    shutil.rmtree(hf_home / "hub", ignore_errors = True)


def _pytest(tree, args):
    t = time.time()
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-o", "addopts=", "-p", "no:cacheprovider", *args],
                       cwd = tree / "studio" / "backend", capture_output = True, text = True, encoding = "utf-8",
                       errors = "replace", env = child_env(), timeout = 1800)
    return {"rc": r.returncode, "tail": (r.stdout + r.stderr)[-3000:], "s": round(time.time() - t, 1)}


def item_smoke(ctx, obs):
    pre = ctx["pre_existing"]
    # -k by function name: --deselect node ids are rootdir-relative and missed here
    names = [x.rsplit("::", 1)[-1] for x in pre]
    kexpr = ["-k", " and ".join(f"not {n}" for n in names)] if names else []
    obs["smoke_pytest"] = _pytest(ctx["head_root"], [*ctx["tests"], *kexpr])
    obs["smoke_ok"] = obs["smoke_pytest"]["rc"] == 0
    if pre:
        # deselected above: run alone on both trees, so a failure there is shown to be the base's too
        obs["pre_existing"] = {"base": _pytest(ctx["base_root"], pre), "head": _pytest(ctx["head_root"], pre)}


def item_bench(ctx, obs):
    kroot = ""
    if sys.platform.startswith("linux") and not ctx["no_kitchen"]:
        kdir = ctx["hf_home"].parent / "ri8t_kitchen"
        o = ctx["work"] / "kern_build.json"
        obs["kern_build"] = run([RV / "kern_build.py", "--dest", kdir, "--out", o, "--only", "k338"], o, ctx["log"],
                                timeout = 3600)
        b = ((obs["kern_build"].get("builds") or {}).get("k338") or {})
        kroot = (b.get("tree") or "") if b.get("ok") else ""
        obs["kern_build"] = {"ok": bool(b.get("ok")), "tree": kroot, "rc": obs["kern_build"].get("rc")}
    tree = ctx["head_root"] if ctx["bench_tree"] == "head" else ctx["base_root"]
    o = ctx["bench_json"]
    args = [RV / "bench.py", "--backend", tree / "studio" / "backend", "--out", o]
    if kroot:
        args += ["--kitchen", kroot]
    obs["bench"] = run(args, o, ctx["log"], timeout = 3600, cwd = tree / "studio" / "backend")
    obs["bench"]["tree"] = ctx["bench_tree"]


def item_stress(ctx, obs):
    o = ctx["work"] / "stress.json"
    tree = ctx["head_root"] / "studio" / "backend"
    obs["stress"] = run([RV / "stress.py", "--backend", tree, "--out", o, "--budget-s", str(ctx["stress_s"])], o,
                        ctx["log"], timeout = int(ctx["stress_s"]) + 900, cwd = tree)


def item_oracle(ctx, obs):
    """kernel_oracle.py (fp64 oracle, Inductor stock arm, compiled-ours + inference arms) over every race tile."""
    od = ctx["work"] / "oracle"
    od.mkdir(parents = True, exist_ok = True)
    backend = ctx["head_root"] / "studio" / "backend"
    t = time.time()
    with open(ctx["log"], "ab") as fh:
        r = subprocess.run([sys.executable, "-u", str(RV / "kernel_oracle.py"), str(RV / "spec_tile_race.py"),
                            "--spec-arg", f"backend={backend}", "--inductor-config", "emulate_precision_casts=True",
                            "--out", str(od)], stdout = fh, stderr = subprocess.STDOUT, env = child_env(),
                           timeout = 3600, cwd = backend)
    res = {"rc": r.returncode, "s": round(time.time() - t, 1)}
    for f in sorted(od.glob("*.json")):
        try:
            res[f.name] = json.loads(f.read_text(encoding = "utf-8"))
        except Exception as exc:  # noqa: BLE001
            res[f.name] = repr(exc)[:200]
    md = sorted(od.glob("*.md"))
    res["report_md"] = md[0].read_text(encoding = "utf-8")[-12000:] if md else None
    obs["oracle"] = res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--items", default = "bench,q21")
    ap.add_argument("--small", action = "store_true")
    ap.add_argument("--tests", default = "")
    ap.add_argument("--pre-existing", default = "", help = "test ids deselected from smoke, run alone on both trees")
    ap.add_argument("--bench-tree", default = "base")
    ap.add_argument("--stress-s", type = float, default = 900)
    ap.add_argument("--int8-families", default = "", help = "families loaded with transformer_quant=int8 requested")
    ap.add_argument("--no-kitchen", action = "store_true")
    ap.add_argument("--q21-plan", default = "B1:base,T1:base:race,T2:base:race,B2:base,B3:base,T3:base:race")
    ap.add_argument("--klein-plan", default = "B1:base,H1:head,H2:head,B2:base")
    ap.add_argument("--krea-plan", default = "B1:base,H1:head,H2:head,B2:base")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    obs: dict = {"state": a.state, "platform": sys.platform, "args": vars(a)}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
    try:
        import torch
        obs["env"] = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None),
                      "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None),
                      "python": sys.version.split()[0]}
        try:
            import triton
            obs["env"]["triton"] = triton.__version__
        except Exception as exc:  # noqa: BLE001
            obs["env"]["triton"] = repr(exc)[:200]
    except Exception as exc:  # noqa: BLE001
        obs["env_error"] = repr(exc)[:500]
    if a.state != "head":
        obs["skipped"] = "measured from the head step only (base tree arms run from there)"
        save()
        return 0
    head = Path(a.checkout).resolve()
    work = out.parent / "rvwork"
    work.mkdir(parents = True, exist_ok = True)
    ctx = {"head_root": head, "base_root": head.parent / "base", "work": work, "log": out.parent / "rv_children.log",
           "hf_home": Path(os.environ.get("AMD_CI_WORK") or work) / "hf_rv", "save": save, "small": a.small,
           "tests": [t for t in a.tests.split(",") if t],
           "pre_existing": [t for t in a.pre_existing.split(",") if t], "bench_tree": a.bench_tree,
           "bench_json": work / "bench.json", "no_kitchen": a.no_kitchen, "stress_s": a.stress_s,
           "load_extra": {f: {"transformer_quant": "int8"} for f in a.int8_families.split(",") if f}}
    obs["trees_exist"] = {"head": head.is_dir(), "base": ctx["base_root"].is_dir()}
    save()
    items = [x for x in a.items.split(",") if x]
    plans = {"q21": a.q21_plan, "klein": a.klein_plan, "krea": a.krea_plan}
    for item in items:
        if item != "smoke" and "smoke" in items and not obs.get("smoke_ok"):
            obs[f"{item}_skipped"] = "smoke failed"
            continue
        t = time.time()
        try:
            if item == "smoke":
                item_smoke(ctx, obs)
            elif item == "bench":
                item_bench(ctx, obs)
            elif item == "oracle":
                item_oracle(ctx, obs)
            elif item == "stress":
                item_stress(ctx, obs)
            else:
                family(ctx, obs, item, parse_plan(plans[item]))
        except Exception:  # noqa: BLE001
            import traceback
            obs[f"{item}_error"] = traceback.format_exc()[-2000:]
        obs.setdefault("item_s", {})[item] = round(time.time() - t, 1)
        save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
