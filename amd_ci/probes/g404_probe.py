#!/usr/bin/env python3
"""G404: MoE dW (and fwd / dX) configs on gfx1151 at 8 vs 4 warps, base vs head. Observes only; JSON to --out.

Per state (base, head; merge recorded and skipped), in priority order under a time budget:
  flip      the state's dW launcher (_grouped_gemm_dW_impl) given the 64x128x64 s3 tile at 8 warps (the failed
            auto-tune fallback before #20816), small dims, gate_up and down, 3 fresh processes each
  autotune  get_or_autotune_moe_kernels in a fresh HOME (small, real, gpt-oss-like dims, 2 runs each): picks, dW
            per-config timings, and the picked dW config through the state's launcher at both GEMMs vs fp64
  space     every dW config the state's autotuner would benchmark (its own early_config_prune) launched raw on the
            per-expert kernel at small and real dims, gate_up and down, each checked against fp64 over repeated
            launches; a worker restarts after any job that raised or crashed, so a fault only loses that job
  confirm   every bad / crashed space job re-run alone in a fresh process
  base only: the full unpruned space (8 warps included even when the state prunes them), fp32 dW, the legacy dW
            kernel, fwd / dX at small dims, and the root-cause matrix of g404_repro.py variants on failing configs
  head only: pytest of the MoE config tests.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train5_probe import build_env, companion, sh, state_env, tail  # noqa: E402

SMALL, REAL, GPTOSS = "16,512,256,4", "128,2048,768,8", "32,2880,2880,4"
TESTS = ["tests/test_moe_dw_rocm_scalar_row_range.py", "tests/test_moe_rocm_fallback_dw_warps.py",
         "tests/test_moe_rocm_lds_fit.py", "tests/test_moe_fallback_smem.py", "tests/test_moe_fallback_tile_dims.py",
         "tests/test_moe_dw_rocm_lds_fallback.py", "tests/test_moe_autotune_operand_device.py",
         "tests/test_moe_dw_per_expert.py", "tests/test_moe_dw_explicit_tile_smem.py"]
SMALL_CHECKS = {"checks": 30, "burst": 60, "checks2": 5}
REAL_CHECKS = {"checks": 6, "burst": 20, "checks2": 2}
KNOBS = [("buffer_ops_off", {"AMDGCN_USE_BUFFER_OPS": "0"}), ("async_copy_off", {"TRITON_HIP_USE_ASYNC_COPY": "0"}),
         ("async_copy_on", {"TRITON_HIP_USE_ASYNC_COPY": "1"}), ("pingpong_off", {"TRITON_HIP_USE_BLOCK_PINGPONG": "0"}),
         ("in_thread_transpose_off", {"TRITON_HIP_USE_IN_THREAD_TRANSPOSE": "0"}),
         ("serialize", {"AMD_SERIALIZE_KERNEL": "3"})]


def fit(block, dim):
    # autotune_cache._fit_block_size: largest power of two <= block and >= 16 dividing dim.
    if dim % block == 0:
        return block
    c = 1 << (block.bit_length() - 1)
    while c >= 16:
        if dim % c == 0:
            return c
        c >>= 1
    return block


def dims(shape, gemm):
    E, H, I, topk = (int(v) for v in shape.split(","))
    return (2 * I, H) if gemm == "gate_up" else (H, I)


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
    ap.add_argument("--budget-min", type = float, default = None)
    ap.add_argument("--quick", action = "store_true",
                    help = "flip, small-dims cold tune, cache replay, small-dims dW spaces and GGUF only (Windows leg)")
    args = ap.parse_args()
    if bool(args.venv) == bool(args.use_current):
        raise SystemExit("exactly one of --venv / --use-current")
    args.companion_base = args.companion_head = args.zoo_sha
    args.out = args.out.resolve()
    work = args.out.parent
    t_start = time.time()
    budget = 60 * (args.budget_min if args.budget_min is not None else 110)
    obs: dict = {"state": args.state, "checkout": args.checkout, "platform": sys.platform, "skipped_steps": []}

    def dump():
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    def left():
        return budget - (time.time() - t_start)

    # An earlier G404 Windows leg planted its cache-replay entry in the runner's real profile (HOME alone did not
    # redirect expanduser there). Remove only entries carrying exactly that planted signature.
    obs["stale_planted_removed"] = []
    real_cache = Path(os.path.expanduser("~")) / ".cache" / "unsloth" / "moe_autotune"
    if real_cache.is_dir():
        for f in real_cache.glob("*.json"):
            try:
                d = json.loads(f.read_text(encoding = "utf-8"))
                dw = d.get("config_bwd_dw") or {}
                if (d.get("metadata") == {"num_experts": 16, "hidden_dim": 512, "intermediate_dim": 256}
                        and [dw.get(k) for k in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "num_stages",
                                                 "num_warps")] == [64, 128, 64, 3, 8]):
                    f.unlink()
                    obs["stale_planted_removed"].append(str(f))
            except Exception:  # noqa: BLE001
                pass
    obs["env"] = build_env(args, work)
    dump()
    if obs["env"].get("error"):
        return 0
    if args.state not in ("base", "head"):
        obs["_skipped"] = ["flip", "autotune", "space"]
        obs["note"] = "only base and head are compared"
        dump()
        return 0
    py = obs["env"]["python"]
    zoo = companion(args, work, args.state)
    obs["zoo"] = zoo
    base = args.state == "base"
    out_dir = work / f"g404_{args.state}"
    out_dir.mkdir(parents = True, exist_ok = True)
    # Homes and Triton caches stay out of the uploaded artifact (out/): two levels up is $AMD_CI_WORK.
    scratch = work.parent.parent / f"g404_scratch_{args.state}"
    scratch.mkdir(parents = True, exist_ok = True)
    tcache = work.parent.parent / "g404_triton_cache"  # shared by both states: the kernel sources are identical

    def env_for(tag, extra = None, cache = None):
        home = scratch / f"home_{tag}"
        home.mkdir(parents = True, exist_ok = True)
        # USERPROFILE too: on Windows os.path.expanduser("~") (the MoE autotune disk cache) reads it, not HOME.
        env = state_env([args.checkout, zoo], {"HOME": str(home), "USERPROFILE": str(home),
                                               "UNSLOTH_COMPILE_LOCATION": str(home / "ucc"),
                                               "TRITON_CACHE_DIR": str(cache or tcache), **(extra or {})})
        for k in ("UNSLOTH_MOE_DISABLE_AUTOTUNE", "UNSLOTH_MOE_DW_KERNEL", "AMD_SERIALIZE_KERNEL"):
            if k not in (extra or {}):
                env.pop(k, None)
        return env, home

    def run_script(tag, script, rargs, timeout, extra = None, cache = None):
        o, log = out_dir / f"{tag}.json", out_dir / f"{tag}.log"
        env, home = env_for(tag, extra, cache)
        t0 = time.time()
        rc = sh([py, "-u", str(HERE / script), "--out", str(o), *rargs], log, timeout = timeout, env = env,
                cwd = str(home))
        rec: dict = {"rc": rc, "secs": round(time.time() - t0, 1)}
        if o.is_file():
            try:
                rec.update(json.loads(o.read_text(encoding = "utf-8")))
            except Exception as e:  # noqa: BLE001
                rec["parse_error"] = repr(e)
        rec["log_tail"] = tail(log, 1500)
        return rec

    def run_list(tag, jobs, idle = 420, extra = None):
        """Run jobs through g404_space.py workers; after a raise / crash / hang, a fresh worker resumes at the next."""
        jf, of, log = out_dir / f"{tag}_jobs.json", out_dir / f"{tag}.jsonl", out_dir / f"{tag}.log"
        jf.write_text(json.dumps(jobs), encoding = "utf-8")
        if of.exists():
            of.unlink()
        env, home = env_for(tag, extra)
        results: dict = {}
        start, workers, t0 = 0, 0, time.time()
        while start < len(jobs):
            workers += 1
            with open(log, "ab") as lf:
                lf.write(f"\n=== worker {workers} start {start}\n".encode())
                lf.flush()
                p = subprocess.Popen([py, "-u", str(HERE / "g404_space.py"), "--jobs", str(jf), "--start", str(start),
                                      "--out", str(of)], stdout = lf, stderr = subprocess.STDOUT, env = env,
                                     cwd = str(home))
                last_size, last_change, hung = -1, time.time(), False
                while p.poll() is None:
                    time.sleep(2)
                    size = of.stat().st_size if of.exists() else 0
                    if size != last_size:
                        last_size, last_change = size, time.time()
                    elif time.time() - last_change > idle:
                        p.kill()  # this worker's own Popen handle (exact PID)
                        p.wait()
                        hung = True
            rc = p.returncode
            lines = []
            if of.exists():
                for ln in of.read_text(encoding = "utf-8", errors = "replace").splitlines():
                    try:
                        lines.append(json.loads(ln))
                    except Exception:  # noqa: BLE001
                        pass
            for r in lines:
                if r.get("event") == "result":
                    results[r["i"]] = r
                elif r.get("event") == "env":
                    results.setdefault("env", r["env"])
            if any(r.get("event") == "import_error" for r in lines):
                results["import_error"] = next(r for r in lines if r.get("event") == "import_error")
                break
            starts = [r["i"] for r in lines if r.get("event") == "start"]
            last = max(starts) if starts else start - 1
            if last >= start and last not in results:
                results[last] = {"i": last, "event": "result", "job": jobs[last],
                                 "status": "hang" if hung else "crash", "rc": rc,
                                 "log_tail": tail(log, 1200)}
            if any(r.get("event") == "finished" for r in lines) and rc == 0:
                break
            if last < start:  # the worker died before starting a job: record it, never skip silently
                results[start] = {"i": start, "event": "result", "job": jobs[start], "status": "worker_failed",
                                  "rc": rc, "log_tail": tail(log, 1200)}
                last = start
            start = last + 1
            if left() < 0:
                results["budget_stop_at"] = start
                break
        out = {"jobs": len(jobs), "workers": workers, "secs": round(time.time() - t0, 1),
               "env": results.pop("env", None), "results": [results[i] for i in sorted(k for k in results
                                                                                        if isinstance(k, int))]}
        for k in ("import_error", "budget_stop_at"):
            if k in results:
                out[k] = results[k]
        return out

    # ---- flip: the explicit 8-warp tile through the state's launcher
    obs["flip"] = {}
    for gemm in ("gate_up", "down"):
        for rep in range(3):
            tag = f"flip_{gemm}_{rep}"
            job = {"kernel": "dW_launcher", "shape": SMALL, "gemm": gemm, "dtype": "bf16",
                   "tile": [64, 128, 64, 3, 8], **SMALL_CHECKS}
            obs["flip"][tag] = run_list(tag, [job])
            dump()

    # ---- the state's autotune space
    problems = [[SMALL, "gate_up", "bf16", 4096], [SMALL, "down", "bf16", 4096], [REAL, "gate_up", "bf16", 4096],
                [REAL, "down", "bf16", 4096], [SMALL, "gate_up", "fp32", 4096]]
    sl = run_script("spacelist", "g404_spacelist.py", ["--problems", json.dumps(problems)], timeout = 900)
    obs["spacelist"] = {k: sl.get(k) for k in ("rc", "phase", "error", "env")}
    spaces = sl.get("spaces") or {}
    obs["spacelist"]["spaces"] = spaces
    dump()

    def pkey(p):
        return f"{p[0]}|{p[1]}|{p[2]}|{p[3]}"

    # ---- autotune picks
    obs["autotune"] = {}

    def autotune(shape, rep):
        tag = f"autotune_{shape.replace(',', '_')}_{rep}"
        r = run_script(tag, "g404_autotune.py", ["--shape", shape], timeout = 2400)
        pick = (r.get("picked") or {}).get("dW")
        if pick:
            jobs = []
            for gemm in ("gate_up", "down"):
                N, K = dims(shape, gemm)
                t = [pick["BLOCK_SIZE_M"], fit(pick["BLOCK_SIZE_N"], N), fit(pick["BLOCK_SIZE_K"], K),
                     pick["num_stages"], pick["num_warps"]]
                jobs.append({"kernel": "dW_launcher", "shape": shape, "gemm": gemm, "dtype": "bf16", "tile": t,
                             **(SMALL_CHECKS if shape == SMALL else REAL_CHECKS)})
            r["pick_check"] = run_list(f"{tag}_check", jobs)
        obs["autotune"][tag] = r
        dump()

    # ---- space sweeps (raw per-expert kernel), confirm bad ones alone
    def sweep(tag, prob, kernel, space_name, full = False, checks = None):
        sp = spaces.get(pkey(prob)) or {}
        cfgs = sp.get("dW_full" if full else space_name) or []
        if prob[2] == "fp32" and kernel.startswith("dW"):
            seen, uniq = set(), []
            for c in cfgs:  # the launcher runs fp32 dW single stage
                k = (c[0], c[1], c[2], c[4])
                if k not in seen:
                    seen.add(k)
                    uniq.append([c[0], c[1], c[2], 1, c[4]])
            cfgs = uniq
        in_space = {tuple(c) for c in (sp.get(space_name) or [])}
        if prob[2] == "fp32":
            in_space = {(c[0], c[1], c[2], 1, c[4]) for c in in_space}
        jobs = [{"kernel": kernel, "shape": prob[0], "gemm": prob[1], "dtype": prob[2], "tile": list(c),
                 "tokens": prob[3], **(checks or (REAL_CHECKS if prob[0] == REAL else SMALL_CHECKS))} for c in cfgs]
        if not jobs:
            obs["space"][tag] = {"error": "empty space", "spacelist": obs["spacelist"].get("error")}
            return
        r = run_list(tag, jobs)
        for rec in r["results"]:
            rec["in_space"] = tuple(rec["job"]["tile"]) in in_space
        r["space_name"], r["full"] = space_name, full
        obs["space"][tag] = r
        dump()

    obs["space"] = {}
    obs["confirm"] = {}
    SPACE = {"dW_small_gate_up": (problems[0], "dW_pe"), "dW_small_down": (problems[1], "dW_pe"),
             "dW_real_gate_up": (problems[2], "dW_pe"), "dW_real_down": (problems[3], "dW_pe"),
             "dW_fp32_small_gate_up": (problems[4], "dW_pe"), "dW_legacy_small_gate_up": (problems[0], "dW_legacy"),
             "fwd_small_gate_up": (problems[0], "fwd"), "dX_small_gate_up": (problems[0], "dX")}

    def space(tag, need_min = 10):
        if left() < need_min * 60:
            obs["skipped_steps"].append(f"space {tag}")
            return
        prob, kernel = SPACE[tag]
        # The base sweeps the full dW list (so tiles a state prunes are measured too); the head its own space.
        sweep(tag, prob, kernel, kernel, full = kernel.startswith("dW"))
        # Confirm every failing job alone (fresh process, nothing launched before it).
        failing = [rec for rec in obs["space"].get(tag, {}).get("results", [])
                   if rec.get("status") in ("bad", "crash", "hang", "error", "worker_failed")]
        for rec in failing[:16]:
            if left() < 5 * 60:
                obs["skipped_steps"].append(f"confirm {tag} (budget)")
                break
            job = rec["job"]
            ctag = f"confirm_{tag}_{'_'.join(map(str, job['tile']))}"
            obs["confirm"][ctag] = run_list(ctag, [job])
            dump()

    def rootcause():
        obs["rootcause"] = {}
        bad_small = [rec["job"]["tile"] for rec in obs["space"].get("dW_small_gate_up", {}).get("results", [])
                     if rec.get("status") in ("bad", "crash", "hang", "error")]
        # Run 1 (46913085999) ran the full variant / knob matrix on three failing gate_up tiles; run 2 adds the
        # expert-count sweep and the failing down-GEMM tile, orig vs scalar row range.
        picks = [[64, 128, 64, 3, 8], [64, 64, 64, 3, 4]]
        obs["rootcause"]["configs"] = picks
        for n, t in enumerate(picks):
            ts = ",".join(map(str, t))
            if n == 0:
                variants = [("orig_a", ["--variant", "orig"], {}), ("scalar", ["--variant", "scalar"], {})]
                for e, tok in ((4, 4096), (8, 4096), (32, 4096), (64, 8192), (16, 2048)):
                    for v in ("orig", "scalar"):
                        variants.append((f"e{e}_t{tok}_{v}", ["--variant", v, "--shape", f"{e},512,256,4",
                                                              "--tokens", str(tok)], {}))
            else:
                variants = [(f"down_{v}_{r}", ["--variant", v, "--gemm", "down"], {})
                            for v in ("orig", "scalar") for r in "ab"]
            rc_out = {}
            for vname, vargs, extra in variants:
                if left() < 3 * 60:
                    obs["skipped_steps"].append(f"rootcause {ts} {vname}")
                    continue
                tag = f"rc{n}_{vname}"
                rargs = ["--tile", ts, *vargs]
                if vname in ("orig_a", "scalar") and n == 0:
                    rargs += ["--dump", str(out_dir / f"asm_{tag}")]
                # A knob may not be in Triton's cache key: its own cache dir.
                cache = scratch / f"tc_{vname}" if extra and "AMD_SERIALIZE_KERNEL" not in extra else None
                rc_out[vname] = run_script(tag, "g404_repro.py", rargs, timeout = 900, extra = extra, cache = cache)
                rc_out[vname].pop("traceback", None)
                obs["rootcause"][ts] = rc_out
                dump()

    # ---- old-cache replay: a planted cache entry with the 8-warp 64x128x64 s3 dW tile, loaded like a model load
    obs["cache"] = {}

    def cache_replay(rep):
        tag = f"cache_{rep}"
        r = run_script(tag, "g404_cache.py", ["--shape", SMALL], timeout = 900)
        cf = r.get("cache_file")
        if cf and str(cf).startswith(str(scratch)) and os.path.isfile(cf):
            os.remove(cf)  # the planted entry never outlives its replay
            r["cache_file_removed"] = True
        pick = (r.get("picked") or {}).get("dW")
        if pick:
            jobs = []
            for gemm in ("gate_up", "down"):
                N, K = dims(SMALL, gemm)
                t = [pick["BLOCK_SIZE_M"], fit(pick["BLOCK_SIZE_N"], N), fit(pick["BLOCK_SIZE_K"], K),
                     pick["num_stages"], pick["num_warps"]]
                jobs.append({"kernel": "dW_launcher", "shape": SMALL, "gemm": gemm, "dtype": "bf16", "tile": t,
                             **SMALL_CHECKS})
            r["pick_check"] = run_list(f"{tag}_check", jobs)
        obs["cache"][tag] = r
        dump()

    # ---- unsloth_zoo GGUF grouped mm_kernel (same zoo in both states, so head only): observation, not judged
    def gguf():
        obs["gguf"] = {}
        cases = [(16, t, rows, tr) for t in ("Q4_K", "Q8_0") for rows in (24, 48, 200) for tr in (1, 0)]
        cases += [(128, "Q4_K", 48, 1), (128, "Q4_K", 48, 0), (8, "Q4_K", 48, 1), (32, "Q4_K", 48, 1)]
        for E, t, rows, tr in cases:
            if left() < 5 * 60:
                obs["skipped_steps"].append(f"gguf E{E} {t} r{rows} t{tr}")
                continue
            tag = f"gguf_E{E}_{t}_r{rows}_t{tr}"
            r = run_script(tag, "g404_gguf.py", ["--E", str(E), "--type", t, "--rows", str(rows), "--trans", str(tr)],
                           timeout = 900)
            r.pop("traceback", None)
            if r.get("status") in ("bad", "error") or r.get("rc") not in (0,):
                # Same case with buffer ops off (the knob that flipped the MoE dW kernel exact), own cache dir.
                r2 = run_script(tag + "_bufops0", "g404_gguf.py", ["--E", str(E), "--type", t, "--rows", str(rows),
                                                                   "--trans", str(tr)], timeout = 900,
                                extra = {"AMDGCN_USE_BUFFER_OPS": "0"}, cache = scratch / "tc_bufops0")
                r2.pop("traceback", None)
                r["buffer_ops_off"] = {k: r2.get(k) for k in ("rc", "status", "max_rel", "n_bad", "n_checked", "bad",
                                                              "error")}
            obs["gguf"][tag] = r
            dump()

    # Priority order: each step checks the remaining budget.
    autotune(SMALL, 0)
    cache_replay(0)
    if not args.quick:
        autotune(REAL, 0)
    space("dW_small_gate_up")
    space("dW_small_down")
    cache_replay(1)
    if not base:
        gguf()
    if args.quick:
        obs["quick"] = True
        obs["secs"] = round(time.time() - t_start, 1)
        if not base:
            env, home = env_for("pytest")
            rc = sh([py, "-m", "pytest", "-q", "-o", "addopts=", "-p", "no:cacheprovider",
                     *[t for t in TESTS if (Path(args.checkout) / t).is_file()]], out_dir / "pytest.log",
                    timeout = 1800, env = env, cwd = args.checkout)
            obs["pytest"] = {"rc": rc, "log_tail": tail(out_dir / "pytest.log", 3000)}
        dump()
        return 0
    space("dW_real_gate_up", 25)
    space("dW_real_down", 25)
    if left() > 25 * 60:
        autotune(GPTOSS, 0)
    else:
        obs["skipped_steps"].append("autotune gptoss")
    space("dW_fp32_small_gate_up")
    # Run 1 covered the legacy dW, fwd and dX spaces at small dims (all exact); not repeated.
    for shape in (SMALL, REAL):
        if left() > 20 * 60:
            autotune(shape, 1)
        else:
            obs["skipped_steps"].append(f"autotune {shape} 1")

    if not base:
        junit = out_dir / "pytest.xml"
        env, home = env_for("pytest")
        rc = sh([py, "-m", "pytest", "-q", "-o", "addopts=", "-p", "no:cacheprovider", f"--junitxml={junit}",
                 *[t for t in TESTS if (Path(args.checkout) / t).is_file()]], out_dir / "pytest.log", timeout = 1800,
                env = env, cwd = args.checkout)
        obs["pytest"] = {"rc": rc, "log_tail": tail(out_dir / "pytest.log", 3000)}
    obs["secs"] = round(time.time() - t_start, 1)
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
