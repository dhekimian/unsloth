#!/usr/bin/env python3
"""CPU-only self test, no model, no GPU (a fake device through DBENCH_FAKE_GPU). Exit 0 = pass.

  1. matrix.py + run_cell.py + score.py on specs/selftest_fake.json: records, resume, passes, video, scores
  2. setup_studio / bline_graphs plumbing checks
  3. the v2 path end to end: parity probes -> parity.py -> timed ABBA-style repeats -> report.py, which must call
     Studio FASTER than the slower fake BlineUI and score the int8 arm against each stack's own bf16
  4. negative controls the toolkit MUST reject: mismatched sigmas, a changed step count, a BlineUI cache hit, a
     lever not engaged (and one with no evidence), a missing reference, a missing VRAM metric, a cross-VM pair,
     non-finite JSON, an incomplete case set, an NVIDIA capability the device lacks, derived s/step under a step
     cache; plus the shim's simulated total / parity hooks and the cross-platform process kill
Needs numpy + pillow (+ psutil); LPIPS is not used (no weight download)."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import textwrap
import time
import types
from pathlib import Path

os.environ.setdefault("DBENCH_BUILD_RETRY_S", "0")  # failing builder steps in these tests retry at once

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common as C  # noqa: E402

FAKE_GPU = {"name": "FakeGPU", "uuid": "GPU-fake", "used_mib": 1000, "own_mib": 800, "sm_mhz": 1500, "temp_c": 50,
            "power_w": 100, "power_limit_w": 300, "cc": "8.9", "total_mib": 24576}


def wipe(path: Path) -> None:
    for p in sorted(path.rglob("*"), reverse = True):
        p.unlink() if (p.is_file() or p.is_symlink()) else p.rmdir()


def legacy_checks(out: Path, failures: list) -> None:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "DBENCH_FAKE_GPU": json.dumps(FAKE_GPU)}
    run = lambda *a: subprocess.run([sys.executable, *map(str, a)], env = env, capture_output = True, text = True)  # noqa: E731
    first = run(HERE / "matrix.py", HERE / "specs/selftest_fake.json", "--out", out, "--no-gate")
    if first.returncode != 1:
        failures.append(f"matrix should exit 1 with one BROKEN cell, got {first.returncode}\n{first.stdout[-2000:]}")
    rec = C.read_record(out / "p1" / "ref")
    if not C.record_ok(rec) or len(rec["renders"]) != 4 or rec.get("step_s_derived") is None:
        failures.append(f"ref record incomplete: {rec and {k: rec.get(k) for k in ('verdict', 'reason', 'step_s_derived')}}")
    if (C.read_record(out / "p1" / "broken") or {}).get("verdict") != "BROKEN":
        failures.append("broken cell not recorded as BROKEN")
    if len((C.read_record(out / "p2" / "ref") or {}).get("renders", [])) != 2:
        failures.append("pass override n=2 not applied")
    if not (out / "p1" / "video" / "v0.npz").exists():
        failures.append("video frames not saved")
    second = run(HERE / "matrix.py", HERE / "specs/selftest_fake.json", "--out", out, "--no-gate", "--only", "ref")
    if "ok record exists" not in second.stdout:
        failures.append("resume did not skip an ok cell")
    sc = run(HERE / "score.py", out, "--no-lpips")
    if sc.returncode != 0:
        failures.append(f"score failed: {sc.stderr[-2000:]}")
    else:
        rows = {r["tag"]: r for r in json.loads((out / "p1" / "scores.json").read_text())["rows"]}
        if rows["same"]["identical"] != "4/4":
            failures.append(f"same-seed fake cell should be identical to ref: {rows['same']}")
        if rows["noisy"]["identical"] != "0/4" or (rows["noisy"]["psnr"] or 99) >= 99:
            failures.append(f"noisy cell should differ from ref: {rows['noisy']}")


def plumbing_checks(failures: list) -> None:
    import setup_studio as S
    for bad, exc in (("/nonexistent/unsloth", FileNotFoundError), ("./missing_checkout", FileNotFoundError),
                     ("not a ref", ValueError)):
        try:
            S.resolve_tree(bad)
            failures.append(f"setup_studio.resolve_tree({bad!r}) did not raise")
        except exc:
            pass
        except Exception as e:  # noqa: BLE001
            failures.append(f"setup_studio.resolve_tree({bad!r}) raised {type(e).__name__}: {e}")
    try:
        import bline_graphs as G
    except Exception as e:  # noqa: BLE001
        failures.append(f"bline_graphs import: {e}")
        return
    h3 = {"dit": "d", "te": "t", "vae": "v", "audio_vae": "a"}
    try:
        for fam in ("minimax-h3", "h3", "minimax_h3"):
            g = G.build(fam, G.GraphParams(prompt = "x", seed = 0, steps = 2, frames = 141, files = h3, nonce = 1))
            if g["cond"]["inputs"]["length"] != 141 or "adecode" not in g:
                failures.append(f"bline_graphs {fam}: unexpected graph {sorted(g)}")
        qf = {"dit": "d", "te": "t", "vae": "v"}
        plain = G.build("qwen21", G.GraphParams(prompt = "x", seed = 0, steps = 2, files = qf))
        if "prefix_cache" in plain:
            failures.append("bline_graphs qwen-image-2.1 added a prefix cache node without graph_extra.prefix_cache")
    except Exception as e:  # noqa: BLE001 - the graphs belong to the model-card toolkit; report, do not crash
        failures.append(f"bline_graphs checks raised {type(e).__name__}: {e}")


# ---------------------------------------------------------------------------------------------- v2 helpers
def cell(tag: str, stack: str, variant: str = "bf16", vm: str = "vm1", delay: float = 0.004, block: int = 1,
         n: int = 3, **opts) -> dict:
    o = {"target": {"name": "colab:L4", "vm_id": vm}, "arm": {"stack": stack, "block": block, "order": "ABBA"},
         "step_delay_s": delay, "dtype": "int8" if variant == "int8" else "bf16", "foreign_wait": False}
    if stack == "blineui":
        o["emulate"] = "blineui"
    if variant == "int8":
        o["noise"] = 0.02
    o.update(opts)
    return C.merge_cell({}, {"tag": tag, "backend": "fake", "family": "fakefam", "variant": variant, "width": 64,
                             "height": 64, "steps": 6, "short_steps": 2, "short_n": 1, "n": n, "warmup": 1,
                             "prompts": "image_24", "options": o})


def run_cell(c: dict, out: Path, parity: bool = False, fake_gpu: dict | None = FAKE_GPU) -> dict:
    import run_cell as R

    saved = os.environ.get("DBENCH_FAKE_GPU")
    if fake_gpu is None:
        os.environ.pop("DBENCH_FAKE_GPU", None)
    else:
        os.environ["DBENCH_FAKE_GPU"] = json.dumps(fake_gpu)
    try:
        return R.run(c, out, quiet = True, parity = parity)
    finally:
        if saved is None:
            os.environ.pop("DBENCH_FAKE_GPU", None)
        else:
            os.environ["DBENCH_FAKE_GPU"] = saved


def write_parity(a: dict, b: dict, dest: Path, quality: bool = False) -> dict:
    import parity as P
    import schema

    res = P.check_pair(a, b, None, quality)
    dest.mkdir(parents = True, exist_ok = True)
    (dest / "parity.json").write_text(schema.dumps(res))
    return res


def v2_checks(root: Path, failures: list) -> None:
    import parity as P
    import report as Rp
    import schema

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    pos = root / "positive"
    cases = []
    # parity first, per variant, quality pairs included
    for var in ("bf16", "int8"):
        a = run_cell(cell(f"s_par_{var}", "studio", var), pos / "_parity", parity = True)
        b = run_cell(cell(f"c_par_{var}", "blineui", var), pos / "_parity", parity = True)
        res = write_parity(a, b, pos / "_parity" / var, quality = True)
        if res["verdict"] != "ok":
            failures.append(f"positive parity {var} should pass: {res['reasons']}")
    # a purpose "parity" plan's cases are parity-mode records: present ones count toward completeness (and stay
    # out of the timing tables)
    par_cases = [f"{s}_par_{v}" for v in ("bf16", "int8") for s in ("s", "c")]
    (pos / "_parity" / "cases.json").write_text(json.dumps(par_cases))
    prep = Rp.build(pos / "_parity", use_lpips = False)
    if not prep["complete"] or prep["missing"]:
        failures.append(f"report: parity-only records must count toward completeness, missing {prep['missing']}")
    (pos / "_parity" / "cases.json").write_text(json.dumps(par_cases + ["s_par_absent"]))
    if Rp.build(pos / "_parity", use_lpips = False)["missing"] != ["s_par_absent"]:
        failures.append("report: a parity-only case with no record must still be missing")
    (pos / "_parity" / "cases.json").unlink()
    # timed: 3 fresh-process repeats per arm (A/A band), interleaved S C C S
    for var in ("bf16", "int8"):
        for blk in (1, 2, 3):
            order = [("studio", 0.004), ("blineui", 0.012), ("blineui", 0.012), ("studio", 0.004)]
            for i, (st, dl) in enumerate(order[:2] if blk != 2 else order[2:]):
                tag = f"{st[0]}_{var}_b{blk}"
                rec = run_cell(cell(tag, st, var, delay = dl, block = blk), pos)
                cases.append(tag)
                if rec["verdict"] != "ok":
                    failures.append(f"positive {tag} not ok: {rec.get('reason')}")
    (pos / "cases.json").write_text(json.dumps(cases))
    rep = Rp.build(pos, use_lpips = False)
    cards = {(c["variant"]): c for c in rep["cards"]}
    bf = cards.get("bf16", {}).get("comparisons") or [{}]
    if not any("lpips" in x for x in rep["could_not_test"]):
        failures.append("report: LPIPS disabled but not listed under could not test")
    if not rep["complete"] or bf[0].get("verdict") != "FASTER" or bf[0].get("valid_pairs") != 9:
        failures.append(f"report positive path: complete={rep['complete']} bf16 comparison {bf[0]}")
    i8 = cards.get("int8", {}).get("stacks", {})
    if not i8 or any(i8[s]["psnr"] is None for s in ("studio", "blineui")):
        failures.append(f"report: int8 quality vs own bf16 missing: { {s: v.get('psnr') for s, v in i8.items()} }")
    st = cards.get("bf16", {}).get("stacks", {}).get("studio", {})
    for key in ("cold_s", "first_step_s", "step_polled", "vram_own", "rss_tree"):
        if st.get(key) is None:
            failures.append(f"report: studio bf16 {key} is UNAVAILABLE on the positive path")
    md = Rp.markdown(rep)
    if "FASTER" not in md or "## Coverage" not in md or "## Could not test" not in md:
        failures.append("report markdown is missing the verdict / coverage / could-not-test sections")
    cli = subprocess.run([sys.executable, str(HERE / "report.py"), str(pos), "--no-lpips"], capture_output = True,
                         text = True, env = {**os.environ})
    if cli.returncode != 0 or not (pos / "report.md").exists():
        failures.append(f"report.py CLI failed on a complete set: {cli.returncode} {cli.stderr[-500:]}")

    neg = root / "negative"
    # 1. mismatched sigmas / 2. changed step count
    s_par = run_cell(cell("s_par", "studio"), neg / "par", parity = True)
    for tag, opt, must in (("c_sig", {"sigma_shift": 0.01}, "sigmas"), ("c_steps", {"steps_offset": 1}, "settings")):
        c_par = run_cell(cell(tag, "blineui", **opt), neg / "par", parity = True)
        res = P.check_pair(s_par, c_par)
        if res["verdict"] != "VOID" or not any(r.startswith(must) for r in res["reasons"]):
            failures.append(f"negative control {tag}: parity must be VOID on {must}, got {res['verdict']} "
                            f"{res['reasons']}")
    # canvas mismatch: one stack renders at half size
    c_half = run_cell(cell("c_half", "blineui", downscale = 2), neg / "par", parity = True)
    res = P.check_pair(s_par, c_half)
    if res["verdict"] != "VOID" or not any(r.startswith("size") for r in res["reasons"]):
        failures.append(f"negative control canvas mismatch: {res['verdict']} {res['reasons']}")
    # GPU-drawn noise on a quality pair
    c_gpu = run_cell(cell("c_gpunoise", "blineui", noise_device = "cuda"), neg / "par", parity = True)
    if P.check_pair(s_par, c_gpu, quality = True)["verdict"] != "VOID":
        failures.append("negative control: GPU-drawn noise on a quality pair was not rejected")
    # card expected_passes: a card that expects CFG passes the fake does not make
    res = P.check_pair(s_par, s_par, {"expected_passes": "steps * 2"})
    if res["verdict"] != "VOID":
        failures.append("negative control: model calls != card expected_passes not rejected")
    if P.expected_passes("__import__('os').system('true')", {}) is not None:
        failures.append("expected_passes evaluated an unsafe expression")
    # 3. BlineUI cache hit
    hit = run_cell(cell("c_hit", "blineui", cache_hit = True), neg / "timed")
    if hit["verdict"] != "VOID" or "cache" not in (hit.get("reason") or ""):
        failures.append(f"negative control cache hit: {hit['verdict']} {hit.get('reason')}")
    # 4. lever not engaged / no evidence
    for tag, eng in (("s_lever_off", {"sage_attention": False}), ("s_lever_none", {})):
        r = run_cell(cell(tag, "studio", levers = {"sage_attention": True}, engaged = eng), neg / "timed")
        if r["verdict"] != "VOID" or "sage_attention" not in (r.get("reason") or ""):
            failures.append(f"negative control {tag}: {r['verdict']} {r.get('reason')}")
    ok_lever = run_cell(cell("s_lever_on", "studio", levers = {"sage_attention": True},
                             engaged = {"sage_attention": True}), neg / "timed")
    if ok_lever["verdict"] != "ok":
        failures.append(f"engaged lever wrongly rejected: {ok_lever.get('reason')}")
    # 5. missing reference
    mref = neg / "noref"
    run_cell(cell("s_int8_only", "studio", "int8"), mref)
    rep = Rp.build(mref, use_lpips = False)
    if not any("missing" in x and "reference" in x for x in rep["could_not_test"]):
        failures.append(f"negative control missing reference not reported: {rep['could_not_test']}")
    if rep["cards"][0]["stacks"]["studio"]["psnr"] is not None:
        failures.append("missing reference produced a quality number")
    # 6. missing VRAM metric
    novram = {k: v for k, v in FAKE_GPU.items() if k not in ("used_mib", "own_mib")}
    r = run_cell(cell("s_novram", "studio"), neg / "timed", fake_gpu = novram)
    if r["verdict"] != "VOID" or "VRAM" not in (r.get("reason") or ""):
        failures.append(f"negative control missing VRAM metric: {r['verdict']} {r.get('reason')}")
    # 7. cross-VM pair (parity ok, timing on two VMs)
    xvm = neg / "xvm"
    a = run_cell(cell("s_px", "studio"), xvm / "_parity", parity = True)
    b = run_cell(cell("c_px", "blineui"), xvm / "_parity", parity = True)
    write_parity(a, b, xvm / "_parity" / "bf16")
    for blk in (1, 2):
        run_cell(cell(f"s_x{blk}", "studio", vm = "vmA", block = blk), xvm)
        run_cell(cell(f"c_x{blk}", "blineui", vm = "vmB", delay = 0.012, block = blk), xvm)
    rep = Rp.build(xvm, use_lpips = False)
    comp = rep["cards"][0]["comparisons"][0]
    if comp["verdict"] != "VOID" or not any("cross-VM" in w for w in comp["invalid"]):
        failures.append(f"negative control cross-VM pair: {comp['verdict']} {comp['invalid'][:2]}")
    # clocks more than 3% apart on one VM, the slow arm also drawing less power (a throttled / contended device;
    # at equal power the difference is the workload's own on a power-capped card and is not voided)
    clk = neg / "clk"
    a = run_cell(cell("s_pk", "studio"), clk / "_parity", parity = True)
    b = run_cell(cell("c_pk", "blineui"), clk / "_parity", parity = True)
    write_parity(a, b, clk / "_parity" / "bf16")
    run_cell(cell("s_k", "studio"), clk)
    run_cell(cell("c_k", "blineui", delay = 0.012), clk, fake_gpu = {**FAKE_GPU, "sm_mhz": 1400, "power_w": 80})
    comp = Rp.build(clk, use_lpips = False)["cards"][0]["comparisons"][0]
    if comp["verdict"] != "VOID" or not any("3%" in w for w in comp["invalid"]):
        failures.append(f"negative control clocks > 3% apart: {comp['verdict']} {comp['invalid'][:2]}")
    # end to end: the same clocks at the same cap and the same draw are kept and the report prints both caps and
    # draws; the same pair at a different cap (equal draw) is still voided
    for name, gpu_o, keep in (("eqpow", {**FAKE_GPU, "sm_mhz": 1400}, True),
                              ("capdiff", {**FAKE_GPU, "sm_mhz": 1400, "power_limit_w": 250}, False),
                              ("belowcap", {**FAKE_GPU, "sm_mhz": 1400, "power_w": 70, "throttle_mask": 0}, "below"),
                              ("thermal", {**FAKE_GPU, "sm_mhz": 1400, "power_w": 70, "throttle_mask": 0x40}, False)):
        d = neg / f"clk_{name}"
        a = run_cell(cell("s_pk", "studio"), d / "_parity", parity = True)
        b = run_cell(cell("c_pk", "blineui"), d / "_parity", parity = True)
        write_parity(a, b, d / "_parity" / "bf16")
        run_cell(cell("s_k", "studio"), d, fake_gpu = {**FAKE_GPU, "throttle_mask": 0} if keep == "below" or
                 name == "thermal" else FAKE_GPU)
        run_cell(cell("c_k", "blineui", delay = 0.012), d, fake_gpu = gpu_o)
        rep = Rp.build(d, use_lpips = False)
        comp = rep["cards"][0]["comparisons"][0]
        md = Rp.markdown(rep)
        if keep == "below":
            if comp["valid_pairs"] != 1 or "Clock rule, below cap" not in md or \
                    [x.get("kind") for x in comp.get("clock_excused") or []] != ["below cap"]:
                failures.append(f"below-cap pair not kept / not listed end to end: {comp['valid_pairs']} "
                                f"{comp.get('clock_excused')} {comp['invalid'][:1]}")
            continue
        if name == "thermal":
            if comp["verdict"] != "VOID" or not any("throttled" in w for w in comp["invalid"]):
                failures.append(f"negative control (hw_thermal throttle below cap) passed: {comp['verdict']} "
                                f"{comp['invalid'][:1]}")
            continue
        if keep and (comp["valid_pairs"] != 1 or not comp.get("clock_excused") or "cap 300 vs 300 W" not in md):
            failures.append(f"equal-power pair not kept / not reported end to end: {comp['valid_pairs']} "
                            f"{comp.get('clock_excused')} {comp['invalid'][:1]}")
        if not keep and (comp["verdict"] != "VOID" or not any("power caps differ" in w for w in comp["invalid"])):
            failures.append(f"negative control (different power cap at equal draw) passed: {comp['verdict']} "
                            f"{comp['invalid'][:1]}")
    # Studio's default tier is measured as RESOLVED: the record says what ran, the report labels it, splits runs that
    # resolved differently, and voids a timed run whose compute-relevant tier differs from its parity probe's
    fast = {"speed_mode": "default", "speed_optims": ["compiled", "cuda_graph", "int8_gemm"],
            "attention_backend": "unsloth_int8", "transformer_quant": "int8", "offload_policy": "none"}
    eager = {**fast, "speed_optims": ["tf32"]}
    noint8 = {**fast, "attention_backend": "sdpa"}
    for name, probe_st, timed_st, want in (("same", fast, [fast, fast], "ok"), ("split", fast, [fast, eager], "split"),
                                          ("attn", fast, [noint8, noint8], "void")):
        d = neg / f"tier_{name}"
        a = run_cell(cell("s_pt", "studio", speed_mode = "default", studio_status = probe_st), d / "_parity",
                     parity = True)
        b = run_cell(cell("c_pt", "blineui"), d / "_parity", parity = True)
        write_parity(a, b, d / "_parity" / "bf16")
        recs = [run_cell(cell(f"s_t{i}", "studio", speed_mode = "default", studio_status = st, block = i), d)
                for i, st in enumerate(timed_st, 1)]
        for i in (1, 2):
            run_cell(cell(f"c_t{i}", "blineui", block = i), d)
        rep = Rp.build(d, use_lpips = False)
        card = rep["cards"][0]
        md = Rp.markdown(rep)
        studios = sorted(k for k in card["stacks"] if k.startswith("studio"))
        rt = recs[0].get("resolved_tier") or {}
        if rt.get("requested") != "default" or rt.get("compiled") is None:
            failures.append(f"tier {name}: record has no resolved tier with the request: {rt}")
        if want == "ok":
            comp = card["comparisons"][0]
            if studios != ["studio"] or comp["valid_pairs"] != 4 or \
                    "requested default): default: compiled + CUDA graph, attention unsloth_int8 (INT8), DiT int8" not in md:
                failures.append(f"tier same: not one resolved arm / not labelled ({studios}, {comp['valid_pairs']}, "
                                f"{[x for x in md.splitlines() if 'resolved tier' in x]})")
        elif want == "split":
            if len(studios) != 2 or not any("eager" in k for k in studios):
                failures.append(f"negative control: runs that resolved different tiers shared one arm ({studios})")
        else:
            comp = card["comparisons"][0]
            if comp["verdict"] != "VOID" or not any("different tier than its parity probe" in w
                                                    for w in comp["invalid"]):
                failures.append(f"negative control: a timed tier unlike its parity probe's (INT8 attention off) "
                                f"was not voided: {comp['verdict']} {comp['invalid'][:1]}")
    # a Studio arm whose tier label splits it ("studio{...}") is still a Studio arm and is compared (the Wan L4 round
    # lost its comparison to that); Studio's cuda_graph audit wins over a speed_optims list that disagrees
    import common as Cm
    st_list = {**fast, "speed_optims": ["compiled"],
               "resolved": {"speed_mode": {"steps": [{"step": "cuda_graph", "status": "engaged"}]}}}
    t2 = Cm.resolved_tier(st_list)
    if not t2.get("cuda_graph") or not t2.get("cuda_graph_conflict"):
        failures.append(f"Studio's cuda_graph audit did not win over speed_optims / the conflict was not kept: {t2}")
    d = neg / "tier_splitcmp"
    a = run_cell(cell("s_pt", "studio", speed_mode = "default", studio_status = fast), d / "_parity", parity = True)
    b = run_cell(cell("c_pt", "blineui"), d / "_parity", parity = True)
    write_parity(a, b, d / "_parity" / "bf16")
    for i, st in enumerate((fast, fast, {**fast, "speed_optims": ["compiled"]}), 1):
        run_cell(cell(f"s_t{i}", "studio", speed_mode = "default", studio_status = st, block = i), d)
        run_cell(cell(f"c_t{i}", "blineui", block = i), d)
    cmps = Rp.build(d, use_lpips = False)["cards"][0]["comparisons"]
    if len(cmps) != 2 or any(c["other"] != "blineui" for c in cmps):
        failures.append(f"split Studio tiers were not each compared with the baseline: {[(c['studio'], c['other']) for c in cmps]}")
    # two Studio arms of one format (SDPA and INT8 attention), each with its own passing parity probe: each arm is
    # held to its own probe, so the newer INT8 probe never voids the SDPA arm
    d = neg / "tier_twoarms"
    probes = {}
    for lab, st in (("sdpa", noint8), ("int8", fast)):
        arm_o = {"stack": "studio", "block": 1, "order": "ABBA", "label": lab}
        a = run_cell(cell(f"s_p{lab}", "studio", speed_mode = "default", studio_status = st, arm = arm_o),
                     d / "_parity", parity = True)
        b = run_cell(cell(f"c_p{lab}", "blineui"), d / "_parity", parity = True)
        probes[lab] = write_parity(a, b, d / "_parity" / lab)
        time.sleep(0.02)  # the INT8 probe is the newer one
    for i in (1, 2):
        for lab, st in (("sdpa", noint8), ("int8", fast)):
            run_cell(cell(f"s_{lab}{i}", "studio", speed_mode = "default", studio_status = st, block = i,
                          arm = {"stack": "studio", "block": i, "order": "ABBA", "label": lab}), d)
        run_cell(cell(f"c_t{i}", "blineui", block = i), d)
    cmps = Rp.build(d, use_lpips = False)["cards"][0]["comparisons"]
    bad = [(c["studio"], c["verdict"], c["invalid"][:1]) for c in cmps
           if c["verdict"] == "VOID" or any("different tier than its parity probe" in w for w in c["invalid"])]
    if any(r["verdict"] != "ok" for r in probes.values()) or len(cmps) != 2 or bad:
        failures.append(f"Studio arms with their own parity probes were not each held to their own: "
                        f"{[r['verdict'] for r in probes.values()]} {len(cmps)} {bad}")
    # one Studio probe paired with two baseline arms of the same format: each pair keeps its own parity result, and
    # each baseline comparison is held to its own (a VOID pair first, then an ok one, must not leave only the ok)
    import parity as PG

    d = neg / "parity_fanout"

    def _arm(stack_, lab, blk = 1):
        return {"stack": stack_, "block": blk, "order": "ABBA", "label": lab, "comparison": "fan"}

    run_cell(cell("s_pf", "studio", arm = _arm("studio", "st")), d / "_parity", parity = True)
    bad = cell("c_pbad", "blineui", arm = _arm("blineui", "cbad"))
    bad["steps"] = 5  # a mismatched step count: this pair must be VOID
    run_cell(bad, d / "_parity", parity = True)
    run_cell(cell("c_pok", "blineui", arm = _arm("blineui", "cok")), d / "_parity", parity = True)
    plan_doc = {"comparisons": [{"id": "fan", "family": "fakefam", "parity_pairs": [
        {"format": "bf16", "a": "s_pf", "b": "c_pbad"}, {"format": "bf16", "a": "s_pf", "b": "c_pok"}]}]}
    g = PG.gate_plan(plan_doc, d / "_parity")
    verdicts = {Path(x["path"]).parent.name: x["verdict"] for x in g["pairs"]}
    for i in (1, 2):
        run_cell(cell(f"s_f{i}", "studio", arm = _arm("studio", "st", i), block = i), d)
        run_cell(cell(f"c_fbad{i}", "blineui", arm = _arm("blineui", "cbad", i), block = i), d)
        run_cell(cell(f"c_fok{i}", "blineui", arm = _arm("blineui", "cok", i), block = i), d)
    cmps = {c["other"]: c for c in Rp.build(d, use_lpips = False)["cards"][0]["comparisons"]}
    ok_c = next((c for k, c in cmps.items() if "cok" in k), None)
    bad_c = next((c for k, c in cmps.items() if "cbad" in k), None)
    if verdicts != {"vs_c_pbad": "VOID", "vs_c_pok": "ok"} or ok_c is None or bad_c is None \
            or ok_c["verdict"] == "VOID" or bad_c["verdict"] != "VOID" \
            or not any("parity gate VOID" in w for w in bad_c["invalid"]):
        failures.append(f"a Studio probe paired with two baseline arms did not keep a result per pair: {verdicts} "
                        f"{[(k, c['verdict'], c['invalid'][:1]) for k, c in cmps.items()]}")
    # 8. non-finite JSON
    try:
        schema.loads('{"a": NaN}')
        failures.append("schema.loads accepted NaN")
    except ValueError:
        pass
    try:
        schema.dumps({"a": float("inf")})
        failures.append("schema.dumps wrote Infinity")
    except ValueError:
        pass
    nf = neg / "nonfinite"
    rec = run_cell(cell("s_ok", "studio"), nf)
    rec["timing"]["new_s_median"] = float("nan")
    C.write_record(nf / "s_ok", rec)
    back = C.read_record(nf / "s_ok")
    if not back or back["verdict"] != "VOID" or back["timing"]["new_s_median"] is not None:
        failures.append(f"NaN in an ok record was not VOIDed on write: {back and back.get('verdict')}")
    (nf / "raw").mkdir(parents = True, exist_ok = True)
    (nf / "raw" / C.RECORD).write_text('{"verdict": "ok", "timing": {"new_s_median": NaN}}')
    if C.read_record(nf / "raw") is not None:
        failures.append("read_record accepted a record with NaN")
    if not any("UNREADABLE" in x for x in Rp.build(nf, use_lpips = False)["could_not_test"]):
        failures.append("report did not list a non-finite record as unreadable")
    # incomplete case set: refused
    (nf / "cases.json").write_text(json.dumps(["s_ok", "c_never_ran"]))
    cli = subprocess.run([sys.executable, str(HERE / "report.py"), str(nf), "--no-lpips"], capture_output = True,
                         text = True)
    if cli.returncode != 2 or "REFUSED" not in cli.stderr:
        failures.append(f"report on an incomplete case set must refuse (exit 2), got {cli.returncode}")
    # capability: the fake card is 8.9, the cell needs 9.0
    r = run_cell({**cell("s_cc", "studio"), "min_compute_cap": "9.0"}, neg / "timed")
    if r["verdict"] != "NOT_RUN" or not str(r.get("reason")).startswith("unsupported"):
        failures.append(f"capability gate: {r['verdict']} {r.get('reason')}")
    if C.auto_dtype("7.5") != "fp16" or C.auto_dtype("8.0") != "bf16":
        failures.append("auto_dtype: T4 must resolve to fp16, sm80+ to bf16")
    # derived s/step flagged under a step cache
    r = run_cell(cell("s_cache", "studio", transformer_cache = "fbcache"), neg / "timed")
    if "step_cache_on" not in str(r["timing"].get("step_s_derived_flag")):
        failures.append(f"derived s/step not flagged under a step cache: {r['timing'].get('step_s_derived_flag')}")


def fairness_checks(root: Path, failures: list) -> None:
    """Negative controls for the PR #876 fairness holes; each FAILS on the tree before the fix (0c98da44)."""
    import types

    import parity as P
    import report as Rp
    import score as Sc

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    fr = root / "fair"
    # 1. precision: the backend's REPORT of the transformer weights vs the card, not card vs card
    q = {"transformer": {"weights": "int8_convrot", "compute": "int8"}, "vae": {"weights": "bf16", "compute": "bf16"}}
    card = {"formats": {"int8": {"studio": {"precision": q}, "bline": {"precision": q}},
                        "bf16": {"studio": {"precision": {"transformer": {"weights": "bf16", "compute": "bf16"}}},
                                 "bline": {"precision": {"transformer": {"weights": "bf16", "compute": "bf16"}}}}}}
    c_i8 = run_cell(cell("c_pi8", "blineui", "int8"), fr / "par", parity = True)
    for tag, rp, want in (("s_pi8_ok", {}, "ok"), ("s_pi8_fellback", {"transformer": "bf16"}, "VOID"),
                          ("s_pi8_noreport", {"transformer": None}, "VOID")):
        s_i8 = run_cell(cell(tag, "studio", "int8", report_precision = rp), fr / "par", parity = True)
        res = P.check_pair(s_i8, c_i8, card)
        hit = any(r.startswith("precision_observed") for r in res["reasons"])
        if res["verdict"] != want or (want == "VOID" and not hit):
            failures.append(f"precision observed-vs-card ({tag}): want {want} via precision_observed, got "
                            f"{res['verdict']} {res['reasons']}")
    # dense bf16 on an fp16-only card: fp16 reports pass only when the plan said so (options.dense_dtype)
    for tag, opts, want in (("t4_dense", {"dense_dtype": "fp16"}, "ok"), ("t4_nodecl", {}, "VOID")):
        a = run_cell(cell(f"s_{tag}", "studio", dtype = "fp16", **opts), fr / "par", parity = True)
        b = run_cell(cell(f"c_{tag}", "blineui", dtype = "fp16", **opts), fr / "par", parity = True)
        res = P.check_pair(a, b, card)
        if res["verdict"] != want:
            failures.append(f"T4 dense fp16 ({tag}): want {want}, got {res['verdict']} {res['reasons']}")
    # 2. a timed baseline-UI request with no execution facts is flagged
    nf = run_cell(cell("c_nofacts", "blineui", no_exec_facts = True), fr / "timed")
    probs = P.cache_problems(nf)
    if not any("execution facts missing" in x for x in probs):
        failures.append(f"timed baseline-UI record without execution facts not flagged: {probs}")
    # 3. the report groups by the plan's comparison id: a simulated-budget run never pairs with a full-card run
    grp = fr / "groups"
    for cmp_id in ("fam_l4", "fam_l4_b12"):
        for st, dl in (("studio", 0.004), ("blineui", 0.012)):
            run_cell(cell(f"{st[0]}_{cmp_id}", st, delay = dl, arm = {"stack": st, "comparison": cmp_id}), grp)
    cards = Rp.build(grp, use_lpips = False)["cards"]
    if sorted(c.get("comparison") for c in cards) != ["fam_l4", "fam_l4_b12"]:
        failures.append(f"report mixes comparisons in one group: {[(c['family'], c.get('comparison')) for c in cards]}")
    # an fp16-native card (SDXL-Turbo): the fp16 run is the stack's own reference, and an int8 run of the same
    # family scores against it instead of reporting a missing bf16 reference
    f16 = fr / "fp16ref"
    run_cell(cell("s_f16", "studio", variant = "fp16"), f16)
    run_cell(cell("s_i8f", "studio", variant = "int8"), f16)
    qrep = Rp.build(f16, use_lpips = False)
    qs = {(c["variant"]): c["stacks"].get("studio", {}).get("quality_note") for c in qrep["cards"]}
    if qs.get("fp16") != "dense reference" or any("missing reference" in x for x in qrep["could_not_test"]):
        failures.append(f"fp16 dense reference not used ({qs}, {[x for x in qrep['could_not_test'] if 'reference' in x][:2]})")
    # 4. the matrix gate's timeout (gate.matrix) voids the pair
    s_ok, o_ok = {"target": {"vm_id": "v"}, "gpu": {}, "telemetry": {}}, {"target": {"vm_id": "v"}, "gpu": {},
                                                                         "telemetry": {}, "tag": "o",
                                                                         "gate": {"gate": "ok",
                                                                                  "matrix": {"gate": "timeout"}}}
    if not any("matrix GPU gate" in x for x in Rp.pair_problems(s_ok, o_ok, {"verdict": "ok"})):
        failures.append("report ignores a matrix-level GPU gate timeout (gate.matrix)")
    # power-capped card (L4 FLUX.3 round): different SM clocks at equal power are the workloads' own; at unequal
    # power (a throttled / contended device) the 3% rule still voids the pair
    # the rule needs the SAME enforced power cap on both runs as well as the same draw; every other case still voids
    def tel(mhz, w, cap = 72.0, lo = None, hi = None, thr = None):
        t = {"sm_mhz_mean": mhz, "power_w_mean": w, "throttle_reasons": thr}
        if cap is not None:
            t.update(power_limit_w = cap, power_limit_w_min = cap if lo is None else lo,
                     power_limit_w_max = cap if hi is None else hi)
        return {"target": {"vm_id": "v"}, "gpu": {"name": "NVIDIA L4"}, "tag": f"t{mhz}", "telemetry": t}
    exc: list = []
    capped = Rp.pair_problems(tel(1222, 70.7), tel(1297, 67.9), {"verdict": "ok"}, exc)
    negs = {"unequal draw": Rp.pair_problems(tel(1222, 70.7), tel(1297, 50.0), {"verdict": "ok"}),
            "different cap": Rp.pair_problems(tel(1222, 70.7, cap = 72.0), tel(1297, 67.9, cap = 60.0), {"verdict": "ok"}),
            "cap not recorded": Rp.pair_problems(tel(1222, 70.7, cap = None), tel(1297, 67.9), {"verdict": "ok"}),
            "cap changed mid-run": Rp.pair_problems(tel(1222, 70.7, lo = 60.0, hi = 72.0), tel(1297, 67.9),
                                                    {"verdict": "ok"})}
    if any("SM clocks" in x for x in capped) or len(exc) != 1 or exc[0]["power_cap_w"] != [72.0, 72.0] or \
            exc[0]["power_w"] != [70.7, 67.9] or exc[0]["sm_mhz"] != [1222, 1297]:
        failures.append(f"clock rule: equal-cap equal-draw pair voided or its excuse not recorded ({capped}, {exc})")
    for name, got in negs.items():
        if not any("SM clocks" in x for x in got):
            failures.append(f"clock rule negative control passed ({name}): {got}")
    # below cap (the LTX-2.5 A100 round: 160-220 W of a 400 W cap, neither device throttled): a clock gap is the
    # stack's own duty cycle and the pair counts, labelled; any limiting throttle reason, an unread reason list or a
    # draw at 90% of the cap or more still voids it
    exc2: list = []
    kept = Rp.pair_problems(tel(1262, 182.9, cap = 400.0, thr = []), tel(1331, 217.6, cap = 400.0, thr = ["sync_boost"]),
                            {"verdict": "ok"}, exc2)
    if kept or len(exc2) != 1 or exc2[0].get("kind") != "below cap":
        failures.append(f"below-cap rule: an unthrottled pair under 90% of the cap was voided ({kept}, {exc2})")
    for name, a, b in (("hw_thermal fired", tel(1262, 182.9, cap = 400.0, thr = ["hw_thermal"]),
                        tel(1331, 217.6, cap = 400.0, thr = [])),
                       ("sw_power_cap fired", tel(1262, 182.9, cap = 400.0, thr = []),
                        tel(1331, 217.6, cap = 400.0, thr = ["sw_power_cap"])),
                       ("hw_slowdown fired", tel(1262, 182.9, cap = 400.0, thr = ["hw_slowdown"]),
                        tel(1331, 217.6, cap = 400.0, thr = [])),
                       ("reasons not recorded", tel(1262, 182.9, cap = 400.0, thr = None),
                        tel(1331, 217.6, cap = 400.0, thr = [])),
                       ("draw at 90% of the cap", tel(1262, 182.9, cap = 400.0, thr = []),
                        tel(1331, 365.0, cap = 400.0, thr = [])),
                       ("cap not recorded", tel(1262, 182.9, cap = None, thr = []),
                        tel(1331, 217.6, cap = 400.0, thr = []))):
        if not any("SM clocks" in x for x in Rp.pair_problems(a, b, {"verdict": "ok"})):
            failures.append(f"below-cap negative control passed ({name})")
    if Rp.pair_problems(tel(1222, 70.7, cap = None), tel(1240, 50.0, cap = None), {"verdict": "ok"}):
        failures.append("clock rule: clocks within 3% voided without a power cap (the cap is only needed past 3%)")
    # 5. score: unpaired / dropped renders reported, seeds checked; the report does not average over the rest
    qd = fr / "quality"
    ref = run_cell(cell("s_qref", "studio", n = 3), qd)
    i8 = run_cell(cell("s_qi8", "studio", "int8", n = 3), qd)
    i8["renders"][0]["seed"] = int(i8["renders"][0]["seed"]) + 1
    C.write_record(qd / "s_qi8", i8)
    qv = Sc.quality_vs_reference(qd / "s_qi8", i8, qd / "s_qref", ref, Sc.Metrics(use_lpips = False))
    if qv.get("n_paired") != 2 or qv.get("n_expected") != 3 or not any("seed" in d["reason"] for d in qv.get("dropped") or []):
        failures.append(f"score: a seed mismatch must be dropped and reported: {qv}")
    rep = Rp.build(qd, use_lpips = False)
    st = rep["cards"][0]["stacks"]["studio"] if rep["cards"] else {}
    if st.get("psnr") is not None or not any("2/3 renders paired" in x for x in rep["could_not_test"]):
        failures.append(f"report averaged quality over partly paired renders: psnr={st.get('psnr')}")
    # 6. the newest parity result wins; borrowing only within a target class
    old = {"group": {"family": "f", "variant": "bf16", "target": "colab:L4"}, "verdict": "ok", "created": 1.0}
    new = {**old, "verdict": "VOID", "created": 2.0}
    if (Rp.parity_for([new, old], "f", "bf16", "colab:L4") or {}).get("verdict") != "VOID" or \
            (Rp.parity_for([old, new], "f", "bf16", "colab:L4") or {}).get("verdict") != "VOID":
        failures.append("report did not pick the newest parity result")
    b200 = {"group": {"family": "f", "variant": "bf16", "target": "local:B200"}, "verdict": "ok", "created": 3.0}
    if Rp.parity_for([b200], "f", "bf16", "amd:gfx1151-linux") is not None or \
            Rp.parity_for([b200], "f", "bf16", "colab:L4") is not None or \
            (Rp.parity_for([b200], "f", "bf16", "colab:G4") or {}).get("from_target") != "local:B200":
        failures.append("parity borrowing crosses target classes (B200 -> AMD / L4) or misses a same-class one (G4)")
    # 7. an accepted sampler difference (card sampler_differs, timing only): timing pair ok, quality pair strict
    trap = {"id": "sampler", "check": "sampler_differs", "accepted_difference": True, "settings": ["sampler"],
            "purposes": ["timing"], "note": "equal evaluations"}
    a = run_cell(cell("s_samp", "studio", sampler = "euler"), fr / "par", parity = True)
    b = run_cell(cell("c_samp", "blineui", sampler = "res_multistep"), fr / "par", parity = True)
    rt, rq = P.check_pair(a, b, {"traps": [trap]}), P.check_pair(a, b, {"traps": [trap]}, quality = True)
    if rt["verdict"] != "ok" or not rt["accepted_differences"] or rq["verdict"] != "VOID":
        failures.append(f"accepted sampler difference: timing {rt['verdict']} {rt['reasons']}, quality {rq['verdict']}")
    if P.check_pair(a, b)["verdict"] != "VOID":
        failures.append("a sampler difference without the card trap must stay VOID")
    # 8. Studio's sampler from the generation record; "default" -> the resident scheduler class
    from backends import studio_inproc as SI

    FlowMatchEulerDiscreteScheduler = type("FlowMatchEulerDiscreteScheduler", (), {"config": {}})
    try:
        got = [SI.studio_sampler({"sampler": None, "schedule_type": None}, FlowMatchEulerDiscreteScheduler()),
               SI.studio_sampler({"sampler": None}, FlowMatchEulerDiscreteScheduler(), "res_multistep"),
               SI.studio_sampler({"sampler": "dpmpp_2m", "schedule_type": "karras"}, None)]
        if [(g["sampler"], g["scheduler"]) for g in got] != [("euler", "simple"), ("res_multistep", "simple"),
                                                              ("dpmpp_2m", "karras")]:
            failures.append(f"studio_sampler mapping wrong: {got}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"studio_sampler: {type(exc).__name__}: {exc}")
    # 8b. a scheduler that resolves its own sigma grid (MOSS-Image: sgm_uniform) reports that grid, not the record's
    MOSSImageScheduler = type("MOSSImageScheduler", (), {"config": {}, "resolved_sigma_schedule": lambda self: "sgm_uniform"})
    try:
        g = SI.studio_sampler({"sampler": None, "schedule_type": "simple"}, MOSSImageScheduler())
        if (g["sampler"], g["scheduler"]) != ("euler", "sgm_uniform"):
            failures.append(f"MOSS-Image scheduler reported as {g} (it runs sgm_uniform: the card's accepted "
                            "scheduler difference then covers the sigma grid; reported as simple the pair is VOID)")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"studio_sampler MOSS: {type(exc).__name__}: {exc}")
    # 8c. LTX-2.5 distilled: Studio states its ancestral sampler on the pipe; the hook's base class must not win
    try:
        LTX = type("LTX25EulerAncestralScheduler", (), {"config": {}})
        pipe = type("Pipe", (), {})()
        pipe.scheduler, pipe._unsloth_ltx25_sampler = LTX(), "euler_ancestral"
        eng = type("Eng", (), {})()
        eng._state = type("St", (), {})()
        eng._state.pipe = pipe
        g = SI.studio_sampler({"sampler": None}, SI.resident_scheduler(eng), SI.family_sampler(eng))
        g2 = SI.studio_sampler({"sampler": None}, LTX())
        if g["sampler"] != "euler_ancestral" or g2["sampler"] != "euler_ancestral":
            failures.append(f"LTX-2.5 sampler reported as {g['sampler']} / {g2['sampler']} (Studio runs euler_ancestral)")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"LTX-2.5 sampler: {type(exc).__name__}: {exc}")
    # 8d. a card's sigma_rounding trap accepts a published list's rounding (LTX-2.5 stage 2 0.4219 vs 0.421875)
    try:
        import models as MD  # noqa: PLC0415

        ltx = MD.load_card("ltx-2.5")

        def prec(stack, s2, sampler):
            return {"verdict": "ok", "arm": {"stack": stack},
                    "parity": {"resolved": {"steps": 8, "cfg": 1.0, "sampler": sampler, "scheduler": None,
                                            "width": 1280, "height": 704, "frames": 121},
                               "sigma_schedules": [[1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0],
                                                   [0.85, 0.725, s2, 0.0]]}}
        r = P.check_pair(prec("studio", 0.421875, "euler_ancestral"), prec("blineui", 0.4219, "euler_ancestral"), ltx)
        far = P.check_pair(prec("studio", 0.421875, "euler_ancestral"), prec("blineui", 0.43, "euler_ancestral"), ltx)
        sig = (r.get("checks") or {}).get("sigmas") or {}
        if sig.get("status") != "ok" or (far.get("checks") or {}).get("sigmas", {}).get("status") != "mismatch" \
                or not any(x.get("component") == "sigmas" for x in r.get("accepted_differences") or []):
            failures.append(f"LTX-2.5 stage-2 rounding: {sig} / far {far.get('checks', {}).get('sigmas')}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"LTX-2.5 sigma rounding: {type(exc).__name__}: {exc}")
    # 9. a server backend's compile time is never this driver's dynamo 0.0
    import run_cell as R

    stub = {}
    if "torch" not in sys.modules:
        tu = types.ModuleType("torch._dynamo.utils")
        tu.compilation_time_metrics = {}
        stub = {"torch": types.ModuleType("torch"), "torch._dynamo": types.ModuleType("torch._dynamo"),
                "torch._dynamo.utils": tu}
        sys.modules.update(stub)
    try:
        srv = types.SimpleNamespace(in_process = False)
        try:
            got = R._compile_s(srv)
        except TypeError:  # the pre-fix signature took no backend: it read the driver's dynamo regardless
            got = R._compile_s()
        if got != (None, None):
            failures.append(f"server backend compile_s from the driver's dynamo: {got}")
    finally:
        for k in stub:
            sys.modules.pop(k, None)


def panel_checks(root: Path, failures: list) -> None:
    """Negative controls for the 19-voter panel's must-fix clusters (review876_tally.txt #N); each fails on 0c98da44."""
    import io
    import tarfile
    import types

    import parity as P
    import report as Rp
    import schema

    pc = root / "panel"
    pc.mkdir(parents = True, exist_ok = True)

    def guard(name, fn):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - a crash on the old tree is that control failing
            failures.append(f"{name}: {type(exc).__name__}: {str(exc)[:300]}")

    # #2: a builder never deletes a shared Hugging Face cache blob (drop_bf16 behind a link into HF_HOME)
    def c2():
        hf = pc / "hf_home"
        blob = hf / "hub" / "models--x--y" / "blobs" / "abc"
        blob.parent.mkdir(parents = True, exist_ok = True)
        blob.write_bytes(b"shared weights")
        out = pc / "build_out"
        out.mkdir(parents = True, exist_ok = True)
        link = out / "q21_dit_bf16.safetensors"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(blob)
        r = subprocess.run([sys.executable, str(HERE / "builders" / "img_build_q5.py"), "--group", "q21", "--roles",
                            "drop_bf16", "--out", str(out)], capture_output = True, text = True,
                           env = {**os.environ, "HF_HOME": str(hf)})
        if not blob.exists():
            failures.append(f"#2 builder deleted a shared HF cache blob (rc {r.returncode})")
    guard("#2", c2)

    # #3: an artifact member never lands outside the extraction dir (existing symlink, drive letter, "..")
    def c3():
        from targets import common as TC

        run = pc / "art_run"
        outside = pc / "outside"
        outside.mkdir(parents = True, exist_ok = True)
        dest = run / "unpacked" / "artifact"
        dest.mkdir(parents = True, exist_ok = True)
        if not (dest / "cell").exists():
            (dest / "cell").symlink_to(outside, target_is_directory = True)
        buf = io.BytesIO()
        with tarfile.open(fileobj = buf, mode = "w:gz") as tf:
            for name in ("cell/record.json", "C:/Users/x/record.json", "../escape.json"):
                ti = tarfile.TarInfo(name)
                ti.size = 2
                tf.addfile(ti, io.BytesIO(b"{}"))
        (run / "artifact.tgz").write_bytes(buf.getvalue())
        TC.unpack_artifacts(run)
        if (outside / "record.json").exists() or (run / "unpacked" / "escape.json").exists() or \
                (dest / "C:").exists():
            failures.append("#3 artifact extraction wrote outside its directory")
    guard("#3", c3)

    # the artifact as Colab returns it: the base64 block split over many stream outputs of the executed notebook
    # (the JSON keys between them are base64-alphabet words), a progress line in the middle, and a broken copy
    # beside it that must not stop the good one from unpacking
    def c_art():
        import base64 as b64
        from targets import common as TC

        run = pc / "art_nb"
        run.mkdir(parents = True, exist_ok = True)
        buf = io.BytesIO()
        with tarfile.open(fileobj = buf, mode = "w:gz") as tf:
            ti = tarfile.TarInfo("cellx/record.json")
            body = json.dumps({"tag": "cellx"}).encode()
            ti.size = len(body)
            tf.addfile(ti, io.BytesIO(body))
        enc = b64.b64encode(buf.getvalue()).decode()
        chunks = [enc[k:k + 40] + "\n" for k in range(0, len(enc), 40)]
        outs = [{"output_type": "stream", "name": "stdout", "text": ["ARTIFACT_B64_BEGIN\n"]}]
        for k, ch in enumerate(chunks):
            outs.append({"output_type": "stream", "name": "stdout", "text": [ch]})
            if k == 1:
                outs.append({"output_type": "stream", "name": "stderr", "text": ["12:00:00 progress 3/5 steps\n"]})
        outs.append({"output_type": "stream", "name": "stdout", "text": ["ARTIFACT_B64_END\n"]})
        (run / "a.executed.ipynb").write_text(json.dumps({"cells": [{"cell_type": "code", "outputs": outs}]}))
        (run / "b.log").write_text("ARTIFACT_B64_BEGIN\nH4sIAAAAAAAAA\nARTIFACT_B64_END\n")
        TC.unpack_artifacts(run)
        if not (run / "unpacked" / "a.executed" / "cellx" / "record.json").exists():
            failures.append("artifact split over notebook stream outputs (with a progress line) was not unpacked")
    guard("artifact-nb", c_art)

    # #26 / #62: a tester-supplied name never writes outside --out
    def c26():
        import import_tester as IT

        res = pc / "tester_results"
        res.mkdir(parents = True, exist_ok = True)
        (res / "evil.json").write_text(json.dumps({"name": "../escaped_by_name", "stack": "studio", "outcome": "x",
                                                   "wl": {}}))
        out = pc / "tester_out"
        with open(os.devnull, "w") as dn:
            import contextlib

            with contextlib.redirect_stdout(dn):
                IT.main([str(res), "--out", str(out)])
        if (pc / "escaped_by_name").exists():
            failures.append("#26/#62 a tester-supplied name wrote outside --out")
    guard("#26", c26)

    # #14 / #19 / #27: the generated cleanup step kills nothing when the work root is unset
    def c14():
        import importlib.util as iu

        spec = iu.spec_from_file_location("gw_panel", HERE / "amd" / "gen_workflow.py")
        GW = iu.module_from_spec(spec)
        spec.loader.exec_module(GW)
        text = GW.JOB
        i = text.index("Stop anything this job started")
        block = text[text.index("run: |", i) + 6:text.index("- uses: actions/upload-artifact", i)]
        script = textwrap.dedent(block.replace("{{", "{").replace("}}", "}")).replace('kill -$sig "$pid"',
                                                                                     'echo WOULD_KILL "$pid"')
        script = script.replace("sleep 5", "true")
        r = subprocess.run(["bash", "-c", script], capture_output = True, text = True,
                           env = {k: v for k, v in os.environ.items() if k != "AMD_CI_WORK"})
        if "WOULD_KILL" in r.stdout:
            failures.append("#14 Linux cleanup with AMD_CI_WORK unset selects processes to kill")
        if shutil.which("pwsh"):
            ps = GW.STOP_PS.split("run: |", 1)[1]
            ps = textwrap.dedent(ps).replace("Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue",
                                             "Write-Output WOULD_STOP")
            ps = ps.replace("Get-CimInstance Win32_Process",
                            "@([pscustomobject]@{CommandLine='python unrelated.py'; ProcessId=987654; Name='p'})")
            r = subprocess.run(["pwsh", "-NoProfile", "-Command", ps], capture_output = True, text = True,
                               env = {k: v for k, v in os.environ.items() if k != "AMD_CI_WORK"})
            if "WOULD_STOP" in r.stdout:
                failures.append("#14 Windows cleanup with AMD_CI_WORK unset selects an unrelated process")
    guard("#14", c14)

    # #6: an ok CPU record is not VOID for lacking a GPU-only metric
    def c6():
        rec = run_cell(cell("s_cpu", "studio", target = {"name": "cpu", "vm_id": "cpu-1"}), pc / "cpu", fake_gpu = None)
        if rec["verdict"] != "ok":
            failures.append(f"#6 a CPU render is {rec['verdict']}: {rec.get('reason')}")
    guard("#6", c6)

    # #16 / #43: a flattened plan spec (positional, as the AMD probe runs it) with a parity pair whose probe never
    # wrote a record: its timed cell must not run
    def c16():
        tcell = cell("cmp1__s_bf16__k1p0", "studio", arm = {"stack": "studio", "comparison": "cmp1",
                                                            "format": "bf16", "purpose": "timing"})
        spec = {"name": "flat", "defaults": {}, "cells": [tcell],
                "comparisons": [{"id": "cmp1", "family": "fakefam",
                                 "parity_pairs": [{"format": "bf16", "a": "cmp1__s__parity", "b": "cmp1__c__parity",
                                                   "quality": False, "waive": []}]}]}
        sp = pc / "flat_spec.json"
        sp.write_text(json.dumps(spec))
        out = pc / "flat_out"
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "DBENCH_FAKE_GPU": json.dumps(FAKE_GPU)}
        subprocess.run([sys.executable, str(HERE / "matrix.py"), str(sp), "--out", str(out), "--no-gate"],
                       capture_output = True, text = True, env = env)
        rec = C.read_record(out / tcell["tag"]) or {}
        if rec.get("verdict") != "NOT_RUN":
            failures.append(f"#16/#43 a timed cell ran with its parity probes missing ({rec.get('verdict')})")
    guard("#16", c16)

    # #17 / #45: an untimed trial and a different Studio arm never enter a comparison's medians / A/A band
    def c17():
        d = pc / "pool"
        for blk in (1, 2):
            run_cell(cell(f"s_def_{blk}", "studio", delay = 0.004, block = blk,
                          arm = {"stack": "studio", "label": "s_bf16", "comparison": "cp"}), d)
            run_cell(cell(f"s_max_{blk}", "studio", delay = 0.0005, block = blk,
                          arm = {"stack": "studio", "label": "s_bf16_max", "comparison": "cp"}), d)
            run_cell(cell(f"c_{blk}", "blineui", delay = 0.012, block = blk,
                          arm = {"stack": "blineui", "label": "c_bf16", "comparison": "cp"}), d)
        run_cell(cell("trial__vm1", "studio", delay = 0.05, arm = {"stack": "studio", "label": "s_bf16",
                                                                   "comparison": "cp", "purpose": "trial"}), d)
        pa = run_cell(cell("s_pp", "studio", arm = {"stack": "studio", "comparison": "cp"}), d / "_parity", parity = True)
        pb = run_cell(cell("c_pp", "blineui", arm = {"stack": "blineui", "comparison": "cp"}), d / "_parity",
                      parity = True)
        write_parity(pa, pb, d / "_parity" / "bf16")
        card = Rp.build(d, use_lpips = False)["cards"][0]
        tags = {t for c in card["comparisons"] for t in c["studio_tags"]}
        mixed = [c for c in card["comparisons"] if {"s_def_1", "s_max_1"} <= set(c["studio_tags"])]
        n = sum(st["n_total"] for st in card["stacks"].values())
        if not tags or "trial__vm1" in tags or n != 6 or mixed:
            failures.append(f"#17/#45 report pooled a trial or two Studio arms: records {n} (want 6), "
                            f"{[c['studio_tags'] for c in card['comparisons']]}")
    guard("#17", c17)

    # #20 / #44: the card's per-row count is compared with denoiser_items (batched CFG: 25 calls, 50 rows)
    def c20():
        a = run_cell(cell("s_cfg", "studio", cfg = 7.0), pc / "par", parity = True)
        b = run_cell(cell("c_cfg", "blineui", cfg = 7.0), pc / "par", parity = True)
        res = P.check_pair(a, b, {"expected_passes": "steps * (2 if cfg > 1 else 1)"})
        if res["checks"]["passes"]["status"] != "ok":
            failures.append(f"#20/#44 batched CFG rows rejected: {res['checks']['passes']['detail']}")
        bad = P.check_pair(a, b, {"expected_passes": "steps * 3"})
        if bad["checks"]["passes"]["status"] != "mismatch":
            failures.append("#20/#44 control: a wrong card count must still void")
    guard("#20", c20)

    # #39: one cached sampler stage of a two-stage graph fails the cache gate
    def c39():
        from backends import base as BB
        from backends.blineui import BlineUIBackend

        be = BlineUIBackend.__new__(BlineUIBackend)
        BB.Backend.__init__(be, cell("c_cache2", "blineui"), pc)
        be.graph = {"s1": {"class_type": "SamplerCustomAdvanced"}, "s2": {"class_type": "SamplerCustomAdvanced"}}
        be.ws_error = None
        facts = be._apply_events([(1.0, "execution_cached", {"nodes": ["s1"]}), (2.0, "executing", {"node": "s2"})])
        if not facts.get("sampler_cached"):
            failures.append(f"#39 a partly cached sampler passed: {facts}")
    guard("#39", c39)

    # #46 / #66: every sigma stage is compared; a null sigma is missing evidence, not a crash
    def c46():
        base = {"verdict": "ok", "arm": {"stack": "studio"}, "parity": {"resolved": {"steps": 2}}}
        mk = lambda st, sch: {**base, "arm": {"stack": st}, "parity": {**base["parity"], "sigma_schedules": sch,  # noqa: E731
                                                                       "sigmas": sch[-1]}}
        res = P.check_pair(mk("studio", [[1.0, 0.5, 0.0], [0.8, 0.0]]), mk("blineui", [[1.0, 0.4, 0.0], [0.8, 0.0]]))
        if res["checks"]["sigmas"]["status"] != "mismatch":
            failures.append(f"#46 a different first stage passed: {res['checks']['sigmas']}")
        res = P.check_pair(mk("studio", [[1.0, None, 0.0]]), mk("blineui", [[1.0, 0.5, 0.0]]))
        if res["checks"]["sigmas"]["status"] != "missing":
            failures.append(f"#66 a null sigma: {res['checks']['sigmas']}")
    guard("#46/#66", c46)

    # a shift one stack resolves dynamically (no fixed value to report: Studio's FLUX.3 klein) is held to the dumped
    # sigma schedules, which the shift only parameterizes; any other one-sided or differing shift still voids
    def cshift():
        sig = [1.0, 0.9, 0.5, 0.0]
        mk = lambda st, shift, s: {"verdict": "ok", "arm": {"stack": st}, "parity": {  # noqa: E731
            "resolved": {"steps": 3, "cfg": 1.0, "sampler": "euler", "scheduler": "simple", "shift": shift},
            "sigmas": s}}
        res = P.check_pair(mk("studio", None, sig), mk("blineui", 1.93586, list(sig)))
        if res["checks"]["settings"]["status"] != "ok":
            failures.append(f"shift: an unreported dynamic shift with equal sigmas voided: {res['checks']['settings']}")
        res = P.check_pair(mk("studio", None, sig), mk("blineui", 1.93586, [1.0, 0.8, 0.5, 0.0]))
        if res["checks"]["settings"]["status"] != "mismatch":
            failures.append(f"shift control: unreported shift with different sigmas passed: {res['checks']['settings']}")
        res = P.check_pair(mk("studio", 3.0, sig), mk("blineui", 1.93586, list(sig)))
        if res["checks"]["settings"]["status"] != "mismatch":
            failures.append(f"shift control: two reported shifts that differ passed: {res['checks']['settings']}")
        a, b = mk("studio", None, sig), mk("blineui", None, list(sig))
        b["parity"]["resolved"]["scheduler"] = None  # ManualSigmas: explicit sigmas, no scheduler name
        if P.check_pair(a, b)["checks"]["settings"]["status"] != "ok":
            failures.append("scheduler: explicit sigmas on one side with equal schedules voided")
        b["parity"]["sigmas"] = [1.0, 0.8, 0.5, 0.0]
        if P.check_pair(a, b)["checks"]["settings"]["status"] != "mismatch":
            failures.append("scheduler control: a one-sided scheduler with different sigmas passed")
    guard("shift-from-sigmas", cshift)

    # Studio over HTTP: the client sees no scheduler class, so the sampler / schedule come from the class the parity
    # hook saw set the sigmas in the server; a sampler the stack stated, or evidence that is not the hook's, wins
    def chooks():
        import run_cell as R

        ev = {"source": "hooks", "sigma_source": "FlowMatchEulerDiscreteScheduler"}
        res = R._sampler_from_hooks({"steps": 4, "sampler": None, "scheduler": None}, ev)
        if (res.get("sampler"), res.get("scheduler")) != ("euler", "simple"):
            failures.append(f"HTTP sampler not taken from the server's scheduler class: {res}")
        res = R._sampler_from_hooks({"sampler": "res_multistep", "scheduler": None}, ev)
        if res.get("sampler") != "res_multistep":
            failures.append(f"a stated sampler was overwritten by the hook's class: {res}")
        res = R._sampler_from_hooks({"sampler": None, "scheduler": None}, {**ev, "source": "backend"})
        if res.get("sampler") is not None:
            failures.append(f"non-hook evidence filled the sampler: {res}")
    guard("http-sampler-from-hooks", chooks)

    # Studio over HTTP: the image route rewrites the prompt with an LLM by default (FLUX.3 klein, MiniMax-H3-Image);
    # the baseline arm runs with the enhancer off, so every image request says enhance_prompt=false unless asked
    def cenhance():
        from backends.studio_http import generate_fields

        cell = {"width": 1024, "height": 1024, "guidance": 1.0}
        img = generate_fields(cell, {}, 6, 7, "image")
        asked = generate_fields(cell, {"generate": {"enhance_prompt": True}}, 6, 7, "image")
        vid = generate_fields(cell, {}, 6, 7, "video")
        if img.get("enhance_prompt") is not False or asked.get("enhance_prompt") is not True or "enhance_prompt" in vid:
            failures.append(f"HTTP enhance_prompt default wrong: {img} / {asked} / {vid}")
    guard("http-enhance-off", cenhance)

    # no NVML in the driver venv (a tester's own Studio venv has no nvidia-ml-py): the SMI fallback still reads the
    # SM clock, or the reporter's 3% clock rule voids every pair on an NVIDIA card
    def csmiclk():
        import subprocess as SP

        import telemetry as T

        orig_smi, orig_vendor = C.smi, C.gpu_vendor
        try:
            C.gpu_vendor = lambda: "nvidia"
            T._SMI_FIELDS.clear()
            C.smi = lambda args, timeout = 20: SP.CompletedProcess(args, 0, "1065, 89, 293.40, 300.00, 0x0000000000000024\n", "")
            thr = T.smi_clocks("0")
            T._SMI_FIELDS.clear()
            # a driver that rejects the reasons field: an error line first, then the query without it
            calls = []

            def smi_old(args, timeout = 20):
                calls.append(args)
                bad = any("clocks_event_reasons" in a for a in args)
                return SP.CompletedProcess(args, 0, "Field \"clocks_event_reasons.active\" is not a valid field\n"
                                           if bad else "1065, 89, 293.40, 300.00\n", "")
            C.smi = smi_old
            got = T.smi_clocks("0")
            C.smi = lambda args, timeout = 20: SP.CompletedProcess(args, 0, "1065, 89, [N/A], [N/A]\n", "")
            na = T.smi_clocks("0")
        finally:
            C.smi, C.gpu_vendor = orig_smi, orig_vendor
        if thr != (1065.0, 89.0, 293.4, 300.0, 0x24) or T.throttle_names(0x24) != ["sw_power_cap", "sw_thermal"] \
                or len(calls) != 2:
            failures.append(f"SMI throttle reasons wrong: {thr} {T.throttle_names(0x24)} ({len(calls)} queries)")
        T._SMI_FIELDS.clear()
        # the enforced power cap rides with the clock: the equal-power clock rule needs it on both arms
        if got != (1065.0, 89.0, 293.4, 300.0, None) or na != (1065.0, 89.0, None, None, None):
            failures.append(f"SMI clock fallback wrong: {got} / {na}")
        # the cooldown gate reads the temperature the same way, or it is "unavailable" and the pair is refused
        orig_handle = T.handle
        try:
            C.gpu_vendor = lambda: "nvidia"
            C.smi = lambda args, timeout = 20: SP.CompletedProcess(args, 0, "1065, 54, 80.10\n", "")
            T.handle = lambda device: None
            gate = T.cooldown("0", 57, timeout_s = 1, poll_s = 0.1, log = lambda *a: None)
        finally:
            C.smi, C.gpu_vendor, T.handle = orig_smi, orig_vendor, orig_handle
        if gate.get("gate") != "ok" or gate.get("temp_c") != 54:
            failures.append(f"cooldown without NVML: {gate}")
    guard("smi-clocks", csmiclk)

    # Wan2.2-TI2V-5B: Studio applies the baseline's shift 8 to the resident UniPC at load and its video result says
    # flow_shift None; the reader takes the resident scheduler's shift, and diffusers' UniPC flow grid is labelled as
    # its own schedule (it is not the baseline's "simple": the dumps differ by 0.159 relative)
    def cwanshift():
        import setup_studio as SS
        from backends import studio_inproc as SI

        seen = {}
        real_launch = SS.launch
        SS.launch = lambda **kw: seen.update(kw) or "srv"
        try:
            opts = {"server_env": {"A": "1"}, "studio_hf_token": "env"}
            SS.server_from_env_or_launch(opts, secret_env = {"HF_TOKEN": "hf_selftest_dummy"})  # secret-scrub: allow
        finally:
            SS.launch = real_launch
        if (seen.get("env") or {}) != {"A": "1", "HF_TOKEN": "hf_selftest_dummy"} or "HF_TOKEN" in opts["server_env"]:
            failures.append(f"studio token: the server did not get the ambient token, or it leaked into opts: {seen}")

        class UniPCMultistepScheduler:  # noqa: N801 - the diffusers class name is the lookup key
            config = {"use_flow_sigmas": True, "flow_shift": 8.0, "prediction_type": "flow_prediction"}

        class FlowMatchEulerDiscreteScheduler:  # noqa: N801 - FLUX.3 klein on the Nov 19 L4: static 6.93 in config
            config = {"shift": 6.93, "use_dynamic_shifting": False}

        cell = {"steps": 20, "guidance": 5.0, "width": 1280, "height": 704, "frames": 121, "options": {}}
        got = SI.studio_resolved({"resolved": {"steps": 20}}, cell, 20,
                                 {"flow_shift": None, "resident_shift": SI.resident_shift(UniPCMultistepScheduler())})
        names = SI.scheduler_names(UniPCMultistepScheduler())
        if got.get("shift") != 8.0 or names[:2] != ("uni_pc", "flow_linspace"):
            failures.append(f"Wan shift / UniPC grid not read from the resident scheduler: {got.get('shift')} {names}")
        if SI.resident_shift(FlowMatchEulerDiscreteScheduler()) is not None:
            # its config shift is another parameterisation than the baseline's flux shift (1.936): reading it voided
            # an equal FLUX.3 pair (sigmas agree) on the Nov 19 L4 round
            failures.append("a FlowMatch scheduler's config shift was reported as the run's shift")
        req = SI.studio_resolved({}, {**cell, "options": {"generate": {"flow_shift": 5.0}}}, 20,
                                 {"resident_shift": 8.0})
        if req.get("shift") != 5.0:
            failures.append(f"a requested shift lost to the resident one: {req.get('shift')}")
    guard("wan-shift", cwanshift)

    # MiniMax-H3 (A100 round, Nov 19): Studio's H3 scheduler builds its grid in h3_simple_sigmas and never reaches
    # the stock set_timesteps the hook wraps, so the probe dumped no sigmas; and the card leaves Studio's audio VAE
    # dtype unknown, which the gate read as missing. The hook now emits that grid; the loaded VAEs' dtypes fill a
    # card component left null
    def ch3():
        import types

        import torch

        import parity as P
        from backends import studio_inproc as SI
        from shim import dbench_hooks as H

        got = []
        orig = H._emit
        H._emit = got.append
        try:
            mod = types.ModuleType("core.inference.video_minimax_h3_sampling")
            mod.h3_simple_sigmas = lambda shift, steps: torch.tensor([1.0, 0.5, 0.0])
            H._patch_h3_sampling(mod)
            mod.h3_simple_sigmas(12.0, 2)
        finally:
            H._emit = orig
        saved = os.environ.get("DBENCH_PARITY_DUMP")
        os.environ["DBENCH_PARITY_DUMP"] = "1"
        try:
            targets = H._targets()
        finally:
            if saved is None:
                os.environ.pop("DBENCH_PARITY_DUMP", None)
            else:
                os.environ["DBENCH_PARITY_DUMP"] = saved
        if not got or got[0].get("sigmas") != [1.0, 0.5, 0.0] or got[0].get("stack") != "studio" or \
                "core.inference.video_minimax_h3_sampling" not in targets:
            failures.append(f"H3 sigma grid not emitted by the hook: {got}")
        pipe = types.SimpleNamespace(vae = torch.nn.Linear(2, 2).half(), audio_vae = torch.nn.Linear(2, 2))
        md = SI.module_dtypes(pipe)
        if md.get("audio_vae", {}).get("weights") != "fp32" or md.get("vae", {}).get("weights") != "fp16":
            failures.append(f"loaded VAE dtypes not read: {md}")
        card = {"formats": {"x": {"studio": {"precision": {"audio_vae": {"weights": None, "compute": None},
                                                           "vae": {"weights": "fp16", "compute": "fp16"}}}}}}
        rec = {"arm": {"stack": "studio"}, "cell": {"variant": "x"},
               "parity": {"precision": {"audio_vae": md["audio_vae"], "vae": {"weights": "bf16", "compute": "bf16"}}}}
        side, src = P.side_precision(rec, card)
        if side["audio_vae"]["weights"] != "fp32" or side["vae"]["weights"] != "fp16" or "backend report" not in src:
            failures.append(f"a card-unknown component did not take the backend's strong report: {side} {src}")
        weak = {**rec, "parity": {"precision": {"audio_vae": "fp32"}}}
        if P.side_precision(weak, card)[0]["audio_vae"]["weights"] is not None:
            failures.append("a weak (bare token) report filled a card-unknown component")
    guard("h3-evidence", ch3)

    # MiniMax-H3-Image (3090 recheck, Nov 20): Studio's MiniMaxH3ImageScheduler lives in
    # core.inference.diffusion_minimax_h3_image, which the diffusers.schedulers hook never reached, so the probe had
    # no sigma dump and no sampler / scheduler in process or over HTTP. The hook now wraps that module's scheduler and
    # the class name resolves to euler / simple (in process from the pipeline, over HTTP from the dumped class)
    def ch3i():
        import types

        import torch

        import run_cell as R
        from backends import studio_inproc as SI
        from shim import dbench_hooks as H

        name = "core.inference.diffusion_minimax_h3_image"
        saved = os.environ.get("DBENCH_PARITY_DUMP")
        os.environ["DBENCH_PARITY_DUMP"] = "1"
        try:
            fn = H._targets().get(name)
        finally:
            if saved is None:
                os.environ.pop("DBENCH_PARITY_DUMP", None)
            else:
                os.environ["DBENCH_PARITY_DUMP"] = saved
        if fn is None:
            failures.append(f"no parity hook targets {name}")
            return
        mod = types.ModuleType(name)

        class MiniMaxH3ImageScheduler:
            def set_timesteps(self, num_inference_steps = None, device = None, sigmas = None):
                self.sigmas = torch.tensor([1.0, 0.75, 0.25, 0.0])

        MiniMaxH3ImageScheduler.__module__ = name
        mod.MiniMaxH3ImageScheduler = MiniMaxH3ImageScheduler
        got = []
        orig = H._emit
        H._emit = got.append
        try:
            fn(mod)
            mod.MiniMaxH3ImageScheduler().set_timesteps(3)
        finally:
            H._emit = orig
        ev = {**H.summarize(got), "source": "hooks"}
        if ev.get("sigmas") != [1.0, 0.75, 0.25, 0.0] or ev.get("sigma_source") != "MiniMaxH3ImageScheduler":
            failures.append(f"H3-Image sigma grid not emitted by the hook: {got}")
        res = R._sampler_from_hooks({"steps": 3, "sampler": None, "scheduler": None}, ev)
        if (res.get("sampler"), res.get("scheduler")) != ("euler", "simple"):
            failures.append(f"H3-Image sampler / scheduler unresolved over HTTP: {res}")
        inproc = SI.studio_sampler({"sampler": None, "schedule_type": None}, MiniMaxH3ImageScheduler())
        if (inproc.get("sampler"), inproc.get("scheduler")) != ("euler", "simple"):
            failures.append(f"H3-Image sampler / scheduler unresolved in process: {inproc}")
    guard("h3-image-sigmas", ch3i)

    # a mirror-rule VOID carries the card's own account of what would unblock the pair (MiniMax-H3's NVFP4 AWQ
    # encoder: published only by the baseline UI's org, a quantised derivative no official file verifies)
    def cunblock():
        import mirror as M
        import models as MC

        card = MC.load_card("minimax-h3")
        te = card["formats"]["int8"]["bline"]["files"]["te"]
        rec = {"arm": {"stack": "blineui"}, "settings": {"files": {"applied": {"te": "x/" + te}}}}
        probs = M.record_problems(rec, card, "int8")
        if not probs or "unblocks when:" not in probs[0] or "int8_teint8" not in probs[0]:
            failures.append(f"mirror VOID does not say what unblocks it: {probs}")
    guard("mirror-unblock", cunblock)

    # mirror rule at run time: a mirror copy is used only after every tensor equals the official checkpoint's (key
    # map for renames / fused tensors, optional cast); a changed, extra or unmapped tensor fails it; a baseline record
    # that ran a file without an official source and without a recorded verification is VOID at the parity gate
    def cmirror():
        import tempfile

        import torch
        from safetensors.torch import save_file

        import mirror as M
        import parity as P

        d = Path(tempfile.mkdtemp(dir = os.environ.get("TMPDIR")))
        q, k, v, w = (torch.randn(4, 3, dtype = torch.bfloat16) for _ in range(4))
        f32 = torch.randn(3, dtype = torch.float32)
        save_file({"l.0.q": q, "l.0.k": k, "l.0.v": v, "l.0.w": w, "n": f32.to(torch.bfloat16)}, str(d / "off1.st"))
        save_file({"extra.unused": torch.zeros(2)}, str(d / "off2.st"))
        km = {"l.{i}.qkv": {"cat": ["l.{i}.q", "l.{i}.k", "l.{i}.v"], "dim": 0}, "x.{i}.w": "l.{i}.w"}
        offs = [d / "off1.st", d / "off2.st"]
        save_file({"l.0.qkv": torch.cat([q, k, v]), "x.0.w": w, "n": f32.to(torch.bfloat16)}, str(d / "good.st"))
        bad_w = w.clone()
        bad_w[0, 0] += 1
        save_file({"l.0.qkv": torch.cat([q, k, v]), "x.0.w": bad_w}, str(d / "changed.st"))
        save_file({"l.0.qkv": torch.cat([q, k, v]), "x.0.w": w, "mirror.only": torch.ones(1)}, str(d / "extra.st"))
        save_file({"l.0.qkv": torch.cat([q, v, k]), "x.0.w": w}, str(d / "order.st"))
        good = M.verify_tensors(d / "good.st", offs, km)
        if not good["verified"] or good["compared"] != 3 or good["n_official_unused"] != 1:
            failures.append(f"mirror: an exact repackage (rename + fused qkv) was not verified: {good}")
        for name in ("changed", "extra", "order"):
            if M.verify_tensors(d / f"{name}.st", offs, km)["verified"]:
                failures.append(f"mirror negative control passed: {name} tensor")
        save_file({"l.0.w": w, "n": f32}, str(d / "f32.st"))
        save_file({"l.0.w": w, "n": f32.to(torch.bfloat16)}, str(d / "off_bf16.st"))
        if M.verify_tensors(d / "f32.st", [d / "off_bf16.st"])["verified"]:
            failures.append("mirror: a dtype change passed without cast")
        # cast compares the official tensor cast to the mirror's dtype: bf16 -> f32 of a rounded value != f32 value
        if M.verify_tensors(d / "f32.st", [d / "off_bf16.st"], cast = True)["verified"]:
            failures.append("mirror: cast hid a precision loss (official bf16 vs mirror f32 values)")
        entry = {"repo": "mir/x", "file": "m.st", "sha256": "a" * 64, "mirror": True,
                 "official": {"repo": "off/x", "files": ["o.st"]}, "verify": {"method": "tensors", "key_map": km}}
        try:
            M.verify_entry(entry, d / "changed.st", offs)
            failures.append("mirror: verify_entry let a changed tensor through")
        except RuntimeError:
            pass
        ok = M.verify_entry(entry, d / "good.st", offs)
        card = {"formats": {"bf16": {"bline": {"sources": {"dit.st": {"source": None, "reason": "mirror only"}}}}}}
        rec = {"arm": {"stack": "blineui"}, "cell": {"variant": "bf16"},
               "settings": {"files": {"applied": {"dit": "dit.st", "vae": "vae.st"}}}}
        if not M.record_problems(rec, card, "bf16"):
            failures.append("mirror: a baseline record that ran an unsourced file unverified was not flagged")
        if M.record_problems({**rec, "staged_files": {"dit.st": ok}}, card, "bf16") or \
                "verified by tensors: 3/3 tensors equal" not in " ".join(M.staged_lines({"staged_files": {"dit.st": ok}})):
            failures.append(f"mirror: a verified staged file was flagged or not described: {ok}")
        a = {"tag": "s", "verdict": "ok", "arm": {"stack": "studio"}, "cell": {"variant": "bf16"}, "parity": {}}
        res = P.check_pair(a, {**rec, "tag": "c", "verdict": "ok", "parity": {}}, card)
        if "mirror_blineui" not in res["checks"] or res["checks"]["mirror_blineui"]["status"] != "mismatch":
            failures.append(f"parity gate passed an unverified mirror file: {res['checks'].get('mirror_blineui')}")
    guard("mirror", cmirror)

    # #15: a keyword-only denoiser input keeps its batch rows; a nested denoiser is not a second evaluation
    def c15():
        dump = pc / "hooks.jsonl"
        dump.unlink(missing_ok = True)
        code = textwrap.dedent(f"""
            import sys, torch
            sys.path.insert(0, {str(HERE / 'shim')!r})
            import dbench_hooks as H
            H._patch_torch_module_hook(torch.nn.modules.module)
            class ModelMixin(torch.nn.Module):
                pass
            class InnerTransformer2DModel(ModelMixin):
                def forward(self, hidden_states):
                    return hidden_states
            class OuterUNet2DConditionModel(ModelMixin):
                def __init__(self):
                    super().__init__()
                    self.inner = InnerTransformer2DModel()
                def forward(self, sample=None):
                    return self.inner(sample)
            OuterUNet2DConditionModel()(sample=torch.zeros(2, 4))
        """)
        subprocess.run([sys.executable, "-c", code], capture_output = True, text = True,
                       env = {**os.environ, "DBENCH_PARITY_DUMP": str(dump)})
        sys.path.insert(0, str(HERE / "shim"))
        import dbench_hooks as H

        ev = H.summarize(H.read_events(dump))
        if ev.get("denoiser_calls") != 1 or ev.get("denoiser_items") != 2:
            failures.append(f"#15 keyword input / nested denoiser miscounted: calls {ev.get('denoiser_calls')} "
                            f"items {ev.get('denoiser_items')}")
    guard("#15", c15)

    # the extnames module the hooks load by path is importable by name: torch.compile imports the module of every
    # function it traces, and an unregistered one made the Studio parity probes run eager
    def cext():
        code = ("import sys, importlib; sys.path.insert(0, sys.argv[1]); import dbench_hooks as H; H._ext('x'); "
                "importlib.import_module('dbench_extnames'); print('OK')")
        r = subprocess.run([sys.executable, "-c", code, str(HERE / "shim")], capture_output = True, text = True)
        if "OK" not in r.stdout:
            failures.append(f"dbench_extnames not importable after the hooks load it: {r.stderr[-300:]}")
    guard("#ext", cext)

    # the sigmas hook keeps set_timesteps' signature: diffusers' retrieve_timesteps reads it before passing custom
    # sigmas, and refuses a scheduler whose signature lacks them (FLUX.3 klein parity probe, Studio 96bf6de124d)
    def csig():
        import inspect
        import types

        sys.path.insert(0, str(HERE / "shim"))
        import dbench_hooks as H

        mod = types.ModuleType("diffusers.schedulers.scheduling_dbench_selftest")

        class FakeScheduler:
            def set_timesteps(self, num_inference_steps = None, device = None, sigmas = None, mu = None):
                self.sigmas = sigmas

        FakeScheduler.__module__ = mod.__name__
        mod.FakeScheduler = FakeScheduler
        H._patch_scheduler_module(mod)
        params = inspect.signature(FakeScheduler.set_timesteps).parameters
        if not getattr(FakeScheduler.set_timesteps, "_dbench", False) or "sigmas" not in params:
            failures.append(f"sigmas hook hid set_timesteps' signature: {list(params)}")
    guard("sigmas-signature", csig)

    # #65: settings the backend did not read back (source "cell") are missing, not equal
    def c65():
        a = {"verdict": "ok", "arm": {"stack": "studio"}, "parity": {"resolved": {"steps": 4, "source": "studio"}}}
        b = {"verdict": "ok", "arm": {"stack": "sdcpp"},
             "parity": {"resolved": {"steps": 4, "source": "cell (not read back from the stack)"}}}
        if P.check_pair(a, b)["checks"]["settings"]["status"] != "missing":
            failures.append("#65 cell-sourced settings were compared as read back")
    guard("#65", c65)

    # #67: missing precision evidence on one side is never an accepted difference
    def c67():
        q = {"transformer": {"weights": "int8_convrot", "compute": "int8"},
             "text_encoder": {"weights": "bf16", "compute": "bf16"}}
        card = {"formats": {"int8": {"studio": {"precision": q}, "bline": {}}},
                "traps": [{"id": "te", "check": "precision_equal", "accepted_difference": True,
                           "components": ["text_encoder"], "formats": ["int8"], "note": "x"}]}
        a = {"verdict": "ok", "arm": {"stack": "studio"}, "cell": {"variant": "int8"},
             "parity": {"precision": {"transformer": "int8", "text_encoder": "bf16"}}}
        b = {"verdict": "ok", "arm": {"stack": "blineui"}, "cell": {"variant": "int8"},
             "parity": {"precision": {"transformer": "int8"}}}
        row, acc, _ = P.check_precision(a, b, card)
        if any(x["component"] == "text_encoder" for x in acc) or row["status"] == "ok":
            failures.append(f"#67 one-sided missing evidence accepted: {row} {acc}")
    guard("#67", c67)

    # #75: a gate that could not run is "unavailable", never "ok"
    def c75():
        import run_cell as R
        import telemetry as T

        saved = T.cooldown
        T.cooldown = lambda *a, **k: {"gate": "unavailable"}
        try:
            g = R._gates({"options": {"cool_to_c": 60, "foreign_wait": False}}, None, lambda m: None)
        finally:
            T.cooldown = saved
        if g.get("gate") != "unavailable":
            failures.append(f"#75 an unavailable gate summarised as {g.get('gate')}")
    guard("#75", c75)

    # #90 negative control: a busy device (util over the idle threshold, no foreign process listed: the 2026-11-24
    # Colab T4 klein cells started at 57-58 %) must not pass the remote idle gate, and report.py must drop its pairs
    def c90():
        import report as RP
        import telemetry as T

        saved = os.environ.get("DBENCH_FAKE_GPU")
        try:
            os.environ["DBENCH_FAKE_GPU"] = json.dumps({"used_mib": 447, "procs": {}, "util": 57})
            busy = T.foreign_idle_wait("0", set(), hold_s = 0, timeout_s = 0.05, poll_s = 0.01, log = lambda m: None)
            os.environ["DBENCH_FAKE_GPU"] = json.dumps({"used_mib": 447, "procs": {}, "util": 0})
            idle = T.foreign_idle_wait("0", set(), hold_s = 0, timeout_s = 5, poll_s = 0.01, log = lambda m: None)
        finally:
            if saved is None:
                os.environ.pop("DBENCH_FAKE_GPU", None)
            else:
                os.environ["DBENCH_FAKE_GPU"] = saved
        if busy.get("gate") != "timeout" or busy.get("reason") != "busy":
            failures.append(f"#90 a 57 % busy device passed the idle gate: {busy}")
        if idle.get("gate") != "ok":
            failures.append(f"#90 an idle device failed the idle gate: {idle}")
        rec = {"tag": "s1", "gate": {"gate": "timeout", "foreign": busy}, "target": {"vm_id": "v"}}
        probs = RP.pair_problems(rec, {"tag": "c1", "gate": {"gate": "ok"}, "target": {"vm_id": "v"}},
                                 {"verdict": "ok"})
        if not any("util 57% over the 10% idle threshold" in x for x in probs):
            failures.append(f"#90 report kept a pair with a busy-gated cell, or did not say why: {probs}")
    guard("#90", c90)

    # #52: own-tree VRAM NVML cannot attribute is UNAVAILABLE (None), not 0.0
    def c52():
        import telemetry as T

        s = T.Sampler.__new__(T.Sampler)
        s.fake, s.h, s.device, s.own_vram_fallback = None, object(), "0", None
        saved = T.compute_procs
        T.compute_procs = lambda device: {999999: 512}
        try:
            got = s._own({os.getpid()})
        finally:
            T.compute_procs = saved
        if got is not None:
            failures.append(f"#52 unattributed own VRAM reported as {got}")
    guard("#52", c52)

    # #13: a direct fetch with the wrong bytes fails the card's sha256 (the VM driver and fetch_files)
    def c13():
        import huggingface_hub

        from targets import fetch_files as FF
        from backends import studio_inproc as SI
        from targets import vm_driver as VD

        rb = {"mode": "serial", "reason": "CUDA graphs"}
        if SI.status_subset({"loaded": True, "request_batching": rb}).get("request_batching") != rb:
            failures.append("studio status: status_subset drops request_batching, so run_cell never reads it")

        bad = pc / "dl" / "w.safetensors"
        bad.parent.mkdir(parents = True, exist_ok = True)
        bad.write_bytes(b"not the pinned file")
        entry = {"repo": "org/repo", "file": "w.safetensors", "sha256": "0" * 64}
        saved = huggingface_hub.hf_hub_download
        huggingface_hub.hf_hub_download = lambda *a, **k: str(bad)
        try:
            doc = {"cells": [{"tag": "t", "options": {"files": {"dit": "w.safetensors"}}}],
                   "downloads": {"w.safetensors": entry}}
            for name, fn in (("fetch_files", lambda: FF.resolve(doc, pc / "ffroot")),
                             ("vm_driver", lambda: VD.Files(pc, ["t"], {"t": doc["cells"][0]}, None,
                                                            doc["downloads"]).resolve(doc["cells"][0]))):
                try:
                    fn()
                    failures.append(f"#13 {name} accepted a download whose sha256 differs from the card")
                except RuntimeError:
                    pass
        finally:
            huggingface_hub.hf_hub_download = saved
    guard("#13", c13)

    # #47: a token inside a compressed artifact is caught by the leak scan
    def c47():
        from targets import _remote as RM

        run = pc / "leak_run"
        run.mkdir(parents = True, exist_ok = True)
        buf = io.BytesIO()
        tok = ("hf_" + "".join(chr(c) for c in range(65, 91)) + "abcdefgh").encode()
        with tarfile.open(fileobj = buf, mode = "w:gz") as tf:
            ti = tarfile.TarInfo("cell/server.log")
            ti.size = len(tok)
            tf.addfile(ti, io.BytesIO(tok))
        (run / "artifact.tgz").write_bytes(buf.getvalue())
        try:
            RM.collect(run)
            failures.append("#47 a token inside artifact.tgz passed the leak scan")
        except SystemExit:
            pass
    guard("#47", c47)

    # #10: the sampler thread stops and joins (Thread._stop not shadowed: Python 3.12 calls it in join())
    def c10():
        import telemetry as T

        s = T.Sampler(None)
        s.start()
        s.stop()
        s.join(timeout = 5)
    guard("#10", c10)
    del schema, types


def shim_checks(root: Path, failures: list) -> None:
    """The PYTHONPATH shim on fake torch / bline modules: simulated total, parity events, sitecustomize chaining."""
    import budget as B
    import extnames as X

    fake = root / "fakemods"
    # the fake server package is named as the REAL one (extnames.ext: identity here, the real spelling in a public copy)
    for rel, text in {
        "torch/__init__.py": "",
        "torch/cuda/__init__.py": "def mem_get_info(device=None):\n    return (5 * 2**30, 80 * 2**30)\n",
        "bline/__init__.py": "",
        "bline/samplers.py": textwrap.dedent("""
            class CFGGuider:
                cfg = 1.0
                def sample(self, noise, latent_image, sampler, sigmas, *a, **k):
                    return sigmas
        """),
        "bline/model_base.py": textwrap.dedent("""
            class BaseModel:
                def apply_model(self, x, t, **k):
                    return x
        """),
        "chain/sitecustomize.py": "import os\nos.environ['CHAINED_SITE'] = '1'\n",
    }.items():
        p = fake / X.ext(rel)
        p.parent.mkdir(parents = True, exist_ok = True)
        p.write_text(text)
    dump = root / "dump.jsonl"
    env = B.child_env({k: v for k, v in os.environ.items() if k != "PYTHONPATH"}, {"sim_total_gib": 1}, str(dump))
    env["PYTHONPATH"] += os.pathsep + str(fake) + os.pathsep + str(fake / "chain")
    code = textwrap.dedent("""
        import importlib, os, torch.cuda
        S = importlib.import_module(os.environ["DBENCH_TEST_PKG"] + ".samplers")
        M = importlib.import_module(os.environ["DBENCH_TEST_PKG"] + ".model_base")
        class X:
            shape = (2, 4)
        S.CFGGuider().sample([0.0], None, None, [1.0, 0.5, 0.0])
        for _ in range(3):
            M.BaseModel().apply_model(X(), 0)
        print(torch.cuda.mem_get_info()[1], os.environ.get('CHAINED_SITE'))
    """)
    env["DBENCH_TEST_PKG"] = X.ext("bline")
    r = subprocess.run([sys.executable, "-c", code], env = env, capture_output = True, text = True, cwd = str(root))
    if r.returncode != 0 or r.stdout.split() != [str(2**30), "1"]:
        failures.append(f"shim: simulated total / chained sitecustomize wrong: {r.stdout!r} {r.stderr[-800:]}")
    sys.path.insert(0, str(B.SHIM))
    import dbench_hooks as H

    ev = H.summarize(H.read_events(dump))
    if ev.get("sigmas") != [1.0, 0.5, 0.0] or ev.get("denoiser_calls") != 3 or ev.get("denoiser_items") != 6:
        failures.append(f"shim parity events wrong: {ev}")


def kill_check(failures: list) -> None:
    code = "import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); time.sleep(60)"
    proc = subprocess.Popen([sys.executable, "-c", code], start_new_session = os.name != "nt")
    time.sleep(0.5)
    try:
        import psutil

        kids = psutil.Process(proc.pid).children(recursive = True)
    except Exception:  # noqa: BLE001
        kids = []
    C.kill_tree(proc, timeout = 5)
    if proc.poll() is None or any(k.is_running() and k.status() != "zombie" for k in kids):
        failures.append("kill_tree left a process running")


def cluster_checks(root: Path, failures: list) -> None:
    """Negative controls for panel clusters #28, #29, #30, #35, #68 and #78 (review876_tally.txt); each fails on
    6d9eb747."""
    import bline_graphs as G
    import plan as P
    import score as S
    from backends.blineui import BlineUIBackend, BlineUIError

    cc = root / "clusters"
    cc.mkdir(parents = True, exist_ok = True)

    def guard(name, fn):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - a crash on the old tree is that control failing
            failures.append(f"{name}: {type(exc).__name__}: {str(exc)[:300]}")

    def backend(cell, names, info):
        b = BlineUIBackend(cell, cc)
        b.names, b.info = names, {"commit": "0" * 10}
        b.api = lambda path, payload = None, timeout = 30: info
        return b

    def spec(*names_):  # an object_info entry per class: a COMBO list for the file inputs
        return {"input": {"required": {k: [list(v)] for k, v in names_}}}

    # #28: the load-time node check validates the graph the cell renders (GGUF loader rewrite, the cell's frames)
    def c28():
        z = {"family": "z-image", "width": 1024, "height": 1024, "steps": 8, "options": {"family": "z-image"}}
        names = {"dit": "z-Q4_K_M.gguf", "te": "te.safetensors", "vae": "vae.safetensors"}
        g = G.build("z-image", G.GraphParams(prompt = "p", seed = 0, steps = 8, width = 1024, height = 1024,
                                             files = names))
        info = {n["class_type"]: {"input": {"required": {}}} for n in g.values()}
        info.update({"UNETLoader": spec(("unet_name", ["other.safetensors"])),
                     "UnetLoaderGGUF": spec(("unet_name", [names["dit"]]))})
        backend(z, names, info)._check_nodes(G.module("z-image"))  # base: "UNETLoader.unet_name ... not in BlineUI's list"
    guard("#28", c28)

    def c28b():
        ltx = {"family": "ltx-2.3", "kind": "video", "width": 1280, "height": 704, "frames": 121, "fps": 25,
               "steps": 8, "options": {"family": "ltx-2.3"}}
        b = backend(ltx, {"checkpoint": "c.safetensors", "te": "t.safetensors"}, {})
        try:
            b._check_nodes(G.module("ltx-2.3"))
            failures.append(f"#28 the ltx-2.3 node check was skipped ({getattr(b, 'check_skipped', None)})")
        except BlineUIError as exc:
            if "has no node" not in str(exc):
                failures.append(f"#28 unexpected node-check error: {exc}")
    guard("#28b", c28b)

    # #29: resolved settings are the render params first (stage-1 latent / CFGOverride are not the cell's values)
    def c29():
        ltx = {"family": "ltx-2.3", "kind": "video", "width": 1280, "height": 704, "frames": 121, "fps": 25,
               "steps": 8, "options": {"family": "ltx-2.3", "cfg": 4.0}}
        b = backend(ltx, {"checkpoint": "c.safetensors", "te": "t.safetensors"}, {})
        b._params = G.GraphParams(prompt = "p", seed = 0, steps = 8, width = 1280, height = 704, frames = 121,
                                  cfg = 4.0, files = b.names)
        b.graph = G.build("ltx-2.3", b._params)
        r = b.resolved_settings()
        want = {"width": 1280, "height": 704, "frames": 121, "steps": 8, "cfg": 4.0}
        got = {k: r.get(k) for k in want}
        if got != want:
            failures.append(f"#29 resolved settings {got} != the cell's {want}")
    guard("#29", c29)

    # #30: CFGNorm (a MODEL -> MODEL patch) gets no per-render nonce, like ModelSamplingAuraFlow
    def c30():
        g = {"n": {"class_type": "CFGNorm", "inputs": {"strength": 1.0}}, G.SAVE: {"class_type": "SaveImage", "inputs": {}}}
        G.apply_nonce(g, G.GraphParams(prompt = "p", seed = 0, steps = 1, width = 64, height = 64, files = {}, nonce = 3,
                                       nonce_nodes = "all"))
        if "_bench_nonce" in g["n"]["inputs"]:
            failures.append("#30 CFGNorm carries a per-render nonce (re-patched every render)")
    guard("#30", c30)

    cards = P.load_cards(["qwen-image-2.1"], None)
    base = {"name": "x", "revisions": {"unsloth_sha": "0" * 40, "zoo_sha": "1" * 40, "bline_ref": "v0.45.6"}, "models": ["qwen-image-2.1"],
            "repeats": 3, "n": 2, "targets": ["colab:A100-80"],
            "arms": [{"stack": "studio", "format": "int8"}, {"stack": "blineui", "format": "int8"}]}

    # #35: an arm on a stack the card cannot map (diffusers) is refused alone, not the whole comparison
    def c35():
        pl = P.build_plan({**base, "arms": base["arms"] + [{"stack": "diffusers", "format": "int8"}]}, cards)
        why = [r["reason"] for r in pl["not_run"] if r["arm"] == "d_int8"]
        if len(pl["comparisons"]) != 1 or not any("diffusers model" in w for w in why):
            failures.append(f"#35 a diffusers arm without a model dropped the comparison "
                            f"({len(pl['comparisons'])} comparisons, {why})")
    guard("#35", c35)

    # #68: a target listed twice is refused by name; arm generate merges with the card's; fp8 cells carry the
    # compute capability their kernels need (tester:<label> names no GPU)
    def c68():
        try:
            P.build_plan({**base, "targets": ["colab:A100-80", "colab:A100-80"]}, cards)
            failures.append("#68b a duplicate target was planned")
        except SystemExit as exc:
            if "listed twice" not in str(exc):
                failures.append(f"#68b duplicate target: {exc}")
        except AssertionError as exc:
            failures.append(f"#68b duplicate target fails as an internal assert: {str(exc)[:120]}")
        card = {"family": "x", "kind": "image", "defaults": {"steps": 20, "width": 512, "height": 512},
                "formats": {"bf16": {"studio": {"model": "m"}}, "fp8": {"studio": {"model": "m8"}}},
                "studio": {"gen": {"true_cfg_scale": 4.0}}}
        cell = P.card_to_cell(card, {"stack": "studio", "format": "bf16",
                                     "options": {"generate": {"steps": 9, "extra": 1}}}, 2, 1)
        if cell["options"].get("generate") != {"true_cfg_scale": 4.0, "extra": 1} or cell.get("steps") != 9:
            failures.append(f"#68d arm generate replaced the card's or kept a request field: "
                            f"{cell['options'].get('generate')} steps={cell.get('steps')}")
        cell = P.card_to_cell(card, {"stack": "studio", "format": "fp8"}, 2, 1)
        if cell.get("min_compute_cap") != "8.9":
            failures.append(f"#68e an fp8 cell carries no min_compute_cap ({cell.get('min_compute_cap')})")
    guard("#68", c68)

    # #78: Studio's max tier is a step cache for the derived s/step, and score.py never falls back to a flagged one
    def c78():
        if not C.step_cache_on({"options": {"speed_mode": "max"}}):
            failures.append("#78 speed_mode=max is not flagged as a step cache")
        d = cc / "score78"
        (d / "c1").mkdir(parents = True, exist_ok = True)
        (d / "c1" / C.RECORD).write_text(json.dumps({"tag": "c1", "verdict": "NOT_RUN", "reason": "x",
                                                     "step_s_derived": 0.5, "timing": {
                                                         "step_s_derived": 0.5,
                                                         "step_s_derived_flag": "step_cache_on:speed_mode=max"}}))
        rows = S.score_dir(d, {}, None, None, [])["rows"]
        if rows[0].get("step_s") is not None:
            failures.append(f"#78 score.py used a flagged derived s/step ({rows[0].get('step_s')})")
    guard("#78", c78)

    # #79: fetch_files pulls the plan's Studio prefetch repos into $HF_HOME/hub (vm_driver.prefetch), not only files
    def c79():
        import huggingface_hub

        from targets import fetch_files as FF

        got = []
        saved = (huggingface_hub.snapshot_download, huggingface_hub.hf_hub_download, os.environ.get("HF_HOME"))
        hub_saved = os.environ.pop("HF_HUB_CACHE", None)  # HF_HOME/hub is the cache when no HF_HUB_CACHE is set
        huggingface_hub.snapshot_download = lambda repo, **k: got.append(("snap", repo, k.get("cache_dir")))
        huggingface_hub.hf_hub_download = lambda repo, f, **k: got.append(("file", repo, k.get("cache_dir")))
        os.environ["HF_HOME"] = str(cc / "hf79")
        try:
            doc = {"cells": [], "prefetch": {"a/pipe": {"repo": "a/pipe"},
                                             "b/one:x.gguf": {"repo": "b/one", "file": "x.gguf"}}}
            FF.prefetch(doc, download = False)
            if got:
                failures.append(f"#79 a dry run prefetched {got}")
            FF.prefetch(doc)
        finally:
            huggingface_hub.snapshot_download, huggingface_hub.hf_hub_download = saved[:2]
            if saved[2] is None:
                os.environ.pop("HF_HOME", None)
            else:
                os.environ["HF_HOME"] = saved[2]
            if hub_saved is not None:
                os.environ["HF_HUB_CACHE"] = hub_saved
        hub = os.path.join(str(cc / "hf79"), "hub")
        if sorted(got) != [("file", "b/one", hub), ("snap", "a/pipe", hub)]:
            failures.append(f"#79 fetch_files prefetch fetched {got}, want both repos into {hub}")
    guard("#79", c79)

    # #80: a relative --out still gives stack servers (own cwd) an absolute parity dump and work dirs
    def c80():
        import budget as Bu
        from backends.base import Backend

        rel = os.path.relpath(str(cc / "rel80" / "_parity.jsonl"))
        env = Bu.child_env({}, None, rel)
        if not os.path.isabs(env.get("DBENCH_PARITY_DUMP", "")):
            failures.append(f"#80 child_env exported a relative parity dump ({env.get('DBENCH_PARITY_DUMP')})")
        import types

        saved = {k: os.environ.get(k) for k in ("DBENCH_PARITY_DUMP", "DBENCH_SIM_TOTAL_MIB")}
        real = sys.modules.get("dbench_hooks")
        sys.modules["dbench_hooks"] = types.SimpleNamespace(install = dict)  # the env only, no import hooks here
        try:
            os.environ.pop("DBENCH_SIM_TOTAL_MIB", None)
            Bu.install_in_process(None, rel)
            if not os.path.isabs(os.environ.get("DBENCH_PARITY_DUMP", "")):
                failures.append("#80 install_in_process set a relative parity dump")
        finally:
            if real is None:
                sys.modules.pop("dbench_hooks", None)
            else:
                sys.modules["dbench_hooks"] = real
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        b = Backend({"tag": "t", "options": {}}, Path(os.path.relpath(str(cc / "rel80"))))
        if not b.out.is_absolute():
            failures.append(f"#80 backend work root stayed relative ({b.out})")
    guard("#80", c80)

    def q21(fmt):  # the real card's baseline file sources for one format
        card = json.loads((HERE / "models" / "qwen-image-2.1.json").read_text())
        return card["formats"][fmt]["bline"]["sources"]

    # #81: the VM driver and fetch_files hand builders the baseline python / checkout / ConvRot tool explicitly
    # (builders run in the driver process, whose environment has neither); BASELINE_* names are read too
    def c81():
        import builders
        from targets import fetch_files as FF
        from targets import vm_driver as VD

        root = cc / "vm81"
        (root / "src" / "BlineUI").mkdir(parents = True, exist_ok = True)
        (root / "bline_py.txt").write_text("/vm/venvs/base/bin/python\n")
        (root / "convrot_tool.txt").write_text("/vm/src/convrot_tool/q.py\n")
        want = {"python": "/vm/venvs/base/bin/python", "bline_dir": str(root / "src" / "BlineUI"),
                "tool": "/vm/src/convrot_tool/q.py"}
        name = "qwen_image_2.1_vae_bf16.safetensors"
        downloads = {name: q21("bf16")[name]}
        cell = {"tag": "t", "options": {"files": {"vae": name}}}
        got = []
        saved = builders.build_file
        builders.build_file = lambda entry, n, out, **k: got.append(k) or Path(out) / n
        try:
            VD.Files(root, ["t"], {"t": cell}, None, downloads, build_kw = VD.builder_kw(root)).resolve(cell)
            FF.resolve({"cells": [cell], "downloads": downloads}, root / "ff", build_kw = want)
        finally:
            builders.build_file = saved
        for who, k in zip(("vm_driver", "fetch_files"), got):
            if any(k.get(x) != v for x, v in want.items()):
                failures.append(f"#81 {who} called a builder with {k}, want {want}")
        if len(got) != 2:
            failures.append(f"#81 expected 2 builder calls, got {len(got)}")
        envs = {k: os.environ.pop(k, None) for k in ("DIFFUSION_BENCH_BLINE_PYTHON", "DIFFUSION_BENCH_BASELINE_PYTHON")}
        os.environ["DIFFUSION_BENCH_BASELINE_PYTHON"] = "/b/python"
        try:
            py = builders.plan_build(downloads[name], name, cc / "pb81")["cmds"][0][0]
        finally:
            for k, v in envs.items():
                os.environ.pop(k, None)
                if v is not None:
                    os.environ[k] = v
        if py != "/b/python":
            failures.append(f"#81 builders ignored DIFFUSION_BENCH_BASELINE_PYTHON (ran {py})")
    guard("#81", c81)

    # #82: a VM whose plan needs the int8 ConvRot quantizer gets its pinned copy from setup (or is refused at prepare)
    def c82():
        import extnames
        from targets import notebook as NB

        src = q21("int8")
        cells = {"t": {"tag": "t", "options": {"files": {k: k for k in src}}}}
        sl = {"vm": {"vm_id": "v82"}, "cells": cells, "downloads": src}
        envs = {k: os.environ.pop(k, None) for k in ("DBENCH_CONVROT_REPO", "DBENCH_CONVROT_SHA", "DBENCH_CONVROT_PATH")}
        # the private pin when present; a public copy has none, so the environment route stands in for it
        pin = extnames.convrot_tool(required = False) or {"repo": "https://example.invalid/tools", "sha": "a" * 40,
                                                           "path": "q.py"}
        os.environ.update({f"DBENCH_CONVROT_{k.upper()}": v for k, v in pin.items()})
        try:
            line = NB.convrot_env(sl)
        finally:
            for k in envs:
                os.environ.pop(k, None)
        if f"CONVROT_SHA={pin['sha']}" not in line or f"CONVROT_REPO={pin['repo']}" not in line:
            failures.append(f"#82 the setup cell does not ask for the pinned quantizer ({line!r})")
        if NB.convrot_env({**sl, "downloads": {k: v for k, v in src.items() if "convrot" not in k}}):
            failures.append("#82 a slice without int8 ConvRot builds still fetches the quantizer")
        sh = (HERE / "targets" / "vm_setup.sh").read_text()
        if "convrot_tool.txt" not in sh or "CONVROT_SHA" not in sh:
            failures.append("#82 vm_setup.sh does not provision the quantizer for the driver")
        saved = extnames.private_defaults
        extnames.private_defaults = dict
        try:
            NB.convrot_env(sl)
            failures.append("#82 no quantizer pin, yet the int8 arms were prepared")
        except SystemExit as exc:
            if "DBENCH_CONVROT_REPO" not in str(exc):
                failures.append(f"#82 the refusal is not actionable: {exc}")
        finally:
            extnames.private_defaults = saved
            for k, v in envs.items():
                if v is not None:
                    os.environ[k] = v
    guard("#82", c82)

    # #83: the Metal target reads Studio's own memory from the MPS driver (vram_source "mps_driver"); a stack with no
    # Metal reading is an explicit UNAVAILABLE there, not VOID; a missing VRAM metric elsewhere still VOIDs
    def c83():
        import types

        import run_cell as RC
        import schema
        import telemetry as T
        from backends.base import Backend

        def ok_rec(target, backend):
            r = schema.new_record({"tag": "m83", "backend": backend, "options": {"target": {"name": target}}})
            r.update({"verdict": "ok", "requests": [{"kind": "new", "total_s": 1.0}]})
            r["timing"]["new_s_median"] = 1.0
            return r

        def none_sampler(hits = 0):
            s = T.Sampler.__new__(T.Sampler)
            s.source, s.fallback_hits = "none", hits
            return s

        vram = lambda r: [x for x in schema.validate(r) if "VRAM metric" in x]  # noqa: E731
        mac = ok_rec("mac:macos-15", "blineui")
        RC.vram_source(mac, none_sampler(), None)
        if vram(mac) or mac["memory"]["vram_source"] != "unavailable":
            failures.append(f"#83 a Metal baseline record with no device memory is not UNAVAILABLE: {vram(mac)}")
        nv = ok_rec("colab:L4", "blineui")
        RC.vram_source(nv, none_sampler(), None)
        if not vram(nv):
            failures.append("#83 an NVIDIA ok record without a VRAM metric was accepted")
        nv["memory"].update({"vram_source": "unavailable", "vram_unavailable_reason": "claimed"})
        if not vram(nv):
            failures.append("#83 an UNAVAILABLE claim waived the VRAM metric on an NVIDIA target")
        fake = types.SimpleNamespace(
            cuda = types.SimpleNamespace(is_available = lambda: False),
            backends = types.SimpleNamespace(mps = types.SimpleNamespace(is_available = lambda: True)),
            mps = types.SimpleNamespace(driver_allocated_memory = lambda: 3 * 2**30, synchronize = lambda: None))
        real = sys.modules.get("torch")
        sys.modules["torch"] = fake
        try:
            b = Backend({"tag": "s", "options": {}}, cc / "m83")
            b.in_process = True
            s = none_sampler()
            s.fake, s.h, s.device, s.own_vram_fallback = None, None, None, b.own_vram_mib
            own = s._own(set())
        finally:
            if real is None:
                sys.modules.pop("torch", None)
            else:
                sys.modules["torch"] = real
        st = ok_rec("mac:macos-15", "studio")
        st["memory"]["peak_vram_own_gib"] = None if own is None else round(own / 1024, 3)
        RC.vram_source(st, s, b)
        if own != 3072 or st["memory"]["vram_source"] != "mps_driver" or vram(st):
            failures.append(f"#83 Studio on MPS: own {own} MiB, source {st['memory']['vram_source']}, {vram(st)}")
    guard("#83", c83)

    # #84: one run unpacked from two copies (artifact.tgz + the base64 block in a log / notebook) is one repeat:
    # the collector and report.py dedup on run_id, so duplicates never widen aa_n or narrow the A/A band
    def c84():
        import base64
        import io
        import shutil
        import tarfile

        import report as Rp
        from targets import common as TC

        d = cc / "dup84"
        shutil.rmtree(d, ignore_errors = True)
        a = run_cell(cell("s_pd", "studio"), d / "_parity", parity = True)
        b = run_cell(cell("c_pd", "blineui"), d / "_parity", parity = True)
        write_parity(a, b, d / "_parity" / "bf16")
        run_cell(cell("s_d", "studio"), d)
        run_cell(cell("c_d", "blineui", delay = 0.012), d)
        before = Rp.build(d, use_lpips = False)["cards"][0]["comparisons"][0]["aa_n"]
        for tag in ("s_d", "c_d"):  # the same records again, as a second unpack of the same payload
            shutil.copytree(d / tag, d / "unpacked" / "log_copy" / tag)
        rep = Rp.build(d, use_lpips = False)
        after = rep["cards"][0]["comparisons"][0]["aa_n"]
        if after != before:
            failures.append(f"#84 duplicated payloads changed aa_n {before} -> {after}")
        if not any("duplicate record copies" in x for x in rep["could_not_test"]):
            failures.append("#84 report.py does not warn about dropped duplicate records")
        # the collector (private side only: it restores a public copy's names): one tarball, found as artifact.tgz
        # and inside a log -> one record per run
        import extnames

        if extnames.is_public():
            return
        buf = io.BytesIO()
        with tarfile.open(fileobj = buf, mode = "w:gz") as tf:
            tf.add(str(d / "s_d" / C.RECORD), arcname = "s_d/record.json")
            tf.add(str(d / "c_d" / C.RECORD), arcname = "c_d/record.json")
        run = cc / "dup84_run"
        shutil.rmtree(run, ignore_errors = True)
        run.mkdir(parents = True)
        (run / "artifact.tgz").write_bytes(buf.getvalue())
        (run / "driver.log").write_text(f"x\n{TC.MARK_BEGIN}\n{base64.b64encode(buf.getvalue()).decode()}\n"
                                        f"{TC.MARK_END}\n")
        recs = TC.collect_records(run)
        if sorted(r.get("tag") for r in recs) != ["c_d", "s_d"]:
            failures.append(f"#84 the collector returned {len(recs)} records for 2 runs: "
                            f"{sorted(r.get('tag') for r in recs)}")
    guard("#84", c84)


def nov21_checks(root: Path, failures: list) -> None:
    """Controls for the 2026-11-21 decisions on scripts#876's open questions (each fails on the tree before them)."""
    import parity as P
    import plan as PL

    def guard(name, fn):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - a crash on the old tree is that control failing
            failures.append(f"{name}: {type(exc).__name__}: {str(exc)[:300]}")

    sig = [1.0, 0.75, 0.4, 0.0]

    def mk(stack, sampler, scheduler, sigmas, items):
        return {"verdict": "ok", "tag": stack[0], "arm": {"stack": stack}, "parity": {
            "resolved": {"steps": 3, "cfg": 1.0, "sampler": sampler, "scheduler": scheduler, "width": 64,
                         "height": 64, "source": "x"},
            "sigmas": sigmas, "denoiser_items": items, "denoiser_calls": items}}

    # (1) an unstated Studio sampler / scheduler is covered by equal sigmas AND equal evaluation rows; a stated
    # mismatch, a sigma mismatch, a pass mismatch, or a silent baseline still void
    def c1():
        res = P.check_pair(mk("studio", None, None, sig, 3), mk("blineui", "euler", "simple", list(sig), 3))
        st = res["checks"]["settings"]
        if st["status"] != "ok" or "covered" not in st["detail"]:
            failures.append(f"open q1: unstated Studio sampler with equal sigmas + passes voided: {st}")
        bad = P.check_pair(mk("studio", None, None, sig, 2), mk("blineui", "euler", "simple", list(sig), 3))
        if bad["checks"]["settings"]["status"] != "mismatch":
            failures.append(f"open q1 control: unstated sampler with unequal passes passed: {bad['checks']['settings']}")
        bad = P.check_pair(mk("studio", None, None, sig, 3), mk("blineui", "euler", "simple", [1.0, 0.7, 0.4, 0.0], 3))
        if bad["checks"]["settings"]["status"] != "mismatch":
            failures.append("open q1 control: unstated sampler with different sigmas passed")
        bad = P.check_pair(mk("studio", "dpmpp_2m", "simple", sig, 3), mk("blineui", "euler", "simple", list(sig), 3))
        if bad["checks"]["settings"]["status"] != "mismatch":
            failures.append("open q1 control: a stated, different Studio sampler passed")
        bad = P.check_pair(mk("studio", "euler", "simple", sig, 3), mk("blineui", None, "simple", list(sig), 3))
        if bad["checks"]["settings"]["status"] != "mismatch":
            failures.append("open q1 control: an unstated baseline sampler was covered (only Studio's silence is)")
        from backends.studio_inproc import scheduler_names
        if scheduler_names("FlowMatchEulerDiscreteScheduler", {"FlowMatchEulerDiscreteScheduler": ["x", "y"]})[:2] \
                != ("x", "y"):
            failures.append("open q1: the card's studio.scheduler_map does not win over the generic table")
    guard("open q1 sampler names", c1)

    # (8) the planner's per-run overhead comes from the card's measured est_load_s, per GPU and stack
    def c8():
        card = {"family": "f", "kind": "image", "formats": {"int8": {"est_s_per_render": {"L4": 10.0},
                "est_load_s": {"L4": {"studio": 30.0, "blineui": 90.0}}}}}
        cell = {"variant": "int8", "warmup": 1, "n": 2, "short_n": 0, "options": {"arm": {"stack": "studio"}}}
        if PL.est_cell_min(card, "colab:L4", cell) != round((30.0 + 3 * 10.0) / 60, 2):
            failures.append(f"open q8: card est_load_s not used: {PL.est_cell_min(card, 'colab:L4', cell)}")
        cell["options"]["arm"]["stack"] = "blineui"
        if PL.load_s_estimate(card, "int8", "colab:A100-40", "blineui")[0] != 90.0:
            failures.append("open q8: another GPU's measured load not used when the target has none")
        if PL.load_s_estimate({"kind": "video", "formats": {}}, "x", "colab:L4", "studio")[0] != 240.0:
            failures.append("open q8: the default for an unmeasured card changed")
    guard("open q8 load time", c8)

    # a request "frames" override runs a short clip on every arm of its own comparison id
    def cframes():
        cards = PL.load_cards(["wan2.2-5b"], None)
        req = {"name": "x", "revisions": {"unsloth_sha": "a" * 40, "bline_ref": "v0"},
               "models": [{"family": "wan2.2-5b", "frames": 41}],
               "arms": [{"stack": "studio", "format": "fp16"}, {"stack": "blineui", "format": "fp16"}],
               "targets": ["colab:A100-40"], "repeats": 3, "n": 1}
        plan = PL.build_plan(req, cards)
        cells = [c for c in plan["cells"] if c.get("family") == "wan2.2-5b"]
        if not cells or any(c.get("frames") != 41 for c in cells) or \
                not all("_f41" in (c["options"]["arm"]["comparison"]) for c in cells):
            failures.append(f"frames override not applied to every arm: {[(c.get('tag'), c.get('frames')) for c in cells]}")
    guard("frames override", cframes)

    # a T4 Studio load reads the dense transformer: its prefetch keeps the weights other GPUs skip
    def cdense():
        import models as M
        card = M.load_card("flux.3-klein")
        l4 = PL.studio_prefetch(card, "int8", "colab:L4")
        t4 = PL.studio_prefetch(card, "int8", "kaggle:T4x2")
        snap = lambda pf: [e for e in pf.values() if e.get("file") is None]  # noqa: E731
        if not snap(l4) or not all(e.get("ignore_patterns") for e in snap(l4)):
            failures.append(f"dense_on: the L4 snapshot lost its ignore patterns: {l4}")
        if not snap(t4) or any(e.get("ignore_patterns") for e in snap(t4)) or set(l4) == set(t4):
            failures.append(f"dense_on: the T4 snapshot still skips the dense transformer: {t4}")
    guard("dense_on T4 prefetch", cdense)

    # card_timings: timed records only (no trial / probe / budget run), overhead = load + first-render excess
    def ctimings():
        import card_timings as CT
        d = root / "nov21_timings"

        def rec(tag, purpose, load, first, steady, budget=None):
            r = {"verdict": "ok", "run_id": tag, "tag": tag, "timing": {"load_s": load, "first_render_s": first,
                                                                         "steady_s_median": steady},
                 "cell": {"card": "qwen-image-2.1", "options": {"target": {"name": "colab:L4",
                                                                           "simulated_budget_gib": budget}}},
                 "arm": {"stack": "studio", "format": "int8", "purpose": purpose}}
            (d / tag).mkdir(parents = True, exist_ok = True)
            (d / tag / "record.json").write_text(json.dumps(r))
        rec("a", "timing", 60.0, 30.0, 10.0)
        rec("b", "timing", 80.0, 10.0, 10.0)
        rec("trial__x", "trial", 999.0, 1.0, 1.0)
        rec("p", "parity", 999.0, 1.0, 1.0)
        rec("bud", "timing", 999.0, 1.0, 1.0, budget = 8)
        g = CT.gather([d])
        vals = sorted(v for v, _ in g.get(("qwen-image-2.1", "int8", "L4", "studio", "fresh"), {}).values())
        if vals != [80.0, 80.0]:
            failures.append(f"card_timings: expected two timed runs at 80 s overhead, got {vals} ({list(g)})")
    guard("card_timings", ctimings)

    # a precision difference the card accepts on some GPUs only (Studio's dense T4 text encoder) passes there and
    # still voids on a bf16 card, where it means Studio's hosted encoder was missing
    def cgpu():
        import models as M
        card = M.load_card("flux.3-klein")

        def rec(stack, tname, te):
            return {"verdict": "ok", "tag": stack, "arm": {"stack": stack, "format": "int8"},
                    "cell": {"card": "flux.3-klein", "variant": "int8", "options": {"target": {"name": tname}}},
                    "parity": {"precision": {"text_encoder": {"weights": te, "compute": te},
                                             "transformer": {"weights": "int8_convrot" if stack == "blineui" else "int8",
                                                             "compute": "int8"}}}}
        for tname, want in (("colab:T4", None), ("colab:L4", "mismatch")):
            a = rec("studio", tname, "float16")
            b = rec("blineui", tname, "int8_convrot")
            row, acc, obs = P.check_precision(a, b, card)
            bad = [r for r in (row, obs) if r and r.get("status") == "mismatch"]
            if want is None and (bad or not any(x["id"] == "t4_dense_text_encoder" for x in acc)):
                failures.append(f"precision_on T4: Studio's dense T4 encoder voided or not reported: {row} {obs}")
            if want == "mismatch" and not bad:
                failures.append(f"precision_on control: a dense Studio encoder on L4 passed: {row} {obs} {acc}")
    guard("gpu-scoped precision", cgpu)


def nov22_checks(root: Path, failures: list) -> None:
    """Controls for the three AMD CI toolkit bugs of Nov 22 (each fails on the tree before the fix): the parity
    results the runner writes never reached report.py (the Linux artifact dropped them), a clip length set on one arm
    never reached the baseline graph (121 vs 21 frames), and Windows had no device-memory reader."""
    import re
    import types

    import parity as P
    import plan as PL
    import report as R
    import run_cell as RC
    import schema
    import telemetry as T

    def guard(name, fn):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - a crash on the old tree is that control failing
            failures.append(f"{name}: {type(exc).__name__}: {str(exc)[:300]}")

    # ---- 1. the runner's parity results reach report.py through the AMD Linux artifact, before any timing
    sys.path.insert(0, str(HERE / "amd"))
    import gen_workflow as GW

    lin = GW.render_linux({"branch": "amd-ci-selftest", "jobs": [{"id": "m1_cells", "spec": "plan.json"}]},
                          "0" * 40, "v0.0.0")
    upload = lin[lin.index("actions/upload-artifact"):]
    upload = upload[upload.index("path: |"):].split("\n")[1:]
    globs = [ln.strip() for ln in upload if ln.strip().startswith("${{ env.AMD_CI_WORK }}/")]
    old_globs = [g for g in globs if not re.search(r"parity|sigmas|spec\.json|matrix_summary", g)]

    def artifact(work: Path, dest: Path, pats: list) -> Path:
        """What actions/upload-artifact keeps of WORK under these path globs (relative to the common root)."""
        for g in pats:
            rel = g.replace("${{ env.AMD_CI_WORK }}/", "")
            for src in work.glob(rel):
                for f in ([src] if src.is_file() else [x for x in src.rglob("*") if x.is_file()]):
                    to = dest / f.relative_to(work)
                    to.parent.mkdir(parents = True, exist_ok = True)
                    shutil.copy2(f, to)
        return dest

    def amd_like(name: str, c_opts: dict) -> dict:
        """The AMD probe's way: a flattened plan spec, one matrix.py process per cell, in plan order."""
        work = root / name / "work"
        runs = work / "dbench" / "states" / "base" / "runs"
        arm = lambda st, purpose: {"stack": st, "comparison": "cmpP", "format": "bf16", "purpose": purpose,  # noqa: E731
                                   "label": f"{st[0]}_bf16", "block": 0, "order": "parity"}
        cells = [cell("cmpP__s_bf16__parity", "studio", n = 1, parity_probe = True, arm = arm("studio", "parity")),
                 cell("cmpP__c_bf16__parity", "blineui", n = 1, parity_probe = True, arm = arm("blineui", "parity"),
                      **c_opts),
                 cell("cmpP__s_bf16__k1p0", "studio", n = 1, arm = arm("studio", "timing")),
                 cell("cmpP__c_bf16__k1p1", "blineui", n = 1, arm = arm("blineui", "timing"), **c_opts)]
        spec = {"name": name, "defaults": {}, "cells": cells,
                "comparisons": [{"id": "cmpP", "family": "fakefam", "parity_pairs": [
                    {"format": "bf16", "a": cells[0]["tag"], "b": cells[1]["tag"], "quality": False, "waive": []}]}]}
        sp = root / name / "spec.json"
        sp.parent.mkdir(parents = True, exist_ok = True)
        sp.write_text(json.dumps(spec))
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "DBENCH_FAKE_GPU": json.dumps(FAKE_GPU)}
        before_timing = None
        for c in cells:
            if "__k" in c["tag"] and before_timing is None:  # the first timed cell: the gate must have run already
                before_timing = sorted(str(x.relative_to(runs)) for x in runs.rglob("parity*.json"))
            subprocess.run([sys.executable, str(HERE / "matrix.py"), str(sp), "--out", str(runs), "--only", c["tag"],
                            "--force", "--no-gate"], capture_output = True, text = True, env = env, timeout = 300)
        recs = {c["tag"]: (C.read_record(runs / c["tag"]) or {}).get("verdict") for c in cells}
        new = artifact(work, root / name / "art_new", globs)
        old = artifact(work, root / name / "art_old", old_globs)
        return {"before": before_timing, "recs": recs, "new": R.load_parity(new), "old": R.load_parity(old)}

    def c1():
        if not globs or len(old_globs) == len(globs):
            failures.append(f"nov22 #1: the Linux upload step carries no parity results: {globs}")
            return
        ok = amd_like("par_ok", {})
        got = [(r.get("pair"), r.get("verdict")) for r in ok["new"]]
        if not ok["before"] or got != [(["cmpP__s_bf16__parity", "cmpP__c_bf16__parity"], "ok")]:
            failures.append(f"nov22 #1: parity result written before timing {ok['before']}, in the artifact {got}")
        if ok["recs"].get("cmpP__s_bf16__k1p0") != "ok" or ok["recs"].get("cmpP__c_bf16__k1p1") != "ok":
            failures.append(f"nov22 #1: an ok pair's timed cells did not run: {ok['recs']}")
        if ok["old"]:  # negative control: the old upload globs lose them, which is what voided every pair
            failures.append("nov22 #1: the pre-fix upload globs kept the parity results (the control cannot fail)")
        # negative control: a pair the gate rejects (canvas downscaled on the baseline) leaves its VOID result in
        # the artifact, and its timed cells never ran
        bad = amd_like("par_void", {"downscale": 2})
        if [r.get("verdict") for r in bad["new"]] != ["VOID"] or \
                {bad["recs"].get("cmpP__s_bf16__k1p0"), bad["recs"].get("cmpP__c_bf16__k1p1")} != {"NOT_RUN"}:
            failures.append(f"nov22 #1: a VOID pair: artifact {[r.get('verdict') for r in bad['new']]}, timed "
                            f"{bad['recs']}")
    guard("nov22 #1 parity results in the artifact", c1)

    # ---- 2. the clip length / fps of the cell reach every video graph; one arm's clip length reaches every arm
    def c2_plan():
        cards = PL.load_cards(["wan2.2-5b"], None)
        req = {"name": "x", "revisions": {"unsloth_sha": "a" * 40, "bline_ref": "v0"},
               "models": [{"family": "wan2.2-5b", "formats": ["fp16"]}], "targets": ["amd:gfx1151-linux"],
               "repeats": 3, "n": 1, "negative_control": True,
               "arms": [{"stack": "studio", "format": "fp16", "options": {"generate": {"num_frames": 21}}},
                        {"stack": "blineui", "format": "fp16", "options": {"generate": {}}}]}
        plan = PL.build_plan(req, cards)
        cells = [c for c in plan["cells"] if c.get("family") == "wan2.2-5b"]
        frames = {c["tag"].rsplit("__", 2)[-2] + "__" + c["tag"].rsplit("__", 1)[-1]: c.get("frames") for c in cells}
        if not cells or set(frames.values()) != {21} or not any(c["options"]["arm"]["stack"] == "blineui"
                                                                for c in cells):
            failures.append(f"nov22 #2: an arm's num_frames 21 did not reach every arm: {frames}")
        req2 = json.loads(json.dumps(req))
        req2["arms"][1]["options"]["generate"] = {"num_frames": 41}
        plan2 = PL.build_plan(req2, cards)
        why = [x["reason"] for x in plan2["not_run"] if x.get("arm") == "comparison"]
        if plan2["comparisons"] or not any("different settings" in w for w in why):
            failures.append(f"nov22 #2: arms asking for 21 vs 41 frames were planned: {why}")
        bad = [{"options": {"arm": {"label": "s"}}, "frames": 21}, {"options": {"arm": {"label": "c"}}, "frames": 121}]
        if not PL.render_setting_mismatch(bad) or PL.render_setting_mismatch(bad[:1]):
            failures.append("nov22 #2: render_setting_mismatch misses 21 vs 121 frames")
    guard("nov22 #2 one arm's frames reach every arm", c2_plan)

    def c2_graphs():
        import bline_graphs as G
        from backends.blineui import BlineUIBackend

        lengths = {"wan2.2-5b": 21, "wan2.2-a14b": 21, "wan2.1-t2v": 21, "hunyuanvideo-1.5": 21, "ltx-2.5": 25,
                   "ltx-2.3": 25, "ltx-2.3-dev": 25, "minimax-h3": 22, "o22-h3": 22}
        video = sorted(f for f in G.FAMILIES if getattr(G.module(f), "VIDEO", False))
        if sorted(lengths) != video:
            failures.append(f"nov22 #2: video graph families changed, update the control: {video}")
        for fam in video:
            mod = G.module(fam)
            want = lengths.get(fam, 21)
            b = BlineUIBackend.__new__(BlineUIBackend)
            b.opts = {"family": fam}
            b.cell = {"width": 640, "height": 384, "frames": want, "fps": 12, "options": b.opts}
            b.names = {r: f"{r}.safetensors" for r in mod.FILES}
            if fam == "hunyuanvideo-1.5":  # its dual text encoder
                b.names["te"] = ["qwen_2.5_vl_7b.safetensors", "byt5_small_glyphxl.safetensors"]
            g = G.build(fam, b.graph_params("a prompt", 1, 4, "x", None))
            lens = {k: n["inputs"]["length"] for k, n in g.items() if isinstance(n.get("inputs", {}).get("length"), int)}
            fnum = {k: n["inputs"]["frames_number"] for k, n in g.items() if "frames_number" in n.get("inputs", {})}
            fps = {k: n["inputs"]["fps"] for k, n in g.items() if n.get("class_type") == "CreateVideo"}
            rate = {k: n["inputs"]["frame_rate"] for k, n in g.items() if "frame_rate" in n.get("inputs", {})
                    and not isinstance(n["inputs"]["frame_rate"], list)}
            if not lens or set(lens.values()) != {want} or (fnum and set(fnum.values()) != {want}):
                failures.append(f"nov22 #2: {fam} frames={want}: latent length {lens}, audio frames {fnum}")
            if (fps and set(fps.values()) != {12.0}) or (rate and {float(v) for v in rate.values()} != {12.0}):
                failures.append(f"nov22 #2: {fam} fps=12: CreateVideo {fps}, frame_rate {rate}")
            b.cell["frames"] = want + 1  # off the family's lattice: refused, never silently replaced
            try:
                G.build(fam, b.graph_params("a prompt", 1, 4, "x", None))
                failures.append(f"nov22 #2: {fam} accepted an off-lattice length {want + 1}")
            except ValueError:
                pass
    guard("nov22 #2 video graphs take the cell's frames / fps", c2_graphs)

    def c2_gate():
        def rec(stack, frames):
            return {"verdict": "ok", "tag": stack[0], "arm": {"stack": stack}, "parity": {
                "resolved": {"steps": 3, "cfg": 1.0, "sampler": "euler", "scheduler": "simple", "width": 64,
                             "height": 64, "frames": frames, "source": "x"},
                "sigmas": [1.0, 0.5, 0.0], "denoiser_items": 3, "denoiser_calls": 3}}
        res = P.check_pair(rec("studio", 21), rec("blineui", 121), None, False)
        if res["verdict"] == "ok" or "frames" not in json.dumps(res["reasons"]):
            failures.append(f"nov22 #2: the gate passed 21 vs 121 frames: {res['verdict']} {res['reasons']}")
    guard("nov22 #2 the gate rejects a frame-count mismatch", c2_gate)

    # ---- 3. a device-memory reading from any source counts and names its source; no reading stays VOID
    def ok_rec():
        r = schema.new_record({"tag": "w3", "backend": "blineui", "options": {"target": {"name": "amd:gfx1151-windows"}}})
        r.update({"verdict": "ok", "requests": [{"kind": "new", "total_s": 1.0}]})
        r["timing"]["new_s_median"] = 1.0
        return r

    def sample(readings: list) -> tuple:
        """A Sampler over a scripted gpu_query (no NVML, no fake device), stopped after the readings ran out."""
        it = iter(readings)
        saved = (C.gpu_query, T.handle, os.environ.pop("DBENCH_FAKE_GPU", None))
        C.gpu_query = lambda device = None: next(it, readings[-1])
        T.handle = lambda device: None
        try:
            s = T.Sampler("0", interval = 0.25)
            s.interval = 0.001  # the retry cadence is counted in polls, not seconds
            s.start()
            deadline = time.time() + 10
            while time.time() < deadline and len(s.samples) < 10 * len(readings) + 40:
                time.sleep(0.01)
            s.stop()
        finally:
            C.gpu_query, T.handle = saved[0], saved[1]
            if saved[2] is not None:
                os.environ["DBENCH_FAKE_GPU"] = saved[2]
        w = s.window()
        r = ok_rec()
        r["memory"]["peak_vram_device_gib"] = None if w["device_mib"] is None else round(w["device_mib"] / 1024, 3)
        RC.vram_source(r, s, None)
        return s, r, [x for x in schema.validate(r) if "VRAM metric" in x]

    def c3():
        pdh = {"used_mib": 6144, "total_mib": 131072, "util": 0, "name": "wddm", "source": "wddm_pdh"}
        s, r, prob = sample([pdh])
        if prob or r["memory"].get("vram_source") != "wddm_pdh" or r["memory"]["peak_vram_device_gib"] != 6.0:
            failures.append(f"nov22 #3: a WDDM reading: source {r['memory'].get('vram_source')}, "
                            f"peak {r['memory']['peak_vram_device_gib']}, {prob}")
        # no reader at start, torch.cuda.mem_get_info once the in-process load made a context: still measured
        late = {"used_mib": 9000, "total_mib": 131072, "util": 0, "name": "t", "source": "torch_mem_get_info"}
        s, r, prob = sample([{}] * 12 + [late])
        if prob or r["memory"].get("vram_source") != "torch_mem_get_info":
            failures.append(f"nov22 #3: a late torch reading: source {r['memory'].get('vram_source')}, {prob}")
        # negative control: nothing measures the device -> still VOID
        s, r, prob = sample([{}])
        if not prob:
            failures.append("nov22 #3: an ok Windows record with no device reading was accepted")
        # gpu_query routes Windows (no NVIDIA) to the PDH reader and tags the source
        saved = (C.on_windows, C.windows_gpu_mem, C.gpu_vendor)
        C.on_windows, C.windows_gpu_mem, C.gpu_vendor = (lambda: True), (lambda: dict(pdh)), (lambda: "none")
        try:
            q = C.gpu_query("0")
        finally:
            C.on_windows, C.windows_gpu_mem, C.gpu_vendor = saved
        if q.get("source") != "wddm_pdh" or q.get("used_mib") != 6144:
            failures.append(f"nov22 #3: gpu_query on Windows without NVIDIA: {q}")
        if C.windows_gpu_mem() != {} and os.name != "nt":
            failures.append("nov22 #3: the PDH reader answered off Windows")
        # torch fallback: never creates a device context; reads one that exists
        real = sys.modules.get("torch")
        calls = []
        fake = types.SimpleNamespace(cuda = types.SimpleNamespace(
            is_initialized = lambda: False, device_count = lambda: 1,
            mem_get_info = lambda i = 0: calls.append(i) or (2 << 30, 8 << 30)))
        sys.modules["torch"] = fake
        try:
            cold = C.torch_device_mem("0")
            fake.cuda.is_initialized = lambda: True
            warm = C.torch_device_mem("0")
        finally:
            if real is None:
                sys.modules.pop("torch", None)
            else:
                sys.modules["torch"] = real
        if cold or len(calls) != 1 or warm.get("used_mib") != 6144 or warm.get("source") != "torch_mem_get_info":
            failures.append(f"nov22 #3: torch fallback: cold {cold}, warm {warm}, mem_get_info calls {calls}")
    guard("nov22 #3 device memory sources", c3)


def returning_checks(root: Path, failures: list) -> None:
    """The returning-user arm end to end (klein base int8 on an L4: load 77.7 s on a fresh home, 27.3 s on the second
    launch, 26.9-27.6 s from the third): plan.py's returning set per arm on every stack, run_cell's warm home per arm
    (wiped at launch 1, kept to the last launch, removed after it), the page-cache probe, and report.py /
    card_timings.py rows keyed on the cache state with a negative control that pooling is refused."""
    import uuid

    import card_timings as CT
    import plan as PL
    import report as Rp
    import schema

    def guard(name, fn):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - a crash on the old tree is that control failing
            failures.append(f"{name}: {type(exc).__name__}: {str(exc)[:300]}")

    def cplan():
        cards = PL.load_cards(["flux.3-klein-base"], None)
        req = {"name": "r", "revisions": {"unsloth_sha": "a" * 40, "bline_ref": "v0"}, "returning": True,
               "page_cache": "drop", "models": [{"family": "flux.3-klein-base", "formats": ["int8"], "n": 1}],
               "arms": [{"stack": "studio", "format": "int8"}, {"stack": "blineui", "format": "int8"}],
               "targets": ["colab:L4"], "repeats": 3}
        plan = PL.build_plan(req, cards)
        cmp = plan["comparisons"][0]
        cells = {c["tag"]: c for c in plan["cells"]}
        ret = cmp.get("returning") or {}
        got = {lab: [(cells[t]["options"].get("returning_launch"), cells[t]["options"]["arm"]["purpose"],
                      cells[t]["options"].get("returning_last")) for t in tags] for lab, tags in ret.items()}
        want = [(1, "warmup", False), (2, "timing", False), (3, "timing", True)]
        if sorted(got) != ["c_int8", "s_int8"] or any(v != want for v in got.values()):
            failures.append(f"returning: plan sets {got}")
        keys = {cells[t]["options"].get("cache_key") for tags in ret.values() for t in tags}
        if len(keys) != 2 or any(t in tl for tl in cmp["runs"].values() for tags in ret.values() for t in tags):
            failures.append(f"returning: one warm home per arm {keys}, kept out of the fresh repeats {cmp['runs']}")
        probes = [c for c in plan["cells"] if c["options"].get("parity_probe")]
        if not probes or any(c["options"].get("cache") for c in probes) or \
                any(c["options"].get("page_cache") != "drop" for c in plan["cells"] if c["tag"] in cmp["order"]):
            failures.append("returning: a parity probe inherited a returning home, or page_cache did not reach a cell")
        order = [t for t in cmp["order"] if t in cells and cells[t]["options"].get("cache") == "returning"]
        if cmp["order"][-len(order):] != order:
            failures.append(f"returning: the returning launches do not follow the fresh blocks: {cmp['order']}")
        if PL.build_plan({**req, "returning": False}, cards)["comparisons"][0].get("returning"):
            failures.append("returning: cells planned without the flag")
    guard("returning plan", cplan)

    d = root / "returning"
    sfx = uuid.uuid4().hex[:8]
    pre = lambda stack: "s" if stack == "studio" else "c"  # noqa: E731 - tags independent of the stack's name

    def rcell(tag, stack, launch, delay, last = None):
        arm = {"stack": stack, "label": f"{pre(stack)}_bf16", "comparison": "cr", "format": "bf16",
               "purpose": "warmup" if launch == 1 else "timing", "order": "returning"}
        return cell(tag, stack, delay = delay, n = 2, arm = arm, cache = "returning", cache_key = f"cr_{stack}_{sfx}",
                    returning_launch = launch, returning_last = bool(last))

    def crun():
        import run_cell as RC  # noqa: F401 - run_cell(...) below goes through it

        weights = d / "w" / "dit.safetensors"
        weights.parent.mkdir(parents = True, exist_ok = True)
        with open(weights, "wb") as f:
            f.write(os.urandom(70 << 20))
            f.flush()
            os.fsync(f.fileno())
        home = C.WS / "temp" / "diffusion_bench" / "returning" / "studio" / f"cr_studio_{sfx}"
        home.mkdir(parents = True, exist_ok = True)
        (home / "stale").write_text("x")  # a previous run's home: launch 1 must start from empty
        recs = {}
        for blk in (1, 2):
            for stack, dl in (("studio", 0.004), ("blineui", 0.012)):
                tag = f"{pre(stack)}_fresh_{blk}"
                recs[tag] = run_cell(cell(tag, stack, delay = dl, block = blk, n = 2, files = {"dit": str(weights)},
                                          page_cache = "drop" if blk == 1 else "keep",
                                          arm = {"stack": stack, "label": f"{pre(stack)}_bf16", "comparison": "cr",
                                                 "format": "bf16", "purpose": "timing"}), d)
        marks = {}
        for launch in (1, 2, 3):
            for stack, dl in (("studio", 0.004), ("blineui", 0.012)):
                tag = f"{pre(stack)}_r{launch}"
                recs[tag] = run_cell(rcell(tag, stack, launch, dl, last = launch == 3), d)
            marks[launch] = (home / "stale").exists(), home.exists()
            if launch == 1:
                (home / "kept").write_text("x")
            marks[f"kept{launch}"] = (home / "kept").exists()
        if marks[1][0] or not marks["kept2"] or marks[3][1]:
            failures.append(f"returning: home not wiped at launch 1 / kept to launch 3 / removed after it: {marks}")
        keys = {t: schema.cache_key(r) for t, r in recs.items()}
        if keys.get("s_r1") != "returning warmup" or keys.get("s_r2") != "returning L2" or \
                keys.get("c_r3") != "returning warm" or keys.get("s_fresh_1") != "fresh":
            failures.append(f"returning: cache keys {keys}")
        pc1, pc2 = recs["s_fresh_1"].get("page_cache") or {}, recs["s_fresh_2"].get("page_cache") or {}
        if pc1.get("files") != 1 or pc1.get("method") not in ("mincore", "fincore", "read_rate") or \
                (pc1.get("method") == "mincore" and (pc1.get("resident_frac") != 0.0 or not pc1.get("dropped"))):
            failures.append(f"returning: page cache probe after a drop {pc1}")
        if pc2.get("dropped") or pc2.get("files") != 1:
            failures.append(f"returning: page cache probe without a drop {pc2}")
        pa = run_cell(cell("s_pp", "studio", arm = {"stack": "studio", "comparison": "cr", "format": "bf16"}),
                      d / "_parity", parity = True)
        pb = run_cell(cell("c_pp", "blineui", arm = {"stack": "blineui", "comparison": "cr", "format": "bf16"}),
                      d / "_parity", parity = True)
        write_parity(pa, pb, d / "_parity" / "bf16")
        rep = Rp.build(d, use_lpips = False)
        card = next(c for c in rep["cards"] if c["comparison"] == "cr")
        st = card["stacks"]
        want_rows = {"studio", "blineui", "studio <returning L2>", "blineui <returning L2>",
                     "studio <returning warm>", "blineui <returning warm>"}
        if set(st) != want_rows or st["studio"]["n_ok"] != 2 or st["studio <returning L2>"]["n_ok"] != 1:
            failures.append(f"returning: report rows {sorted(st)} "
                            f"(fresh n {st.get('studio', {}).get('n_ok')}): warm-up or returning pooled into fresh")
        fresh_med = C.stat_median([recs[t]["timing"]["new_s_median"] for t in ("s_fresh_1", "s_fresh_2")])
        if st.get("studio", {}).get("new_s") != fresh_med:
            failures.append(f"returning: the fresh Studio median {st.get('studio', {}).get('new_s')} is not the "
                            f"fresh runs' {fresh_med}")
        pairs = {(c["studio"], c["other"]) for c in card["comparisons"]}
        if pairs != {("studio", "blineui"), ("studio <returning L2>", "blineui <returning L2>"),
                     ("studio <returning warm>", "blineui <returning warm>")}:
            failures.append(f"returning: comparisons across cache states {sorted(pairs)}")
        # negative controls: a returning record pooled into a fresh median, or paired with a fresh one, is refused
        if not schema.pooled_cache_modes([recs["s_fresh_1"], recs["s_r2"]]) or \
                schema.pooled_cache_modes([recs["s_fresh_1"], recs["s_fresh_2"]]):
            failures.append("returning: pooled_cache_modes does not refuse a fresh + returning pool")
        if not any("cache state differs" in x for x in Rp.pair_problems(recs["s_r2"], recs["c_fresh_1"], {"verdict": "ok"})):
            failures.append("returning: a returning Studio run paired with a fresh baseline run was accepted")
        # card_timings: fresh and returning rows side by side, the warm-up never counted
        g = CT.gather([d])
        cache_rows = sorted({k[-1] for k in g if k[3] == "studio"})
        if cache_rows != ["fresh", "returning L2", "returning warm"]:
            failures.append(f"returning: card_timings rows {sorted(g)}")
    guard("returning run + report", crun)


def quality_ref_checks(root: Path, failures: list) -> None:
    """Quality against the stack's own dense run when one root holds several clip lengths for one family and
    target: the dense run of the SAME comparison with the same render settings is the reference (never the first
    dense run found), a reference with different settings is VOID with the reason, and Metrics.pair refuses two
    clips of different lengths instead of truncating both to the shorter one."""
    import numpy as np

    import report as Rp
    import score as Sc

    m = Sc.Metrics(use_lpips = False)
    a, b = np.zeros((9, 8, 8, 3), np.uint8), np.zeros((3, 8, 8, 3), np.uint8)
    got = m.pair(a, b)
    if "frame count mismatch" not in str(got.get("error")):
        failures.append(f"Metrics.pair scored a 9-frame clip against a 3-frame one (truncated): {got}")
    if "error" in m.pair(a, a.copy()):
        failures.append("Metrics.pair refused two clips of the same length")

    def vcell(tag, variant, frames, cmp):
        c = cell(tag, "studio", variant, n = 1, arm = {"stack": "studio", "block": 1, "order": "ABBA",
                                                       "comparison": cmp})
        return {**c, "kind": "video", "frames": frames, "fps": 8}

    q = root / "quality_clips"
    # the short clip's dense run sorts first, so the old lookup scored the long int8 clip against it
    run_cell(vcell("a_ref_short", "bf16", 3, "fakefam@L4@f3"), q)
    run_cell(vcell("b_ref_long", "bf16", 9, "fakefam@L4@f9"), q)
    run_cell(vcell("c_i8_long", "int8", 9, "fakefam@L4@f9"), q)
    rep = Rp.build(q, use_lpips = False)
    card = next((c for c in rep["cards"] if c["variant"] == "int8"), {})
    st = (card.get("stacks") or {}).get("studio") or {}
    if st.get("quality_refs") != ["b_ref_long"] or st.get("psnr") is None:
        failures.append(f"quality: the long int8 clip was not scored against its own comparison's dense run: {st}")
    # negative control: only the short dense run left -> VOID with the reason, no number
    wipe(q / "b_ref_long")
    rep = Rp.build(q, use_lpips = False)
    card = next((c for c in rep["cards"] if c["variant"] == "int8"), {})
    st = (card.get("stacks") or {}).get("studio") or {}
    if st.get("psnr") is not None or not any("c_i8_long: quality VOID" in x and "frames 9 != 3" in x
                                             for x in rep["could_not_test"]):
        failures.append(f"quality: a 9-frame int8 clip was scored against a 3-frame reference: psnr={st.get('psnr')} "
                        f"{[x for x in rep['could_not_test'] if 'quality' in x]}")
    # the same through quality_vs_reference directly (a pinned ref tag bypasses the lookup): VOID, never truncated
    i8, ref = C.read_record(q / "c_i8_long"), C.read_record(q / "a_ref_short")
    qv = Sc.quality_vs_reference(q / "c_i8_long", i8, q / "a_ref_short", ref, m)
    if qv.get("n_paired") or not qv.get("size_mismatch"):
        failures.append(f"quality_vs_reference paired clips of different lengths: {qv}")



H3_ON = "video.h3_attn: INT8 attention engaged (policy auto from default, raced): 52 attention modules"
H3_OFF = "video.h3_attn: INT8 attention not engaged (policy auto from default, not eligible): 0 attention modules"
GEMM_LINES = ["diffusion.int8_gemm: 228 int8 Linear(s) run the fused-dequant GEMM (bf16 out) on sm_89",
              "diffusion.int8_gemm: 38 int8 Linear(s) on cuda:0 run the prebuilt CUTLASS GEMM (2 weight shape(s) won "
              "the race against the Triton kernel)"]
MINI_GOLDEN = {"schema": 1, "version": 1, "profiles": {"l4": "NVIDIA L4 | sm89 | datacenter | 22.5 GB"},
               "cells": {"l4.minimax-h3.int8_attn_auto": {"on": True, "cfg": "exact_steps=4", "why": "auto_race"},
                         "l4.minimax-h3.autoopt": {"on": True, "engaged": ["compiled", "tf32"], "cfg": "dtype=bfloat16"},
                         "l4.any.int8_gemm.cutlass_prebuilt": {"on": True}}}


def lever_checks(root: Path, failures: list) -> None:
    """The lever fingerprint (levers.py) and the preflight (plan.py --preflight, report.py's preflight table), each
    with the negative control it must catch: the R7 regression (#19098, H3 video Auto INT8 attention 52 modules on
    the Ada -> 0) replayed from both sides, a lever lost against the golden and against a previous round, a head
    slowdown beyond the A/A band, the INT8 GEMM census; plus the bf16 reference arm (plan "reference")."""
    import logging

    import levers as LV
    import plan as PL
    import report as Rp

    try:
        for name, want in (("Tesla T4", "t4"), ("NVIDIA L4", "l4"), ("NVIDIA A100-SXM4-40GB", "a100_40"),
                           ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "rtx_pro6000"),
                           ("NVIDIA RTX 6000 Ada Generation", "rtx6000_ada"), ("NVIDIA GeForce RTX 3090", "rtx3090")):
            got = LV.profile_for({"name": name})[0]
            if got != want:
                failures.append(f"levers.profile_for({name!r}) = {got!r}, want {want!r}")
        if LV.profile_for({"name": "FakeGPU"}, {"name": "colab:G4"})[0] != "rtx_pro6000":
            failures.append("levers.profile_for: the target fallback (colab:G4) did not map")
        tap = LV.LogTap().ensure()
        logging.getLogger("core.inference.video").warning(H3_ON.replace("52", "%d"), 52)
        logging.getLogger("x").warning("unrelated line")
        try:
            import structlog

            structlog.get_logger("core.inference.diffusion_int8_gemm").info(GEMM_LINES[1])
            want_n = 2
        except ImportError:
            want_n = 1
        lines = tap.snapshot()
        if len(lines) != want_n or lines[0] != H3_ON:
            failures.append(f"levers.LogTap captured {lines}, want the H3 line (+ the structlog GEMM line)")
        census = LV.gemm_census(GEMM_LINES)
        if census != {"fused": 228, "arch": "sm89", "cutlass": 38}:
            failures.append(f"levers.gemm_census parsed {census}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"levers unit checks: {type(exc).__name__}: {exc}")

    def st(modules: int, compiled: bool = True) -> dict:
        return {"family": "minimax-h3", "speed_mode": "default", "transformer_quant": "int8", "offload_policy": "none",
                "speed_optims": ["compiled", "tf32"] if compiled else ["tf32"],
                "attention_backend": "unsloth_int8" if modules else "_native_flash",
                "resolved": {"int8_attention": {"value": "on" if modules else "off", "engaged": bool(modules),
                                                "modules": modules, "impl": "cuda" if modules else None,
                                                "mode": "auto", "status": "applied"}}}

    def pf_cell(tag, role, modules, delay, cmp_id = "minimax-h3_colab-l4_f124", block = 1):
        arm = {"stack": "studio", "block": block, "order": "ABBA", "comparison": cmp_id, "label": f"s_int8_{role}",
               "purpose": "timing", "format": "int8", "tier": "default"}
        c = cell(tag, "studio", "int8", n = 1, delay = delay, arm = arm, preflight_role = role,
                 preflight = {"workload": "H1", "label": "MiniMax-H3 video"}, studio_status = st(modules),
                 log_lines = [H3_ON if modules else H3_OFF] + GEMM_LINES)
        c["family"] = "minimax-h3"
        return c

    l4 = {**FAKE_GPU, "name": "NVIDIA L4"}
    # (a) R7 from the other side: base 1fe75adde2e had no INT8 attention on sm89, head engages it -> LOST ON BASE
    pre = root / "preflight_r7"
    for tag, role, mods, delay in (("b1", "base", 0, 0.012), ("h1", "head", 52, 0.006), ("h2", "head", 52, 0.006),
                                   ("b2", "base", 0, 0.012)):
        run_cell(pf_cell(tag, role, mods, delay), pre, fake_gpu = l4)
    rec = C.read_record(pre / "h1") or {}
    fp = (rec.get("engagement") or {}).get("fingerprint") or {}
    ia = (fp.get("levers") or {}).get("int8_attention") or {}
    if fp.get("profile") != "l4" or ia.get("modules") != 52 or not ia.get("on") or \
            ((fp.get("levers") or {}).get("int8_gemm") or {}).get("cutlass") != 38:
        failures.append(f"run_cell recorded no / a wrong lever fingerprint: profile {fp.get('profile')}, int8_attention "
                        f"{ia}, levers {sorted(fp.get('levers') or {})}")
    rows = LV.preflight_rows(Rp.load_records(pre)[0], MINI_GOLDEN)
    r0 = rows[0] if rows else {}
    if len(rows) != 1 or not any(f.startswith("LOST ON BASE int8_attention") for f in r0.get("flags") or []) or \
            r0.get("blocks_handover") or r0.get("timing") != "FASTER":
        failures.append(f"preflight: the R7 lever (INT8 attention 0 on base, 52 on head) not flagged as lost on base, "
                        f"or head blocked / not faster: {r0.get('flags')} {r0.get('timing')} {r0.get('blocks_handover')}")
    md = "\n".join(LV.preflight_markdown(rows))
    if "LOST ON BASE int8_attention" not in md or "| H1 " not in md:
        failures.append("preflight table does not show the H3 row with the lost-on-base flag")
    # (b) the regression direction: head loses the lever and is slower -> FLAG, blocks the hand-over
    bad = root / "preflight_regress"
    for tag, role, mods, delay in (("b1", "base", 52, 0.006), ("h1", "head", 0, 0.012), ("h2", "head", 0, 0.012),
                                   ("b2", "base", 52, 0.006)):
        run_cell(pf_cell(tag, role, mods, delay), bad, fake_gpu = l4)
    rows = LV.preflight_rows(Rp.load_records(bad)[0], MINI_GOLDEN)
    flags = (rows[0] if rows else {}).get("flags") or []
    if not any(f.startswith("LOST ON HEAD int8_attention") for f in flags) or not any(f.startswith("SLOWER") for f in flags) \
            or not any(f.startswith("GOLDEN MISS head l4.minimax-h3.int8_attn_auto") for f in flags) or \
            not (rows[0] if rows else {}).get("blocks_handover"):
        failures.append(f"preflight: head losing INT8 attention (52 -> 0) and running slower not flagged: {flags}")
    # (c) report.py: the same loss against the golden and against a previous round is a line at the TOP
    rep = Rp.build(bad, use_lpips = False, golden = None, previous = str(pre))
    gpath = root / "mini_golden.json"
    gpath.write_text(json.dumps(MINI_GOLDEN))
    rep = Rp.build(bad, use_lpips = False, golden = str(gpath), previous = str(pre))
    md = Rp.markdown(rep)
    top = md.split("## ")[0]
    if "REGRESSION minimax-h3 int8 l4" not in top or "int8_attention engaged 52 modules" not in top or \
            "GOLDEN MISS" not in top:
        failures.append(f"report: a lever lost vs the previous round / golden is not a top line: {top[:600]}")
    if "## Lever diff" not in md:
        failures.append("report: no Lever diff section with --golden / --previous")
    # (d) no source is not a loss: a fingerprint without the INT8 GEMM census never reports it lost
    a = LV.fingerprint(st(52), [H3_ON] + GEMM_LINES, {"name": "NVIDIA L4"})
    b = LV.fingerprint(st(52), [H3_ON], {"name": "NVIDIA L4"})
    if LV.diff(a, b):
        failures.append(f"levers.diff reported a lever the second run has no source for: {LV.diff(a, b)}")
    c = LV.fingerprint(st(52), [H3_ON, GEMM_LINES[0], GEMM_LINES[1].replace("38", "12")], {"name": "NVIDIA L4"})
    if not any(k == "REGRESSION" and n == "int8_gemm_cutlass" for k, n, *_ in LV.diff(a, c)):
        failures.append(f"levers.diff: CUTLASS Linears 38 -> 12 not a REGRESSION: {LV.diff(a, c)}")

    # Studio's real shapes: a dense DiT reports transformer_quant "bf16" (a lost int8 DiT is a REGRESSION, not a
    # config change), and a bare int8_attention decision record states its module count only in the reason
    q8 = {"family": "flux.3-klein", "resolved": {"transformer_quant": {"value": "int8"},
                                                  "int8_attention": {"value": "on", "status": "applied",
                                                                     "reason": "unsloth_int8 (cuda) on 31 attention modules"}}}
    q16 = {"family": "flux.3-klein", "resolved": {"transformer_quant": {"value": "bf16"},
                                                   "int8_attention": {"value": "on", "status": "applied",
                                                                      "reason": "unsloth_int8 (cuda) on 20 attention modules"}}}
    d = LV.diff(LV.fingerprint(q8, [], {"name": "NVIDIA L4"}), LV.fingerprint(q16, [], {"name": "NVIDIA L4"}))
    if ("transformer_quant" not in [n for k, n, *_ in d if k == "REGRESSION"]
            or "int8_attention" not in [n for k, n, *_ in d if k == "REGRESSION"]):
        failures.append(f"levers.diff: int8 DiT -> bf16 and INT8 attention 31 -> 20 modules not REGRESSIONs: {d}")
    # (e) plan.py --preflight from a tester package (read by ast, never run)
    pkg = root / "pkg"
    (pkg / "bench").mkdir(parents = True, exist_ok = True)
    (pkg / "plans").mkdir(exist_ok = True)
    (pkg / "bench" / "configs.json").write_text(json.dumps({"studio": {
        "h3_video": {"load": {"model_path": "MiniMaxAI/MiniMax-H3"}, "gen": {"fps": 24}},
        "klein": {"load": {"model_path": "black-forest-labs/flux-3-image-klein"}, "gen": {"enhance_prompt": False}}}}))
    (pkg / "bench" / "bench.py").write_text(
        "raise SystemExit('never run')\nWORKLOADS = {\n"
        "    'K1': dict(model = 'klein', w = 1024, h = 1024, steps = 16, guidance = 1.0, label = 'klein'),\n"
        "    'H1': dict(model = 'h3', w = 960, h = 544, steps = 20, frames = 124, guidance = 1.0, label = 'h3'),\n}\n")
    (pkg / "plans" / "r.txt").write_text("# x\n--stack studio --config h3_video --workload H1 --gpu 0 --tag a\n"
                                         "--stack bline --config default --workload H1 --gpu 0\n"
                                         "--stack studio --config klein --workload K1 --gpu 0\n"
                                         "--stack studio --config klein_fast --workload K1 --gpu 0\n")
    try:
        req = PL.preflight_request(str(pkg), "a" * 40, "b" * 40, ["colab:L4", "colab:T4"], None,
                                   str(pkg / "plans" / "r.txt"), ["H1.frames=41"])
        cards = PL.load_cards(sorted({m["family"] for m in req["models"]}), None)
        plan = PL.build_plan(req, cards)
        h3 = [c for c in plan["cells"] if c["family"] == "minimax-h3" and c["options"]["target"]["name"] == "colab:L4"]
        roles = [c["options"].get("preflight_role") for c in h3]
        base = [c for c in h3 if c["options"].get("preflight_role") == "base"]
        vm = next(v for v in plan["vms"] if v["target"] == "colab:L4")
        problems = []
        if roles != ["base", "head", "head", "base"]:
            problems.append(f"H3 runs {roles}, want B H H B")
        if not base or base[0]["options"].get("studio_src") != "a" * 40 or base[0].get("frames") != 41 or \
                base[0].get("n") != 3 or base[0].get("warmup") != 3 or \
                base[0]["options"].get("transformer_quant") is not None or \
                base[0]["options"].get("local_files_only") is not False:
            problems.append(f"base cell {base[:1]}")
        if any(c["options"].get("parity_probe") or c["tag"].startswith("trial__") for c in plan["cells"]):
            problems.append("preflight planned parity probes / a separate trial load")
        if not vm["slots"][0][0].get("trial") or not vm["slots"][0][0].get("timed"):
            problems.append("the first timed run is not the trial")
        if not any(x["family"] == "minimax-h3" and x["target"] == "colab:T4" for x in plan["not_run"]):
            problems.append("H3 on a 12.7 GB-host T4 was not NOT_RUN")
        if not any(x.get("config") == "klein_fast" for x in req["preflight"]["skipped"]):
            problems.append("a second Studio config of one workload was not named as skipped (duplicate tags)")
        if problems:
            failures.append(f"plan --preflight: {problems}")
        # the host RAM floor is waived only on the target the card names, and never for a budget arm
        card = cards["minimax-h3"]
        t = PL.norm_target("colab:L4")
        if PL.format_blocker(card, "int8", t, {"stack": "studio", "format": "int8"}) is not None or \
                PL.format_blocker(card, "int8", t, {"stack": "studio", "format": "int8", "budget_gib": 16}) is None:
            failures.append("plan: card host_ram_ran_on waiver wrong (full L4 must run, a 16 GiB budget arm must not)")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"plan --preflight: {type(exc).__name__}: {exc}")

    # (f) the bf16 reference arm: one untimed run per stack after the timed ones, same prompts / seeds / size
    try:
        req = {"name": "ref", "revisions": {"unsloth_sha": "0" * 40, "zoo_sha": "1" * 40, "bline_ref": "v0.45.6"},
               "models": [{"family": "qwen-image-2.1", "formats": ["int8"]}], "reference": "bf16",
               "arms": [{"stack": "studio", "format": "int8", "options": {"transformer_quant": "int8",
                                                                          "generate": {"enhance_prompt": False}}},
                        {"stack": "blineui", "format": "int8"}],
               "targets": ["colab:L4"], "repeats": 3, "n": 2}
        plan = PL.build_plan(req, PL.load_cards(["qwen-image-2.1"], None))
        refs = [c for c in plan["cells"] if c["options"]["arm"].get("purpose") == "reference"]
        timed = {c["options"]["arm"]["stack"]: c for c in plan["cells"]
                 if c["options"]["arm"].get("purpose") == "timing" and not c["tag"].startswith("trial__")}
        cmp = plan["comparisons"][0]
        problems = []
        if sorted(c["options"]["arm"]["stack"] for c in refs) != ["blineui", "studio"]:
            problems.append(f"reference cells {[c['tag'] for c in refs]}")
        for c in refs:
            tm = timed[c["options"]["arm"]["stack"]]
            if c["variant"] != "bf16" or any(c.get(k) != tm.get(k) for k in ("width", "height", "steps", "n", "prompts")):
                problems.append(f"{c['tag']} renders other settings than {tm['tag']}")
            if c["options"]["arm"]["stack"] == "studio" and (
                    c["options"].get("transformer_quant") not in (None, "none")
                    or (c["options"].get("generate") or {}).get("enhance_prompt") is not False):
                problems.append(f"{c['tag']} kept the arm's quant pin or lost its render options: {c['options']}")
            if c["options"]["arm"]["stack"] == "studio" and c["options"].get("local_files_only") is not False:
                problems.append(f"{c['tag']} loads offline (a whole-repo prefetch an int8 probe skipped lacks the dense files)")
            if c["tag"] in [t for tl in cmp["runs"].values() for t in tl] or cmp["order"][-1] not in [x["tag"] for x in refs]:
                problems.append(f"{c['tag']} counted as a timed run, or not after them")
        if not any("bf16" in k for k in plan["downloads"]):
            problems.append(f"the baseline bf16 file is not downloaded: {sorted(plan['downloads'])[:6]}")
        if problems:
            failures.append(f"plan reference arm: {problems}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"plan reference arm: {type(exc).__name__}: {exc}")
    # (g) Kaggle's per-kernel /tmp write cap: two comparisons that each write 60 GiB never share one VM
    try:
        t = PL.norm_target("kaggle:T4x2")
        two = [{"id": f"w{i}", "est_min": 10.0, "disk_gib": 60.0, "order": [], "family": "x"} for i in range(2)]
        if len(PL.schedule_target(t, two, {}, {})[0]) != 2:
            failures.append("plan: two 60 GiB comparisons packed onto one Kaggle VM (90 GB /tmp write cap)")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"plan Kaggle write cap: {type(exc).__name__}: {exc}")
    q = root / "reference_arm"
    run_cell(cell("i8", "studio", "int8", n = 2, arm = {"stack": "studio", "block": 1, "order": "ABBA",
                                                         "comparison": "fakefam@L4", "purpose": "timing"}), q)
    run_cell(cell("ref", "studio", "bf16", n = 2, arm = {"stack": "studio", "block": 0, "order": "reference",
                                                          "comparison": "fakefam@L4", "purpose": "reference"}), q)
    rep = Rp.build(q, use_lpips = False)
    st_ = next((c["stacks"].get("studio") for c in rep["cards"] if c["variant"] == "int8"), {}) or {}
    if st_.get("quality_refs") != ["ref"] or st_.get("psnr") is None or any(c["variant"] == "bf16" for c in rep["cards"]):
        failures.append(f"report: the int8 arm was not scored against the reference run, or the reference became a "
                        f"timing row: refs {st_.get('quality_refs')} psnr {st_.get('psnr')} "
                        f"cards {[c['variant'] for c in rep['cards']]}")


HOOK_COMPILE_PROBE = r"""
import os, sys
sys.path.insert(0, sys.argv[1])
import torch
import dbench_hooks
dbench_hooks._patch_torch_module_hook(torch.nn.modules.module)
class ModelMixin(torch.nn.Module):
    pass
class FakeTransformer2DModel(ModelMixin):
    def __init__(self):
        super().__init__()
        self.l = torch.nn.Linear(8, 8)
    def forward(self, hidden_states=None):
        return self.l(hidden_states)
m = FakeTransformer2DModel()
m(hidden_states=torch.randn(2, 8))
eager = len(open(os.environ["DBENCH_PARITY_DUMP"]).read().splitlines())
from torch._dynamo.utils import counters
torch._dynamo.reset(); counters.clear()
c = torch.compile(m, backend="eager", fullgraph=True)
for b in (3, 5, 8, 3):
    c(hidden_states=torch.randn(b, 8)).sum().backward()
print("RESULT", eager, sum(counters["graph_break"].values()))
"""


def recheck_checks(root: Path, failures: list) -> None:
    """Controls for the scripts#876 recheck (Nov 25), each failing on 76180f5753: the preflight's load body, its
    fail-closed timing, parity hooks under torch.compile, the deferred Auto compile, tester NVFP4, unproven quantised
    dispatch, the bf16 reference's nested pins / fp16 cards / dense check, safe-path entry points, the vendored
    private fetch in standalone bundles, and the memory scope labels."""
    import levers as LV
    import plan as PL
    import report as Rp

    # (1, 4) the tester's load body is the load; no speed_mode; past the third generation
    try:
        pkg = root / "pkg_recheck"
        (pkg / "bench").mkdir(parents = True, exist_ok = True)
        (pkg / "bench" / "configs.json").write_text(json.dumps({"studio": {"h3_video": {
            "load": {"model_path": "someorg/MiniMax-H3-alt", "attention_backend": "sdpa", "memory_mode": "fast"},
            "gen": {"fps": 24}}}}))
        (pkg / "bench" / "bench.py").write_text("WORKLOADS = {'H1': dict(model = 'h3', w = 960, h = 544, steps = 20, "
                                                "frames = 124, guidance = 1.0, label = 'h3')}\n")
        try:
            from backends.studio_inproc import load_kwargs

            req = PL.preflight_request(str(pkg), "a" * 40, "b" * 40, ["colab:L4"], ["H1"])
            plan = PL.build_plan(req, PL.load_cards(["minimax-h3"], None))
            c0 = next(c for c in plan["cells"] if c["options"].get("preflight_role") == "base")
            kw = load_kwargs(c0["options"], "video")
            bad = []
            if c0.get("model") != "someorg/MiniMax-H3-alt":
                bad.append(f"model {c0.get('model')}")
            if kw.get("attention_backend") != "sdpa" or kw.get("memory_mode") != "fast":
                bad.append(f"load kwargs {kw}")
            if "speed_mode" in kw or c0["options"].get("speed_mode") is not None:
                bad.append("speed_mode set (Studio's deferred Auto compile needs it unset)")
            # the tester's cadence for H1 (no plan line names it): cold + 1 warm-up, 2 timed clips (plan.TESTER_CADENCE)
            if (int(c0.get("warmup") or 0), int(c0.get("n") or 0)) != (2, 2):
                bad.append(f"warmup / n {c0.get('warmup')} / {c0.get('n')}: not the tester's H1 cadence (2 / 2)")
            if bad:
                failures.append(f"recheck 1/4 preflight load: {bad}")
        except Exception as exc:  # noqa: BLE001
            failures.append(f"recheck 1/4 preflight load: {type(exc).__name__}: {exc}")
    except Exception as exc:  # noqa: BLE001 - a crash in a control is its failure
        failures.append(f"recheck 1, 4: {type(exc).__name__}: {exc}")

    # (2) fail closed: every run ok, one VM + GPU UUID, clocks within 3%, the base arm's A/A band
    try:
        def rr(role, step, verdict = "ok", vm = "vm1", uuid = "GPU-a", mhz = 1500.0):
            return {"cell": {"width": 64, "height": 64, "steps": 6, "family": "minimax-h3", "variant": "int8",
                             "options": {"preflight_role": role, "preflight": {"workload": "H1"}}},
                    "arm": {"stack": "studio", "comparison": "c1", "label": f"s_int8_{role}"}, "verdict": verdict,
                    "reason": None if verdict == "ok" else "boom", "timing": {"step_s_polled_median": step},
                    "target": {"name": "colab:L4", "vm_id": vm}, "gpu": {"name": "NVIDIA L4", "uuid": uuid},
                    "telemetry": {"sm_mhz_mean": mhz}, "status_after": {"family": "minimax-h3", "speed_mode": "default"}}
        cases = {
            "broken head run": [rr("base", 1.0), rr("base", 1.0), rr("head", 1.0), rr("head", None, "BROKEN")],
            "different GPU UUID": [rr("base", 1.0), rr("base", 1.0), rr("head", 0.8, uuid = "GPU-b"), rr("head", 0.8)],
            "clocks apart": [rr("base", 1.0), rr("base", 1.0), rr("head", 0.8, mhz = 1700.0), rr("head", 0.8, mhz = 1700.0)],
        }
        for name, recs in cases.items():
            rows = LV.preflight_rows(recs)
            if not rows or not rows[0].get("blocks_handover") or not rows[0]["timing"].startswith("UNDECIDED"):
                failures.append(f"recheck 2 preflight passed a {name}: {rows and (rows[0]['timing'], rows[0]['flags'])}")
        rows = LV.preflight_rows([rr("base", 1.0), rr("base", 1.01), rr("head", 1.08), rr("head", 1.32)])
        if not rows or rows[0].get("timing") != "SLOWER":
            failures.append(f"recheck 2 the A/A band is not the base arm's (a noisy head hid a 10%+ slowdown): "
                            f"{rows and (rows[0]['timing'], rows[0]['band'])}")
        bad_root = root / "preflight_regress"  # lever_checks' head-loses-the-lever round
        if bad_root.is_dir():
            r = subprocess.run([sys.executable, str(HERE / "report.py"), str(bad_root), "--no-lpips"], capture_output = True,
                               text = True)
            if r.returncode != 4:
                failures.append(f"recheck 2 report.py exit {r.returncode} on a blocking preflight row (want 4)")
        else:
            failures.append("recheck 2: lever_checks' preflight_regress round is missing")
    except Exception as exc:  # noqa: BLE001 - a crash in a control is its failure
        failures.append(f"recheck 2: {type(exc).__name__}: {exc}")

    # (3) parity hooks: compile-safe, and never in a timed arm's environment
    try:
        import budget as B

        dump = root / "hook_probe.jsonl"
        dump.write_text("")
        r = subprocess.run([sys.executable, "-c", HOOK_COMPILE_PROBE, str(HERE / "shim")], capture_output = True,
                           text = True, env = {**os.environ, "DBENCH_PARITY_DUMP": str(dump), "CUDA_VISIBLE_DEVICES": ""},
                           timeout = 600)
        got = [ln.split() for ln in r.stdout.splitlines() if ln.startswith("RESULT")]
        if r.returncode != 0 or not got or got[0][1] != "1" or got[0][2] != "0":
            failures.append(f"recheck 3 parity hooks under torch.compile(fullgraph): rc {r.returncode} {got} "
                            f"{r.stderr.strip()[-300:]}")
        env = B.child_env({"DBENCH_PARITY_DUMP": "/x/leak.jsonl", "PATH": os.environ.get("PATH", "")}, None, None)
        if "DBENCH_PARITY_DUMP" in env:
            failures.append("recheck 3 a timed arm's server env inherits DBENCH_PARITY_DUMP (parity hooks on a timed arm)")
    except Exception as exc:  # noqa: BLE001 - a crash in a control is its failure
        failures.append(f"recheck 3: {type(exc).__name__}: {exc}")

    # (5) a tester's NVFP4 card is not refused before its GPU is seen
    try:
        import targets as TG

        card = PL.load_cards(["flux.3-klein"], None)["flux.3-klein"]
        for name, want in (("tester:RTX-5090", None), ("tester:RTX-3090", "nvfp4"), ("tester:box", None)):
            why = PL.format_blocker(card, "nvfp4", PL.norm_target(name), {"stack": "studio", "format": "nvfp4"})
            if (want is None) != (why is None or "nvfp4 support" not in why):
                failures.append(f"recheck 5 {name} nvfp4: {why}")
        if "nvfp4" in PL.norm_target({"name": "tester:box", "cc": "8.6"})["dtypes"] or \
                "nvfp4" not in TG.dtypes_for_cc("12.0"):
            failures.append("recheck 5 a request's tester cc does not set the dtypes")
    except Exception as exc:  # noqa: BLE001 - a crash in a control is its failure
        failures.append(f"recheck 5: {type(exc).__name__}: {exc}")

    # (6) quantised compute with no dispatch evidence is UNVERIFIED
    try:
        import parity as P

        q = {"transformer": {"weights": "nvfp4", "compute": "nvfp4"}}
        base_rec = {"engagement": {"bline_log_lines": ["model weight dtype torch.bfloat16"]}}
        studio_rec = {"status_after": {"resolved": {"transformer_quant": {"value": "nvfp4", "status": "applied"}}}}
        unv = P.dispatch_unverified(((base_rec, q, "baseline"), (studio_rec, q, "studio")))
        if len(unv) != 1 or not unv[0].startswith("baseline"):
            failures.append(f"recheck 6 NVFP4 from a file token passed as proven dispatch: {unv}")
    except Exception as exc:  # noqa: BLE001 - a crash in a control is its failure
        failures.append(f"recheck 6: {type(exc).__name__}: {exc}")

    # (7) the bf16 reference: nested pins stripped, no fp16-card reference, a dense DiT asserted
    try:
        try:
            req = {"name": "r7", "revisions": {"unsloth_sha": "0" * 40, "zoo_sha": "1" * 40, "bline_ref": "v0.45.6"},
                   "models": [{"family": "qwen-image-2.1", "formats": ["int8"]}], "reference": "bf16",
                   "arms": [{"stack": "studio", "format": "int8", "options": {"load": {"transformer_quant": "int8",
                                                                                       "memory_mode": "fast"}}},
                            {"stack": "blineui", "format": "int8"}], "targets": ["colab:L4"], "repeats": 3, "n": 2}
            cards = PL.load_cards(["qwen-image-2.1"], None)
            plan = PL.build_plan(req, cards)
            ref = next(c for c in plan["cells"] if c["tag"].endswith("s_bf16_ref"))
            from backends.studio_inproc import load_kwargs

            kw = load_kwargs(ref["options"], "image")
            if kw.get("transformer_quant") not in (None, "none") or kw.get("memory_mode") != "fast":
                failures.append(f"recheck 7 the bf16 reference still loads {kw}")
            t4 = PL.build_plan({**req, "targets": ["colab:T4-HM"]}, cards)
            if any(c["tag"].endswith("_ref") for c in t4["cells"]) or \
                    not any("fp16-only" in str(x.get("reason")) for x in t4["not_run"]):
                failures.append("recheck 7 a bf16 reference was planned on an fp16-only T4")
        except Exception as exc:  # noqa: BLE001
            failures.append(f"recheck 7 reference plan: {type(exc).__name__}: {exc}")
        st8 = {"arm": {"stack": "studio"}, "status_after": {"transformer_quant": "int8"}}
        st16 = {"arm": {"stack": "studio"}, "status_after": {"transformer_quant": None,
                                                             "resolved": {"transformer_quant": {"value": "bf16"}}}}
        if not Rp.dense_reference_problem(st8) or Rp.dense_reference_problem(st16):
            failures.append("recheck 7 report accepts an int8 DiT as a dense reference (or refuses a dense one)")
    except Exception as exc:  # noqa: BLE001 - a crash in a control is its failure
        failures.append(f"recheck 7: {type(exc).__name__}: {exc}")

    # (8) safe-path entry points: fetch_files as a script, round.py's adapter calls
    try:
        spec = root / "safe_spec.json"
        spec.write_text(json.dumps({"cells": [], "prefetch": {}, "vms": []}))
        r = subprocess.run([sys.executable, str(HERE / "targets" / "fetch_files.py"), "--spec", str(spec), "--root",
                            str(root / "safe_root"), "--write", str(root / "safe_out.json"), "--dry-run"],
                           capture_output = True, text = True, cwd = str(root), env = {**os.environ, "PYTHONSAFEPATH": "1"})
        if r.returncode != 0:
            failures.append(f"recheck 8 fetch_files.py under PYTHONSAFEPATH=1: rc {r.returncode} {r.stderr.strip()[-300:]}")
        import round as RD

        seen = []
        saved = RD.run
        try:
            RD.run = lambda cmd, **kw: seen.append([str(c) for c in cmd]) or 0
            rd = root / "safe_round" / "colab" / "runs" / "vm1"
            rd.mkdir(parents = True, exist_ok = True)
            RD.collect(root / "safe_round", "colab")
        finally:
            RD.run = saved
        if not seen or "-m" in seen[0] or not seen[0][1].endswith("target.py"):
            failures.append(f"recheck 8 round.py calls the adapter as {seen[:1]} (python -m fails under PYTHONSAFEPATH)")
    except Exception as exc:  # noqa: BLE001 - a crash in a control is its failure
        failures.append(f"recheck 8: {type(exc).__name__}: {exc}")

    # (9) a standalone bundle (no scripts/git_fetch_private.py) still resolves a named Studio ref
    try:
        import setup_studio as SS

        gitd = root / "gitfx"
        bare, clone = gitd / "up.git", gitd / "clone"
        if gitd.exists():
            shutil.rmtree(gitd)
        gitd.mkdir(parents = True)
        g = lambda *a, cwd = None: subprocess.run(["git", *a], cwd = cwd, capture_output = True, text = True)  # noqa: E731
        g("init", "-q", "--bare", "-b", "main", str(bare))
        work = gitd / "work"
        g("init", "-q", "-b", "main", str(work))
        (work / "f").write_text("x")
        g("add", "f", cwd = work)
        g("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "c", cwd = work)
        g("push", "-q", str(bare), "main", cwd = work)
        g("clone", "-q", str(bare), str(clone))
        want = g("rev-parse", "HEAD", cwd = work).stdout.strip()
        hidden = sys.modules.get("git_fetch_private", "<absent>")
        sys.modules["git_fetch_private"] = None  # the module a standalone bundle does not carry
        try:
            got = SS._private_fetch(clone, "main")
        except Exception as exc:  # noqa: BLE001
            got = f"{type(exc).__name__}: {exc}"
        finally:
            if hidden == "<absent>":
                sys.modules.pop("git_fetch_private", None)
            else:
                sys.modules["git_fetch_private"] = hidden
        left = g("for-each-ref", "refs/private-fetch/", cwd = clone).stdout.strip()
        if got != want or left:
            failures.append(f"recheck 9 named ref in a bundle without git_fetch_private: {got} (want {want}), left {left!r}")
    except Exception as exc:  # noqa: BLE001 - a crash in a control is its failure
        failures.append(f"recheck 9: {type(exc).__name__}: {exc}")

    # (P2) memory scope: summed RSS labelled, a split load's other devices named as unmeasured
    try:
        import run_cell as RC

        rec = {"memory": {}}
        RC.memory_scope(rec, {"options": {"load": {"gpu_ids": [0, 1]}}}, "0")
        if rec["memory"].get("vram_split_unmeasured") != ["1"] or "RSS" not in str(rec["memory"].get("rss_kind")):
            failures.append(f"recheck P2 memory scope: {rec['memory']}")
    except Exception as exc:  # noqa: BLE001 - a crash in a control is its failure
        failures.append(f"recheck P2: {type(exc).__name__}: {exc}")


def nov23_checks(failures: list) -> None:
    """Controls for two AMD CI findings of Nov 22 (each fails on the tree before the fix): the LTX-2.5 int8 trial failed
    offline because the card prefetched only the gated Diffusers pack (not Studio's hosted int8 files nor the ungated
    mirror Studio loads the pack through), and the public Linux artifact carried the baseline's pip logs."""
    import re

    import plan as PL

    try:
        card = json.loads((HERE / "models" / "ltx-2.5.json").read_text(encoding = "utf-8"))
        pf = PL.studio_prefetch(card, "int8", "amd:gfx1151-linux")
        files = {(e["repo"], e.get("file")) for e in pf.values()}
        for need in (("unsloth/LTX-2.5-FP8", "LTX-2.5-INT8-ConvRot.safetensors"),
                     ("unsloth/LTX-2.5-FP8", "LTX-2.5-text_encoder-INT8-ConvRot.safetensors")):
            if need not in files:
                failures.append(f"nov23 LTX-2.5 int8 prefetch misses Studio's hosted file {need}")
        pack = pf.get("Lightricks/LTX-2.5-Diffusers:*") or {}
        if pack.get("alt_repo") != "unsloth/LTX-2.5-FP8":
            failures.append("nov23 LTX-2.5 int8 pack prefetch has no ungated mirror (alt_repo) for no-token runners")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"nov23 LTX-2.5 card: {type(exc).__name__}: {exc}")
    try:
        sys.path.insert(0, str(HERE / "amd"))
        import gen_workflow as GW

        lin = GW.render_linux({"branch": "amd-ci-selftest", "jobs": [{"id": "m1_cells", "spec": "plan.json"}]},
                              "0" * 40, "v0.0.0")
        bad = [ln.strip() for ln in lin.splitlines()
               if re.search(r"pip install", ln) and "baseline" in ln and re.search(r">\s*\"?\$AMD_CI_WORK/out/", ln)]
        if bad:
            failures.append(f"nov23 a baseline pip install writes its log (package names) into the uploaded out/: {bad[:2]}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"nov23 gen_workflow: {type(exc).__name__}: {exc}")

def nov24_checks(failures: list) -> None:
    """Controls for the LTX-2.5 int8 AMD CI run of Nov 22 (each fails on the tree before the fix): the card left the
    Studio arm's transformer_quant unset, Studio's auto kept a bf16 DiT on gfx1151, and the "weight-only" and "W8A8"
    arms rendered byte-identical clips that were still filed as ok int8 results."""
    import plan as PL
    import schema as SC

    try:
        gaps = []
        for f in sorted((HERE / "models").glob("*.json")):
            card = json.loads(f.read_text(encoding = "utf-8"))
            for fmt, fe in (card.get("formats") or {}).items():
                if not str(fmt).startswith("int8") or not isinstance((fe or {}).get("studio"), dict):
                    continue
                cell = PL.card_to_cell(card, {"stack": "studio", "format": fmt}, 1, 0)
                if not cell["options"].get("transformer_quant"):
                    gaps.append(f"{card.get('family')}:{fmt}")
        if gaps:
            failures.append(f"nov24 int8 Studio arms with transformer_quant unset (auto may run a bf16 DiT): {gaps}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"nov24 int8 card audit: {type(exc).__name__}: {exc}")
    try:
        def rec(tq, control = None, fmt = "int8", stack = "studio"):
            arm = {"stack": stack, "format": fmt, **({"control": control} if control else {})}
            return {"cell": {"backend": stack, "variant": fmt, "options": {"arm": arm, "transformer_quant": "int8"}},
                    "status": {"transformer_quant": tq}, "engagement": {"status_after": {"transformer_quant": tq}}}
        if not SC.int8_studio_problems(rec(None)):
            failures.append("nov24 an int8 Studio record with transformer_quant None is not VOID")
        if not SC.int8_studio_problems(rec("int8", control = "bf16_dit")):
            failures.append("nov24 a bf16_dit control that ran an int8 DiT is not VOID")
        for r, why in ((rec("int8"), "an int8 DiT"), (rec(None, control = "bf16_dit"), "the bf16_dit control"),
                       (rec(None, fmt = "bf16"), "a bf16 format"), (rec(None, stack = "blineui"), "a baseline cell")):
            if SC.int8_studio_problems(r):
                failures.append(f"nov24 int8 VOID rule wrongly fires on {why}")
        full = SC.new_record({"tag": "nov24", "backend": "studio", "variant": "int8",
                              "options": {"arm": {"stack": "studio", "format": "int8"}}})
        full["verdict"] = "ok"
        full["status"] = {"transformer_quant": None}
        if not any("transformer_quant None" in x for x in SC.validate(full)):
            failures.append("nov24 schema.validate does not apply the int8 Studio VOID rule")
        cell = PL.card_to_cell(json.loads((HERE / "models" / "ltx-2.5.json").read_text(encoding = "utf-8")),
                               {"stack": "studio", "format": "int8", "control": "bf16_dit",
                                "options": {"transformer_quant": None}}, 1, 0)
        if cell["options"].get("transformer_quant") is not None:
            failures.append("nov24 an arm option transformer_quant None does not override the card's int8")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"nov24 int8 VOID rule: {type(exc).__name__}: {exc}")
    try:  # round.collect scores the run dir, whose records sit under unpacked/<source>/<cell>/
        import tempfile

        import score as Sc

        with tempfile.TemporaryDirectory() as td:
            for src in ("artifact", "log_copy"):
                d = Path(td) / "unpacked" / src / "cellx"
                d.mkdir(parents = True)
                (d / C.RECORD).write_text(json.dumps({"tag": "cellx", "backend": "studio", "renders": []}))
            got = Sc.cells_in(Path(td))
            if list(got) != ["cellx"] or got["cellx"][0].parent.name != "artifact":
                failures.append(f"nov24 score.cells_in on a collected run dir: {sorted(got)}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"nov24 unpacked scoring: {type(exc).__name__}: {exc}")
    try:  # no NVML / SMI on macOS: a default foreign-VRAM gate there is "unavailable" and voids every pair
        import run_cell as RC

        g = RC._gates({"backend": "studio", "options": {"target": {"name": "mac:macos-15"}}}, "0", lambda *_: None)
        if "foreign" in g:
            failures.append(f"nov24 the Mac target runs the foreign-VRAM gate by default: {g}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"nov24 Mac gate default: {type(exc).__name__}: {exc}")
    try:  # a parity-only comparison (the Mac runner's "parity" purpose) is reported, and a VOID gate is not "nothing"
        import tempfile

        import report as Rp

        with tempfile.TemporaryDirectory() as td:
            d = Path(td, "s__k1p0")
            d.mkdir()
            (d / "parity.json").write_text(json.dumps({
                "verdict": "VOID", "reasons": ["precision_observed: studio transformer: backend reported 'bfloat16'"],
                "comparison": "sdxl-turbo_mac", "created": 1.0,
                "group": {"family": "sdxl-turbo", "variant": "fp16", "target": "mac:macos-15"}}))
            rep = Rp.build(Path(td))
            po = rep.get("parity_only") or []
            if not (po and po[0]["verdict"] == "VOID" and any("parity VOID" in x for x in rep["could_not_test"])
                    and rep["coverage"].get("sdxl-turbo", {}).get("mac:macos-15") == "parity only: VOID"):
                failures.append(f"nov24 parity-only comparison missing from the report: {po} {rep['could_not_test']}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"nov24 parity-only report: {type(exc).__name__}: {exc}")
    try:  # one parity comparison with two formats: an older int8 VOID must survive a newer bf16 ok (Codex 4687687587)
        import tempfile

        import report as Rp

        with tempfile.TemporaryDirectory() as td:
            for name, fmt, verdict, created in (("s__i8", "int8", "VOID", 1.0), ("s__bf", "bf16", "ok", 2.0)):
                d = Path(td, name)
                d.mkdir()
                (d / "parity.json").write_text(json.dumps({
                    "verdict": verdict, "reasons": [] if verdict == "ok" else ["sigmas differ"],
                    "comparison": "q21_mac", "created": created, "pair": [f"studio-{fmt}", f"bline-{fmt}"],
                    "group": {"family": "qwen-image-2.1", "variant": fmt, "target": "mac:macos-15"}}))
            rep = Rp.build(Path(td))
            fmts = sorted(x["variant"] for x in rep.get("parity_only") or [])
            if fmts != ["bf16", "int8"] or not any("parity VOID" in x for x in rep["could_not_test"]) or \
                    rep["coverage"].get("qwen-image-2.1", {}).get("mac:macos-15") != "parity only: VOID":
                failures.append(f"nov25 parity-only report drops a format of one comparison: {fmts} "
                                f"{rep['could_not_test']} {rep['coverage']}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"nov25 parity-only formats: {type(exc).__name__}: {exc}")

def public_collect_checks(root: Path, failures: list) -> None:
    """(1) A public-bundle run (Mac / AMD) writes its baseline cell dirs under the sentinel name; after
    collect_records the staged private cases.json must find them, or report.py refuses a finished run. (2) The
    direct download in targets/fetch_files.py (the AMD / Mac / local file step) builds a gated file the hub refuses
    with the card's alt_build, as builders.build_file and vm_driver.Files.resolve do."""
    try:
        import public_bundle as PB
    except ImportError:  # the public copy ships no public_bundle: collection runs on the private side only
        print("SKIP public collect check: public_bundle not shipped in this copy")
        PB = None
    import report as Rp
    from targets import common as TC

    class _NoBundle(Exception):
        pass

    try:
        if PB is None:
            raise _NoBundle
        word = PB.restore_text(PB.SENTINEL + "ui")
        run = root / "public_mac" / "mac-macos-15-1"
        priv = f"fakefam_mac__c_{word}_bf16__p0"
        tmp = root / "public_mac_src"
        run_cell(cell(priv, "blineui", vm = "mac-1", n = 1, parity_probe = True, purpose = "parity"), tmp)
        src = tmp / priv
        pub = run / PB.rewrite_text(priv)
        pub.mkdir(parents = True, exist_ok = True)
        for f in src.rglob("*"):
            if f.is_file():
                dst = pub / PB.rewrite_text(str(f.relative_to(src)))
                dst.parent.mkdir(parents = True, exist_ok = True)
                try:
                    dst.write_text(PB.rewrite_text(f.read_text()))
                except UnicodeDecodeError:
                    dst.write_bytes(f.read_bytes())
        (run / "parity.json").write_text(json.dumps({"pairs": [{"a": pub.name}], "verdict": "PASS"}))
        plan_dir = root / "public_mac_plan"
        plan_dir.mkdir(parents = True, exist_ok = True)
        (plan_dir / "plan.json").write_text("{}")
        (plan_dir / "cases.json").write_text(json.dumps({"plan": "p", "cases": [{"tag": priv, "vm_id": "x"}]}))
        with contextlib.redirect_stdout(io.StringIO()):
            recs = TC.collect_records(run, "mac:macos-15", plan_dir / "plan.json")
        rep = Rp.build(run, use_lpips = False)
        if not recs or not rep.get("complete") or not (run / priv).is_dir() or \
                PB.SENTINEL in (run / "parity.json").read_text():
            failures.append(f"public Mac parity record not complete after collect_records: complete "
                            f"{rep.get('complete')}, missing {rep.get('missing')}, dirs {sorted(x.name for x in run.iterdir())}")
    except _NoBundle:
        pass
    except Exception as e:  # noqa: BLE001
        failures.append(f"public collect check raised {type(e).__name__}: {e}")

    try:
        import builders
        import huggingface_hub
        from targets import fetch_files as FF

        class GatedRepoError(Exception):
            pass

        def hub(*_a, **_k):
            raise GatedRepoError("403 gated")

        calls = []

        def build(entry, name, out_dir, **_k):
            calls.append((entry.get("build"), entry.get("alt_build"), name))
            return Path(out_dir) / name

        alt = "scripts/imgcmp_nov5/build_q5.py --group f3 --roles dit_bf16"
        ent = {"repo": "black-forest-labs/flux-3-image-klein-bline", "file": "diffusion_models/x-bf16.safetensors",
               "alt_build": alt}
        doc = {"downloads": {"x-bf16.safetensors": ent},
               "cells": [{"tag": "c", "options": {"files": {"dit": "x-bf16.safetensors"}}}]}
        saved = (huggingface_hub.hf_hub_download, builders.build_file)
        huggingface_hub.hf_hub_download, builders.build_file = hub, build
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                try:
                    out = FF.resolve(doc, root / "ff_alt")
                except GatedRepoError:
                    out = None
                bare = {"downloads": {"x-bf16.safetensors": {k: v for k, v in ent.items() if k != "alt_build"}},
                        "cells": doc["cells"]}
                try:
                    FF.resolve(bare, root / "ff_alt2")
                    raised = False
                except GatedRepoError:
                    raised = True
        finally:
            huggingface_hub.hf_hub_download, builders.build_file = saved
        if out is None or calls != [(alt, None, "x-bf16.safetensors")] or not \
                str(out["cells"][0]["options"]["files"]["dit"]).endswith("x-bf16.safetensors") or not raised:
            failures.append(f"fetch_files: a refused gated download is not built with the card's alt_build (or a "
                            f"refusal without one did not raise): calls {calls}, raised {raised}")
    except Exception as e:  # noqa: BLE001
        failures.append(f"fetch_files alt_build check raised {type(e).__name__}: {e}")


GUARD_GOLDEN_DEFAULT = C.WS / "wt_gpu_guard_a" / "studio" / "backend" / "tests" / "fixtures" / \
    "diffusion_gpu_lever_golden.json"


def golden_compat_checks(failures: list) -> None:
    """levers.py reads the Studio guard golden (unslothai/unsloth#19390), whose cells keep growing (selected INT8 GEMM
    tile per shape, per-ordinal profiles, graph-install state). (a) A cell in a format this reader does not know is an
    INFO line, never a crash, a GOLDEN MISS or a GOLDEN EXTRA; dict profiles and a list-shaped cells block load.
    (b) The CURRENT golden from the guard branch (``DBENCH_LEVER_GOLDEN``, else the wt_gpu_guard_a worktree) loads,
    every cell parses, and golden_diff runs for every profile x family in it; skipped with a message when absent."""
    import copy

    import levers as LV

    try:
        g = copy.deepcopy(MINI_GOLDEN)
        fp = {"profile": "l4", "family": "minimax-h3", "pinned": [],
              "levers": {"int8_attention": {"on": True, "modules": 52}, "attention_backend": {"on": True, "cfg": "x"}}}
        for bad in ({"cfg": "auto", "why": "no on key"}, "on", {"on": "maybe"}, {"on": True, "engaged": {"a": 1}}, 7):
            g["cells"]["l4.minimax-h3.int8_attn_auto"] = bad
            g["cells"]["l4.minimax-h3.sdpa_backend"] = bad
            try:
                rows = LV.golden_diff(g, fp)
            except Exception as e:  # noqa: BLE001
                failures.append(f"golden_diff crashed on an unknown cell format {bad!r}: {type(e).__name__}: {e}")
                continue
            kinds = {r[1]: r[0] for r in rows}
            if any(kinds.get(k) != "INFO" for k in ("l4.minimax-h3.int8_attn_auto", "l4.minimax-h3.sdpa_backend")) \
                    or any(r[0] in ("GOLDEN_MISS", "GOLDEN_EXTRA") for r in rows):
                failures.append(f"golden_diff: an unknown cell format {bad!r} is not a lone INFO line: {rows}")
        # new keys on a known cell (the guard's per-shape tile, graph-install state) still parse and still diff
        g["cells"]["l4.minimax-h3.int8_attn_auto"] = {"on": True, "cfg": None, "tile": "256x128x128", "graph": "ok"}
        if LV.parse_golden_cell(g["cells"]["l4.minimax-h3.int8_attn_auto"])[1]:
            failures.append("parse_golden_cell rejects a known cell that carries extra keys")
        fp_off = {**fp, "levers": {"int8_attention": {"on": False}}}
        if not any(r[0] == "GOLDEN_MISS" for r in LV.golden_diff(g, fp_off)):
            failures.append("golden_diff: an extra key on a known cell hid the GOLDEN MISS")
        # golden v6+: a dual-DiT MoE cell lists each expert's engaged steps; an item every expert has is expected as
        # before, one an expert lost is a per-expert INFO line (never an expectation of "on" from the union), and
        # a malformed experts value is an unknown format
        gw = {"profiles": MINI_GOLDEN["profiles"], "cells": {
            "l4.wan2.2-t2v-a14b.autoopt": {"on": True, "cfg": "dtype=bfloat16", "engaged": ["compiled", "tf32"],
                                           "experts": [["compiled", "tf32"], ["tf32"]]}}}
        fpw = {"profile": "l4", "family": "wan2.2-t2v-a14b", "pinned": [],
               "levers": {"compiled": {"on": False}, "tf32": {"on": True}}}
        ex = LV.golden_expect(gw, fpw)
        rows = LV.golden_diff(gw, fpw)
        comp = [r for r in ex if r[1] == "compiled"]
        if not (len(comp) == 1 and comp[0][5] and comp[0][5].startswith("per-expert: compiled on 1 of 2")) or \
                not any(r[1] == "tf32" and r[2] is True and not r[5] for r in ex) or \
                [r[0] for r in rows] != ["INFO"] or rows[0][2] != "per-expert engagement":
            failures.append(f"golden experts: a step lost on one expert is not a per-expert INFO line: {ex} {rows}")
        gw["cells"]["l4.wan2.2-t2v-a14b.autoopt"]["experts"] = [["compiled"], "tf32"]
        if not LV.parse_golden_cell(gw["cells"]["l4.wan2.2-t2v-a14b.autoopt"])[1]:
            failures.append("parse_golden_cell accepted a malformed per-expert list")
        # dict profiles, a list-shaped cells block
        g2 = {"profiles": {"l4": {"name": "NVIDIA L4", "arch": "sm89"}, "fake": {"name": "X", "synthetic": True},
                           "odd": 5},
              "cells": [{"id": k, **v} for k, v in MINI_GOLDEN["cells"].items() if isinstance(v, dict)]}
        if LV.golden_profiles(g2) != {"NVIDIA L4": "l4"} or set(LV.golden_cells(g2)) != \
                {k for k, v in MINI_GOLDEN["cells"].items() if isinstance(v, dict)}:
            failures.append(f"golden_profiles / golden_cells: dict profiles or a list cells block not read: "
                            f"{LV.golden_profiles(g2)}")
    except Exception as e:  # noqa: BLE001
        failures.append(f"golden compat checks crashed: {type(e).__name__}: {e}")

    path = Path(os.environ.get("DBENCH_LEVER_GOLDEN") or GUARD_GOLDEN_DEFAULT)
    if not path.is_file():
        print(f"SKIP guard golden check: {path} not found (set DBENCH_LEVER_GOLDEN to the unslothai/unsloth#19390 "
              "studio/backend/tests/fixtures/diffusion_gpu_lever_golden.json)")
        return
    try:
        g = LV.load_golden(str(path))
        rep = LV.golden_parse_report(g)
        if rep["problems"] or not rep["cells"]:
            failures.append(f"guard golden {path}: {len(rep['problems'])} of {rep['cells']} cells do not parse, "
                            f"first {rep['problems'][:5]}")
        if not rep["profile_names"]:
            failures.append(f"guard golden {path}: no device profile read from {rep['profiles']} profiles")
        pids = {cid.split(".", 1)[0] for cid in LV.golden_cells(g)}
        fams = {cid.split(".")[1] for cid in LV.golden_cells(g) if cid.count(".") >= 2}
        lev = {"int8_attention": {"on": False}, "attention_backend": {"on": True, "cfg": "_native_flash"},
               "transformer_quant": {"on": True, "cfg": "int8_dynamic"}, "int8_gemm_cutlass": {"on": False}}
        n = 0
        for pid in sorted(pids):
            for fam in sorted(fams):
                for off in (False, True):
                    LV.golden_diff(g, {"profile": pid, "family": fam, "offload": off, "pinned": [], "levers": lev})
                    n += 1
        print(f"guard golden {path}: {rep['parsed']}/{rep['cells']} cells parse, {rep['profile_names']} device "
              f"profiles, golden_diff ran for {n} profile x family x offload cases")
    except SystemExit as e:
        failures.append(f"guard golden {path}: load_golden refused it: {e}")
    except Exception as e:  # noqa: BLE001
        failures.append(f"guard golden {path}: {type(e).__name__}: {e}")



# The R7 / R8 tester rounds: R7 (Studio 1fe75adde2e) served every timed int8 image render from the CUTLASS GEMM it
# raced at load; R8 (15b1f60266e, #19308) deferred that race to an idle spell its back-to-back client never left, so
# every timed image render ran Triton (1-7% slower) while the load-time fingerprint matched. R8 fixed the Ada H3 video
# INT8 attention loss of R7 and added a 4-step exact start (the 3090 lost 4 of 20 INT8 attention steps per clip).
TESTER_FIXTURE = HERE / "fixtures" / "tester_r7_r8_logs.json"
# (renders before the timed ones, timed renders) per fixture cell, as the tester's plans ran them
TESTER_FIXTURE_CADENCE = {"K1": (3, 3), "Q1": (3, 3), "T1": (3, 3), "KB": (2, 3), "HI": (2, 3), "Q3": (2, 3),
                          "H1_ada": (2, 2), "H1_3090": (2, 2)}


def timed_kernel_selftest(root: Path, failures: list, verbose: bool = False) -> list:
    """Each timed-render check against canned R7 / R8 server-log snippets (fixtures/tester_r7_r8_logs.json), the
    preflight row built from them, the cadence and verdict-cache rules and the tester's render counts. Returns the
    per-cell verdict lines (printed with --timed-kernels)."""
    import levers as LV
    import plan as PL
    import timed_kernels as TK

    lines = []
    try:
        logs = json.loads(TESTER_FIXTURE.read_text())["logs"]
    except Exception as exc:  # noqa: BLE001
        failures.append(f"timed kernels: fixture unreadable: {type(exc).__name__}: {exc}")
        return lines

    def rec(role, ev, step = 1.0, gaps = (0.02, 0.03, 0.01, 0.04, 0.02), caches = "empty", timed = 3, mode = "back_to_back"):
        return {"cell": {"width": 64, "height": 64, "steps": 6, "family": "fakefam", "variant": "int8",
                         "options": {"preflight_role": role, "cadence": mode,
                                     "preflight": {"workload": "K1", "n_new": 3, "n_warm": 2}}},
                "arm": {"stack": "studio", "comparison": "c1", "label": f"s_int8_{role}"}, "verdict": "ok",
                "timing": {"step_s_polled_median": step}, "target": {"name": "colab:L4", "vm_id": "vm1"},
                "gpu": {"name": "NVIDIA L4", "uuid": "GPU-a"}, "telemetry": {"sm_mhz_mean": 1500.0},
                "cadence": {"mode": mode, "gaps_s": list(gaps), "max_gap_s": max(gaps), "timed_renders": timed},
                "verdict_caches": {"state": caches}, "timed_kernels": ev}

    def row_of(base_ev, head_ev, **kw):
        hk = {k[5:]: v for k, v in kw.items() if k.startswith("head_")}
        bk = {k[5:]: v for k, v in kw.items() if k.startswith("base_")}
        rows = LV.preflight_rows([rec("base", base_ev, **bk), rec("base", base_ev, **{**bk, "step": bk.get("step", 1.0) * 1.005}),
                                  rec("head", head_ev, **hk), rec("head", head_ev, **hk)])
        return rows[0]

    try:
        for cell_id, (pre, nt) in TESTER_FIXTURE_CADENCE.items():
            r7 = TK.evidence(logs[f"r7/{cell_id}"], pre, nt)
            r8 = TK.evidence(logs[f"r8/{cell_id}"], pre, nt)
            video = cell_id.startswith("H1")
            # the R7 / R8 run on its own (head-only checks), and the preflight row base R7 vs head R8 / R7
            own7, own8 = TK.problems(r7), TK.problems(r8)
            row78, row77 = row_of(r7, r8), row_of(r7, r7)
            got7 = "PASS" if not own7 and not row77["blocks_handover"] else "FAIL"
            got8 = "FAIL" if (own8 or row78["blocks_handover"]) else "PASS"
            lines.append(f"{cell_id:8s} R7 {TK.describe(r7):44s} -> {got7} | R8 {TK.describe(r8):44s} -> {got8}"
                         + (f" ({'; '.join(f for f in row78['flags'])[:160]})" if got8 == "FAIL" else ""))
            if got7 != "PASS":
                failures.append(f"timed kernels {cell_id}: R7 must PASS, got {own7} {row77['flags']}")
            if not video and (got8 != "FAIL" or not own8 or r8.get("gemm") != "pending"):
                failures.append(f"timed kernels {cell_id}: R8 image cell must FAIL on the starved CUTLASS race: "
                                f"{TK.describe(r8)} {own8} {row78['flags']}")
            if not video and not any(f.startswith("KERNEL LOST ON HEAD int8 GEMM") for f in row78["flags"]):
                failures.append(f"timed kernels {cell_id}: base R7 vs head R8 did not flag the lost CUTLASS GEMM")
            if cell_id == "H1_ada" and (got8 != "PASS" or (r8.get("attention") or {}).get("int8_steps") != 16
                                        or (r7.get("attention") or {}).get("engaged") is not False):
                failures.append(f"timed kernels H1 Ada: R8 must PASS (INT8 attention 0 -> 16 of 20 steps): "
                                f"{TK.describe(r7)} / {TK.describe(r8)} {row78['flags']}")
            if cell_id == "H1_3090" and not any("INT8 attention steps per render" in f for f in row78["flags"]):
                failures.append(f"timed kernels H1 3090: the 4-step exact start (20 -> 16 INT8 steps) not flagged: "
                                f"{row78['flags']}")

        # the fixed build (#19547): the race runs before render 3 when renders come back to back
        fixed_lines = [
            '{"event": "diffusion.int8_gemm: 2 render(s) ran back to back on the Triton int8 GEMM with the CUTLASS '
            'race pending; this render ran the race first"}',
            '{"event": "diffusion.int8_gemm: deferred CUTLASS race done on cuda:0 in 30.10 s: 4 of 4 weight shape(s) '
            'won; renders after each win re-record their CUDA graphs on it"}']

        def inject(text: str, render_idx: int) -> str:
            out, ends, placed = [], 0, False
            for ln in text.splitlines():
                if not placed and ends == render_idx and '"image_generation_progress"' in ln:
                    out += fixed_lines
                    placed = True
                out.append(ln)
                if '"request_completed"' in ln and '/generate' in ln:
                    ends += 1
            return "\n".join(out) + "\n"

        k1 = TK.evidence(inject(logs["r8/K1"], 2), 3, 3)  # race in render 3 = the last warm-up
        kb = TK.evidence(inject(logs["r8/KB"], 2), 2, 3)  # render 3 = KB's first timed render
        if k1.get("gemm") != "cutlass" or TK.problems(k1) or row_of(TK.evidence(logs["r7/K1"], 3, 3), k1)["blocks_handover"]:
            failures.append(f"timed kernels: the fixed build's K1 (race before render 3, 2 warm-ups) must PASS: "
                            f"{TK.describe(k1)} {TK.problems(k1)}")
        if kb.get("gemm") != "race_in_timed" or kb.get("race_in_timed") != 1 or not TK.problems(kb):
            failures.append(f"timed kernels: a race paid inside timed render 1 (KB, 1 warm-up) not flagged: "
                            f"{TK.describe(kb)}")
        idle = TK.evidence(logs["r8/K1"], 3, 3, race_status = {"before_timed": {"state": "done"}, "after_timed": {"state": "done"}})
        if idle.get("gemm") != "cutlass" or idle.get("source") != "status":
            failures.append(f"timed kernels: Studio's deferred_race_status did not decide the GEMM state: {idle}")
        starved = TK.evidence(logs["r7/K1"], 3, 3, race_status = {"before_timed": {"state": "pending"},
                                                                  "after_timed": {"state": "pending"}})
        if starved.get("gemm") != "pending":
            failures.append(f"timed kernels: deferred_race_status pending through the timed renders not STARVED: {starved}")
        if not TK.evidence(logs["r7/K1"], 3, 9).get("incomplete"):
            failures.append("timed kernels: a log with fewer renders than planned was not marked incomplete")
        # in-process runs: the bench's own render markers around captured lines
        mk = TK.marked_log([(["diffusion.int8_gemm: CUTLASS race of 3 weight shape(s) on cuda:0 runs after the "
                              "first image; until then they run the Triton kernel"], [])] + [([], [])] * 4)
        if TK.evidence(mk, 2, 3).get("gemm") != "pending":
            failures.append("timed kernels: a marked in-process log with a pending race was not STARVED")

        # (4) the steady-state gate fires with no lever check; (1) cadence; (2) verdict caches
        r7 = TK.evidence(logs["r7/K1"], 3, 3)
        slow = row_of(r7, r7, head_step = 1.05)
        if slow["timing"] != "SLOWER" or not slow["blocks_handover"] or any(f.startswith("KERNEL") for f in slow["flags"]):
            failures.append(f"timed kernels: head 5% slower with the same kernels not SLOWER: {slow['timing']} {slow['flags']}")
        gap = row_of(r7, r7, head_gaps = (0.02, 2.6, 0.01))
        if not gap["blocks_handover"] or not any(f.startswith("CADENCE head") for f in gap["flags"]):
            failures.append(f"timed kernels: a 2.6 s idle gap in a back-to-back run not flagged: {gap['flags']}")
        cache = row_of(r7, r7, base_caches = "not_empty")
        if not cache["timing"].startswith("UNDECIDED"):
            failures.append(f"timed kernels: a base arm with a non-empty verdict cache was decided: {cache['timing']}")
        few = row_of(r7, r7, head_timed = 1)
        if not few["timing"].startswith("UNDECIDED"):
            failures.append(f"timed kernels: one timed render (tester runs 3) was decided: {few['timing']}")
        gapped = row_of(r7, r7, head_gaps = (3.0, 3.0), head_mode = "gapped", base_gaps = (3.0, 3.0),
                        base_mode = "gapped")
        if gapped["blocks_handover"]:
            failures.append(f"timed kernels: the gapped cadence option was refused: {gapped['flags']} {gapped['timing']}")
        ok_row = row_of(r7, r7)
        if ok_row["blocks_handover"] or ok_row["timing"] != "TIE":
            failures.append(f"timed kernels: identical R7 arms blocked: {ok_row['timing']} {ok_row['flags']}")

        # the tester's render counts reach the cells (cold + its warm-ups + its timed renders)
        pkg = root / "pkg_cadence"
        (pkg / "bench").mkdir(parents = True, exist_ok = True)
        (pkg / "plans").mkdir(exist_ok = True)
        (pkg / "bench" / "configs.json").write_text(json.dumps({"studio": {
            "klein": {"load": {"model_path": "black-forest-labs/flux-3-image-klein"}, "gen": {"enhance_prompt": False}},
            "klein_base": {"load": {"model_path": "black-forest-labs/flux-3-image-klein-base"}},
            "h3_video": {"load": {"model_path": "MiniMaxAI/MiniMax-H3"}, "gen": {"fps": 24}}}}))
        (pkg / "bench" / "bench.py").write_text(
            "WORKLOADS = {\n"
            "    'K1': dict(model = 'klein', w = 1024, h = 1024, steps = 16, guidance = 1.0, label = 'k'),\n"
            "    'KB': dict(model = 'klein', w = 1024, h = 1024, steps = 50, guidance = 3.5, label = 'kb'),\n"
            "    'H1': dict(model = 'h3', w = 960, h = 544, steps = 20, frames = 124, guidance = 1.0, label = 'h'),\n}\n")
        (pkg / "plans" / "r8_studio.txt").write_text(
            "--stack studio --config klein --workload K1 --gpu 0 --n-warm 2 --n-new 3 --tag r8m1\n"
            "--stack studio --config klein_base --workload KB --gpu 0 --n-warm 1 --n-new 3 --tag r8m1\n"
            "--stack studio --config h3_video --workload H1 --gpu 0 --n-warm 1 --n-new 2 --tag r8m1\n")
        req = PL.preflight_request(str(pkg), "a" * 40, "b" * 40, ["colab:A100-40"], None)
        plan = PL.build_plan(req, PL.load_cards(sorted({m["family"] for m in req["models"]}), None))
        want = {"flux.3-klein": (3, 3), "flux.3-klein-base": (2, 3), "minimax-h3": (2, 2)}
        for c in plan["cells"]:
            if c["options"].get("preflight_role") and c["family"] in want:
                if (c.get("warmup"), c.get("n")) != want[c["family"]] or c["options"].get("cadence") != "back_to_back" \
                        or not c["options"].get("clear_verdict_caches"):
                    failures.append(f"timed kernels plan: {c['family']} warmup/n {(c.get('warmup'), c.get('n'))}, "
                                    f"want {want[c['family']]}; cadence {c['options'].get('cadence')}")
                    break
        g = PL.preflight_request(str(pkg), "a" * 40, "b" * 40, ["colab:A100-40"], ["K1"], cadence = "gapped")
        if any(a["options"].get("gap_s") != PL.PREFLIGHT_GAP_S for a in g["arms"]):
            failures.append("timed kernels plan: --cadence gapped did not set the idle gap")

        # run_cell end to end (fake Studio, in-process log tap): back to back with no gap, the timed renders' kernel
        # evidence from its own render markers, and the preflight row on those records
        recs = []
        for role, lines_ in (("base", ["diffusion.int8_gemm: 228 int8 Linear(s) on cuda:0 run the prebuilt CUTLASS "
                                       "GEMM (3 weight shape(s) won the race against the Triton kernel)"]),
                             ("head", ["diffusion.int8_gemm: CUTLASS race of 3 weight shape(s) on cuda:0 runs after "
                                       "the first image; until then they run the Triton kernel"])):
            for i in range(2):
                c = cell(f"tk_{role}{i}", "studio", "int8", n = 3, cadence = "back_to_back", clear_verdict_caches = True,
                         log_lines = lines_, preflight_role = role, preflight = {"workload": "K1", "n_new": 3})
                c["warmup"] = 3
                c["options"]["arm"].update({"comparison": "tk", "label": f"s_int8_{role}"})
                recs.append(run_cell(c, root / "tk_e2e"))
        cad = recs[2].get("cadence") or {}
        tkh = recs[2].get("timed_kernels") or {}
        if cad.get("mode") != "back_to_back" or cad.get("max_gap_s", 9) > 0.5 or len(cad.get("gaps_s") or []) != 5 \
                or tkh.get("gemm") != "pending" or (recs[0].get("timed_kernels") or {}).get("gemm") != "cutlass":
            failures.append(f"timed kernels run_cell: cadence {cad} head {tkh.get('gemm')} base "
                            f"{(recs[0].get('timed_kernels') or {}).get('gemm')}")
        e2e = LV.preflight_rows(recs)
        if not e2e or not any(f.startswith("KERNEL LOST ON HEAD int8 GEMM") for f in e2e[0]["flags"]):
            failures.append(f"timed kernels run_cell: preflight row did not flag head's starved race: "
                            f"{e2e and e2e[0]['flags']}")

        # run_cell: the verdict cache of this run's Studio home is emptied, nothing else
        import run_cell as RC

        home = root / "vc_home"
        for d in ("cache/diffusion_int8_cutlass", "cache/diffusion_int8_attention", "cache/other", "keep"):
            (home / d).mkdir(parents = True, exist_ok = True)
        (home / "cache" / "diffusion_verdicts.json").write_text("{}")
        st = RC._clear_verdict_caches({"options": {"studio_home": str(home)}})
        left = sorted(p.name for p in (home / "cache").iterdir())
        if st.get("state") != "empty" or left != ["other"] or not (home / "keep").is_dir():
            failures.append(f"timed kernels: verdict caches not cleared exactly: {st} {left}")
    except Exception as exc:  # noqa: BLE001 - a crash in a control is its failure
        import traceback as _tb

        failures.append(f"timed kernels: {type(exc).__name__}: {exc} {_tb.format_exc()[-600:]}")
    if verbose:
        for ln in lines:
            print(ln)
    return lines


def concurrency_checks(root: Path, failures: list) -> None:
    """The concurrent-clients mode and the serving-engine backends, each with a negative control:
    throughput math on known times; the fake serving queue (serial vs batching) through run_cell, the N-client
    scheduler (N in flight, unique prompt + seed per request), the cache-bust (a reused request must be caught as a
    baseline-UI cache hit), the baseline UI backend's per-prompt state across threads; NOT_RUN for a backend with no
    concurrent path and for a model an engine does not support (plan and run_cell); a cross-VM throughput pair
    refused; plan cells keyed by level; the engines' launch flags (batching arms, caches off) and venv isolation."""
    import concurrency as K
    import engines as E
    import plan as PL
    import throughput_report as TR

    base = root / "concurrency"
    wipe(base)
    base.mkdir(parents = True, exist_ok = True)

    # 1. throughput math on known times: 2 clients, 6 requests completing every 0.5 s after a 1 s ramp
    reqs = [{"ok": True, "t_submit": 0.0 if i < 2 else 0.5 * i, "t_start": 0.1 * i, "t_done": 1.0 + 0.5 * i}
            for i in range(6)]
    tp = K.throughput(reqs, 2)
    # window: completion 2 (t=1.5) to completion 6 (t=3.5) -> 4 outputs / 2 s = 120 / min
    if tp.get("per_min") != 120.0 or tp["window"]["outputs"] != 4:
        failures.append(f"concurrency: throughput math {tp.get('per_min')} / {tp.get('window')} != 120 / 4 outputs")
    if abs(tp["latency_s"]["p50"] - 1.0) > 1e-9 or abs(tp["latency_s"]["p95"] - 1.375) > 1e-9:
        failures.append(f"concurrency: latency percentiles wrong {tp['latency_s']}")
    if K.throughput(reqs[:2], 2).get("flag") is None:
        failures.append("concurrency: a window with no completion after the ramp-up was not flagged")
    # a request whose submit() raised has no stack stamp (t_submit None): it counts as failed, never a TypeError
    tpf = K.throughput(reqs + [{"ok": False, "t_submit": None, "t_start": None, "t_done": None,
                                "error": "ConnectionError: refused"}], 2)
    if tpf.get("failed") != 1 or tpf.get("per_min") != 120.0:
        failures.append(f"concurrency: an unstamped failed request broke the window: {tpf}")

    # requests <= clients and the server coalesces the wave: 16 completions at 10.000-10.015 s are no steady window;
    # the overall rate (16 / 10.015 s = 95.86 / min) is reported, flagged, and marked not steady
    _co = [{"ok": True, "t_submit": 0.0, "t_start": None, "t_done": 10.0 + 0.001 * i} for i in range(16)]
    _tco = K.throughput(_co, 16)
    if abs((_tco.get("per_min") or 0) - 95.86) > 0.05 or _tco.get("steady") is not False or not _tco.get("flag"):
        failures.append(f"concurrency: a coalesced single wave was read as a steady rate: {_tco.get('per_min')} "
                        f"steady={_tco.get('steady')}")

    class _RaisingSubmit:
        def submit(self, row, steps):
            raise ConnectionError("refused before any handle")

        def wait(self, h):
            raise AssertionError("never reached")

    _ent = K.run_clients(_RaisingSubmit(), [{"id": "z", "seed": 1, "prompt": "x"}], 1, 1, timeout_s = 30)
    if _ent[0]["error"] is None or _ent[0].get("t_submit") is None or _ent[0].get("t_failed") is None:
        failures.append(f"concurrency: a submit() that raised left no client stamps: {_ent[0]}")
    rows = K.request_rows([{"id": "a", "seed": 1, "prompt": "x"}, {"id": "b", "seed": 2, "prompt": "y"}], 5)
    if len({(r["id"], r["seed"], r["prompt"]) for r in rows}) != 5 or len({r["seed"] for r in rows}) != 5:
        failures.append(f"concurrency: request_rows did not give 5 unique prompt + seed requests: {rows}")
    if len({(r["prompt"], r["seed"]) for r in K.request_rows(rows[:2], 5, unique = False)}) != 2:
        failures.append("concurrency: the unique=False negative control did not reuse rows")

    def conc_cell(tag, n, bmax = 1, delay = 0.0, vm = "vm1", **opts):
        o = {"concurrency": n, "requests": 4 * n, "fake_server": {"batch_max": bmax, "service_s": 0.04,
             "batch_scale": 0.25, "batch_delay_s": delay}, "arm": {"stack": "fake", "comparison": f"fake_c{n}",
             "label": tag.rsplit("__", 1)[0]}}
        o.update(opts)
        c = cell(tag, "fake", vm = vm, n = 2, **o)
        c["short_n"] = 0
        return c

    try:
        # a warm-up wave past concurrency_timeout_s: the clients stop submitting (a sleeping backend shows no submit
        # after run_clients returns) and the cell is BROKEN, never a measured window behind live warm-up workers
        class _SleepyH:
            def __init__(self, row):
                self.row, self.t_submit, self.t_done, self.t_start, self.facts = row, time.time(), None, None, {}

        class _Sleepy:
            calls = 0

            def submit(self, row, steps):
                _Sleepy.calls += 1
                return _SleepyH(row)

            def wait(self, h):
                time.sleep(0.4)
                return "img"
        _wst: dict = {}
        K.run_clients(_Sleepy(), [{"id": f"w{i}", "seed": i, "prompt": "x"} for i in range(8)], 1, 2, timeout_s = 0.5,
                      drain_s = 2.0, status = _wst)
        _n_ret = _Sleepy.calls
        time.sleep(1.0)
        if _Sleepy.calls != _n_ret or not _wst.get("timed_out") or _wst.get("live_workers") or \
                _wst.get("not_submitted", 0) < 1:
            failures.append(f"concurrency: clients kept submitting after the deadline ({_n_ret} -> {_Sleepy.calls}) or "
                            f"the status is wrong: {_wst}")
        # an open loop spends ONE timeout_s on dispatch and joins (arrivals 0 / 0.1 / 0.2 s, timeout 0.21 s, no drain)
        _t_ol = time.time()
        K.run_clients(_Sleepy(), [{"id": f"o{i}", "seed": i, "prompt": "x"} for i in range(3)], 1, 3,
                      arrival = {"rate_per_min": 600}, timeout_s = 0.21, drain_s = 0)
        if time.time() - _t_ol > 0.35:
            failures.append(f"concurrency: an open loop ran {time.time() - _t_ol:.3f} s past a 0.21 s timeout")
        _trc = conc_cell("trl__4", 4)
        _trc["options"]["arm"]["purpose"] = "trial"
        _trr = run_cell(_trc, base)
        if _trr.get("throughput") or any(q.get("kind") == "conc" for q in _trr.get("requests") or []):
            failures.append("concurrency: a trial cell from an older plan still ran a concurrent window")
        wto = run_cell(conc_cell("wto__4", 4, concurrency_timeout_s = 0.01), base)
        if wto["verdict"] != "BROKEN" or "warm-up" not in str(wto.get("reason")):
            failures.append(f"concurrency: a warm-up past its timeout was not BROKEN: {wto['verdict']} {wto.get('reason')}")
        # the post-warm-up cooldown (the last pre-window temperature gate) timing out after a passing start gate: the
        # cell is VOID, never an ok window; all gates passing is the negative control
        import run_cell as _RC
        import telemetry as _T

        def cool_run(tag, fail_last):
            calls: list = []

            def fake_cool(device, target_c, **k):
                calls.append(target_c)
                return {"gate": "ok", "temp_c": 50.0, "target_c": target_c, "waited_s": 0.0}
            saved_c, saved_v = _T.cooldown, _RC.C.visible_gpu
            _T.cooldown, _RC.C.visible_gpu = fake_cool, (lambda: "0")
            try:
                n_ok = None
                if fail_last:
                    run_cell(conc_cell(tag + "probe__4", 4, cool_to_c = 60, foreign_wait = False), base)
                    n_ok, calls[:] = len(calls), []

                    def fake_cool(device, target_c, **k):  # noqa: F811
                        calls.append(target_c)
                        g = "timeout" if len(calls) == n_ok else "ok"
                        return {"gate": g, "temp_c": 75.0 if g == "timeout" else 50.0, "target_c": target_c,
                                "waited_s": 0.0}
                    _T.cooldown = fake_cool
                return run_cell(conc_cell(tag + "__4", 4, cool_to_c = 60, foreign_wait = False), base)
            finally:
                _T.cooldown, _RC.C.visible_gpu = saved_c, saved_v
        cool_bad, cool_ok = cool_run("cwb", True), cool_run("cwo", False)
        cw = (cool_bad.get("throughput") or {}).get("cooldown_after_warmup") or {}
        if cw.get("gate") != "timeout" or (cool_bad.get("gate") or {}).get("gate") != "ok" \
                or cool_bad["verdict"] == "ok" or "post-warm-up cooldown" not in str(cool_bad.get("reason")):
            failures.append(f"concurrency: a timed-out post-warm-up cooldown still gave {cool_bad['verdict']} "
                            f"(start gate {(cool_bad.get('gate') or {}).get('gate')}, after warm-up {cw.get('gate')}, "
                            f"reason {cool_bad.get('reason')})")
        if cool_ok["verdict"] != "ok":
            failures.append(f"concurrency: passing cooldown gates gave {cool_ok['verdict']} {cool_ok.get('reason')}")
        import report as _RPg
        if not _RPg.gate_problems(cool_bad):
            failures.append("report: gate_problems missed a timed-out post-warm-up cooldown")
        serial1 = run_cell(conc_cell("ser__1", 1), base)
        serial4 = run_cell(conc_cell("ser__4", 4), base)
        batch4 = run_cell(conc_cell("bat__4", 4, bmax = 4, delay = 0.01), base)
        for r in (serial1, serial4, batch4):
            if r["verdict"] != "ok":
                failures.append(f"concurrency: {r['tag']} {r['verdict']} {r.get('reason')}")
        t1, t4, tb = (r.get("throughput") or {} for r in (serial1, serial4, batch4))
        want = 60.0 / 0.04  # one emulated GPU, one request per 0.04 s
        for name, t in (("serial N=1", t1), ("serial N=4", t4)):
            if not t.get("per_min") or abs(t["per_min"] - want) / want > 0.2:
                failures.append(f"concurrency: {name} {t.get('per_min')}/min, expected about {want:.0f}")
        if not t4.get("latency_s", {}).get("p50") or t4["latency_s"]["p50"] < 3 * 0.04:
            failures.append(f"concurrency: serial N=4 p50 latency {t4.get('latency_s')} shows no queueing")
        if not (t4.get("queue_wait_s") or {}).get("p50") or t4["queue_wait_s"]["p50"] < 0.04:
            failures.append(f"concurrency: serial N=4 queue wait {t4.get('queue_wait_s')} not measured")
        want_b = 4 / (0.01 + 0.04 * 1.75) * 60
        if not tb.get("per_min") or tb["per_min"] < 1.5 * t4.get("per_min", 1e9) or abs(tb["per_min"] - want_b) / want_b > 0.3:
            failures.append(f"concurrency: batching N=4 {tb.get('per_min')}/min, expected about {want_b:.0f} "
                            f"(serial {t4.get('per_min')})")
        if tb.get("observed_batch_max") != 4:
            failures.append(f"concurrency: the batching server never formed a batch of 4 ({tb.get('observed_batch_max')})")
        # the scheduler: exactly N in flight, N distinct clients, every request unique, media saved per request
        cr = [q for q in serial4["requests"] if q["kind"] == "conc"]
        events = sorted([(q["t_submit"], 1) for q in cr] + [(q["t_done"], -1) for q in cr])
        cur = peak = 0
        for _, dlt in events:
            cur += dlt
            peak = max(peak, cur)
        if peak != 4 or len({q["client"] for q in cr}) != 4 or len(cr) != 16:
            failures.append(f"concurrency: scheduler ran {peak} in flight over {len({q['client'] for q in cr})} "
                            f"clients for {len(cr)} requests (want 4 / 4 / 16)")
        if len({(q["id"], q["seed"]) for q in cr}) != 16 or len(serial4["media"]) != 16:
            failures.append("concurrency: requests not unique, or media missing")
        if serial4.get("timing", {}).get("new_s_median") is not None or any(q["kind"] == "new" for q in serial4["requests"]):
            failures.append("concurrency: a concurrent cell also ran single-client new renders")
        cw = [q for q in serial4["requests"] if q["kind"] == "warmup" and q.get("concurrent")]
        if len(cw) != 4 or (serial4["throughput"].get("warmup") or {}).get("requests") != 4 or \
                any(q["id"].startswith("warmup") for q in cr):
            failures.append(f"concurrency: the untimed concurrent warm-up round is missing or timed ({len(cw)} warm-ups)")
    except Exception as exc:  # noqa: BLE001
        import traceback

        failures.append(f"concurrency fake runs: {type(exc).__name__}: {exc} {traceback.format_exc()[-600:]}")
        return

    # 1b. batching must be SHOWN, compiles inside the window void, rejections are counted (not failures)
    try:
        b1 = run_cell(conc_cell("exp_b1__4", 4, bmax = 1, expect_batching = True), base)
        if b1["verdict"] == "ok" or "largest observed batch is 1" not in str(b1.get("reason")):
            failures.append(f"concurrency: a batching arm that never batched was not VOID: {b1['verdict']} {b1.get('reason')}")
        cg = run_cell(conc_cell("exp_cg__4", 4, bmax = 1, expect_batching = True,
                                studio_status = {"speed_optims": ["compiled", "cuda_graph"]}), base)
        if cg["verdict"] != "ok" or "CUDA-graph" not in str((cg.get("throughput") or {}).get("batching_note")):
            failures.append(f"concurrency: a CUDA-graph load was not reported serial (status-read) instead of VOID: "
                            f"{cg['verdict']} {cg.get('reason')} {(cg.get('throughput') or {}).get('batching_note')}")
        rs = run_cell(conc_cell("exp_rbs__4", 4, bmax = 1, expect_batching = True, studio_status = {
            "request_batching": {"mode": "serial", "reason": "CUDA graphs: every request renders alone"}}), base)
        rbs = (rs.get("throughput") or {})
        if rs["verdict"] != "ok" or "request_batching mode serial" not in str(rbs.get("batching_note")) or \
                ((rbs.get("request_batching") or {}).get("start") or {}).get("mode") != "serial":
            failures.append(f"concurrency: a load Studio declares serial (status.request_batching) was not reported "
                            f"serial with the field recorded: {rs['verdict']} {rs.get('reason')} {rbs.get('batching_note')}")
        ra = run_cell(conc_cell("exp_rba__4", 4, bmax = 1, expect_batching = True, studio_status = {
            "speed_optims": ["compiled", "cuda_graph"], "request_batching": {"mode": "any", "reason": None}}), base)
        if ra["verdict"] == "ok":  # negative control: the field, not the tier heuristic, decides
            failures.append("concurrency: request_batching mode any on a CUDA-graph tier did not void a batch-1 window")
        b4 = run_cell(conc_cell("exp_b4__4", 4, bmax = 4, delay = 0.01, expect_batching = True), base)
        if b4["verdict"] != "ok" or (b4["throughput"].get("warmup") or {}).get("waves") != [1, 2, 3, 4]:
            failures.append(f"concurrency: a batching arm's warm-up did not cover every batch size 1..4, or the arm "
                            f"failed: {b4['verdict']} {b4.get('reason')} {(b4['throughput'].get('warmup') or {})}")
        cw = run_cell(conc_cell("cmp_win__2", 2, log_per_render = ["Autotune Choices Stats: AUTOTUNE mm 1x2"],
                                log_after = 7), base)
        if cw["verdict"] == "ok" or "compile / autotune inside the timed window" not in str(cw.get("reason")):
            failures.append(f"concurrency: a compile inside the window was not VOID: {cw['verdict']} {cw.get('reason')}")
        rj = run_cell(conc_cell("rej__2", 2, reject_every = 3), base)
        t = rj.get("throughput") or {}
        if rj["verdict"] != "ok" or not t.get("rejected") or t.get("failed"):
            failures.append(f"concurrency: 409 rejections not counted apart from failures: {rj['verdict']} "
                            f"{rj.get('reason')} rejected={t.get('rejected')} failed={t.get('failed')}")
        late = [q for q in serial4["requests"] if q["kind"] == "conc" and q.get("t_done_backend") is not None
                and q["t_done"] + 1e-6 < q["t_done_backend"]]
        if late:
            failures.append("concurrency: t_done stamped before the backend's own completion")
    except Exception as exc:  # noqa: BLE001
        import traceback

        failures.append(f"concurrency evidence checks: {type(exc).__name__}: {exc} {traceback.format_exc()[-600:]}")

    # 2. cache-bust: the baseline-UI emulation serves a repeated (prompt, seed) from cache with cache_bust none
    try:
        pos = run_cell(conc_cell("cb_pos__2", 2, emulate = "blineui", cache_bust = "none", requests = 30), base)
        neg = run_cell(conc_cell("cb_neg__2", 2, emulate = "blineui", cache_bust = "none", requests = 30,
                                 concurrency_unique = False), base)
        if pos["verdict"] != "ok":
            failures.append(f"concurrency cache-bust positive control: {pos['verdict']} {pos.get('reason')}")
        if neg["verdict"] == "ok" or "cache" not in str(neg.get("reason")):
            failures.append(f"concurrency cache-bust NEGATIVE control not caught: {neg['verdict']} {neg.get('reason')}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"concurrency cache-bust: {type(exc).__name__}: {exc}")

    # 3. NOT_RUN: a backend with no concurrent path; an engine with no path for the model (run_cell + plan)
    try:
        nr = run_cell(C.merge_cell({}, {"tag": "sd_conc", "backend": "sdcpp", "kind": "image", "width": 64,
                                        "height": 64, "steps": 2, "prompts": "image_24", "n": 1,
                                        "options": {"concurrency": 2, "foreign_wait": False}}), base)
        if nr["verdict"] != "NOT_RUN" or "concurrent" not in str(nr.get("reason")):
            failures.append(f"concurrency: a non-concurrent backend was not NOT_RUN: {nr['verdict']} {nr.get('reason')}")
        for be in ("vllm_omni", "sglang_diffusion"):
            un = run_cell(C.merge_cell({}, {"tag": f"{be}_unsup", "backend": be, "kind": "image", "width": 64,
                                            "height": 64, "steps": 2, "prompts": "image_24", "n": 1,
                                            "model": "some/model", "options": {
                                                "concurrency": 2, "foreign_wait": False, "engine_supported": False,
                                                "engine_reason": "not in the engine's model registry"}}), base)
            if un["verdict"] != "NOT_RUN" or "registry" not in str(un.get("reason")):
                failures.append(f"concurrency: unsupported {be} model not NOT_RUN: {un['verdict']} {un.get('reason')}")
        import models as M

        zcard = json.loads(json.dumps(M.load_card("z-image-turbo")))
        zcard.pop("engines", None)  # the case under test: a card with no engine mapping (the real card now has one)
        klein = M.load_card("flux.2-klein-4b")
        unsup = json.loads(json.dumps(klein))
        unsup["family"] = "klein-unsupported"
        unsup["engines"] = {"sglang": {"supported": False, "reason": "no pipeline class"}}
        req = {"name": "conc_selftest", "revisions": {"unsloth_sha": "a" * 40, "zoo_sha": "b" * 40, "bline_ref": "v0"},
               "models": ["z-image-turbo", "flux.2-klein-4b", "klein-unsupported"],
               "arms": [{"stack": "studio", "format": "bf16"}, {"stack": "blineui", "format": "bf16"},
                        {"stack": "vllm_omni", "format": "bf16", "batching": "both"},
                        {"stack": "sglang", "format": "bf16", "batching": "both"}],
               "targets": ["colab:G4"], "concurrency": [1, 4], "concurrency_aa": [1], "repeats": 3, "n": 2,
               "warmup": 1, "parity": False}
        plan = PL.build_plan(req, {"z-image-turbo": zcard, "flux.2-klein-4b": klein, "klein-unsupported": unsup})
        nrs = plan["not_run"]
        if not any(x["family"] == "z-image-turbo" and "engines.vllm_omni" in x["reason"] for x in nrs):
            failures.append(f"concurrency plan: a card with no engine mapping was not NOT_RUN: {nrs}")
        if not any(x["family"] == "klein-unsupported" and "no pipeline class" in x["reason"] and x["arm"].startswith("sg")
                   for x in nrs):
            failures.append(f"concurrency plan: an engines.sglang supported:false card was not NOT_RUN: {nrs}")
        # 4. plan cells keyed by concurrency: ids per level, A/A level runs every arm twice, others once
        kc = [c for c in plan["comparisons"] if c["family"] == "flux.2-klein-4b"]
        if sorted(c.get("concurrency") for c in kc) != [1, 4] or not all(c["id"].endswith(f"_c{c['concurrency']}")
                                                                          for c in kc):
            failures.append(f"concurrency plan: comparisons not keyed by level: {[c['id'] for c in kc]}")
        cells = {c["tag"]: c for c in plan["cells"]}
        for c in kc:
            want_runs = 2 if c["concurrency"] == 1 else 1
            bad = {a: len(t) for a, t in c["runs"].items() if len(t) != want_runs}
            if bad or len(c["runs"]) != 5:
                failures.append(f"concurrency plan {c['id']}: runs per arm {bad or c['runs']} (want {want_runs}, 5 arms)")
            for tag in c["order"]:
                o = cells[tag]["options"]
                if o.get("concurrency") != c["concurrency"] or o.get("requests") != max(4 * c["concurrency"],
                                                                                         c["concurrency"] + 30):
                    failures.append(f"concurrency plan {tag}: options.concurrency / requests {o.get('concurrency')} "
                                    f"{o.get('requests')}")
                    break
                if cells[tag]["options"]["arm"]["stack"] == "studio" and cells[tag]["backend"] != "studio_http":
                    failures.append(f"concurrency plan {tag}: Studio arm not over HTTP ({cells[tag]['backend']})")
        # an engine arm's not_run_families plans it NOT_RUN for that model with the request's reason
        plan_nr = PL.build_plan({**req, "arms": [{**a, "not_run_families": {"flux.2-klein-4b": "hung in r2"}}
                                                 if a["stack"] == "sglang" else a for a in req["arms"]]},
                                {"z-image-turbo": zcard, "flux.2-klein-4b": klein, "klein-unsupported": unsup})
        if not any(x["family"] == "flux.2-klein-4b" and x["arm"].startswith("sg") and "hung in r2" in x["reason"]
                   for x in plan_nr["not_run"]) or any(
                cells_["options"]["arm"]["stack"] == "sglang" and cells_.get("family") == "flux.2-klein-4b"
                for cells_ in plan_nr["cells"]):
            failures.append("concurrency plan: not_run_families did not plan the arm NOT_RUN for that model")
        # a VM's trial cell is one single-client render, never a copied concurrent window
        _trials = [c for c in plan["cells"] if str(c.get("tag", "")).startswith("trial__")]
        if not _trials or any(k in c["options"] for c in _trials for k in ("concurrency", "requests", "expect_batching")):
            failures.append(f"concurrency plan: trial cells keep concurrent options: "
                            f"{[(c['tag'], c['options'].get('concurrency'), c['options'].get('requests')) for c in _trials]}")
        # an explicit "concurrency_aa": [] runs every arm once at every level (no fallback to lowest + highest)
        plan0 = PL.build_plan({**req, "concurrency_aa": []},
                              {"z-image-turbo": zcard, "flux.2-klein-4b": klein, "klein-unsupported": unsup})
        twice = {c["id"]: a for c in plan0["comparisons"] for a, t in c["runs"].items() if len(t) != 1}
        if twice:
            failures.append(f"concurrency plan: concurrency_aa [] still ran arms twice: {twice}")
        # an arm's aa_levels drops its repeat at other A/A levels; the other arms keep theirs
        plan1 = PL.build_plan({**req, "arms": [{**a, "aa_levels": [4]} if a["stack"] == "blineui" else a
                                              for a in req["arms"]]},
                              {"z-image-turbo": zcard, "flux.2-klein-4b": klein, "klein-unsupported": unsup})
        c1 = next(c for c in plan1["comparisons"] if c["family"] == "flux.2-klein-4b" and c.get("concurrency") == 1)
        runs1 = {a: len(t) for a, t in c1["runs"].items()}
        if any(n != (1 if a.startswith("c") else 2) for a, n in runs1.items()):
            failures.append(f"concurrency plan: aa_levels did not limit the A/A repeat to its arm: {runs1}")
        labels = {cells[t]["options"]["arm"]["label"] for c in kc for t in c["order"]}
        if not {"vo_bf16_bm1", "sg_bf16_bm1", "sg_bf16_bon"} <= labels or "vo_bf16_bon" in labels:
            failures.append(f"concurrency plan: engine batching arms wrong: {sorted(labels)}")
        if not any(x["family"] == "flux.2-klein-4b" and x["arm"] == "vo_bf16_bon" and "cannot batch" in x["reason"]
                   for x in nrs):
            failures.append("concurrency plan: vLLM-Omni batching-on for a pipeline without request batching was "
                            "not NOT_RUN")
        eng = [cells[t] for c in kc for t in c["order"] if cells[t]["backend"] in ("vllm_omni", "sglang_diffusion")]
        if not eng or not all(e["options"].get("engine_offline") and e["model"] == "black-forest-labs/FLUX.2-klein-4B"
                              for e in eng):
            failures.append("concurrency plan: engine cells lack the card's model or the offline flag")
    except Exception as exc:  # noqa: BLE001
        import traceback

        failures.append(f"concurrency NOT_RUN / plan: {type(exc).__name__}: {exc} {traceback.format_exc()[-800:]}")

    # 5. throughput table: equal-N comparison with an A/A band, and a cross-VM pair refused
    try:
        cmp_dir = base / "table"
        wipe(cmp_dir)
        recs = []
        for tag, vm, bmax, delay in (("s_bf16__k1p0", "vm1", 1, 0.0), ("s_bf16__k1p3", "vm1", 1, 0.0),
                                     ("sg_bf16_bon__k1p1", "vm1", 4, 0.01), ("sg_bf16_bon__k1p2", "vm1", 4, 0.01)):
            c = conc_cell(tag, 4, bmax = bmax, delay = delay)
            c["options"]["arm"] = {"stack": "studio" if tag.startswith("s_") else "sglang", "label": tag.split("__")[0],
                                   "comparison": "fam_c4"}
            r = run_cell(c, cmp_dir)
            recs.append((cmp_dir / tag, r, r["verdict"], []))
        tab = TR.table(recs, None, baseline = "studio")
        e = tab["comparisons"][0] if tab["comparisons"] else {}
        import report as _RP
        _seen = []
        _orig_table = TR.table
        TR.table = lambda *a, **kw: (_seen.append(kw.get("baseline")), _orig_table(*a, **kw))[1]
        try:
            _RP.build(cmp_dir, None, use_lpips = False, throughput_baseline = "sglang")
            _RP.build(cmp_dir, None, use_lpips = False)
        except Exception as exc:  # noqa: BLE001
            _seen.append(f"{type(exc).__name__}: {exc}")
        finally:
            TR.table = _orig_table
        if _seen != ["sglang", "studio"]:
            failures.append(f"report: --baseline did not reach the throughput table (baselines seen {_seen})")
        sg = next((a for a in e.get("arms") or [] if a["arm"] == "sg_bf16_bon"), {})
        if e.get("refused") or not sg.get("ratio_vs_base") or sg["ratio_vs_base"] < 1.5 or sg.get("verdict") != "faster" \
                or sg.get("band") is None:
            failures.append(f"concurrency table: batching arm not faster at equal N with a band: {sg}")
        if not any("Throughput" in ln for ln in TR.markdown(tab)):
            failures.append("concurrency table: markdown has no throughput section")
        y = json.loads(json.dumps(recs[2][1]))
        y["cell"]["variant"] = "int8"
        tab3 = TR.table(recs[:2] + [(recs[2][0], y, "ok", [])], None, baseline = "studio")
        a3 = next(a for a in tab3["comparisons"][0]["arms"] if a["arm"] == "sg_bf16_bon")
        if a3.get("ratio_vs_base") is not None or "different formats" not in str(a3.get("verdict")):
            failures.append(f"concurrency table: a ratio across formats (int8 vs bf16) was printed: {a3}")
        # an arm whose runs have no steady window gives no faster / slower, however large its ratio
        _ns = [json.loads(json.dumps(r)) for _, r, _, _ in recs]
        for _i in (2, 3):
            _ns[_i]["throughput"]["steady"] = False
        _nsa = next(a for a in TR.table([(recs[i][0], r, "ok", []) for i, r in enumerate(_ns)], None,
                                        baseline = "studio")["comparisons"][0]["arms"] if a["arm"] == "sg_bf16_bon")
        if _nsa.get("verdict") in ("faster", "slower") or "steady" not in str(_nsa.get("verdict")):
            failures.append(f"concurrency table: an arm with no steady window gave verdict {_nsa.get('verdict')}")
        # a record from before the field, windowed by the old requests <= clients rule, is not steady either
        _old = [json.loads(json.dumps(r)) for _, r, _, _ in recs]
        for _i in (2, 3):
            _old[_i]["throughput"].pop("steady", None)
            _old[_i]["throughput"]["window_rule"] = "requests <= clients: from the first completion"
        _oa = next(a for a in TR.table([(recs[i][0], r, "ok", []) for i, r in enumerate(_old)], None,
                                       baseline = "studio")["comparisons"][0]["arms"] if a["arm"] == "sg_bf16_bon")
        if _oa.get("verdict") in ("faster", "slower"):
            failures.append(f"concurrency table: an old requests <= clients window still gave {_oa.get('verdict')}")
        # device gate: an arm run (or a baseline run) whose GPU gate timed out / could not run never gives a verdict;
        # a passed gate is the negative control (the batching arm stays "faster")
        def gate_tab(which, gate):
            rs = [json.loads(json.dumps(r)) for _, r, _, _ in recs]
            rs[which]["gate"] = gate
            t = TR.table([(recs[i][0], r, "ok", []) for i, r in enumerate(rs)], None, baseline = "studio")
            return next(a for a in t["comparisons"][0]["arms"] if a["arm"] == "sg_bf16_bon")
        for which, gate in ((3, {"gate": "timeout", "foreign": {"reason": "busy", "util": 80, "max_util": 5}}),
                            (1, {"gate": "unavailable"}), (2, {"gate": "ok", "matrix": {"gate": "timeout"}})):
            ga = gate_tab(which, gate)
            if ga.get("verdict") != "VOID (GPU gate)" or not ga.get("gate_problem"):
                failures.append(f"concurrency table: run {which} with GPU gate {gate} still gave {ga.get('verdict')}")
        if gate_tab(3, {"gate": "ok"}).get("verdict") != "faster":
            failures.append("concurrency table: a passed GPU gate voided the ratio (negative control)")
        # cross-VM: the same comparison with one run on another VM must be refused, with no ratio printed
        x = dict(recs[2][1])
        x["target"] = {**(x.get("target") or {}), "vm_id": "vm2"}
        tab2 = TR.table(recs[:2] + [(recs[2][0], x, "ok", [])], None, baseline = "studio")
        if not tab2["refused"] or any(a.get("ratio_vs_base") for a in tab2["comparisons"][0]["arms"]):
            failures.append(f"concurrency table: a cross-VM pair was NOT refused: {tab2['refused']}")

        def cp(rec, **kw):
            r = json.loads(json.dumps(rec))
            tp = r.setdefault("throughput", {})
            tp["clocks"] = {**(tp.get("clocks") or {}), "sm_mhz_mean": kw.get("mhz", 2000.0),
                            "power_w_mean": kw.get("w", 590.0), "power_limit_w": 600.0,
                            "throttle_reasons": kw.get("thr", []), "temp_c_max": 60}
            if "lvl" in kw:
                r["cell"]["options"]["concurrency"] = kw["lvl"]
                for arm in (r["cell"]["options"].get("arm"), r.get("arm")):
                    if isinstance(arm, dict):
                        arm["comparison"] = f"fam_c{kw['lvl']}"
            if "tgt" in kw:
                r["target"] = {**(r.get("target") or {}), "name": kw["tgt"], "vm_id": "vm1"}
            return r

        # clocks: a throttled REPEAT (not the first run) must void the ratio; equal clocks are the negative control
        def clocks_tab(slow):
            rs = [cp(recs[0][1]), cp(recs[1][1]), cp(recs[2][1]),
                  cp(recs[3][1], mhz = 1000.0, w = 300.0, thr = ["hw_slowdown"]) if slow else cp(recs[3][1])]
            t = TR.table([(recs[i][0], r, "ok", []) for i, r in enumerate(rs)], None, baseline = "studio")
            return next(a for a in t["comparisons"][0]["arms"] if a["arm"] == "sg_bf16_bon")
        # cross-arm clocks: the throttled arm WINNING keeps a lower-bound verdict, the throttled arm losing is VOID
        def cross_tab(throttle):
            sg = throttle == "arm"
            capped, free = {"mhz": 1780.0, "w": 600.0, "thr": ["sw_power_cap"]}, {"mhz": 1950.0, "w": 500.0}
            rs = [cp(recs[i][1], **(free if sg else capped)) for i in (0, 1)] + \
                 [cp(recs[i][1], **(capped if sg else free)) for i in (2, 3)]
            t = TR.table([(recs[i][0], r, "ok", []) for i, r in enumerate(rs)], None, baseline = "studio")
            return next(a for a in t["comparisons"][0]["arms"] if a["arm"] == "sg_bf16_bon")
        won_thr, lost_thr = cross_tab("arm"), cross_tab("base")
        if won_thr.get("verdict") != "faster (lower bound, throttled)":
            failures.append(f"concurrency table: a throttled arm that won was not kept as a lower bound: "
                            f"{won_thr.get('verdict')} {won_thr.get('clock_problem')}")
        if lost_thr.get("verdict") != "VOID (clocks)":
            failures.append(f"concurrency table: a throttled baseline that lost was not VOID: {lost_thr.get('verdict')}")
        slow, even = clocks_tab(True), clocks_tab(False)
        if slow.get("verdict") != "VOID (clocks)" or "k1p2" not in str(slow.get("clock_problem")):
            failures.append(f"concurrency table: a throttled second repeat did not void the ratio: {slow.get('verdict')} "
                            f"{slow.get('clock_problem')}")
        if even.get("verdict") == "VOID (clocks)":
            failures.append(f"concurrency table: equal clocks were voided: {even.get('clock_problem')}")

        # quantized leg: an fp8 arm references its OWN stack's bf16 run, gets a ratio against that bf16 arm and against
        # the baseline stack's fp8 arm; the bf16 Studio arm stays the baseline
        def as_fmt(rec, fmt, label):
            r = cp(rec)
            r["cell"]["variant"] = fmt
            for arm in (r["cell"]["options"].get("arm"), r.get("arm")):
                if isinstance(arm, dict):
                    arm["label"] = label
            return r
        q = [cp(recs[0][1]), cp(recs[1][1]), cp(recs[2][1]), cp(recs[3][1]),
             as_fmt(recs[0][1], "fp8", "s_fp8"), as_fmt(recs[1][1], "fp8", "s_fp8"),
             as_fmt(recs[2][1], "fp8", "sg_fp8"), as_fmt(recs[3][1], "fp8", "sg_fp8")]
        ref = TR._reference(q[6], [(recs[i % 4][0], r) for i, r in enumerate(q)])
        if not ref or (ref[1].get("cell") or {}).get("variant") != "bf16" or TR.stack(ref[1]) != "sglang":
            failures.append(f"quantized leg: an fp8 arm's LPIPS reference is not its own stack's bf16 run: "
                            f"{(ref or (None, {}))[1].get('tag')}")
        tq = TR.table([(recs[i % 4][0], r, "ok", []) for i, r in enumerate(q)], None, baseline = "studio")
        eq = tq["comparisons"][0]
        sgq = next(a for a in eq["arms"] if a["arm"] == "sg_fp8")
        if eq.get("baseline") != "s_bf16" or sgq.get("ratio_vs_own_bf16") is None \
                or sgq.get("baseline_same_format") != "s_fp8":
            failures.append(f"quantized leg: baseline {eq.get('baseline')}, sg_fp8 vs own bf16 "
                            f"{sgq.get('ratio_vs_own_bf16')}, same-format partner {sgq.get('baseline_same_format')}")

        # quantized ratios obey the clock rule and the comparison's refusal: a throttled bf16 reference (the arm beats
        # a capped card) is VOID, never an unqualified "faster"; a comparison refused for spanning VMs gives no ratio
        capped = {"mhz": 1780.0, "w": 600.0, "thr": ["sw_power_cap"]}
        qt = list(q)
        qt[2], qt[3] = cp(q[2], **capped), cp(q[3], **capped)
        qt[6], qt[7] = cp(q[6], mhz = 1950.0, w = 500.0), cp(q[7], mhz = 1950.0, w = 500.0)
        sgt = next(a for a in TR.table([(recs[i % 4][0], r, "ok", []) for i, r in enumerate(qt)], None,
                                       baseline = "studio")["comparisons"][0]["arms"] if a["arm"] == "sg_fp8")
        if sgt.get("verdict_vs_own_bf16") != "VOID (clocks)" or sgt.get("ratio_vs_own_bf16") is not None:
            failures.append(f"quantized leg: a throttled bf16 reference still gave {sgt.get('verdict_vs_own_bf16')} "
                            f"({sgt.get('ratio_vs_own_bf16')})")
        qv = list(q)
        qv[7] = json.loads(json.dumps(q[7]))
        qv[7]["target"] = {**(qv[7].get("target") or {}), "vm_id": "vm2"}
        ev = TR.table([(recs[i % 4][0], r, "ok", []) for i, r in enumerate(qv)], None, baseline = "studio")["comparisons"][0]
        if not ev.get("refused") or any(a.get(k) is not None for a in ev["arms"]
                                        for k in ("ratio_vs_own_bf16", "ratio_vs_baseline_same_format")):
            failures.append(f"quantized leg: a cross-VM comparison still printed format ratios: {ev.get('refused')}")
        # the own-bf16 partner matches the batching / tier: bf16 max1 10/min, bf16 batched 20/min, fp8 batched 20/min
        # is a 1.0x quantization speed-up, never 2.0x borrowed from batching
        mix = {"arms": [{"arm": "b1", "stack": "sglang", "format": "bf16", "batching": "max1", "per_min": 10.0},
                        {"arm": "bb", "stack": "sglang", "format": "bf16", "batching": "on (max 4)", "per_min": 20.0},
                        {"arm": "fb", "stack": "sglang", "format": "fp8", "batching": "on (max 4)", "per_min": 20.0}]}
        TR._format_ratios(mix, "studio")
        if mix["arms"][2].get("ratio_vs_own_bf16") != 1.0:
            failures.append(f"quantized leg: fp8 batched paired with a bf16 arm of other batching "
                            f"(ratio {mix['arms'][2].get('ratio_vs_own_bf16')})")
        # same configured batching, different observed max batch (labels from batching_of): still a valid pair
        def _rec(variant, seen):
            return {"backend": "sglang", "arm": {"stack": "sglang"},
                    "cell": {"variant": variant, "kind": "image", "options": {"engine_batching": "on"}},
                    "throughput": {"observed_batch_max": seen, "batching": {"max_batch": 4}}}
        rb, rq = _rec("bf16", 2), _rec("fp8", 4)
        obs = {"arms": [{"arm": "bb", "stack": "sglang", "format": "bf16", "batching": TR.batching_of(rb),
                         "batching_key": TR.batching_key(rb), "per_min": 20.0},
                        {"arm": "fb", "stack": "sglang", "format": "fp8", "batching": TR.batching_of(rq),
                         "batching_key": TR.batching_key(rq), "per_min": 30.0}]}
        TR._format_ratios(obs, "studio")
        if obs["arms"][0]["batching"] == obs["arms"][1]["batching"] or obs["arms"][1].get("ratio_vs_own_bf16") != 1.5:
            failures.append(f"quantized leg: differing observed batch sizes hid the bf16 partner "
                            f"({obs['arms'][0]['batching']!r} / {obs['arms'][1]['batching']!r}, "
                            f"ratio {obs['arms'][1].get('ratio_vs_own_bf16')})")
        # the graphs-off pair (pr_nocg vs main_nocg) obeys the GPU gate and clock rules too: a gate-timeout,
        # half-clock main_nocg gives no ratio; clean twins are the negative control
        def relab(rec, label, **kw):
            r = cp(rec, **kw)
            for arm in (r["cell"]["options"].get("arm"), r.get("arm")):
                if isinstance(arm, dict):
                    arm["label"] = label
            return r

        def tier_tab(bad):
            tw = {"mhz": 1000.0, "w": 300.0, "thr": ["hw_slowdown"]} if bad else {}
            rs = [relab(recs[0][1], "s_bf16_main"), relab(recs[1][1], "s_bf16_main"),
                  relab(recs[0][1], "s_bf16_main_nocg", **tw), relab(recs[1][1], "s_bf16_main_nocg", **tw),
                  relab(recs[2][1], "s_bf16_pr_nocg"), relab(recs[3][1], "s_bf16_pr_nocg")]
            if bad:
                rs[2]["gate"] = {"gate": "timeout", "foreign": {"reason": "busy", "util": 90, "max_util": 5}}
            t = TR.table([(recs[i % 4][0], r, "ok", []) for i, r in enumerate(rs)], None, baseline = "studio")
            return next(a for a in t["comparisons"][0]["arms"] if a["arm"] == "s_bf16_pr_nocg")
        tb_bad, tb_ok = tier_tab(True), tier_tab(False)
        if tb_bad.get("ratio_vs_same_tier_main") is not None or not str(tb_bad.get("verdict_vs_same_tier_main")).startswith("VOID"):
            failures.append(f"concurrency table: a gate-timeout, throttled main_nocg still gave a same-tier ratio "
                            f"{tb_bad.get('ratio_vs_same_tier_main')} ({tb_bad.get('verdict_vs_same_tier_main')})")
        if tb_ok.get("ratio_vs_same_tier_main") is None:
            failures.append(f"concurrency table: a clean main_nocg twin gave no same-tier ratio: {tb_ok}")

        # bands: a single-run level borrows the arm's A/A band only from the same target / VM / GPU / format
        def band_tab(tgt_aa, tgt_single):
            aa = [cp(r, lvl = 16, tgt = tgt_aa) for _, r, _, _ in recs]
            single = [cp(recs[i][1], lvl = 4, tgt = tgt_single) for i in (0, 1, 2)]
            t = TR.table([(recs[0][0], r, "ok", []) for r in aa + single], None, baseline = "studio")
            e4 = next(e for e in t["comparisons"] if e["level"] == 4)
            return next(a for a in e4["arms"] if a["arm"] == "sg_bf16_bon")
        same, other = band_tab("tA", "tA"), band_tab("tA", "tB")
        if same.get("band") is None or "borrowed" not in str(same.get("band_source")):
            failures.append(f"concurrency table: a same-target band was not borrowed: {same.get('band_source')}")
        if other.get("band") is not None:
            failures.append(f"concurrency table: a band was borrowed across targets: {other.get('band_source')}")
        # a contaminated A/A level (one repeat at a fifth of the rate, gate timed out, half clock) lends no band to a
        # healthy single-run level
        aa_bad = [cp(r, lvl = 16, tgt = "tA") for _, r, _, _ in recs]
        aa_bad[3] = cp(recs[3][1], lvl = 16, tgt = "tA", mhz = 1000.0, w = 300.0, thr = ["hw_slowdown"])
        aa_bad[3]["throughput"]["per_min"] = aa_bad[2]["throughput"]["per_min"] * 0.2
        aa_bad[3]["gate"] = {"gate": "timeout", "foreign": {"reason": "busy", "util": 90, "max_util": 5}}
        single = [cp(recs[i][1], lvl = 4, tgt = "tA") for i in (0, 1, 2)]
        tbad = TR.table([(recs[0][0], r, "ok", []) for r in aa_bad + single], None, baseline = "studio")
        sgb = next(a for a in next(e for e in tbad["comparisons"] if e["level"] == 4)["arms"] if a["arm"] == "sg_bf16_bon")
        if sgb.get("band") is not None or sgb.get("verdict") == "TIE":
            failures.append(f"concurrency table: a contaminated A/A level lent its band: {sgb.get('band')} "
                            f"({sgb.get('band_source')}), verdict {sgb.get('verdict')}")
        # a capped A/A level (no steady window, e.g. N=16 with 16 requests) lends no band to a steady single-run level
        aa_cap = [cp(r, lvl = 16, tgt = "tA") for _, r, _, _ in recs]
        for r in aa_cap:
            r["throughput"]["steady"] = False
        tcap = TR.table([(recs[0][0], r, "ok", []) for r in aa_cap + single], None, baseline = "studio")
        sgc = next(a for a in next(e for e in tcap["comparisons"] if e["level"] == 4)["arms"] if a["arm"] == "sg_bf16_bon")
        if sgc.get("band") is not None:
            failures.append(f"concurrency table: a non-steady A/A level lent its band: {sgc.get('band')} "
                            f"({sgc.get('band_source')})")
        # clip length: a band measured on 21-frame clips is never borrowed by a 121-frame level (plan's _f<frames>
        # comparison ids); the same clip length at both levels is the negative control
        def clip(rec, lvl, frames):
            r = cp(rec, lvl = lvl, tgt = "tA")
            r["cell"]["frames"] = frames
            for arm in (r["cell"]["options"].get("arm"), r.get("arm")):
                if isinstance(arm, dict):
                    arm["comparison"] = f"fam_tA_f{frames}_c{lvl}"
            return r

        def clip_tab(f_aa, f_single):
            rs = [clip(r, 16, f_aa) for _, r, _, _ in recs] + [clip(recs[i][1], 4, f_single) for i in (0, 1, 2)]
            t = TR.table([(recs[0][0], r, "ok", []) for r in rs], None, baseline = "studio")
            e4c = next(e for e in t["comparisons"] if e["level"] == 4)
            return next(a for a in e4c["arms"] if a["arm"] == "sg_bf16_bon")
        cross_clip, same_clip = clip_tab(21, 121), clip_tab(121, 121)
        if cross_clip.get("band") is not None:
            failures.append(f"concurrency table: a 121-frame level borrowed a 21-frame A/A band: "
                            f"{cross_clip.get('band_source')}")
        if same_clip.get("band") is None or "borrowed" not in str(same_clip.get("band_source")):
            failures.append(f"concurrency table: a same-clip-length band was not borrowed: {same_clip.get('band_source')}")
        # quality reference: of two clip lengths of one stack, the reference for a 121-frame arm is the 121-frame run,
        # even when the 21-frame run ranks first (lower level, earlier tag)
        r21 = clip(recs[2][1], 1, 21)
        r21["tag"] = "a_short"
        r121 = clip(recs[3][1], 4, 121)
        r121["tag"] = "z_full"
        arm121 = clip(recs[2][1], 16, 121)
        pick = TR._reference(arm121, [(recs[0][0], r21), (recs[0][0], r121)])
        if not pick or pick[1].get("tag") != "z_full":
            failures.append(f"quality reference: a 121-frame arm was scored against "
                            f"{pick and pick[1].get('tag')} instead of the 121-frame run")
        # two formats in one comparison: each format files its A/A band under its own format, so int8's single-run
        # level borrows int8's band (not none because the band key took the first row's bf16 format)
        def fmt_lvl(rec, fmt, label, lvl):
            return cp(as_fmt(rec, fmt, label), lvl = lvl, tgt = "tA")
        mf = [fmt_lvl(recs[i][1], f, f"{'s' if i < 2 else 'sg'}_{f}", 16) for f in ("bf16", "int8") for i in range(4)]
        mf += [fmt_lvl(recs[i][1], f, f"{'s' if i < 2 else 'sg'}_{f}", 4) for f in ("bf16", "int8") for i in (0, 2)]
        tmf = TR.table([(recs[0][0], r, "ok", []) for r in mf], None, baseline = "studio")
        e4f = next(e for e in tmf["comparisons"] if e["level"] == 4)
        for want in ("sg_bf16", "sg_int8", "s_int8"):
            a = next((x for x in e4f["arms"] if x["arm"] == want), {})
            if a.get("band") is None or "borrowed" not in str(a.get("band_source")):
                failures.append(f"concurrency table: {want} in a two-format comparison did not borrow its own "
                                f"format's band: {a.get('band')} ({a.get('band_source')})")
        # dedup: of two copies of one run, the one whose dir holds its scoring media wins, whatever sorts first
        import schema as _SC
        _d1, _d2 = base / "dd_artifact" / "c", base / "dd_stream" / "c"
        for _d in (_d1, _d2):
            _d.mkdir(parents = True, exist_ok = True)
        (_d2 / "c00.png").write_bytes(b"x")
        _rec = {"run_id": "r1", "media": [{"id": "c00", "file": "c00.png"}]}
        _kept, _ndrop = _SC.dedup([(_d1, _rec), (_d2, dict(_rec))], lambda x: x[1],
                                  prefer = lambda x: _SC.media_present(x[1], x[0]))
        if _ndrop != 1 or _kept[0][0] != _d2:
            failures.append(f"dedup: the media-less copy shadowed the streamed copy with media: {_kept}")
    except Exception as exc:  # noqa: BLE001
        import traceback

        failures.append(f"concurrency table: {type(exc).__name__}: {exc} {traceback.format_exc()[-800:]}")

    # 6. engines: batching arms, caches off, venv isolation, the setup dry run builds nothing
    try:
        ports = {"http": 1, "aux1": 2, "aux2": 3}
        vo1 = E.server_command("vllm_omni", Path("/x/bin"), "m", ports, {"engine_batching": "max1"})[0]
        vo2 = E.server_command("vllm_omni", Path("/x/bin"), "m", ports, {"engine_batching": "on"})[0]
        sg1, sgenv, _ = E.server_command("sglang", Path("/x/bin"), "m", ports, {"engine_batching": "max1"})
        sg2 = E.server_command("sglang", Path("/x/bin"), "m", ports, {"engine_batching": "on", "batch_max": 8})[0]
        j = " ".join
        if "--max-num-seqs 1" not in j(vo1) or "--max-num-seqs 16" not in j(vo2) or "--cache-backend none" not in j(vo1):
            failures.append(f"engines: vLLM-Omni flags wrong: {vo1} / {vo2}")
        if "--batching-max-size 1" not in j(sg1) or "--batching-max-size 8" not in j(sg2) or \
                "--batching-mode dynamic" not in j(sg2) or sgenv.get("SGLANG_CACHE_DIT_ENABLED") != "0":
            failures.append(f"engines: SGLang flags wrong: {sg1} / {sg2} / {sgenv}")
        body = E.image_body("sglang", {"width": 512, "height": 256, "guidance": 0.0}, {"prompt": "p", "seed": 7}, 4)
        if body.get("num_inference_steps") != 4 or body.get("seed") != 7 or body.get("size") != "512x256" or \
                body.get("enable_teacache") is not False or body.get("guidance_scale") != 0.0:
            failures.append(f"engines: request body not explicit: {body}")
        if body.get("output_format") != "png" or E.sglang_png_level(body.get("output_compression")) != 1:
            failures.append(f"engines: image body must pin output_format png at zlib level 1: {body}")
        _jb = E.image_body("studio", {"output_format": "jpeg", "output_compression": 90}, {"prompt": "p", "seed": 7}, 4)
        _sb = E.image_body("sglang", {"output_format": "jpeg", "output_compression": 90}, {"prompt": "p", "seed": 7}, 4)
        if (_jb.get("output_format"), _jb.get("output_compression")) != ("jpeg", 90) or \
                (_sb.get("output_format"), _sb.get("output_compression")) != ("jpeg", 90):
            failures.append(f"engines: output format differs across stacks: {_jb} / {_sb}")
        # the pack's media cap trims every cell's tail, never whole cells that sort last
        from targets.vm_driver import pack_media_order as _pmo
        _m = _pmo(["o/b_c16/c00.png", "o/b_c16/c01.png", "o/b_c16/c02.png", "o/b_c1/c00.png", "o/b_c1/c01.png"])
        if set(_m[:2]) != {"o/b_c16/c00.png", "o/b_c1/c00.png"} or _m[-1] != "o/b_c16/c02.png":
            failures.append(f"vm_driver: pack media order is not round-robin over cells: {_m}")
        # heartbeat: a cell longer than the heartbeat period prints progress lines and still returns its exit code
        import targets.vm_driver as _VD
        _hb_log = base / "hb.log"
        _hb_log.write_text("step 3/16\n")
        _saved_hb = _VD.HEARTBEAT_S
        _VD.HEARTBEAT_S = 0.2
        _buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(_buf):
                _rc = _VD._wait_with_heartbeat(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.7)"]),
                                               30, "hbcell", "0", _hb_log)
        finally:
            _VD.HEARTBEAT_S = _saved_hb
        if _rc != 0 or "hbcell still running" not in _buf.getvalue() or "step 3/16" not in _buf.getvalue():
            failures.append(f"vm_driver: no heartbeat during a long cell: rc={_rc} {_buf.getvalue()[:200]!r}")
        # a timed-out cell whose kill_tree raises (psutil pidfd_open EINVAL on the Colab image) is still killed and the
        # driver thread survives
        _victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session = True)

        def _bad_kill():
            raise OSError(22, "Invalid argument")
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                _VD._kill_cell(_victim, _bad_kill, "victim")
            if _victim.poll() is None:
                failures.append("vm_driver: a timed-out cell survived a failing kill_tree")
        except Exception as exc:  # noqa: BLE001
            failures.append(f"vm_driver: a failing kill_tree escaped the timeout handler ({type(exc).__name__}: {exc})")
            _victim.kill()
        # per-cell streaming: a finished cell's block alone (no final artifact: a wall-limit cut) unpacks to its record
        # and the media within its quota
        import base64 as _b64

        import targets.common as _TCm
        from targets.vm_driver import cell_tarball as _ctb
        _so = base / "ship_out"
        (_so / "cellA").mkdir(parents = True, exist_ok = True)
        (_so / "cellA" / "record.json").write_text(json.dumps({"verdict": "ok", "tag": "cellA", "run_id": "runA",
                                                               "media": [{"id": "c00", "file": "c00.png"}]}))
        for _i in range(3):
            (_so / "cellA" / f"c0{_i}.png").write_bytes(b"x" * 100)
        _data, _media = _ctb(_so, "cellA", 250)
        _blk = _b64.b64encode(_data).decode()
        _rd = base / "ship_run"
        _rd.mkdir(parents = True, exist_ok = True)
        (_rd / "vm.log").write_text("noise\n  | CELL_B64_BEGIN cellA\n  | " + _blk + "\n  | CELL_B64_END cellA\nkilled\n")
        _TCm.unpack_artifacts(_rd)
        _u = _rd / "unpacked" / "vm" / "cellA"
        if not (_u / "record.json").exists() or sorted(p.name for p in _u.glob("*.png")) != ["c00.png", "c01.png"] \
                or len(_media) != 2:
            failures.append(f"vm_driver: a streamed cell block did not unpack alone (record + 2 media within quota): "
                            f"{sorted(p.name for p in _u.glob('*')) if _u.exists() else 'missing'}")
        # one streamed cell + a final artifact.tgz that left that cell's media out (they were streamed): collect keeps
        # the copy that can be scored, although unpacked/artifact sorts first
        import tarfile as _tarfile
        with _tarfile.open(_rd / "artifact.tgz", "w:gz") as _tf:
            _tf.add(_so / "cellA" / "record.json", arcname = "cellA/record.json")
        _recs = _TCm.collect_records(_rd)
        _ra = [r for r in _recs if r.get("run_id") == "runA"]
        if len(_ra) != 1 or not (Path(_ra[0]["_path"]).parent / "c00.png").exists():
            failures.append(f"collect: the media-less final artifact shadowed the streamed cell: "
                            f"{[r.get('_path') for r in _ra]}")
        # the engine server's PYTHONPATH is filtered AFTER run_cell's server_env (built from os.environ) is merged: a
        # workspace root holding an sglang clone never reaches the engine; a lone sitecustomize dir (memory cap) stays
        try:
            from backends.openai_engine import engine_env as _eenv
            _ws, _cap = base / "pp_ws", base / "pp_cap"
            (_ws / "sglang").mkdir(parents = True, exist_ok = True)
            (_cap).mkdir(parents = True, exist_ok = True)
            (_cap / "sitecustomize.py").write_text("")
            _pp = os.pathsep.join([str(_ws), str(_cap)])
            _env = _eenv({"PYTHONPATH": _pp}, {"PYTHONPATH": _pp, "X": "1"}, {}, {})
            if _env.get("PYTHONPATH") != str(_cap) or _env.get("X") != "1":
                failures.append(f"engines: server_env brought the workspace PYTHONPATH back: {_env.get('PYTHONPATH')}")
        except Exception as exc:  # noqa: BLE001
            failures.append(f"engines: no engine env builder ({type(exc).__name__}: {exc})")
        # a card's engine request {"guidance_scale": null} drops the key (vLLM-Omni FLUX.3 flow-map refuses any value)
        nob = E.image_body("vllm_omni", {"guidance": 1.0, "options": {"engine_request": {"guidance_scale": None}}},
                           {"prompt": "p", "seed": 7}, 16)
        if "guidance_scale" in nob or nob.get("num_inference_steps") != 16:
            failures.append(f"engines: engine_request null did not drop guidance_scale: {nob}")
        from backends.openai_engine import SGLANG_BATCH_RE as _SBR
        _lines = ("Processed dynamic batch of 3/16 request(s) with max_delay=5.00ms\n"
                  "Processed native grouped batch of 4/16 request(s) with max_delay=5.00ms\n"
                  "Processed native grouped batch sequentially: 9/16 request(s) with max_delay=5.00ms\n")
        if sorted(int(m.group(1)) for m in _SBR.finditer(_lines)) != [3, 4]:
            failures.append("engines: SGLang batch evidence must count dynamic and native grouped batches, "
                            "never the sequential grouped path")
        saved = os.environ.get("DIFFUSION_BENCH_STUDIO_PYTHON")
        os.environ["DIFFUSION_BENCH_STUDIO_PYTHON"] = sys.executable
        try:
            if not E._foreign_python(sys.executable):
                failures.append("engines: an engine install into Studio's python was not refused")
        finally:
            if saved is None:
                os.environ.pop("DIFFUSION_BENCH_STUDIO_PYTHON", None)
            else:
                os.environ["DIFFUSION_BENCH_STUDIO_PYTHON"] = saved
        # two venvs whose pythons are symlinks to one base interpreter are still different venvs
        lk = base / "venvA" / "bin"
        lk.mkdir(parents = True, exist_ok = True)
        if not (lk / "python").exists():
            (lk / "python").symlink_to(sys.executable)
        saved_c = os.environ.get("DIFFUSION_BENCH_BLINE_PYTHON")
        os.environ["DIFFUSION_BENCH_BLINE_PYTHON"] = str(lk / "python")
        try:
            other = base / "venvB" / "bin"
            other.mkdir(parents = True, exist_ok = True)
            if not (other / "python").exists():
                (other / "python").symlink_to(sys.executable)
            if E._foreign_python(str(other / "python")):
                failures.append("engines: an engine venv was refused because its python symlinks to the same base "
                                "interpreter as the baseline UI's")
            if not E._foreign_python(str(lk / "python")):
                failures.append("engines: the baseline UI's own python was not refused")
        finally:
            if saved_c is None:
                os.environ.pop("DIFFUSION_BENCH_BLINE_PYTHON", None)
            else:
                os.environ["DIFFUSION_BENCH_BLINE_PYTHON"] = saved_c
        for eng in E.ENGINES:
            dr = E.ensure(eng, dry_run = True)
            if not dr.get("dry_run") or "cu130" not in " ".join(dr["commands"]) or "studio" in dr["venv"].split("/")[-1]:
                failures.append(f"engines: {eng} dry run wrong: {dr}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"engines: {type(exc).__name__}: {exc}")

    try:
        from backends.openai_engine import unsupported_reason

        picks = [E.log_evidence(t)["attention_backend"] for t in (
            '[x] server_args: {"attention_backend": null}\n[x] Attention backends for transformer: dynamic_cudnn_sdpa\n'
            '[x] Using dynamic_cudnn_sdpa attention backend',
            "INFO Resolved diffusion attention backend 'FLASH_ATTN' for role='self' via platform default",
            '[x] server_args: {"attention_backend": null}')]
        if picks != ["dynamic_cudnn_sdpa", "FLASH_ATTN", None]:
            failures.append(f"engines: attention backend read from the server log wrong: {picks}")
        if not unsupported_reason("RuntimeError: 'Flux2KleinPipeline' does not support request-level batching. Use "
                                  "max_num_seqs=1") or unsupported_reason("INFO server ready on port 30000"):
            failures.append("engines: a startup refusal in the server log is not read as NOT_RUN (or a clean log is)")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"engines unsupported_reason: {type(exc).__name__}: {exc}")

    # 7. the baseline UI backend: N threads submitting at once get distinct nonces / prompt ids on their handles
    try:
        import threading

        import bline_graphs
        from backends.blineui import BlineUIBackend

        b = BlineUIBackend({"tag": "cx", "backend": "blineui", "kind": "image", "width": 64, "height": 64,
                            "options": {"family": "flux2-klein"}}, base / "cx")

        class _Alive:
            def poll(self):
                return None
        b.srv, b.names = _Alive(), {}
        seen, lock = [], threading.Lock()
        b.graph_params = lambda prompt, seed, steps, prefix, nonce: {"nonce": nonce, "prefix": prefix}
        orig = (bline_graphs.build, bline_graphs.module)
        bline_graphs.build = lambda fam, p: {"1": {"class_type": "X", "inputs": {"nonce": p["nonce"]}}}
        bline_graphs.module = lambda fam: None

        def api(path, payload = None, timeout = 30):
            with lock:
                seen.append(payload["prompt"]["1"]["inputs"]["nonce"])
                return {"prompt_id": f"pid{len(seen)}"}
        b.api = api
        b.log_size = lambda: 0
        handles = []
        try:
            ths = [threading.Thread(target = lambda i=i: handles.append(b.submit({"id": f"r{i}", "prompt": "p",
                                                                                  "seed": i}, 2))) for i in range(16)]
            [t.start() for t in ths]
            [t.join() for t in ths]
        finally:
            bline_graphs.build, bline_graphs.module = orig
        if len(set(seen)) != 16 or len({h.state["pid"] for h in handles}) != 16 or \
                len({h.state["nonce"] for h in handles}) != 16:
            failures.append(f"concurrency: baseline UI submits shared a nonce / prompt id across threads: {sorted(seen)}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"concurrency baseline UI submit: {type(exc).__name__}: {exc}")


def provenance_checks(root: Path, failures: list) -> None:
    """provenance.py on a synthetic SGLang cell: the revision comes from the cell's own snapshot path, per-component
    attention / loader / dtype are parsed, an NVFP4 line is detected; negative control: a cell with no logs reports
    "not reported" and borrows the revision only from a same-VM cell, labelled."""
    import provenance as PV

    vm = root / "provenance" / "vm"
    wipe(vm.parent)
    a, b = vm / "sg_cell", vm / "studio_cell"
    (a / "_engine").mkdir(parents = True)
    b.mkdir(parents = True)
    sha = "e7b7dc27f91deacad38e78976d1f2b499d76a294"
    (a / "_engine" / "server.log").write_text(
        f"Loading text_encoder from /h/hub/models--black-forest-labs--FLUX.2-klein-4B/snapshots/{sha}/te\n"
        "Attention backends for text_encoder: torch_sdpa\nLoaded text_encoder: Qwen3ForCausalLM (sgl-diffusion version)\n"
        "Loading Flux2Transformer2DModel from 1 safetensors file(s) , param_dtype: torch.bfloat16\n"
        "Attention backends for transformer: torch_sdpa\nLoaded transformer: Flux2Transformer2DModel (sgl-diffusion version)\n"
        "Using pipeline from model_index.json: Flux2KleinPipeline\nLayerwise offload summary: text_encoder (vram: 0.9 GB)\n"
        "Numerics policy: cudnn TF32 and bf16 reduced-precision reduction enabled.\nusing nvfp4 gemm\n")
    cell = {"card": "flux.2-klein-4b", "variant": "bf16", "model": "black-forest-labs/FLUX.2-klein-4B"}
    (a / "record.json").write_text(json.dumps({"backend": "sglang_diffusion", "cell": cell, "verdict": "ok",
        "arm": {"label": "sg", "format": "bf16"},
        "status": {"versions": {"dists": {"sglang": "0.5.23"}}}}))
    (b / "record.json").write_text(json.dumps({"backend": "studio_http", "cell": cell, "verdict": "ok",
        "arm": {"label": "s", "format": "bf16"}, "status": {"dtype": "bfloat16", "repo_id": cell["model"]}}))
    sdc = vm / "sdcpp_cell"
    sdc.mkdir(parents = True)
    (sdc / "record.json").write_text(json.dumps({"backend": "sdcpp", "cell": cell, "verdict": "ok",
                                                 "arm": {"label": "sd", "format": "bf16"}}))
    try:
        rows = {r["arm"]: r["provenance"] for r in PV.annotate([vm])}
    except Exception as exc:  # noqa: BLE001
        failures.append(f"provenance: an sdcpp record aborted the directory ({type(exc).__name__}: {exc})")
        rows = {}
    if rows and (rows.get("sd") or {}).get("supported") is not False:
        failures.append(f"provenance: the sdcpp record is not reported as unsupported: {rows.get('sd')}")
    sg, st = rows.get("sg") or {}, rows.get("s") or {}
    comp = sg.get("components") or {}
    want = [(sg.get("engine", {}).get("version") == "0.5.23", "engine version"),
            ((sg.get("checkpoint") or [{}])[0].get("revision") == sha, "own snapshot revision"),
            ((comp.get("transformer") or {}).get("attention") == "torch_sdpa", "DiT attention"),
            ((comp.get("transformer") or {}).get("weights_dtype") == "bfloat16", "DiT dtype"),
            ("offload" in (comp.get("text_encoder") or {}), "TE offload"),
            ("Flux2KleinPipeline" in (sg.get("loader") or ""), "pipeline class"),
            (str(sg.get("nvfp4", "")).startswith("loaded/mentioned"), "NVFP4 detected"),
            ("same VM" in ((st.get("checkpoint") or [{}])[0].get("revision_source") or ""), "borrowed revision labelled"),
            ((st.get("components") or {}).get("vae", {}).get("attention") == PV.NR, "unreported stays not reported"),
            (st.get("nvfp4") == "none in logs", "no NVFP4 on a clean cell")]
    # a quantized engine arm: checkpoint and declared precision follow the planner's format-aware entry (the vLLM-Omni
    # FP8 arm loads the ModelOpt FP8 repo with an fp8 DiT), whether or not the record names the model; bf16 is the
    # negative control (the base repo, bf16)
    kcard = PV._card({"cell": {"card": "flux.2-klein-4b"}})
    fp8_rec = {"backend": "vllm_omni", "arm": {"format": "fp8"}, "cell": {"card": "flux.2-klein-4b", "variant": "fp8"}}
    bf_rec = {"backend": "vllm_omni", "arm": {"format": "bf16"}, "cell": {"card": "flux.2-klein-4b", "variant": "bf16"}}
    want += [(PV._weight_files(kcard, fp8_rec, "vllm_omni")[0][0] == "feizhai123/flux2-klein-4b-modelopt-fp8",
              "FP8 engine arm checkpoint = the ModelOpt FP8 repo"),
             ((PV._declared(fp8_rec, kcard, "vllm_omni").get("transformer") or {}).get("weights") == "fp8",
              "FP8 engine arm declared DiT precision fp8"),
             (PV._weight_files(kcard, bf_rec, "vllm_omni")[0][0] == "black-forest-labs/FLUX.2-klein-4B",
              "bf16 engine arm checkpoint = the base repo"),
             ((PV._declared(bf_rec, kcard, "vllm_omni").get("transformer") or {}).get("weights") == "bf16",
              "bf16 engine arm declared DiT precision bf16")]
    # a BFL package-layout engine load (FLUX.3 card ignore_patterns) keeps the root DiT / VAE hashes it reads and
    # drops the diffusers folders it skips; no layout given (a diffusers-folder load) is the negative control
    pkg = "bench/flux3-pkg"
    PV._HF_CACHE[(pkg, "r1")] = {"sha": "r1", "files": {"model.safetensors": "aa", "ae.safetensors": "bb",
        "text_encoder/model.safetensors": "cc", "transformer/x.safetensors": "dd", "vae/y.safetensors": "ee"}}
    f3 = PV._card({"cell": {"card": "flux.3-klein"}})
    f3_ign = PV._engine(f3, "sglang", {"backend": "sglang", "arm": {"format": "bf16"},
                                         "cell": {"card": "flux.3-klein", "variant": "bf16"}}).get("ignore_patterns")
    got_pkg = set((PV.hf_sha256(pkg, "r1", None, f3_ign).get("sha256") or {}))
    got_dir = set((PV.hf_sha256(pkg, "r1", None).get("sha256") or {}))
    PV._HF_CACHE.pop((pkg, "r1"), None)
    want += [(got_pkg == {"model.safetensors", "ae.safetensors", "text_encoder/model.safetensors"},
              f"package-layout engine arm keeps the root DiT / VAE hashes (got {sorted(got_pkg)})"),
             ("model.safetensors" not in got_dir, "a diffusers-folder load still drops the root single files")]
    for good, what in want:
        if not good:
            failures.append(f"provenance: {what}")
    wipe(vm.parent)


def video_job_and_local_timing_checks(failures: list) -> None:
    """Studio's concurrent video path sends the merged options.generate fields the cold render sends (and refuses the
    ones /v1/videos cannot carry); a local target planned exclusive for timing launches gpu_queue --exclusive --b200
    instead of being refused, while a shared local lease still refuses timing."""
    import tempfile
    import threading
    import types

    import engines as E
    import plan as PL
    from backends import studio_http as SH
    from backends.base import NotSupported as _NS

    cell = {"kind": "video", "width": 1280, "height": 704, "guidance": 5.0, "frames": 121, "fps": 24,
            "negative_prompt": "blur"}
    b = SH.StudioHttpBackend.__new__(SH.StudioHttpBackend)
    b.cell, b.kind, b.opts = cell, "video", {"concurrency": 2, "generate": {"guidance": 4.0, "num_frames": 41}}
    b._tls, b.request_facts = threading.local(), {}
    b._thread_client = lambda: types.SimpleNamespace(base_url = "http://x", token = "t")
    sent = []

    class FakeMC:
        def __init__(self, *a, **kw):
            pass

        def video(self, fields, **kw):
            sent.append(dict(fields))
            return [], 24.0, {"id": "j"}, None

    saved = E.MediaClient
    E.MediaClient = FakeMC
    try:
        h = types.SimpleNamespace(row = {"prompt": "p", "seed": 7}, steps = 8, facts = {}, t_start = None, t_done = None)
        b.wait(h)
        want = SH.generate_fields(cell, b.opts, 8, 7, "video")
        got = sent[0] if sent else {}
        if got.get("guidance") != 4.0 or got.get("num_frames") != 41 or got.get("size") != "1280x704" or \
                got.get("steps") != want["steps"] or got.get("seed") != 7 or got.get("negative_prompt") != "blur":
            failures.append(f"studio video concurrent: /v1/videos body ignores the merged generate fields: {got}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"studio video concurrent: wait() failed ({type(exc).__name__}: {exc})")
    finally:
        E.MediaClient = saved
    b.opts = {"concurrency": 2, "generate": {"flow_shift": 3.0}}
    try:
        b.load()
        failures.append("studio video concurrent: flow_shift override was not refused")
    except _NS as exc:
        if "flow_shift" not in str(exc):
            failures.append(f"studio video concurrent: the refusal does not name the override: {exc}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"studio video concurrent: override not checked before the load ({type(exc).__name__}: {exc})")

    from targets import local as LT

    cards = PL.load_cards(["wan2.2-5b"], None)
    req = {"name": "x", "revisions": {"unsloth_sha": "a" * 40, "bline_ref": "v0"},
           "models": [{"family": "wan2.2-5b", "formats": ["fp16"]}], "repeats": 3, "n": 1,
           "targets": [{"name": "local:B200", "purpose": "timing", "exclusive": True}],
           "arms": [{"stack": "studio", "format": "fp16"}, {"stack": "blineui", "format": "fp16"}]}
    try:
        plan = PL.build_plan(req, cards)
        if not plan["vms"] or not any(it.get("timed") for vm in plan["vms"] for s in vm["slots"] for it in s):
            failures.append(f"local exclusive timing: no timed cells planned ({plan.get('not_run')})")
        with tempfile.TemporaryDirectory() as td:
            try:
                LT.prepare(json.loads(json.dumps(plan)), td)
                sh = (Path(td) / "run_local.sh").read_text()
                runs = [ln for ln in sh.splitlines() if "gpu_queue.py\" run" in ln]
                if not runs or any("--exclusive --b200 --est-min" not in ln or " --gb " in ln for ln in runs):
                    failures.append(f"local exclusive timing: launch is not an exclusive --b200 lease: {runs}")
            except SystemExit as exc:
                failures.append(f"local exclusive timing: prepare refused the exclusive timing plan: {exc}")
            shared = json.loads(json.dumps(plan))
            for vm in shared["vms"]:
                vm["exclusive"] = False
            try:
                LT.prepare(shared, td)
                failures.append("local timing: a shared local lease with timing cells was not refused")
            except SystemExit:
                pass
        try:
            PL.build_plan({**req, "targets": [{"name": "local:B200", "purpose": "timing"}]}, cards)
            failures.append("local timing: a non-exclusive local timing target was planned")
        except SystemExit:
            pass
    except Exception as exc:  # noqa: BLE001
        failures.append(f"local exclusive timing: {type(exc).__name__}: {exc}")


def studio_token_checks(failures: list) -> None:
    """options.studio_hf_token=env saves the token through Studio's Settings route before the load (the gated-repo
    user path), records only that it did, and refuses to go on without a token (negative control)."""
    from backends import studio_http as SH

    class Cl:
        def __init__(self):
            self.calls = []

        def request(self, method, path, body = None, **kw):
            self.calls.append((method, path, sorted((body or {}).keys())))

    # the concurrent OpenAI route forwards the options.generate overrides it reads and refuses the ones it cannot
    # honour (SDXL fp16's sampler / schedule_type), before any server starts
    from backends.base import NotSupported as _NS
    b2 = SH.StudioHttpBackend.__new__(SH.StudioHttpBackend)
    b2.opts, b2.kind = {"concurrency": 4, "generate": {"sampler": "dpmpp_2m", "schedule_type": "karras"}}, "image"
    try:
        b2.load()
        failures.append("studio openai route: sampler / schedule_type overrides were not refused")
    except _NS as exc:
        if "sampler" not in str(exc) or "schedule_type" not in str(exc):
            failures.append(f"studio openai route: the refusal does not name the overrides: {exc}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"studio openai route: overrides not checked before the load ({type(exc).__name__}: {exc})")
    try:
        fwd, bad = SH.openai_overrides({"generate": {"guidance": 5.0, "negative_prompt": "x", "enhance_prompt": False}})
        if fwd != {"guidance": 5.0, "negative_prompt": "x"} or bad:
            failures.append(f"studio openai route: supported overrides not forwarded: {fwd} / {bad}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"studio openai route: no override mapping ({type(exc).__name__}: {exc})")

    # the timed OpenAI requests carry the same effective generate fields as the native cold render / batch warm-ups:
    # a cell with steps=4 and options.generate.steps=8 (and a guidance / seed / canvas override) measures what it warmed
    import threading as _th
    import types

    import engines as _EN
    sent: list = []

    class _FakeMC:
        def __init__(self, *a, **k):
            pass

        def image(self, body):
            sent.append(dict(body))
            return None, {}

    class _H:
        def __init__(self):
            self.row, self.steps, self.facts, self.t_done = {"prompt": "p", "seed": 7, "id": "a"}, 4, {}, None
    b3 = SH.StudioHttpBackend.__new__(SH.StudioHttpBackend)
    b3.cell = {"kind": "image", "width": 512, "height": 512, "steps": 4, "guidance": 1.0, "negative_prompt": ""}
    b3.opts = {"concurrency": 2, "generate": {"steps": 8, "guidance": 3.5, "width": 768, "seed": 11,
                                              "enhance_prompt": False}}
    b3.kind, b3.client, b3._tls = "image", None, _th.local()
    b3._thread_client = lambda: types.SimpleNamespace(base_url = "http://x", token = "t")
    b3.request_facts = {}
    saved_mc = _EN.MediaClient
    _EN.MediaClient = _FakeMC
    try:
        b3.wait(_H())
    except Exception as exc:  # noqa: BLE001
        sent.append(f"{type(exc).__name__}: {exc}")
    finally:
        _EN.MediaClient = saved_mc
    native = SH.generate_fields(b3.cell, b3.opts, 4, 7, "image")
    got = sent[0] if sent and isinstance(sent[0], dict) else {}
    want = {k: native[k] for k in ("width", "height", "steps", "guidance", "seed")}
    if {k: got.get(k) for k in want} != want or "enhance_prompt" in got:
        failures.append(f"studio openai route: the timed body {got or sent} is not the native merged fields {want}")
    b = SH.StudioHttpBackend.__new__(SH.StudioHttpBackend)
    b.opts, b.client = {"studio_hf_token": "env"}, Cl()
    old = {k: os.environ.pop(k, None) for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
    try:
        os.environ["HF_TOKEN"] = "hf_selftest_dummy"  # secret-scrub: allow
        b._token = None
        got = b._settings_hf_token()
        src = Path(SH.__file__).read_text()
        if b._token != "hf_selftest_dummy" or '"load_body": body' not in src or "**send)" not in src:  # secret-scrub: allow
            failures.append("studio token: the load request does not carry the token, or the record would")
        if b.client.calls != [("PUT", "/api/settings/hugging-face-token", ["token"])] or "hf_" in str(got):
            failures.append(f"studio token: Settings PUT not made or the value leaked into the record: {b.client.calls} {got}")
        os.environ.pop("HF_TOKEN")
        try:
            b._settings_hf_token()
            failures.append("studio token: no HF_TOKEN did not refuse the gated load")
        except RuntimeError:
            pass
        from targets import vm_driver as VD

        if not VD.keeps_token_env({"backend": "studio_http", "keep_tokens": True}) or \
                VD.keeps_token_env({"backend": "studio_http"}) or VD.keeps_token_env({"backend": "blineui"}):
            failures.append("studio token: the driver does not keep the token for exactly the marked cells")
        b.opts = {}
        if b._settings_hf_token() is not None:
            failures.append("studio token: a cell without studio_hf_token touched Settings")
    finally:
        os.environ.pop("HF_TOKEN", None)
        for k, v in old.items():
            if v is not None:
                os.environ[k] = v


def engine_stdout_checks(failures: list) -> None:
    """engines.py ensure keeps stdout a JSON document: its log lines go to stderr (vm_setup.sh parsed install
    chatter as JSON on the first G4 trial)."""
    import engines as E

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        E.log("installing")
    if out.getvalue() or "installing" not in err.getvalue():
        failures.append(f"engines: log went to stdout ({out.getvalue()!r}), not stderr")
    r = subprocess.run([sys.executable, str(HERE / "engines.py"), "ensure", "sglang", "--dry-run"],
                       capture_output = True, text = True)
    try:
        json.loads(r.stdout)
    except ValueError:
        failures.append(f"engines: ensure --dry-run stdout is not one JSON document: {r.stdout[:200]!r}")


# SGLang 0.5.23 server-log lines from the Nov 25 B200 leg (FLUX.2 klein 4B, default --performance-mode auto): the text
# encoder streamed from pinned host memory, the DiT layerwise-offloaded for its compile warmup
SGLANG_OFFLOADED_LOG = """\
[11-25 23:10:49] Keeping default layerwise components resident for Flux2KleinPipelineConfig because minimum available memory on selected GPUs is 177.74 GiB: vae
[11-25 23:10:49] Auto memory policy for Flux2KleinPipelineConfig: 177.7 GiB of free device memory selects layerwise offload for text_encoder, image_encoder. Explicit placement flags always win.
[11-25 23:10:49] Disabling component offload for Flux2KleinPipelineConfig because minimum available memory on selected GPUs is 177.74 GiB: dit_cpu_offload=False
[11-25 23:10:49] server_args: {"performance_mode": "auto", "dit_cpu_offload": false, "layerwise_offload_components": ["text_encoder", "image_encoder"], "offload_during_compile": true}
[11-25 23:11:31] Layerwise offload ready for Flux2Transformer2DModel in 5.92s: groups=2, layers=25, prefetch/group=1, resident=0/25 (forward), policy=leading
[11-25 23:11:38] Layerwise offload summary: text_encoder (vram: 0.92 GB, host pinned: 6.77 GB)
"""
SGLANG_RESIDENT_LOG = """\
[11-27 10:00:00] Applying performance_mode=speed
[11-27 10:00:00] server_args: {"performance_mode": "speed", "dit_cpu_offload": false, "text_encoder_cpu_offload": false, "layerwise_offload_components": null, "offload_during_compile": false}
[11-27 10:00:20] Compiling transformer with mode: max-autotune-no-cudagraphs
"""


def sglang_residency_checks(failures: list) -> None:
    """SGLang arms run every component GPU-resident like the other stacks: the launch carries --performance-mode
    speed and --offload-during-compile false (the old argv, which let the auto policy stream the text encoder from
    host memory, fails here), engine_residency "auto" is the only way back to the engine default, and a resident
    launch whose server log still shows offloaded weights fails its load instead of being timed."""
    import engines as E
    from backends.sglang_diffusion import SglangDiffusionBackend

    ports = {"http": 1, "aux1": 2, "aux2": 3}
    j = " ".join
    for arm in ("max1", "on"):
        argv, _env, facts = E.server_command("sglang", Path("/x/bin"), "m", ports, {"engine_batching": arm})
        # the default arm is SGLang's own default + speed preset: eager (enable_torch_compile False in 0.5.23)
        if "--performance-mode speed" not in j(argv) or "--offload-during-compile false" not in j(argv) or \
                facts.get("residency") != "resident" or "--enable-torch-compile" in argv or facts.get("compile") or \
                facts.get("compile_source") != "engine default":
            failures.append(f"sglang residency: default {arm} launch is not GPU-resident + eager: {argv} {facts}")
    comp, _e, cf = E.server_command("sglang", Path("/x/bin"), "m", ports, {"engine_compile": True})
    if "--enable-torch-compile" not in comp or "--performance-mode speed" not in j(comp) or not cf.get("compile"):
        failures.append(f"sglang residency: the compiled tier lost --enable-torch-compile or residency: {comp}")
    vo_default = E.server_command("vllm_omni", Path("/x/bin"), "m", ports, {})[0]
    vo_eager = E.server_command("vllm_omni", Path("/x/bin"), "m", ports, {"engine_compile": False})[0]
    if "--enforce-eager" in vo_default or "--enforce-eager" not in vo_eager:
        failures.append(f"sglang residency: vLLM-Omni compile default changed: {vo_default} / {vo_eager}")
    # a card's not_run_targets_compiled blocks only a compiled tier on that target; the default arm still runs
    import plan as PL

    card = {"family": "k", "engines": {"sglang": {"model": "m", "formats": ["bf16"],
                                                  "not_run_targets_compiled": {"local:B200": "per-length autotune"}}}}
    tgt = {"name": "local:B200", "dtypes": ["bf16"], "kind": "local"}
    if PL.engine_blocker(card, "bf16", tgt, "sglang", {"stack": "sglang", "batching": "max1"}) is not None or \
            "per-length autotune" not in str(PL.engine_blocker(card, "bf16", tgt, "sglang", {
                "stack": "sglang", "batching": "max1", "options": {"engine_compile": True}})):
        failures.append("sglang residency: not_run_targets_compiled does not scope to the compiled tier")
    auto = E.server_command("sglang", Path("/x/bin"), "m", ports, {"engine_residency": "auto"})[0]
    if "--performance-mode" in auto or "--offload-during-compile" in auto:
        failures.append(f"sglang residency: engine_residency auto still forces placement flags: {auto}")
    vo = E.server_command("vllm_omni", Path("/x/bin"), "m", ports, {})[0]
    if "--performance-mode" in vo:
        failures.append(f"sglang residency: SGLang flags leaked into the vLLM-Omni argv: {vo}")
    try:
        E.server_command("sglang", Path("/x/bin"), "m", ports, {"engine_residency": "offload"})
        failures.append("sglang residency: an unknown engine_residency was accepted")
    except ValueError:
        pass
    ev_old = E.offload_evidence("sglang", SGLANG_OFFLOADED_LOG)
    if not any("Layerwise offload summary: text_encoder" in x for x in ev_old) or \
            not any("Auto memory policy" in x for x in ev_old) or not any("Flux2Transformer2DModel" in x for x in ev_old):
        failures.append(f"sglang residency: the Nov 25 offloaded log is not flagged: {ev_old}")
    if any("dit_cpu_offload=False" in x for x in ev_old):
        failures.append(f"sglang residency: a 'cpu_offload=False' line counted as offload evidence: {ev_old}")
    if E.offload_evidence("sglang", SGLANG_RESIDENT_LOG) or E.offload_evidence("vllm_omni", SGLANG_OFFLOADED_LOG):
        failures.append("sglang residency: a resident SGLang log (or a vLLM-Omni log) yields offload evidence")
    # load(): the resident arm refuses an offloaded server; the auto arm records the evidence and proceeds
    base = Path(os.environ.get("TMPDIR", "/tmp")) / f"dbench_sg_res_{os.getpid()}"
    for residency, log_text, want_raise in (("resident", SGLANG_OFFLOADED_LOG, True),
                                            ("resident", SGLANG_RESIDENT_LOG, False),
                                            ("auto", SGLANG_OFFLOADED_LOG, False)):
        b = SglangDiffusionBackend({"model": "black-forest-labs/FLUX.2-klein-4B", "kind": "image",
                                    "options": {"engine_residency": residency}}, base / residency)

        def fake_launch(_b = b, _t = log_text, _r = residency):
            _b.work.mkdir(parents = True, exist_ok = True)
            _b.logp = _b.work / "server.log"
            _b.logp.write_text(_t)
            _b.launch = {"residency": _r, "cmdline": "sglang serve"}
            _b.base_url = "http://127.0.0.1:1"

        b._launch = fake_launch
        try:
            st = b.load()
            if want_raise:
                failures.append(f"sglang residency: a {residency} launch with an offloaded log was not refused: {st}")
            elif residency == "auto" and not st.get("offload_evidence"):
                failures.append(f"sglang residency: the auto arm's status lost its offload evidence: {st}")
        except RuntimeError as exc:
            if not want_raise:
                failures.append(f"sglang residency: {residency} launch refused wrongly: {exc}")
        finally:
            shutil.rmtree(base / residency, ignore_errors = True)
    shutil.rmtree(base, ignore_errors = True)
    # the host CPU load rides every timed window's clocks
    import telemetry as T

    ct = T.host_cpu_times()
    summ = T.host_cpu_summary([(0.0, 0, 0, 1.0), (1.0, 50, 100, 2.0), (2.0, 150, 200, 3.5)])
    if (sys.platform.startswith("linux") and ct is None) or summ.get("host_cpu_busy_pct_mean") != 75.0 or \
            summ.get("host_cpu_busy_pct_max") != 100.0 or summ.get("host_load1_max") != 3.5:
        failures.append(f"telemetry: host CPU summary wrong: times={ct} summary={summ}")


def engine_video_start_checks(failures: list) -> None:
    """MediaClient.video dates a job's server-side start only from a poll that saw it executing: queued straight to
    completed between polls leaves t_start None (else queue_wait would hold the whole render); queued, running,
    completed is the positive control."""
    import engines as E

    stub = types.ModuleType("studio_client")
    stub.decode_mp4 = lambda raw: ([], 24)
    saved = sys.modules.get("studio_client")
    sys.modules["studio_client"] = stub
    try:
        for seq, want_start in ((["queued", "completed"], False), (["queued", "in_progress", "completed"], True)):
            polls = iter(seq)

            def request(method, path, body = None, raw = False, timeout = None, content_type = None, _p = polls):
                if method == "POST":
                    return {"id": "v1"}
                if path.endswith("/content"):
                    return b""
                return {"status": next(_p)}

            c = E.MediaClient("http://x")
            c.request = request
            t_start = c.video({"prompt": "p"}, poll_s = 0, multipart = False)[3]
            if (t_start is not None) != want_start:
                failures.append(f"engines: video {seq} gave t_start {t_start!r} (want {'a time' if want_start else 'None'})")
    finally:
        if saved is None:
            sys.modules.pop("studio_client", None)
        else:
            sys.modules["studio_client"] = saved


def engine_target_checks(failures: list) -> None:
    """A card's engines.<stack>.not_run_targets makes that arm NOT_RUN on the named target only (SGLang Krea-2 on the
    B200, which never gives a steady window there) and leaves other targets alone (negative control)."""
    import plan as PL

    card = {"family": "x", "engines": {"sglang": {"model": "m", "formats": ["bf16"],
                                                  "not_run_targets": {"local:B200": "no steady window"}}}}
    b200 = PL.engine_blocker(card, "bf16", {"name": "local:B200", "dtypes": ["bf16"], "kind": "local"}, "sglang",
                             {"batching": "max1"})
    g4 = PL.engine_blocker(card, "bf16", {"name": "colab:G4", "dtypes": ["bf16"], "kind": "colab"}, "sglang",
                           {"batching": "max1"})
    if not b200 or "no steady window" not in b200 or g4 is not None:
        failures.append(f"engine targets: not_run_targets not scoped to its target: B200 {b200!r}, G4 {g4!r}")


def batching_race_checks(failures: list) -> None:
    """Studio's batching race step (run_cell.studio_race, options.studio_race / studio_g2c_inject): sizes, the deferred
    retry, the G2c injection into the server's own home, a failed race as a window problem; vLLM-Omni queue-wait
    starts grouped into batches (run_cell.shared_start_max); the report's race clause."""
    import tempfile as _tf  # noqa: PLC0415
    from types import SimpleNamespace  # noqa: PLC0415

    import run_cell as RC  # noqa: PLC0415
    import throughput_report as TR  # noqa: PLC0415
    from backends.studio_http import StudioHttpBackend  # noqa: PLC0415

    def want(cond, msg):
        if not cond:
            failures.append(f"batching race: {msg}")

    want(RC.race_sizes({"sizes": "auto"}, 4, 8) == [2, 4], "auto sizes at N=4")
    want(RC.race_sizes({}, 16, 8) == [2, 4, 8], "auto sizes at N=16")
    want(RC.race_sizes({}, 16, 4) == [2, 4], "auto sizes under a cap of 4")
    want(RC.race_sizes({"sizes": [4, 2]}, 16, 8) == [2, 4], "explicit sizes")
    with _tf.TemporaryDirectory() as td:
        gate = "no G2c verdict for flux.2-klein on NVIDIA B200 (graph)"
        report = {"width": 1024, "height": 1024, "sizes": {
            "2": {"promoted": True, "serves": False, "speedup_lb": 1.12, "path": "graph", "quality_gate": gate},
            "4": {"promoted": False, "reason": "speedup lower bound 0.970 below 1.05", "speedup_lb": 0.97}}}
        calls, renders = [], []

        class Stub:
            server = SimpleNamespace(home = td, attached = False)
            inject_g2c = StudioHttpBackend.inject_g2c

            def batch_race(self, body, timeout_s = 0):
                calls.append(body)
                if len(calls) == 1:
                    return {"status": 409, "detail": "this load's speed profile is still deferred (it engages on the "
                                                     "third image); render a few images, then race", "s": 0.0}
                return {"status": 200, "body": {"race": report, "request_batching": {"mode": "serial"}}, "s": 3.0}

            def render(self, row, steps):
                renders.append(row["id"])

            def status(self):
                f = Path(td) / "cache" / "batch_quality.json"
                ok = f.is_file() and "flux.2-klein|NVIDIA B200|graph" in json.loads(f.read_text())
                return {"request_batching": {"mode": "measured" if ok else "serial", "reason": "x"}}

        cell = {"width": 1024, "height": 1024, "guidance": 1.0}
        opts = {"studio_race": {"sizes": "auto", "repeats": 3}, "studio_g2c_inject": True, "studio_batch_max": 8}
        out = RC.studio_race(cell, Stub(), opts, 16, 4, lambda m: None)
        want(calls and calls[-1]["sizes"] == [2, 4, 8] and calls[-1]["steps"] == 4 and calls[-1]["guidance"] == 1.0,
             f"race body {calls[-1] if calls else None}")
        want(out.get("extra_warmups") == 1 and renders == ["race_warmup0"], f"deferred retry {out.get('extra_warmups')}")
        want(out.get("g2c_injected") == [{"family": "flux.2-klein", "device": "NVIDIA B200", "path": "graph"}],
             f"injection {out.get('g2c_injected')}")
        want((out.get("request_batching_after_inject") or {}).get("mode") == "measured"
             and not out.get("inject_problem"), f"status after injection {out.get('request_batching_after_inject')}")
        # negative control: a server that never reads the file (another home) is flagged, not reported as forced
        deaf = type("D", (Stub,), {"status": lambda self: {"request_batching": {"mode": "serial"}}})
        calls.clear()
        outd = RC.studio_race(cell, deaf(), opts, 16, 4, lambda m: None)
        want(bool(outd.get("inject_problem")), "an injection Studio never saw was not flagged")
        want(out["sizes"]["2"]["promoted"] and not out["sizes"]["4"]["promoted"], "per-size verdicts kept")
        clause = TR._race_of({"studio_race": out})
        want("2: promoted (lb 1.12)" in clause and "4: no (lb 0.97)" in clause and "harness G2c" in clause,
             f"report clause {clause!r}")
        # negative controls: no injection without the option; a race that never ran is reported as an error
        Path(td, "cache", "batch_quality.json").unlink()
        calls.clear()
        out2 = RC.studio_race(cell, Stub(), {"studio_race": True}, 4, 4, lambda m: None)
        want("g2c_injected" not in out2 and not Path(td, "cache", "batch_quality.json").exists(),
             "a race arm without studio_g2c_inject wrote a verdict")

        class Missing(Stub):
            def batch_race(self, body, timeout_s = 0):
                return {"status": 404, "detail": "Not Found", "s": 0.0}

        out3 = RC.studio_race(cell, Missing(), {"studio_race": True}, 4, 4, lambda m: None)
        want(out3.get("error", "").startswith("HTTP 404"), f"missing route not an error: {out3}")
        refused = type("R", (Stub,), {"batch_race": lambda self, b, timeout_s = 0: {
            "status": 409, "detail": "this family's pipeline renders one image per forward", "s": 0.0}})
        out4 = RC.studio_race(cell, refused(), {"studio_race": True}, 4, 4, lambda m: None)
        want(out4.get("refused") and not out4.get("error") and not out4.get("extra_warmups"),
             f"a Studio refusal is recorded, not retried or failed: {out4}")
    qw = "t_submit + server metrics.stage_durations.queue_wait_ms"
    reqs = [{"ok": True, "t_start": t, "t_start_source": qw} for t in (10.0, 10.03, 10.07, 12.5, 12.55)]
    want(RC.shared_start_max(reqs)[0] == 3, f"queue-wait batch grouping {RC.shared_start_max(reqs)}")
    serial = [{"ok": True, "t_start": 10.0 + 0.3 * i, "t_start_source": qw} for i in range(6)]
    want(RC.shared_start_max(serial)[0] == 1, "serial queue-wait starts grouped as a batch")
    other = [{"ok": True, "t_start": t} for t in (5.001, 5.002, 7.0)]
    want(RC.shared_start_max(other)[0] == 2, "other stacks: 10 ms rounding kept")


def request_batch_checks(failures: list) -> None:
    """options.request_batch (one user, one request for B images): throughput counts images, the baseline UI graph
    rewrite sets every batch_size input, the engine body asks n = B, a short batch is an error, B = 1 is unchanged."""
    import base64 as _b64  # noqa: PLC0415
    import io as _io  # noqa: PLC0415

    import bline_graphs as CG  # noqa: PLC0415
    import concurrency as K  # noqa: PLC0415
    import engines as E  # noqa: PLC0415
    from backends.blineui import with_batch_size  # noqa: PLC0415
    from backends.studio_http import generate_fields as sgf  # noqa: PLC0415
    from backends.studio_http import openai_body  # noqa: PLC0415

    def want(cond, msg):
        if not cond:
            failures.append(f"request batch: {msg}")

    # B = 4 at N = 1: 9 requests 2 s apart, 4 images each: the window (after completion 1) is 8 requests = 32 images
    reqs = [{"ok": True, "t_submit": 2.0 * i, "t_done": 2.0 * i + 2.0, "outputs": 4} for i in range(9)]
    tp = K.throughput(reqs, 1)
    want(tp["window"]["outputs"] == 32 and abs(tp["per_min"] - 120.0) < 1e-6, f"B=4 window {tp.get('window')} "
         f"per_min {tp.get('per_min')}")
    want(abs(tp["overall_per_min"] - 36 / 18 * 60) < 1e-6 and tp.get("outputs") == 36, f"B=4 overall {tp}")
    one = K.throughput([{**r, "outputs": 1} for r in reqs], 1)
    base = K.throughput([{k: v for k, v in r.items() if k != "outputs"} for r in reqs], 1)
    want(one == base and base["per_min"] == 30.0 and "outputs" not in base, "B=1 throughput changed")
    # the baseline UI: every batch_size input of a real graph builder's output, a link input untouched, B=1 unchanged
    p = CG.GraphParams(prompt = "x", seed = 1, steps = 4, files = {"dit": "d.safetensors", "te": "t.safetensors",
                                                                  "vae": "v.safetensors"})
    g = CG.build("flux2-klein", p)
    sizes = [n["inputs"]["batch_size"] for n in g.values() if "batch_size" in (n.get("inputs") or {})]
    g4 = with_batch_size(json.loads(json.dumps(g)), 4)
    sizes4 = [n["inputs"]["batch_size"] for n in g4.values() if "batch_size" in (n.get("inputs") or {})]
    want(sizes and set(sizes) == {1} and set(sizes4) == {4}, f"bline batch_size rewrite {sizes} -> {sizes4}")
    want(with_batch_size(json.loads(json.dumps(g)), 1) == g, "B=1 graph changed")
    linked = {"1": {"class_type": "X", "inputs": {"batch_size": ["2", 0]}}}
    try:
        with_batch_size(linked, 4)
        want(False, "a graph with no literal batch_size input was batched")
    except Exception as exc:  # noqa: BLE001
        want("no node with a batch_size" in str(exc), f"linked batch_size: {exc}")
    # engines and Studio: n = B on the OpenAI body, the native render's batch_size, B = 1 bodies unchanged
    cell = {"width": 1024, "height": 1024, "guidance": 1.0, "options": {"request_batch": 4}}
    row = {"prompt": "p", "seed": 7}
    want(E.image_body("sglang", cell, row, 4)["n"] == 4, "engine body n")
    want(E.image_body("vllm_omni", {**cell, "options": {}}, row, 4)["n"] == 1, "engine B=1 body n")
    want(openai_body(cell, cell["options"], 4, 7, "p")["n"] == 4, "Studio OpenAI body n")
    want(sgf(cell, cell["options"], 4, 7, "image").get("batch_size") == 4, "Studio native batch_size")
    want("batch_size" not in sgf(cell, {}, 4, 7, "image") and openai_body(cell, {}, 4, 7, "p")["n"] == 1,
         "Studio B=1 fields changed")
    want("batch_size" not in sgf(cell, cell["options"], 4, 7, "video"), "a video render got batch_size")
    # a response with fewer images than asked is an error
    from PIL import Image  # noqa: PLC0415

    buf = _io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, format = "PNG")
    one_img = {"data": [{"b64_json": _b64.b64encode(buf.getvalue()).decode()}]}
    mc = E.MediaClient("http://127.0.0.1:9")
    mc.request = lambda *a, **k: one_img
    try:
        mc.images({"n": 4})
        want(False, "a 1-image answer to n=4 was accepted")
    except RuntimeError as exc:
        want("asked 4 images, got 1" in str(exc), f"short batch error text: {exc}")
    imgs, _ = mc.images({"n": 1})
    want(len(imgs) == 1, "n=1 answer")


def engine_generate_override_checks(failures: list) -> None:
    """An arm's options.generate render fields reach engine cells too (the engine request builders read only cell
    fields), the arm's own dict is never consumed by one card, and arms asking for different steps are refused."""
    import models as M
    import plan as PL

    try:
        klein = M.load_card("flux.2-klein-4b")
        zt = M.load_card("z-image-turbo")
        arms = [{"stack": "studio", "format": "bf16", "options": {"generate": {"steps": 2}}},
                {"stack": "sglang", "format": "bf16", "batching": "both", "options": {"generate": {"steps": 2}}}]
        req = {"name": "gen_override", "revisions": {"unsloth_sha": "a" * 40, "zoo_sha": "b" * 40, "bline_ref": "v0"},
               "models": ["flux.2-klein-4b", "z-image-turbo"], "arms": arms, "targets": ["colab:G4"],
               "concurrency": [4], "repeats": 3, "n": 2, "warmup": 1, "parity": False}
        plan = PL.build_plan(req, {"flux.2-klein-4b": klein, "z-image-turbo": zt})
        steps = {(c.get("family"), c["options"]["arm"]["stack"]): c.get("steps") for c in plan["cells"]}
        want = {k: 2 for k in steps}
        if not steps or steps != want or {f for f, _ in steps} != {"flux.2-klein-4b", "z-image-turbo"}:
            failures.append(f"generate override: generate.steps 2 did not reach every arm of every card: {steps}")
        if arms[1]["options"]["generate"] != {"steps": 2} or arms[0]["options"]["generate"] != {"steps": 2}:
            failures.append(f"generate override: planning consumed the arm's own generate dict: {arms}")
        req2 = json.loads(json.dumps(req))
        req2["arms"][1]["options"]["generate"] = {"steps": 4}
        req2["models"] = ["flux.2-klein-4b"]
        plan2 = PL.build_plan(req2, {"flux.2-klein-4b": klein})
        why = [x["reason"] for x in plan2["not_run"] if x.get("arm") == "comparison"]
        if plan2["comparisons"] or not any("different settings" in w and "steps" in w for w in why):
            failures.append(f"generate override: Studio 2 steps vs SGLang 4 steps was planned: {why}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"generate override checks crashed: {type(exc).__name__}: {exc}")


def request_batch_aa_checks(failures: list) -> None:
    """A request-batched comparison (_c1_rb<B>) runs every arm twice on a timing target: its own A/A band, since a band
    from the 1-image levels never matches its id (throughput_report._band_key strips only _c<level>)."""
    import models as M
    import plan as PL

    try:
        klein = M.load_card("flux.2-klein-4b")
        arms = [{"stack": "studio", "format": "bf16", "request_batch": [4]},
                {"stack": "sglang", "format": "bf16", "batching": "both", "request_batch": [4]}]
        req = {"name": "rb_aa", "revisions": {"unsloth_sha": "a" * 40, "zoo_sha": "b" * 40, "bline_ref": "v0"},
               "models": ["flux.2-klein-4b"], "arms": arms, "targets": ["colab:G4"], "concurrency": [1, 4],
               "request_batch": [4], "repeats": 3, "n": 2, "warmup": 1, "parity": False}
        plan = PL.build_plan(req, {"flux.2-klein-4b": klein})
        rb = [c for c in plan["comparisons"] if c["id"].endswith("_rb4")]
        runs = {a: len(t) for c in rb for a, t in c["runs"].items()}
        if not rb or not runs or any(n != 2 for n in runs.values()):
            failures.append(f"request_batch A/A: a _rb4 comparison does not run every arm twice: {runs or rb}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"request_batch A/A checks crashed: {type(exc).__name__}: {exc}")


def engine_fixed_render_checks(failures: list) -> None:
    """SGLang's MiniMax-H3 request is a fixed task + target (864x480, 124 frames at 24 fps): a comparison asking for
    another clip length is refused at plan time, not timed as if both engines rendered the same clip."""
    import models as M
    import plan as PL

    try:
        h3 = M.load_card("minimax-h3")
        arms = [{"stack": "vllm_omni", "format": "bf16", "batching": "max1"},
                {"stack": "sglang", "format": "bf16", "batching": "max1"}]
        base = {"name": "h3_fixed", "revisions": {"unsloth_sha": "a" * 40, "zoo_sha": "b" * 40, "bline_ref": "v0"},
                "arms": arms, "targets": ["colab:A100-80"], "concurrency": [1], "repeats": 3, "n": 1, "warmup": 1,
                "parity": False}
        plan = PL.build_plan({**base, "models": ["minimax-h3"]}, {"minimax-h3": h3})
        if not plan["comparisons"]:
            failures.append(f"fixed render: the default H3 workload was refused: {plan['not_run']}")
        plan39 = PL.build_plan({**base, "models": [{"family": "minimax-h3", "frames": 39}]}, {"minimax-h3": h3})
        why = [x["reason"] for x in plan39["not_run"] if x.get("arm") == "comparison"]
        if plan39["comparisons"] or not any("always renders 124" in w for w in why):
            failures.append(f"fixed render: a 39-frame H3 comparison with SGLang's fixed target was planned: {why}")
        import engines as E

        vo = [c for c in plan["cells"] if c["options"]["arm"]["stack"] == "vllm_omni"]
        sg = [c for c in plan["cells"] if c["options"]["arm"]["stack"] == "sglang"]
        row = {"prompt": "p", "seed": 1}
        fv = E.video_fields("vllm_omni", vo[0], row, 20) if vo else {}
        if fv.get("aspect_ratio") != "16:9" or (fv.get("width"), fv.get("height")) != (864, 480):
            failures.append(f"aspect ratio: vLLM-Omni H3 864x480 request lacks aspect_ratio 16:9 + its size: {fv}")
        if sg and "aspect_ratio" in E.video_fields("sglang", sg[0], row, 20):
            failures.append("aspect ratio: the SGLang H3 request gained an aspect_ratio")
        if "aspect_ratio" in E.video_fields("vllm_omni", {"width": 864, "height": 480, "options": {}}, row, 20):
            failures.append("aspect ratio: a vLLM-Omni video card without engines.aspect_ratio sent one")
        names = ["21:9", "16:9", "4:3", "1:1", "3:4", "9:16"]
        got = [E.nearest_aspect_ratio(w, h, names) for w, h in ((1280, 704), (480, 864), (1024, 1024), (832, 640))]
        if got != ["16:9", "9:16", "1:1", "4:3"]:
            failures.append(f"aspect ratio: nearest named ratios {got}")
        why = PL.fixed_render_mismatch([{**vo[0], "width": 856}]) if vo else None
        if not why or "floors it to 832" not in why or (vo and PL.fixed_render_mismatch(vo[:1])):
            failures.append(f"aspect ratio: an H3 canvas vLLM-Omni floors (856 -> 832) was not refused: {why}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"fixed render checks crashed: {type(exc).__name__}: {exc}")


def engine_path_provenance_checks(failures: list) -> None:
    """V14-03 (sgl-project/sglang#53312): SGLang's server warmup is pinned to the timed shape and the served path is
    read from the log (a BCG miss or an empty capture is a window problem). V14-05 (scripts#951): provenance.missing
    names every absent fact and the throughput table VOIDs an ok run whose provenance is incomplete."""
    import engines as E  # noqa: PLC0415
    import provenance as PV  # noqa: PLC0415
    import throughput_report as TR  # noqa: PLC0415
    from backends.openai_engine import sglang_served_path  # noqa: PLC0415

    def want(cond, msg):
        if not cond:
            failures.append(f"engine path / provenance: {msg}")

    ts = {"width": 832, "height": 448, "frames": 65, "steps": 8, "guidance": 1.0}
    f = E.sglang_path_flags({"timed_shape": ts}, False)
    want(f[:2] == ["--warmup-mode", "server"] and "--enable-breakable-cuda-graph" not in f
         and f[f.index("--warmup-resolutions") + 1] == "832x448" and f[f.index("--warmup-num-frames") + 1] == "65"
         and json.loads(f[f.index("--warmup-sampling-params") + 1]) == {"guidance_scale": 1.0, "num_inference_steps": 8},
         f"default warmup flags {f}")
    f2 = E.sglang_path_flags({"timed_shape": {"width": 1024, "height": 1024}, "engine_bcg": False}, False)
    want(f2[f2.index("--enable-breakable-cuda-graph") + 1] == "false" and "--warmup-num-frames" not in f2,
         f"pinned BCG off {f2}")
    argv, _, facts = E.server_command("sglang", Path("/x/bin"), "m", {"http": 1, "aux1": 2, "aux2": 3},
                                      {"timed_shape": ts})
    want("--warmup-resolutions" in argv and facts.get("warmup", {}).get("warmup-resolutions") == "832x448",
         f"server_command carries the timed warmup: {facts.get('warmup')}")
    argv_v, _, _ = E.server_command("vllm_omni", Path("/x/bin"), "m", {"http": 1, "aux1": 2, "aux2": 3},
                                    {"timed_shape": ts})
    want("--warmup-resolutions" not in argv_v, "vLLM-Omni got SGLang warmup flags")
    log_on = ('server_args: {"enable_breakable_cuda_graph": true}\n[Diffusion BCG] captured 12 segment(s), 3 tensor '
              "input(s) for x\nserver warmup req (832x448, 1/8 steps)")
    p_ok = sglang_served_path(log_on, "")
    want(p_ok["path"] == "breakable CUDA graphs" and not p_ok["problems"] and p_ok["warmup_shapes"] == ["832x448"],
         f"captured BCG path {p_ok}")
    p_miss = sglang_served_path(log_on, "quality=high has no captured breakable CUDA graphs (warmup captures ...)")
    want(p_miss["path"] == "eager" and any("#53312" in x for x in p_miss["problems"]), f"BCG miss not flagged {p_miss}")
    p_empty = sglang_served_path('"enable_breakable_cuda_graph": true', "")
    want(p_empty["problems"], "BCG on with nothing captured not flagged")
    p_off = sglang_served_path('"enable_breakable_cuda_graph": false', "")
    want(p_off["path"] == "eager" and not p_off["problems"], f"eager path flagged {p_off}")
    good = {"stack": "sglang", "engine": {"version": "0.5.23"}, "compile": {"state": "eager"},
            "checkpoint": [{"repo": "a/b", "revision": "c" * 40, "sha256": {"x.safetensors": "d" * 64}}],
            "components": {"transformer": {"attention": "fa3"}}}
    want(PV.missing(good) == [], f"complete provenance refused: {PV.missing(good)}")
    for key, mutate in (("engine", lambda g: g.update(engine = {"version": None})),
                        ("revision", lambda g: g["checkpoint"][0].update(revision = None)),
                        ("sha256", lambda g: g["checkpoint"][0].update(sha256 = None)),
                        ("attention", lambda g: g["components"]["transformer"].update(attention = PV.NR)),
                        ("compile", lambda g: g.update(compile = {"state": PV.NR}))):
        bad = json.loads(json.dumps(good))
        mutate(bad)
        want(any(key.split("_")[0] in x for x in PV.missing(bad)), f"missing {key} not named: {PV.missing(bad)}")
    want(PV.missing(None), "a record without provenance passed")
    import tempfile as _tf  # noqa: PLC0415

    with _tf.TemporaryDirectory() as hc:
        (Path(hc) / "models--a--b" / "snapshots" / ("e" * 40)).mkdir(parents = True)
        PV.HF_CACHES[:] = [hc]
        rev, src = PV.cache_revision("a/b")
        want(rev == "e" * 40 and "only snapshot" in str(src), f"cache revision {rev} {src}")
        want(PV.cache_revision("a/none") == (None, None), "a repo not in the cache got a revision")
        PV.HF_CACHES[:] = []
    st = {"resolved": {"attention_backend": {"value": "native", "engaged": "native"}}}
    want(str(PV._components_studio(st)["transformer"]["attention"]).startswith("native"), "Studio resolved attention")
    rec = {"tag": "t", "cell": {"family": "f", "options": {"concurrency": 1, "arm": {"label": "a", "stack": "sglang",
                                                                                         "comparison": "f_c1"}}},
           "throughput": {"per_min": 1.0}, "arm": {"label": "a", "stack": "sglang", "comparison": "f_c1"}}
    out = TR.table([(Path("."), rec, "ok", [])], None, require_provenance = True)
    nok = [x for e in out["comparisons"] for x in e.get("not_ok") or []]
    want(nok and nok[0]["verdict"] == "VOID" and "provenance" in nok[0]["reason"], f"table kept a run without "
         f"provenance: {nok}")
    out2 = TR.table([(Path("."), {**rec, "provenance": good}, "ok", [])], None, require_provenance = True)
    want(not [x for e in out2["comparisons"] for x in e.get("not_ok") or []], "complete provenance VOIDed")


def b200_nov28_checks(root: Path, failures: list) -> None:
    """One check per bug the Nov 28 B200 run hit (14 ok / 34 VOID / 17 BROKEN / 14 NOT_RUN); each fails on the harness
    before the fix. b200_provenance_local_dir: the baseline UI's hf_hub_download(local_dir) files had no revision
    (19 VOID); b200_parity_gate_at_start: vm_driver gated only after a parity slot of its own slice;
    b200_engine_startup_cards: vLLM-Omni H3 auto partition 'combined' (needs Ref2VA/) and LTX-2.5's DiffVAE sidecar
    from another repo at a pinned revision (10 BROKEN); b200_canvas_limits: LTX-2.5 832x448 refused by Studio inside
    a lease (5 BROKEN); b200_flux3_shift: the FLUX.3 graph ignored the card shift (parity VOID, alpha 6.93 vs 16);
    b200_request_n: engines that return one image per request planned at B = 4 (2 BROKEN);
    b200_time_accounting: the report read only the last lease's driver_summary.json; b200_kernel_prefetch: vLLM-Omni
    LTX-2.5's DiffVAE Hub kernel (shi-labs/natten v1) absent from the offline server's cache (every cell BROKEN)."""
    import math

    import models as M
    import parity as PG
    import plan as PL
    import provenance as PV
    import report as RP

    def want(name: str, cond, msg: str) -> None:
        if not cond:
            failures.append(f"{name}: {msg}")

    base = root / "b200_nov28"
    wipe(base)
    base.mkdir(parents = True)

    # b200_provenance_local_dir
    name = "b200_provenance_local_dir"
    try:
        ld = base / "cm" / "black-forest-labs__flux-3-image-klein-bline"
        f = ld / "vae" / "flux2-vae.safetensors"
        f.parent.mkdir(parents = True)
        f.write_bytes(b"x")
        meta = ld / ".cache" / "huggingface" / "download" / "vae" / "flux2-vae.safetensors.metadata"
        meta.parent.mkdir(parents = True)
        meta.write_text("09192d1abae1e57e1a2fcbc5b701cd1d9e2abd51\n" + "8" * 64 + f"\n{time.time() + 5}\n")
        other = base / "cm" / "loose.safetensors"  # a hand-placed / built file: no metadata, nothing claimed
        other.write_bytes(b"y")
        fr = PV.file_revisions({"vae": str(f), "te": [str(other)]})
        want(name, len(fr) == 1 and fr[0]["revision"].startswith("09192d1a") and fr[0]["file"] ==
             "vae/flux2-vae.safetensors", f"file_revisions {fr}")
        rec = {"backend": "blineui", "cell": {"backend": "blineui", "card": "flux.3-klein", "variant": "bf16",
                        "options": {"files": {"dit": str(other), "te": str(other), "vae": str(f)}}},
               "arm": {"label": "c_bf16", "format": "bf16", "stack": "blineui"}, "status": {"file_revisions": fr}}
        rp = base / "rec" / "record.json"
        rp.parent.mkdir()
        prov = PV.build(rec, rp, {}, hf_api = False)
        vae = [c for c in prov["checkpoint"] if c.get("file") == "vae/flux2-vae.safetensors"]
        want(name, vae and vae[0]["revision"] == "09192d1abae1e57e1a2fcbc5b701cd1d9e2abd51"
             and "metadata" in vae[0]["revision_source"] and (vae[0].get("sha256") or {}).get(vae[0]["file"]),
             f"the downloaded VAE's revision / sha256 not taken from its metadata: {vae}")
        miss = PV.missing(prov)
        want(name, not any("flux2-vae" in m for m in miss), f"still missing: {miss}")
        # the gate is not weakened: the same record WITHOUT metadata still names the missing revision
        meta.unlink()
        prov2 = PV.build({**rec, "status": {}}, rp, {}, hf_api = False)
        want(name, any("flux2-vae.safetensors: loaded revision not reported" in m for m in PV.missing(prov2))
             or any(c.get("revision") and "metadata" not in c.get("revision_source", "")
                    for c in prov2["checkpoint"] if c.get("file") == "vae/flux2-vae.safetensors"),
             f"a file with no download metadata got a metadata revision: {prov2['checkpoint']}")
        src = (Path(__file__).parent / "backends" / "blineui.py").read_text()
        want(name, '"file_revisions": self.file_revisions' in src, "the baseline-UI backend does not record "
             "file_revisions at load")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"{name} crashed: {type(exc).__name__}: {exc}")

    # b200_parity_gate_at_start
    name = "b200_parity_gate_at_start"
    try:
        gres = {"void": [("cmpV", "bf16")], "pending": [
            {"comparison": "cmpP", "format": "bf16", "a": "s_probe", "b": "c_probe_later"},
            {"comparison": "cmpQ", "format": "bf16", "a": "s_probe_q", "b": "c_probe_failed"}]}
        got = set(PG.blocked_groups(gres, scheduled = {"c_probe_later"}))
        want(name, got == {("cmpV", "bf16"), ("cmpQ", "bf16")}, f"blocked {got}")
        want(name, set(PG.blocked_groups(gres)) == {("cmpV", "bf16"), ("cmpP", "bf16"), ("cmpQ", "bf16")},
             "with nothing scheduled every pending pair must block")
        vsrc = (Path(__file__).parent / "targets" / "vm_driver.py").read_text()
        i_gate = vsrc.find("scheduled = {it[\"tag\"] for slot in vm[\"slots\"] for it in slot}")
        i_loop = vsrc.find("for si, slot in enumerate(vm[\"slots\"]):")
        want(name, 0 <= i_gate < i_loop, "vm_driver does not gate from the records on disk before its first slot")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"{name} crashed: {type(exc).__name__}: {exc}")

    # b200_engine_startup_cards
    name = "b200_engine_startup_cards"
    try:
        h3 = M.load_card("minimax-h3")
        cell = PL._engine_cell(h3, {"stack": "vllm_omni", "format": "bf16", "batching": "max1"},
                               {"kind": "video", "options": {}})
        args = cell["options"].get("engine_args") or []
        ign = (PL.engine_entry(h3, "vllm_omni", "bf16") or {}).get("ignore_patterns") or []
        want(name, "Ref2VA/*" not in ign or ("--task-type" in args and args[args.index("--task-type") + 1] in
                                             ("fl2va", "t2va")),
             f"vLLM-Omni H3 skips Ref2VA/ but serves the auto ('combined') partition: engine_args {args}")
        want(name, "--trust-remote-code" in args,
             f"vLLM-Omni H3's FL2VA VAEs ship auto_map code and refuse to load without --trust-remote-code: {args}")
        ltx = M.load_card("ltx-2.5")
        pf = PL.engine_prefetch(ltx, "vllm_omni", "bf16")
        side = [e for e in pf.values() if e.get("repo") == "Lightricks/LTX-2.5"
                and e.get("file") == "vae/ltx-2.5-video-vae-bf16.safetensors"]
        want(name, side and side[0].get("revision") == "8a4ff96f581e72bedc1b44367581c49d544a05f1",
             f"vLLM-Omni LTX-2.5's DiffVAE sidecar is not prefetched at its pinned revision: {pf}")
        sys.path.insert(0, str(Path(__file__).parent / "targets"))
        import huggingface_hub as HH
        import vm_driver as VD

        seen, real = [], HH.hf_hub_download
        HH.hf_hub_download = lambda *a, **k: seen.append((a, k))
        try:
            VD.prefetch({"x": {"repo": "o/r", "file": "f.safetensors", "revision": "c" * 40}},
                        {"HF_HUB_CACHE": str(base / "hub"), "HF_HOME": str(base)})
        finally:
            HH.hf_hub_download = real
        want(name, seen and seen[0][1].get("revision") == "c" * 40, f"prefetch dropped the file revision: {seen}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"{name} crashed: {type(exc).__name__}: {exc}")

    # b200_kernel_prefetch: vLLM-Omni LTX-2.5's DiffVAE loads kernels.get_kernel("shi-labs/natten", version=1); the
    # offline server found no refs/v1 in its cache (every vLLM-Omni LTX-2.5 cell BROKEN at startup)
    name = "b200_kernel_prefetch"
    try:
        ltx = M.load_card("ltx-2.5")
        want(name, not M.validate_card(ltx), f"ltx-2.5 card invalid: {M.validate_card(ltx)}")
        req = {"name": "kern", "revisions": {"unsloth_sha": "a" * 40, "zoo_sha": "b" * 40, "bline_ref": "v0"},
               "models": [{"family": "ltx-2.5", "width": 768, "height": 512, "frames": 65}],
               "arms": [{"stack": "studio", "format": "bf16"}, {"stack": "vllm_omni", "format": "bf16"}],
               "targets": ["local:B200"], "repeats": 3, "n": 1, "warmup": 1, "parity": False}
        plan = PL.build_plan(req, {"ltx-2.5": ltx})
        kern = {k: e for k, e in plan["prefetch"].items() if e.get("kernel_version") is not None}
        want(name, any(e.get("repo") == "shi-labs/natten" and e.get("kernel_version") == 1
                       and e.get("engine") == "vllm_omni" for e in kern.values()),
             f"the vLLM-Omni LTX-2.5 cell plans no shi-labs/natten v1 kernel prefetch: {sorted(plan['prefetch'])}")
        want(name, any(k in c.get("prefetch", []) for c in plan["comparisons"] for k in kern),
             "the kernel prefetch is not tied to its comparison (plan_carry would drop it from the VM export)")
        want(name, "KERNEL_PREFETCH:" in PL.listing(plan) and "shi-labs/natten version=1" in PL.listing(plan),
             "the dry-run listing does not show the kernel prefetch")
        sys.path.insert(0, str(Path(__file__).parent / "targets"))
        import vm_driver as VD

        cache = base / "kc" / "hub"
        calls = []

        class R:
            def __init__(self, out):
                self.returncode, self.stdout, self.stderr = 0, out, ""

        def fake_run(argv, env = None, **k):
            calls.append((argv, dict(env or {})))
            if "KERNEL_PREFETCH" in argv[2] and "get_kernel" in argv[2] and "HF_HUB_OFFLINE" not in env:
                d = Path(env["KERNELS_CACHE"]) / "kernels--shi-labs--natten"
                (d / "refs").mkdir(parents = True, exist_ok = True)
                (d / "refs" / "v1").write_text("d" * 40)
                (d / "trees").mkdir(exist_ok = True)
                return R('KERNEL_PREFETCH {"kernels": "0.16.1", "variant": "torch213-cxx11-cu130-x86_64-linux", '
                         '"how": ["get_kernel"]}\n')
            return R("KERNEL_OFFLINE " + "d" * 40 + " torch213-cxx11-cu130-x86_64-linux\n")

        real_run = VD.subprocess.run
        VD.subprocess.run = fake_run
        try:
            VD.prefetch(kern, {"HF_HUB_CACHE": str(cache), "HF_HOME": str(base / "kc"), "HF_HUB_OFFLINE": "1",
                               "DIFFUSION_BENCH_VLLM_OMNI_PYTHON": "/venvs/vllm_omni/bin/python"})
        finally:
            VD.subprocess.run = real_run
        want(name, len(calls) == 2 and all(a[0] == "/venvs/vllm_omni/bin/python" for a, _ in calls),
             f"the kernel prefetch did not run in the vLLM-Omni engine venv: {[a[:1] for a, _ in calls]}")
        if len(calls) == 2:
            (a0, e0), (a1, e1) = calls
            want(name, "get_kernel" in a0[2] and a0[3:] == ["shi-labs/natten", "1"] and "HF_HUB_OFFLINE" not in e0
                 and e0.get("KERNELS_CACHE") == str(cache) and e0.get("HF_HUB_CACHE") == str(cache),
                 f"the fetch is not an online get_kernel into the server's cache: {a0[3:]} {e0.get('KERNELS_CACHE')}")
            want(name, e1.get("HF_HUB_OFFLINE") == "1" and "select_revision_or_version" in a1[2],
                 "the prefetched kernel is not re-resolved offline (the server's lookup)")
        want(name, not (cache / "kernels--shi-labs--natten" / "trees").exists(),
             "the tree listing is kept: huggingface_hub then refuses the partial kernel snapshot offline")
        vsrc = (Path(__file__).parent / "targets" / "vm_driver.py").read_text()
        i_kc = vsrc.find('env["KERNELS_CACHE"] = env.get("HF_HUB_CACHE")')
        want(name, 0 <= i_kc < vsrc.find("    prefetch(pre, env)") < vsrc.find('for si, slot in enumerate(vm["slots"]):'),
             "the servers' KERNELS_CACHE is not pinned to the prefetched hub cache before prefetch and the first slot")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"{name} crashed: {type(exc).__name__}: {exc}")

    # b200_canvas_limits
    name = "b200_canvas_limits"
    try:
        ltx = M.load_card("ltx-2.5")
        want(name, PL.canvas_problem(ltx, 832, 448), "832x448 (372,736 px) is not refused for LTX-2.5")
        want(name, PL.canvas_problem(ltx, 768, 512) is None, f"768x512 refused: {PL.canvas_problem(ltx, 768, 512)}")
        want(name, PL.canvas_problem(ltx, 800, 512), "800x512 (not a multiple of 64) is not refused")
        req = {"name": "canvas", "revisions": {"unsloth_sha": "a" * 40, "zoo_sha": "b" * 40, "bline_ref": "v0"},
               "models": [{"family": "ltx-2.5", "width": 832, "height": 448, "frames": 65}],
               "arms": [{"stack": "studio", "format": "bf16"}, {"stack": "sglang", "format": "bf16"}],
               "targets": ["colab:G4"], "repeats": 3, "n": 1, "warmup": 1, "parity": False}
        try:
            PL.build_plan(req, {"ltx-2.5": ltx})
            want(name, False, "the planner accepted an 832x448 LTX-2.5 canvas")
        except SystemExit as exc:
            want(name, "393,216" in str(exc), f"refusal without the limit: {exc}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"{name} crashed: {type(exc).__name__}: {exc}")

    # b200_flux3_shift
    name = "b200_flux3_shift"
    try:
        import bline_graphs as G

        f3 = M.load_card("flux.3-klein")
        g = G.build("flux3-klein", M.graph_params(f3))
        node = [n for n in g.values() if n.get("class_type") == "ModelSamplingFlux"]
        want(name, node and abs(node[0]["inputs"]["base_shift"] - math.log(16.0)) < 1e-5
             and node[0]["inputs"]["max_shift"] == node[0]["inputs"]["base_shift"],
             f"the FLUX.3 klein graph does not sample at BFL's alpha 16 (mu ln 16): {node}")

        def bline_sigmas(mu: float, steps: int) -> list:  # bline model_sampling.ModelSamplingFlux + simple scheduler
            tab = [math.exp(mu) / (math.exp(mu) + (1 / (i / 10000) - 1)) for i in range(1, 10001)]
            ss = len(tab) / steps
            return [tab[-(1 + int(x * ss))] for x in range(steps)] + [0.0]

        if node:
            got = bline_sigmas(node[0]["inputs"]["base_shift"], 16)
            ref = [16 * t / (1 + 15 * t) for t in (1 - k / 16 for k in range(16))] + [0.0]  # BFL sampling.py
            want(name, max(abs(a - b) for a, b in zip(got, ref)) < 1e-6, "ln 16 sigmas != alpha 16 schedule")
        g0 = G.build("flux3-klein", M.graph_params(f3, shift = 1.93586))
        want(name, not [n for n in g0.values() if n.get("class_type") == "ModelSamplingFlux"],
             "the native mu (BlineUI's own Flux3 default) added a node the template lacks")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"{name} crashed: {type(exc).__name__}: {exc}")

    # b200_request_n
    name = "b200_request_n"
    try:
        f3, krea, qwen = M.load_card("flux.3-klein"), M.load_card("krea-2"), M.load_card("qwen-image-2.1")
        want(name, PL.request_n_refused(f3, {"stack": "vllm_omni", "format": "bf16"}), "vLLM-Omni FLUX.3 n > 1")
        want(name, PL.request_n_refused(krea, {"stack": "sglang", "format": "bf16"}), "SGLang Krea-2 n > 1")
        want(name, PL.request_n_refused(qwen, {"stack": "sglang", "format": "bf16"}) is None, "SGLang Qwen refused")
        req = {"name": "rn", "revisions": {"unsloth_sha": "a" * 40, "zoo_sha": "b" * 40, "bline_ref": "v0"},
               "models": ["flux.3-klein"], "targets": ["colab:G4"], "concurrency": [1], "request_batch": [4],
               "arms": [{"stack": "studio", "format": "bf16", "request_batch": [4]},
                        {"stack": "vllm_omni", "format": "bf16", "batching": "max1", "request_batch": [4]}],
               "repeats": 3, "n": 1, "warmup": 1, "parity": False}
        plan = PL.build_plan(req, {"flux.3-klein": f3})
        rb_vo = [c["tag"] for c in plan["cells"] if (c.get("options") or {}).get("request_batch")
                 and (c["options"].get("arm") or {}).get("stack") == "vllm_omni"]
        want(name, not rb_vo, f"vLLM-Omni FLUX.3 B=4 cells planned: {rb_vo}")
        want(name, any("one image per request" in (x.get("reason") or "") for x in plan["not_run"]),
             f"no NOT_RUN reason for vLLM-Omni FLUX.3 B=4: {plan['not_run']}")
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - a planner refusal is SystemExit
        failures.append(f"{name} crashed: {type(exc).__name__}: {exc}")

    # b200_time_accounting
    name = "b200_time_accounting"
    try:
        vm = base / "runs" / "vmX"
        vm.mkdir(parents = True)

        def summ(tags: dict, el: float) -> dict:
            return {"vm": "vmX", "target": "local:B200", "elapsed_s": el, "time": {"prefetch_s": 1.0},
                    "results": {t: {"s": s, "verdict": "ok"} for t, s in tags.items()}}

        (vm / "driver_summary_b1.json").write_text(json.dumps(summ({"m_c1__s__k1p0": 100.0}, 110)))
        (vm / "driver_summary_b2.json").write_text(json.dumps(summ({"m_c1__c__k1p1": 50.0}, 60)))
        (vm / "driver_summary.json").write_text(json.dumps(summ({"m_c1__c__k1p1": 50.0}, 60)))  # = the last lease
        rows = RP.time_accounting(base / "runs")
        want(name, len(rows) == 1 and rows[0]["timed_s"] == 150.0, f"rows {rows}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"{name} crashed: {type(exc).__name__}: {exc}")


def _CU_shim():
    import budget as B

    return B.SHIM


def png_parity_checks(failures: list) -> None:
    """PNG encode parity: each engine's output_compression -> zlib level mapping (mirrors vLLM-Omni 0.34.0 and SGLang
    0.5.23), the pinned request bodies, png_facts on real PIL / stored PNGs, and the parity gate's png row."""
    import io as _io
    import struct as _st
    import traceback
    import zlib as _z

    import numpy as np

    import engines as E
    import parity as P
    from PIL import Image as _Im

    try:
        # upstream mappings at known points: vLLM-Omni default 100 -> 0, SGLang None / 75 -> 0
        for f, oc, want in ((E.vllm_omni_png_level, None, 0), (E.vllm_omni_png_level, 100, 0),
                            (E.vllm_omni_png_level, 88, 1), (E.vllm_omni_png_level, 98, 1),
                            (E.vllm_omni_png_level, 87, 2), (E.vllm_omni_png_level, 0, 9),
                            (E.sglang_png_level, None, 0), (E.sglang_png_level, 75, 0), (E.sglang_png_level, 11, 1),
                            (E.sglang_png_level, 5, 0), (E.sglang_png_level, 100, 9)):
            if f(oc) != want:
                failures.append(f"png pin: {f.__name__}({oc}) = {f(oc)}, want {want}")
        for eng in ("vllm_omni", "sglang"):
            for lvl in range(10):
                oc = E.png_compression_for(eng, lvl)
                if oc is None or E.ENGINE_PNG_LEVEL[eng](oc) != lvl:
                    failures.append(f"png pin: {eng} level {lvl} -> output_compression {oc} does not map back")
        cell, row = {"width": 64, "height": 64}, {"prompt": "p", "seed": 1}
        for eng in ("vllm_omni", "sglang"):
            b = E.image_body(eng, cell, row, 4)
            pin = E.png_pin(eng, b, {})
            if b.get("output_format") != "png" or not pin["pinned"] or pin["level"] != 1:
                failures.append(f"png pin: {eng} default body not pinned to level 1: {b} {pin}")
            b0 = E.image_body(eng, {**cell, "options": {"png_compress_level": "engine"}}, row, 4)
            if "output_compression" in b0 or E.png_pin(eng, b0, {"png_compress_level": "engine"})["pinned"]:
                failures.append(f"png pin: {eng} 'engine' arm must leave the engine default: {b0}")
            # an engine_request override that moves the knob is caught as unpinned (level 0 for both engines)
            bo = E.image_body(eng, {**cell, "options": {"engine_request": {"output_compression": 100 if eng ==
                                                                           "vllm_omni" else 75}}}, row, 4)
            po = E.png_pin(eng, bo, {})
            if po["pinned"] or po["level"] != 0:
                failures.append(f"png pin: {eng} override to the engine default not seen as unpinned: {po}")
        bj = E.image_body("vllm_omni", {**cell, "output_format": "jpeg"}, row, 4)
        if bj.get("output_compression") != 75:
            failures.append(f"png pin: a jpeg cell must keep quality 75: {bj}")
        try:
            E.png_pin_level({"png_compress_level": 12})
            failures.append("png pin: level 12 accepted")
        except ValueError:
            pass
        # png_facts on what each stack writes: PIL levels (Studio 1, the baseline UI 4), a stored unfiltered PNG
        # (vLLM-Omni / SGLang at their defaults)
        rs = np.random.RandomState(3)
        img = _Im.fromarray((rs.rand(48, 40, 3) * 60 + np.arange(40)[None, :, None]).astype(np.uint8))

        def pil(level):
            buf = _io.BytesIO()
            img.save(buf, format = "PNG", compress_level = level)
            return buf.getvalue()

        def stored():
            a = np.asarray(img)
            rows = np.zeros((a.shape[0], 1 + a.shape[1] * 3), np.uint8)
            rows[:, 1:] = a.reshape(a.shape[0], -1)

            def ch(t, d):
                return _st.pack(">I", len(d)) + t + d + _st.pack(">I", _z.crc32(d, _z.crc32(t)))
            return (b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", _st.pack(">IIBBBBB", a.shape[1], a.shape[0], 8, 2, 0, 0, 0))
                    + ch(b"IDAT", _z.compress(rows.tobytes(), 0)) + ch(b"IEND", b""))
        noise = _Im.fromarray(np.random.RandomState(5).randint(0, 256, (64, 64, 3)).astype(np.uint8))

        def pil_noise(level):
            buf = _io.BytesIO()
            noise.save(buf, format = "PNG", compress_level = level)
            return buf.getvalue()
        for data, want in ((pil(0), "0-1"), (pil(1), 1), (pil(4), "2-5"), (pil(6), 6), (pil(9), "7-9"),
                           (stored(), "0-1")):
            got = (E.png_facts(data) or {}).get("level")
            if got != want:
                failures.append(f"png_facts: level {got!r}, want {want!r}")
        # incompressible rows at level 1: zlib may store the first block, so the bytes say "0-1", never 0
        if (E.png_facts(pil_noise(1)) or {}).get("level") not in (1, "0-1"):
            failures.append(f"png_facts: noise at level 1 read as {(E.png_facts(pil_noise(1)) or {}).get('level')!r}")
        fs = E.png_facts(stored()) or {}
        if fs.get("filters_head") != {"none": 16} or fs.get("first_block") != "stored":
            failures.append(f"png_facts: stored unfiltered PNG not recognised: {fs}")
        if E.png_facts(b"\xff\xd8jpeg") is not None:
            failures.append("png_facts: a non-PNG must give None")
        im, info = E.decode_image_bytes(pil(1))
        if im.size != (40, 48) or not isinstance(info.get("decode_s"), float) or info["png"]["level"] != 1:
            failures.append(f"decode_image_bytes: {im.size} {info}")
        ex = E.client_decode_extra([info, {"decode_s": 0.5, "png": {"level": 0}}], {"pinned": True, "level": 1})
        if ex.get("decode_s") is None or ex["decode_s"] < 0.5 or ex["png"].get("pin", {}).get("level") != 1 or \
                ex["png"].get("levels_in_response") != ["0", "1"]:
            failures.append(f"client_decode_extra: {ex}")

        # parity gate png row
        def blk(level, pinned = False, pin_level = None):
            return {"png": {"level": level, "pin": {"pinned": pinned, "level": pin_level, "source": "t"}}}
        cases = [
            (blk(1), blk("0-1"), False, "mismatch"),  # Studio level 1 vs vLLM-Omni's default stored PNG
            (blk("0-1", True, 1), blk("0-1", True, 1), False, "ok"),  # incompressible rows, both pinned to level 1
            (blk("2-5", True, 2), blk("2-5", True, 5), False, "mismatch"),  # one class, different pinned levels
            (blk("2-5"), blk("2-5"), False, "missing"),  # one class, no pins: levels unknown
            (blk(1), blk("2-5"), False, "mismatch"),  # Studio vs the baseline UI's SaveImage level 4
            (blk(1), blk(1), False, "ok"),
            (blk(1, True, 1), blk("0-1", True, 1), False, "ok"),  # pinned equal on both records
            (blk(1, True, 1), blk(0, False, 0), False, "mismatch"),  # one side pinned, the other not
            (blk(1, True, 1), blk("2-5", True, 1), False, "mismatch"),  # a pin the bytes contradict (shim not taken)
            (blk(1), blk(0), True, None),  # quality pair: no png row
            ({}, {}, False, None),  # older records without PNG facts: no row, backward compatible
            (blk(1), {}, False, "info"),  # a stack that does not report: listed, never voided
        ]
        for pa, pb, quality, want in cases:
            res = P.check_pair({"verdict": "ok", "arm": {"stack": "studio"}, "parity": pa},
                               {"verdict": "ok", "arm": {"stack": "vllm_omni"}, "parity": pb}, quality = quality)
            got = (res["checks"].get("png") or {}).get("status")
            if got != want:
                failures.append(f"parity png: {pa} vs {pb} quality={quality}: status {got!r}, want {want!r}")
            if want == "mismatch" and not any(r.startswith("png:") for r in res["reasons"]):
                failures.append(f"parity png: a level mismatch must be a VOID reason: {res['reasons']}")
        if not P.png_level_matches("0-1", 1) or P.png_level_matches("2-5", 1) or P.png_level_matches(None, 1):
            failures.append("parity png: png_level_matches wrong")
        # the baseline UI pin: the shim env on a launched server, and the shim's SaveImage patch on a stand-in module
        from backends import blineui as _CU
        _env = _CU.png_pin_env({"PYTHONPATH": "/x"}, {})
        if _env.get("DBENCH_PNG_COMPRESS_LEVEL") != "1" or not _env["PYTHONPATH"].startswith(str(_CU_shim())):
            failures.append(f"png pin: baseline UI env not pinned: {_env}")
        if "DBENCH_PNG_COMPRESS_LEVEL" in _CU.png_pin_env({"DBENCH_PNG_COMPRESS_LEVEL": "1"},
                                                          {"png_compress_level": "engine"}):
            failures.append("png pin: the 'engine' arm must not pin the baseline UI")
        import types as _types

        sys.path.insert(0, str(_CU_shim()))
        import dbench_hooks as _DH

        _mod = _types.ModuleType("nodes")

        class _Save:
            def __init__(self):
                self.compress_level = 4

        class _Preview(_Save):
            def __init__(self):
                self.compress_level = 1
        _mod.SaveImage, _mod.PreviewImage = _Save, _Preview
        _old = os.environ.get("DBENCH_PNG_COMPRESS_LEVEL")
        os.environ["DBENCH_PNG_COMPRESS_LEVEL"] = "1"
        try:
            _DH._patch_save_image(_mod)
        finally:
            if _old is None:
                os.environ.pop("DBENCH_PNG_COMPRESS_LEVEL", None)
            else:
                os.environ["DBENCH_PNG_COMPRESS_LEVEL"] = _old
        if _mod.SaveImage().compress_level != 1 or _mod.PreviewImage().compress_level != 1:
            failures.append("png pin: shim SaveImage patch did not set level 1")
        os.environ["DBENCH_PNG_COMPRESS_LEVEL"] = "1"
        try:
            _mod2 = _types.ModuleType("nodes")

            class _Save2:
                def __init__(self):
                    self.compress_level = 4

            class _Prev2(_Save2):
                def __init__(self):
                    super().__init__()
                    self.compress_level = 2
            _mod2.SaveImage, _mod2.PreviewImage = _Save2, _Prev2
            _DH._patch_save_image(_mod2)
            if _mod2.PreviewImage().compress_level != 2:
                failures.append("png pin: shim must leave a subclass with its own __init__ alone")
        finally:
            if _old is None:
                os.environ.pop("DBENCH_PNG_COMPRESS_LEVEL", None)
            else:
                os.environ["DBENCH_PNG_COMPRESS_LEVEL"] = _old
        res = P.check_pair({"verdict": "ok", "arm": {"stack": "studio"}, "parity": blk(1)},
                           {"verdict": "ok", "arm": {"stack": "vllm_omni"}, "parity": blk(0)}, waive = ("png",))
        if (res["checks"].get("png") or {}).get("status") != "waived":
            failures.append(f"parity png: --waive png not honoured: {res['checks'].get('png')}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"png parity checks crashed: {type(exc).__name__}: {exc}\n{traceback.format_exc()[-1500:]}")


def provenance_batch_memmode_checks(root: Path, failures: list) -> None:
    """Batch histogram, memory mode and build provenance reach records and reports; old records render UNAVAILABLE."""
    import subprocess as _sp
    import tempfile as _tf

    import run_cell as R
    import throughput_report as TR

    def _bad(what, got):
        failures.append(f"provenance (ENG-06 / BLINE-02 / BLINE-03): {what}: {str(got)[:400]}")

    try:
        ok = lambda n, **kw: [{"ok": True, "t_submit": 0.0, "t_start": None, **kw} for _ in range(n)]  # noqa: E731
        h = R.batch_histogram({"studio_call_sizes": {"2": 3, "1": 2}, "batch_max": 2}, ok(8))
        if h.get("sizes") != {"1": 2, "2": 3} or "batch_trace" not in str(h.get("source")) or \
                h.get("requests_in_histogram") != 8:
            _bad("Studio batch_trace call sizes not used as the histogram", h)
        h = R.batch_histogram({"batch_lines": 2, "batch_sizes": {"12": 1, "4": 1}, "batch_max": 12,
                               "batch_source": "SGLang 'Processed dynamic / native grouped batch' lines"}, ok(20))
        if h.get("sizes") != {"4": 1, "12": 1} or h.get("requests_unlogged") != 4 or "1" in h["sizes"]:
            _bad("SGLang log batches: unlogged requests must be counted apart, never as batch 1", h)
        h = R.batch_histogram({"batch_max": 4}, [{"ok": True, "fake_batch": 4} for _ in range(8)]
                              + [{"ok": True, "fake_batch": 1}])
        if h.get("sizes") != {"1": 1, "4": 2}:
            _bad("fake server per-request batch sizes not folded into calls", h)
        h = R.batch_histogram({"batch_max": 1, "batch_source": "baseline UI: one prompt at a time (prompt_worker)"}, ok(5))
        if h.get("sizes") != {"1": 5} or "stack statement" not in str(h.get("source")):
            _bad("a stack that states one request per call does not give {1: n}", h)
        qw = [{"ok": True, "t_start": t, "t_start_source": "t_submit + server metrics.stage_durations.queue_wait_ms"}
              for t in (10.0, 10.02, 10.05, 14.0, 18.0, 18.01)]
        h = R.batch_histogram({"batch_max": 3, "batch_source": "requests whose engine-reported start ..."}, qw)
        if h.get("sizes") != {"1": 1, "2": 1, "3": 1} or not str(h.get("source")).startswith("inferred"):
            _bad("vLLM-Omni queue-wait starts not grouped into an inferred histogram", h)
        for ev in ({}, {"batch_max": None, "batch_source": "attached server: its log is not ours"}):
            h = R.batch_histogram(ev, ok(3))
            if h.get("sizes") is not None or not str(h.get("source")).startswith("UNAVAILABLE"):
                _bad(f"no batch evidence ({ev}) must be UNAVAILABLE, not a histogram", h)
        o = R.batching_outcome({"observed_batch_max": 1, "batch_evidence": {"batch_source": "x"},
                                "request_batching": {"end": {"mode": "serial", "reason": "resident weights"}},
                                "rejected": 2, "window_problems": []})
        if o.get("batched") is not False or "resident weights" not in str(o.get("reason")) or \
                "2 request(s) rejected" not in str(o.get("reason")):
            _bad("batching_outcome lost Studio's serial reason or the rejections", o)
        o = R.batching_outcome({"observed_batch_max": None, "batch_evidence": {}})
        if o.get("batched") is not None or not str(o.get("reason")).startswith("UNAVAILABLE"):
            _bad("batching_outcome with no evidence must be UNAVAILABLE", o)
        reqs3 = [{"ok": True, "t_start": 5.0, "t_start_source": "t_submit + metrics.queue_wait_ms"},
                 {"ok": True}, {"ok": True}]
        h = R.batch_histogram({"batch_max": 1, "batch_source": R.shared_start_max(reqs3)[1]}, reqs3)
        if not str(h.get("source")).startswith("inferred") or h.get("sizes") != {"1": 1} or \
                h.get("requests_unlogged") != 2:
            _bad("a start-time batch max of 1 was promoted to a stack statement over every request", h)
        vev = {"batch_max": 1, "batch_lines": 0, "batch_sizes": {},
               "batch_source": "no images.batch line in the window: every request rendered alone"}
        h = R.batch_histogram(vev, ok(4), kind = "video")
        o = R.batching_outcome({"observed_batch_max": 1, "batch_evidence": vev, "batch_histogram": h}, kind = "video")
        if h.get("sizes") is not None or not str(h.get("source")).startswith("UNAVAILABLE") or \
                o.get("batched") is not None:
            _bad("Studio video without video batch evidence must stay UNAVAILABLE", [h, o])
        if R.batch_histogram(vev, ok(4), kind = "image").get("sizes") != {"1": 4}:
            _bad("Studio images with no batch line must still read as one request per call", vev)
        tp = {"observed_batch_max": None, "batch_evidence": {"batch_source": "attached server: its log is not ours",
                                                             "studio_call_sizes": {"2": 2}}}
        tp["batch_histogram"] = R.batch_histogram(tp["batch_evidence"], ok(4))
        o = R.batching_outcome(tp)
        if o.get("batched") is not True or o.get("max_batch") != 2 or o.get("reason"):
            _bad("batching_outcome must follow Studio's call-size histogram over a missing observed_batch_max", o)
        tp = {"observed_batch_max": 1, "batch_evidence": {"batch_max": 1, "batch_source": "launch --max-num-seqs 1"},
              "batch_histogram": {"sizes": {"2": 1}, "source": "inferred: requests sharing a server-side start (10 ms)"}}
        o = R.batching_outcome(tp)
        if o.get("max_batch") != 1:
            _bad("an inferred histogram must not outrank the stack's own observed batch max", o)
    except Exception as exc:  # noqa: BLE001
        import traceback

        _bad("record helpers crashed", f"{type(exc).__name__}: {exc} {traceback.format_exc()[-600:]}")

    try:
        d = root / "prov_batch"
        wipe(d)
        recs = []
        for tag, bmax in (("s_bf16__k1p0", 1), ("sg_bf16_bon__k1p1", 4)):
            c = cell(tag, "fake", n = 2, concurrency = 4, requests = 16,
                     fake_server = {"batch_max": bmax, "service_s": 0.04, "batch_scale": 0.25, "batch_delay_s": 0.01},
                     arm = {"stack": "studio" if tag.startswith("s_") else "sglang", "label": tag.split("__")[0],
                            "comparison": "prov_c4"})
            c["short_n"] = 0
            r = run_cell(c, d)
            recs.append((d / tag, r, r["verdict"], []))
            tp = r.get("throughput") or {}
            bh, bo = tp.get("batch_histogram") or {}, tp.get("batching_outcome") or {}
            if r["verdict"] != "ok" or not isinstance(bh.get("sizes"), dict) or \
                    bh.get("requests_in_histogram") != tp.get("completed") or "queue_wait_n" not in tp:
                _bad(f"{tag}: the record lacks a complete batch histogram / queue_wait_n", (r["verdict"], bh, tp.get("completed")))
            if bmax == 4 and (bo.get("batched") is not True or max(int(k) for k in bh.get("sizes") or {"0": 0}) < 2):
                _bad(f"{tag}: a batching fake server did not export a batched histogram", (bh, bo))
            if bmax == 1 and (bo.get("batched") is not False or not bo.get("reason")):
                _bad(f"{tag}: a batch-max-1 window gave no not-batched reason", bo)
        tab = TR.table(recs, None, baseline = "studio")
        md = "\n".join(TR.markdown(tab))
        sg = next((a for e in tab["comparisons"] for a in e["arms"] if a["arm"] == "sg_bf16_bon"), {})
        if "realized batch sizes" not in md or "queue p95 s" not in md or not sg.get("batch_hist") or \
                TR.hist_text(sg) == "UNAVAILABLE" or "not batched / rejected" not in md:
            _bad("throughput table lacks the histogram / queue p95 / not-batched columns", md[-800:])
        def _as_bline(rec, mode):
            x = json.loads(json.dumps(rec))
            x["backend"] = "blineui"
            if mode is not None:
                x["memory"]["memory_mode"] = {"mode": mode, "label": f"label {mode}"}
            return x
        for mode, want in (("dynamic_vram", "not compared: memory mode dynamic_vram vs resident"),
                           (None, "not compared: memory mode UNAVAILABLE"), ("resident", None)):
            t2 = TR.table([recs[0], (recs[1][0], _as_bline(recs[1][1], mode), "ok", [])], None, baseline = "studio")
            a2 = next((a for e in t2["comparisons"] for a in e["arms"] if a["arm"] == "sg_bf16_bon"), {})
            pv = a2.get("peak_vram_vs_base") or {}
            if want and (pv.get("comparable") is not False or want not in str(pv.get("note"))
                         or pv.get("ratio") is not None):
                _bad(f"throughput peak VRAM compared across memory modes ({mode})", pv)
            if not want and (pv.get("comparable") is not True or pv.get("note")):
                _bad("throughput peak VRAM not compared between matching memory modes", pv)
        xvm = _as_bline(recs[1][1], "resident")
        xvm.setdefault("target", {})["vm_id"] = "another-vm"
        t2 = TR.table([recs[0], (recs[1][0], xvm, "ok", [])], None, baseline = "studio")
        ent = next((e for e in t2["comparisons"] if any(a["arm"] == "sg_bf16_bon" for a in e["arms"])), {})
        a2 = next((a for a in ent.get("arms", []) if a["arm"] == "sg_bf16_bon"), {})
        pv = a2.get("peak_vram_vs_base") or {}
        if not ent.get("refused"):
            _bad("selftest setup: a cross-VM throughput pair was not refused", ent.get("vm"))
        elif pv.get("comparable") is not False or pv.get("ratio") is not None:
            _bad("a refused throughput comparison still publishes a peak VRAM ratio", pv)
        old = json.loads(json.dumps(recs[1][1]))
        for k in ("batch_histogram", "batching_outcome", "queue_wait_n"):
            old["throughput"].pop(k, None)
        t3 = TR.table([recs[0], (recs[1][0], old, "ok", [])], None, baseline = "studio")
        a3 = next((a for e in t3["comparisons"] for a in e["arms"] if a["arm"] == "sg_bf16_bon"), {})
        if a3.get("batch_hist") is not None or TR.hist_text(a3) != "UNAVAILABLE" or \
                "batching outcome UNAVAILABLE" not in "\n".join(TR.markdown(t3)):
            _bad("an old record without the histogram is not rendered UNAVAILABLE", a3)
    except Exception as exc:  # noqa: BLE001
        import traceback

        _bad("end-to-end histogram / table crashed", f"{type(exc).__name__}: {exc} {traceback.format_exc()[-800:]}")

    try:
        from backends import blineui as CU

        on_log = "bline-aimdo version: 0.6.0\nDynamicVRAM support detected and enabled\n"
        plain = {"3": {"class_type": "KSampler", "inputs": {}}}
        comp = {**plain, "9": {"class_type": "TorchCompileModel", "inputs": {}}}
        cases = [(on_log, plain, None, "dynamic_vram"), (on_log, comp, None, "resident"),
                 ("Dynamic vram disabled with argument.\n", plain, None, "resident"), ("", plain, None, None),
                 (on_log, {}, True, "resident")]
        for log, g, copt, want in cases:
            mm = CU.memory_mode_of(log, g, copt)
            if mm.get("mode") != want:
                _bad(f"memory_mode_of wrong for log={log[:30]!r} compile node={'9' in g} opt={copt}", mm)
        if "TorchCompileModel" not in CU.memory_mode_of(on_log, comp)["label"]:
            _bad("a compiled arm's label does not say why Dynamic VRAM is off", CU.memory_mode_of(on_log, comp))
        b = CU.package_build({"version": "1", "direct_url": {"url": "https://x/y.git",
                                                             "vcs_info": {"vcs": "git", "commit_id": "c" * 40}}})
        if b.get("commit") != "c" * 40:
            _bad("a VCS install's commit not recorded", b)
        b = CU.package_build({"version": "0.2.41", "wheel_tags": ["cp312-abi3-manylinux_2_28_x86_64"],
                              "native_ext_hash": {"x/_C.abi3.so": "sha256=abc"}})
        if b.get("commit") is not None or not str(b.get("commit_source")).startswith("UNAVAILABLE"):
            _bad("an index wheel must say UNAVAILABLE for its commit, not invent one", b)
        with _tf.TemporaryDirectory(dir = str(root)) as td:
            _sp.run(["git", "init", "-q", td], check = True)
            _sp.run(["git", "-C", td, "-c", "user.email=a@b", "-c", "user.name=a", "commit", "-q", "--allow-empty",
                     "--no-verify", "-m", "x"], check = True)
            head = _sp.run(["git", "-C", td, "rev-parse", "HEAD"], capture_output = True, text = True).stdout.strip()
            b = CU.package_build({"version": "0.0.1", "direct_url": {"url": f"file://{td}",
                                                                     "dir_info": {"editable": True}}})
            if b.get("commit") != head or "editable" not in str(b.get("source")):
                _bad("a local source build's git HEAD not recorded", b)
        r = _sp.run([sys.executable, "-I", "-c", CU.PKG_PROBE, "pip", "no-such-pkg-dbench"], capture_output = True,
                    text = True, timeout = 120)
        got = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else {}
        if not (got.get("pip") or {}).get("version") or "error" not in (got.get("no-such-pkg-dbench") or {}):
            _bad("the venv package probe did not report an installed + a missing package", (r.returncode, got, r.stderr[-200:]))

        class _Stub:
            def package_provenance(self):
                return {"bline-kitchen": {"version": "0.2.41", "commit": None}, "bline-aimdo": {"version": "0.6.0"}}

            def memory_mode(self):
                return {"mode": "resident", "label": "Dynamic VRAM off: the graph has TorchCompileModel"}
        rec = {"backend": "blineui", "revisions": {"blineui_sha": "a" * 40}, "memory": {}}
        R._baseline_ui_provenance(rec, _Stub())
        if (rec["revisions"].get("bline_kitchen") or {}).get("version") != "0.2.41" or \
                (rec["memory"].get("memory_mode") or {}).get("mode") != "resident" or \
                (rec["revisions"].get("bline_aimdo") or {}).get("version") != "0.6.0":
            _bad("run_cell did not put kitchen / aimdo into revisions and the memory mode into memory", rec)
        other = {"backend": "studio_http", "revisions": {}, "memory": {}}
        R._baseline_ui_provenance(other, _Stub())
        if other != {"backend": "studio_http", "revisions": {}, "memory": {}}:
            _bad("a non-baseline-UI record gained baseline-UI provenance", other)
        if C.memory_mode({"backend": "blineui", "memory": {}})[0] is not None or \
                "UNAVAILABLE" not in C.memory_mode({"backend": "blineui", "memory": {}})[1]:
            _bad("an old baseline-UI record's memory mode is not UNAVAILABLE", C.memory_mode({"backend": "blineui"}))
        import report as _RP

        # VRAM from accepted pairs only, none when VOID (Codex on scripts#986)
        def _rv(tag, gib):
            return (None, {"tag": tag, "backend": "blineui", "memory": {"peak_vram_own_gib": gib,
                                                                         "memory_mode": {"mode": "resident"}}}, "ok", [])
        st = {"s": {"memory_mode": ["resident", "x"]}, "o": {"memory_mode": ["resident", "x"]}}
        bs = {"s": [_rv("s1", 10.0), _rv("s_bad", 40.0)], "o": [_rv("o1", 20.0), _rv("o_bad", 1.0)]}
        pv = _RP.comparison_peak_vram({"studio": "s", "other": "o", "valid_pairs": 1, "studio_tags": ["s1"],
                                       "other_tags": ["o1"]}, st, bs)
        if pv.get("ratio") != 2.0:
            _bad("peak VRAM ratio must use only the accepted pairs' runs", pv)
        pv = _RP.comparison_peak_vram({"studio": "s", "other": "o", "valid_pairs": 0, "studio_tags": [],
                                       "other_tags": []}, st, bs)
        if pv.get("comparable") or pv.get("ratio") is not None:
            _bad("a VOID comparison (no valid pair) must publish no peak VRAM ratio", pv)
        mixed = _RP._stack_memory_mode([_as_bline(recs[1][1], "dynamic_vram"), _as_bline(recs[1][1], "resident")])
        if mixed[0] is not None or "mixed" not in mixed[1]:
            _bad("a stack whose runs mix memory modes is given one mode", mixed)
    except Exception as exc:  # noqa: BLE001
        import traceback

        _bad("baseline-UI helpers crashed", f"{type(exc).__name__}: {exc} {traceback.format_exc()[-800:]}")


def main() -> int:
    t0 = time.time()
    import tempfile

    # a private dir per run: two selftests on one host never wipe each other's state (kept when a check fails)
    (C.WS / "temp" / "diffusion_bench").mkdir(parents = True, exist_ok = True)
    base = Path(tempfile.mkdtemp(prefix = "selftest_", dir = str(C.WS / "temp" / "diffusion_bench")))
    out, v2 = base / "selftest", base / "selftest_v2"
    for d in (out, v2):
        d.mkdir(parents = True, exist_ok = True)
    failures: list = []
    legacy_checks(out, failures)
    plumbing_checks(failures)
    v2_checks(v2, failures)
    fairness_checks(v2, failures)
    panel_checks(v2, failures)
    cluster_checks(v2, failures)
    shim_checks(v2, failures)
    nov21_checks(v2, failures)
    nov22_checks(v2, failures)
    nov23_checks(failures)
    nov24_checks(failures)
    returning_checks(v2, failures)
    quality_ref_checks(v2, failures)
    lever_checks(v2, failures)
    recheck_checks(v2, failures)
    timed_kernel_selftest(v2, failures, verbose = "--timed-kernels" in sys.argv)
    golden_compat_checks(failures)
    public_collect_checks(v2, failures)
    concurrency_checks(v2, failures)
    provenance_checks(v2, failures)
    studio_token_checks(failures)
    video_job_and_local_timing_checks(failures)
    engine_stdout_checks(failures)
    sglang_residency_checks(failures)
    engine_video_start_checks(failures)
    engine_target_checks(failures)
    batching_race_checks(failures)
    engine_path_provenance_checks(failures)
    engine_generate_override_checks(failures)
    request_batch_aa_checks(failures)
    engine_fixed_render_checks(failures)
    request_batch_checks(failures)
    b200_nov28_checks(v2, failures)
    provenance_batch_memmode_checks(v2, failures)
    png_parity_checks(failures)
    kill_check(failures)
    for f in failures:
        print("FAIL:", f)
    print("selftest", "FAILED" if failures else "passed", f"in {time.time() - t0:.0f}s ({out}, {v2})")
    if not failures:
        wipe(base)
        base.rmdir()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
