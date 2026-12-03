#!/usr/bin/env python3
"""Self test for the AMD layer, runnable on any host (no AMD GPU, no model, no push):

  1. the real amd_ci/lib/differential.py drives amd/diffusion_probe.py --dry over two states and both criteria
     modules: the observations must be valid JSON carrying the detected host, and the verdict must be
     INCONCLUSIVE, because a dry run (and, off the CI, a non-gfx1151 host) must never read as a result;
  2. the criteria logic on synthetic gfx1151 observations: a newly broken cell is a REGRESSION, an unchanged run is
     NO_REGRESSION, and in differential mode a base that does not show the defect is VOID while one that does and
     a head that clears it is CONFIRMED;
  3. scaffold_diffusion.py for Linux and Windows: the workflows lint clean, carry the probe, the criteria and the
     GPU concurrency group, and no secret.

  python diffusion_bench/amd/selftest_amd.py [--keep]     # outputs under $WORKSPACE/temp/dbench_amd/selftest
Exit 0 = pass.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLKIT = HERE.parent
AMD_CI = TOOLKIT.parent / "amd_ci"
sys.path.insert(0, str(TOOLKIT))

import common as C  # noqa: E402


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fake_obs(state: str, cells: dict, defect=None) -> dict:
    return {"state": state, "_state": state, "_probe_rc": 0, "dry": False, "defect": defect, "errors": [],
            "host": {"vendor": "amd", "hip": "7.13.99004", "torch": "2.11.0+rocm7.13.0", "arch": "gfx1151",
                     "is_gfx1151": True, "device_name": "AMD Radeon 8060S", "platform": "Linux"},
            "models": {"zimage_turbo": {"source": "downloaded"}},
            "spec": {"selected": sorted(cells)}, "cells": cells}


def cell(verdict="ok", new=10.0, steady=9.0, lpips=0.05, flags=None, **kw) -> dict:
    return {"verdict": verdict, "new_s": new, "steady_s": steady, "lpips": lpips, "ref": "zimg_bf16",
            "flags": flags or {}, "status": {"transformer_quant": kw.get("tq")}, "renders": [],
            "error": kw.get("error")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action = "store_true", help = "keep the previous output directory")
    args = ap.parse_args()
    root = C.WS / "temp" / "dbench_amd" / "selftest"
    if root.exists() and not args.keep:
        shutil.rmtree(root)
    root.mkdir(parents = True, exist_ok = True)
    failures: list = []

    # ------------------------------------------------------------------ 1. real differential.py, dry probe
    states = {"pr": 0, "merged": False, "commits": {"base": "0" * 40, "head": "1" * 40},
              "paths": {"base": str(TOOLKIT.parent), "head": str(TOOLKIT.parent)}}
    (root / "states.json").write_text(json.dumps(states), encoding = "utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
    for crit in ("criteria_no_regression.py", "criteria_differential.py"):
        out = root / crit.replace(".py", "")
        extra = ["--dry", "--work", str(root / "work"), "--only", "tiny_*", "--only", "zimg_*", "--only", "wan_*"]
        if "differential" in crit:
            extra += ["--defect", "broken:zimg_fp8"]
        cmd = [sys.executable, str(AMD_CI / "lib" / "differential.py"), "--states", str(root / "states.json"),
               "--probe", str(HERE / "diffusion_probe.py"), "--criteria", str(HERE / crit), "--out-dir", str(out),
               "--", *extra]
        proc = subprocess.run(cmd, capture_output = True, text = True, env = env, timeout = 1800)
        (out / "differential.log").write_text(proc.stdout + proc.stderr, encoding = "utf-8")
        verdict = (json.loads((out / "verdict.json").read_text(encoding = "utf-8"))
                   if (out / "verdict.json").is_file() else {})
        if verdict.get("verdict") != "INCONCLUSIVE":
            failures.append(f"{crit}: dry run must be INCONCLUSIVE, got {verdict} (log {out / 'differential.log'})")
        for st in ("base", "head"):
            try:
                o = json.loads((out / f"obs_{st}.json").read_text(encoding = "utf-8"))
            except Exception as exc:  # noqa: BLE001
                failures.append(f"{crit}: obs_{st}.json unreadable: {exc}")
                continue
            n_ok = sum(1 for c in o.get("cells", {}).values() if c.get("verdict") == "ok")
            if not o.get("host", {}).get("vendor") or n_ok < 5 or o.get("errors"):
                failures.append(f"{crit}: obs_{st} incomplete: vendor={o.get('host', {}).get('vendor')} ok={n_ok} "
                                f"errors={o.get('errors')}")
            if not any(r.get("thumb") for c in o.get("cells", {}).values() for r in c.get("renders", [])):
                failures.append(f"{crit}: obs_{st} has no thumbnails")
        if "ran on ROCm gfx1151" not in (out / "VERDICT.md").read_text(encoding = "utf-8"):
            failures.append(f"{crit}: VERDICT.md does not show the gfx1151 gate")
        print(f"[1] {crit}: {verdict.get('verdict')} ({verdict.get('why')})")

    # ------------------------------------------------------------------ 2. criteria logic, synthetic observations
    diff = load(AMD_CI / "lib" / "differential.py", "amd_ci_differential")
    reg = load(HERE / "criteria_no_regression.py", "crit_reg")
    base_cells = {"zimg_bf16": cell(lpips = None), "zimg_bf16_repeat": cell(lpips = 0.0), "zimg_int8": cell(tq = "int8")}
    head_same = copy.deepcopy(base_cells)
    obs = {"base": fake_obs("base", base_cells), "head": fake_obs("head", head_same)}
    v, why = diff._decide(reg, obs, reg.gates(obs))
    if v != "NO_REGRESSION":
        failures.append(f"unchanged run should be NO_REGRESSION, got {v}: {why}")
    head_broken = copy.deepcopy(base_cells)
    head_broken["zimg_int8"] = cell("BROKEN", error = "RuntimeError: int8 load failed")
    obs = {"base": fake_obs("base", base_cells), "head": fake_obs("head", head_broken)}
    v, why = diff._decide(reg, obs, reg.gates(obs))
    if v != "REGRESSION":
        failures.append(f"newly broken cell should be REGRESSION, got {v}: {why}")
    head_slow = copy.deepcopy(base_cells)
    head_slow["zimg_int8"] = cell(new = 14.0, steady = 13.0, tq = "int8")
    obs = {"base": fake_obs("base", base_cells), "head": fake_obs("head", head_slow)}
    v, _ = diff._decide(reg, obs, reg.gates(obs))
    if v != "REGRESSION":
        failures.append(f"1.4x slower on both measures should be REGRESSION, got {v}")
    eb, eh = fake_obs("base", base_cells), fake_obs("head", copy.deepcopy(base_cells))
    eb["edge"] = {"checks": {"inproc/image.load": "PASS", "inproc/video.odd": "FAIL"}}
    eh["edge"] = {"checks": {"inproc/image.load": "FAIL", "inproc/video.odd": "FAIL"}}
    v, why = diff._decide(reg, {"base": eb, "head": eh}, reg.gates({"base": eb, "head": eh}))
    if v != "REGRESSION" or "image.load" not in why or "video.odd" in why.split("Also")[0]:
        failures.append(f"edge check PASS -> FAIL should be the (only) REGRESSION, got {v}: {why}")
    noisy = copy.deepcopy(base_cells)
    noisy["zimg_bf16_repeat"] = cell(lpips = 0.2)
    obs = {"base": fake_obs("base", noisy), "head": fake_obs("head", noisy)}
    v, _ = diff._decide(reg, obs, reg.gates(obs))
    if v != "INCONCLUSIVE":
        failures.append(f"a noise floor above the gate should be INCONCLUSIVE, got {v}")
    print("[2] regression criteria checks done")

    dcrit = load(HERE / "criteria_differential.py", "crit_diff")
    fixed_head = {**base_cells, "zimg_fp8": cell(tq = "fp8")}
    broken_base = {**base_cells, "zimg_fp8": cell("BROKEN", error = "fp8 refused")}
    ok_base = {**base_cells, "zimg_fp8": cell(tq = "fp8")}
    d = "broken:zimg_fp8"
    obs = {"base": fake_obs("base", ok_base, d), "head": fake_obs("head", fixed_head, d)}
    v, _ = diff._decide(dcrit, obs, dcrit.gates(obs))
    if v != "VOID":
        failures.append(f"base without the defect must be VOID, got {v}")
    obs = {"base": fake_obs("base", broken_base, d), "head": fake_obs("head", fixed_head, d),
           "merge": {"state": "merge", "skipped_state": True, "reason": "--skip-states merge", "_probe_rc": 0}}
    v, _ = diff._decide(dcrit, obs, dcrit.gates(obs))
    if v != "CONFIRMED":
        failures.append(f"base broken + head fixed should be CONFIRMED, got {v}")
    obs = {"base": fake_obs("base", broken_base, d), "head": fake_obs("head", broken_base, d)}
    v, _ = diff._decide(dcrit, obs, dcrit.gates(obs))
    if v != "FIX_INCOMPLETE":
        failures.append(f"broken at both should be FIX_INCOMPLETE, got {v}")
    slow_spec = "slow:zimg_fp8:zimg_bf16:0.9"
    obs = {"base": fake_obs("base", ok_base, slow_spec),
           "head": fake_obs("head", {**base_cells, "zimg_fp8": cell(new = 7.0, tq = "fp8")}, slow_spec)}
    v, _ = diff._decide(dcrit, obs, dcrit.gates(obs))
    if v != "CONFIRMED":
        failures.append(f"slow: base ratio 1.0 > 0.9 and head 0.7 should be CONFIRMED, got {v}")
    fast_base = {**base_cells, "zimg_fp8": cell(new = 7.0, tq = "fp8")}
    obs = {"base": fake_obs("base", fast_base, slow_spec), "head": fake_obs("head", fast_base, slow_spec)}
    v, _ = diff._decide(dcrit, obs, dcrit.gates(obs))
    if v != "VOID":
        failures.append(f"slow: a base already at 0.7 does not show the defect, must be VOID, got {v}")
    log_spec = "log:zimg_fp8:fell back:fused RoPE on"
    def lc(lines, trunc = False):
        return {**base_cells, "zimg_fp8": {**cell(tq = "fp8"), "log_lines": lines, "log_truncated": trunc}}
    fell, fixed = lc(["x fell back to eager"]), lc(["x fused RoPE on"])
    for name, b, h, want in (("base falls back, head engages", fell, fixed, "CONFIRMED"),
                             ("both fall back", fell, fell, "FIX_INCOMPLETE"),
                             ("head neither falls back nor engages", fell, lc(["x attention sdpa"]),
                              "FIX_INCOMPLETE"),
                             ("head's kept lines were truncated", fell, lc(["x fused RoPE on"], True),
                              "FIX_INCOMPLETE"),
                             ("base never fell back", fixed, fixed, "VOID"),
                             ("no kept log lines at head", fell, lc([]), "INCONCLUSIVE")):
        obs = {"base": fake_obs("base", b, log_spec), "head": fake_obs("head", h, log_spec)}
        v, _ = diff._decide(dcrit, obs, dcrit.gates(obs))
        if v != want:
            failures.append(f"log: {name} should be {want}, got {v}")
    print("[2] differential criteria checks done")

    # ------------------------------------------------------------------ 3. scaffold, Linux and Windows
    scaffold_text: dict = {}
    for windows in (False, True):
        out = root / ("ci_win" if windows else "ci_linux")
        cmd = [sys.executable, str(HERE / "scaffold_diffusion.py"), "--pr", "11766", "--out", str(out),
               "--only", "zimg_*"]
        if windows:
            cmd.append("--windows")
        proc = subprocess.run(cmd, capture_output = True, text = True, timeout = 600)
        (root / f"scaffold_{'win' if windows else 'linux'}.log").write_text(proc.stdout + proc.stderr,
                                                                           encoding = "utf-8")
        wfs = list((out / ".github" / "workflows").glob("*.yml"))
        text = wfs[0].read_text(encoding = "utf-8") if wfs else ""
        scaffold_text["win" if windows else "linux"] = text
        want = ["diffusion_bench/amd/diffusion_probe.py", "criteria_no_regression.py",
                "/dbench/states/*/runs/**/record.json",  # report.py needs the records (Windows uploaded out/ only)
                "amd-ci-gfx1151-gpu-windows" if windows else "amd-ci-gfx1151-gpu", "timeout-minutes: 330",
                "'zimg_*'"]
        missing = [w for w in want if w not in text]
        if proc.returncode != 0 or missing or "secrets." in text or not (out / "diffusion_bench" / "run_cell.py").is_file():
            failures.append(f"scaffold {'windows' if windows else 'linux'}: rc {proc.returncode}, missing {missing}, "
                            f"secrets {'secrets.' in text}; see {root}")
        print(f"[3] scaffold {'windows' if windows else 'linux'}: rc {proc.returncode}, missing {missing or 'none'}")

    # a Windows box without amd-smi on PATH is still an AMD host when WMI names the Radeon (val_nov21: the probe
    # otherwise installed no ROCm torch and measured nothing)
    import diffusion_probe as DP  # noqa: PLC0415
    names = ["AMD Radeon(TM) 8060S Graphics", "Microsoft Basic Display Adapter"]
    if DP.adapters_vendor(names) != "amd" or DP.adapters_vendor(["Microsoft Basic Display Adapter"]) != "none":
        failures.append("probe: WMI adapter names do not identify the Radeon (or a basic adapter passed as AMD)")
    print("[4] windows adapter vendor check")

    failures += nov21_amd_fixes(root, scaffold_text, DP)
    print("[5] AMD run killers found on Nov 21 (state-only, sysfs memory, quantizer fetch, stop step, masking)")
    failures += nov23_amd_fixes(root, DP)
    print("[6] Nov 23: plan cells run in the job's interpreter; the Windows route installs the baseline itself")

    for f in failures:
        print("FAIL:", f)
    print("amd selftest", "FAILED" if failures else "passed", f"({root})")
    return 1 if failures else 0


def nov21_amd_fixes(root: Path, scaffold_text: dict, DP) -> list:
    """Controls for the bugs that killed or voided AMD runs on Nov 21 (each failed on the old tree)."""
    import re  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    import ci_mask as CM  # noqa: PLC0415

    sys.path.insert(0, str(HERE))
    import criteria_common as CC  # noqa: PLC0415
    import gen_workflow as GW  # noqa: PLC0415

    bad = []
    # (1) gen_workflow emits --state-only head=<tag>: the probe parses it (an unknown flag exited 2) and the
    # criteria accept a head that re-runs a subset of the base cells
    pats, per = DP.state_patterns("head", ["a*"], ["head=ref1", "base=x"])
    pats_b, per_b = DP.state_patterns("base", ["a*"], ["head=ref1"])
    if (pats, per) != (["ref1"], True) or (pats_b, per_b) != (["a*"], False):
        bad.append(f"state_patterns: head {pats, per}, base {pats_b, per_b}")
    src = (HERE / "diffusion_probe.py").read_text(encoding = "utf-8")
    if '"--state-only"' not in src:
        bad.append("diffusion_probe.py does not declare --state-only")
    host = {"gpu_arch": "gfx1151"}
    def ob(state, sel, per_state):  # noqa: E306
        return {"state": state, "dry": False, "host": host, "spec": {"selected": sel, "per_state": per_state},
                "cells": {t: {"verdict": "ok"} for t in sel}}
    g_sub = CC.host_gates({"base": ob("base", ["a", "b"], False), "head": ob("head", ["a"], True)})
    g_bad = CC.host_gates({"base": ob("base", ["a", "b"], False), "head": ob("head", ["z"], True)})
    row = lambda gs: next((r for r in gs if "subset" in r[0] or "same cells" in r[0]), None)  # noqa: E731
    if not (row(g_sub) and row(g_sub)[1]) or not (row(g_bad) and not row(g_bad)[1]):
        bad.append(f"criteria --state-only subset gate: subset {row(g_sub)}, foreign head cell {row(g_bad)}")

    # (2) amdgpu sysfs VRAM + GTT: amd-smi's used_vram read 0 GiB on gfx1151 and the preflight failed every job
    with tempfile.TemporaryDirectory(dir = root) as td:
        dev = Path(td, "card1", "device")
        dev.mkdir(parents = True)
        for n, v in {"mem_info_vram_used": 1 << 30, "mem_info_gtt_used": 40 << 30, "mem_info_vram_total": 512 << 20,
                     "mem_info_gtt_total": 96 << 30, "gpu_busy_percent": 7}.items():
            (dev / n).write_text(str(v))
        Path(td, "card0", "device").mkdir(parents = True)  # a card without mem_info files (the display) is skipped
        q = C.amdgpu_sysfs_mem(0, root = td)
        if q.get("used_mib") != 41 * 1024 or q.get("total_mib") != 96 * 1024 + 512 or q.get("util") != 7:
            bad.append(f"amdgpu_sysfs_mem: {q}")

    # (5) the fetch step fetches the int8 quantizer at its pin and hands it to fetch_files.py; (7) no repository
    # variable anywhere, a masked resolve step in every job; (6) the Windows stop step keeps its backslash
    doc = {"branch": "amd-ci-selftest", "jobs": [{"id": "t0_trial", "spec": "plan.json", "only": ["trial__x"],
                                                   "trial": True}, {"id": "m1_cells", "spec": "plan.json"}]}
    lin = GW.render_linux(doc, "0" * 40, "v0.0.0")
    for need in (CM.CONVROT_SHA, '"${TOOLARG[@]}"', "repositories/' + sys.argv[1]", str(CM.CONVROT_REPO_ID)):
        if need not in lin:
            bad.append(f"render_linux lacks {need!r}")
    if lin.count(CM.STEP_NAME) != 2 or "vars.BASELINE_REPO" in lin:
        bad.append(f"render_linux: {lin.count(CM.STEP_NAME)} resolve steps for 2 jobs, vars ref {'vars.BASELINE_REPO' in lin}")
    if lin.index(CM.STEP_NAME) > lin.index("baseline_src.py"):
        bad.append("render_linux: the baseline checkout runs before the masked resolve step")
    if "TrimEnd('\\')" not in GW.STOP_PS or "Contains($w + '\\')" not in GW.STOP_PS:
        bad.append("Windows stop step lost its backslash: " + re.findall(r"TrimEnd\([^)]*\)", GW.STOP_PS)[0])
    for k, t in {**scaffold_text, "render_linux": lin}.items():
        if CM.public_leaks(t) or CM.STEP_NAME not in t or (k == "win") != ("shell: powershell" in t):
            bad.append(f"{k} workflow: {CM.public_leaks(t)[:3]}, resolve step {CM.STEP_NAME in t}")
    # the gate itself: an env block with the repository variable, a job without the step, an export before the mask
    leaky = lin.replace("\nenv:\n", "\nenv:\n  BASELINE_REPO: ${{ vars.BASELINE_REPO }}\n", 1)
    unmasked = lin.replace("add-mask::", "add-note::")
    for name, t in (("env var", leaky), ("no mask", unmasked), ("no step", CM.drop_env_variable(lin).replace(
            f"- name: {CM.STEP_NAME}", "- name: renamed", 1))):
        if not CM.public_leaks(t):
            bad.append(f"public_leaks misses a workflow with {name}")
    try:
        GW.write(root / "leaky_wf", "amd-ci-leaky", leaky)
        bad.append("gen_workflow.write accepted a workflow with vars.BASELINE_REPO in env")
    except SystemExit:
        pass
    # the mask command really masks every spelling, and prints nothing else
    u = "https://github.com/Some-Org/SomeUI.git"
    r = subprocess.run([sys.executable, "-c", CM._MASK_PY], env = {**os.environ, "U": u}, capture_output = True,
                       text = True, timeout = 30)
    masks = {ln.split("::add-mask::", 1)[1] for ln in r.stdout.splitlines() if ln.startswith("::add-mask::")}
    want = {u, "https://github.com/Some-Org/SomeUI", "Some-Org/SomeUI", "SomeUI", "someui", "Some", "some", "Some-Org"}
    if not want <= masks or any(not ln.startswith("::add-mask::") for ln in r.stdout.splitlines()):
        bad.append(f"mask command: missing {sorted(want - masks)}, stdout {r.stdout[:200]!r} {r.stderr[-200:]!r}")

    # (7) baseline_src prints the sha only: a commit subject can name the UI
    with tempfile.TemporaryDirectory(dir = root) as td:
        repo = Path(td, "up")
        g = lambda *a: subprocess.run(["git", *a], capture_output = True, text = True, check = True)  # noqa: E731
        g("init", "-q", str(repo))
        (repo / "requirements.txt").write_text("numpy\n")
        g("-C", str(repo), "add", "-A")
        g("-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "SecretNameUI release")
        r = subprocess.run([sys.executable, str(TOOLKIT / "baseline_src.py"), "--dir", str(Path(td, "co")),
                            "--ref", "HEAD"], env = {**os.environ, "BASELINE_REPO": str(repo)},
                           capture_output = True, text = True, timeout = 60)
        if r.returncode or "SecretName" in r.stdout + r.stderr or not re.search(r"baseline [0-9a-f]{40}", r.stdout):
            bad.append(f"baseline_src: rc {r.returncode}, stdout {r.stdout.strip()[:120]!r}")
    return bad


def nov23_amd_fixes(root: Path, DP) -> list:
    """Controls for the Nov 23 rerun's findings (each fails on the old tree): plan cells named a venv profile, which
    envs.py would build fresh on generic ROCm wheels instead of the job's gfx1151 install; the Windows route ran
    baseline cells with no baseline installed; model wiring needs the symlink privilege on Windows."""
    import tempfile  # noqa: PLC0415
    from unittest import mock  # noqa: PLC0415

    bad = []
    raw = {"defaults": {"venv": "bench"}, "cells": [
        {"tag": "z__s_bf16__k1p0", "backend": "studio", "venv": {"profile": "studio"}},
        {"tag": "z__c_bf16__k1p1", "backend": "blineui", "venv": "bench"},
        {"tag": "z__x", "backend": "studio", "venv": "/opt/own/python"}]}
    spec = DP.derive_spec(raw, ["z__*"], False)
    got = {c["tag"]: c["venv"] for c in spec["cells"]}
    if got != {"z__s_bf16__k1p0": sys.executable, "z__c_bf16__k1p1": sys.executable, "z__x": "/opt/own/python"} \
            or spec["defaults"]["venv"] != sys.executable:
        bad.append(f"probe: plan venv profiles not localised to the job interpreter: {got} {spec['defaults']}")
    if not DP.needs_baseline(spec) or DP.needs_baseline({"cells": [{"tag": "a", "backend": "studio"}]}):
        bad.append("probe: needs_baseline misreads which specs run the baseline")

    amd = {"vendor": "amd", "torch": "2.11.0", "hip": "7.1"}
    with tempfile.TemporaryDirectory(dir = root) as td, mock.patch.dict(os.environ, {}, clear = False):
        for k in ("DIFFUSION_BENCH_BASELINE_PYTHON", "DIFFUSION_BENCH_BASELINE_DIR"):
            os.environ.pop(k, None)
        work = Path(td)
        calls = []

        def fake_run(cmd, log, timeout = 3600):
            cmd = [str(c) for c in cmd]
            calls.append(cmd)
            if "baseline_src.py" in " ".join(cmd):
                (work / "baseline").mkdir(exist_ok = True)
                (work / "baseline" / "main.py").write_text("", encoding = "utf-8")
                (work / "baseline_reqs.txt").write_text("numpy\n", encoding = "utf-8")
            if cmd[1:3] == ["-m", "venv"]:
                py = Path(cmd[3]) / ("Scripts/python.exe" if DP.platform.system() == "Windows" else "bin/python")
                py.parent.mkdir(parents = True, exist_ok = True)
                py.write_text("", encoding = "utf-8")
            return 0

        ok_chk = subprocess.CompletedProcess([], 0, stdout = "2.11.0 7.1 True\n", stderr = "")
        with mock.patch.object(DP, "_run_logged", fake_run), mock.patch.object(DP.subprocess, "run",
                                                                                return_value = ok_chk):
            out = DP.ensure_baseline(spec, amd, work, "v0.0.1", False)
        torch_cmd = next((c for c in calls if DP.GFX1151_INDEX in c), [])
        if out.get("action") != "installed" or not os.environ.get("DIFFUSION_BENCH_BASELINE_PYTHON") \
                or os.environ.get("DIFFUSION_BENCH_BASELINE_DIR") != str(work / "baseline") \
                or not any(a.startswith("torch==") for a in torch_cmd) or "torchaudio" not in torch_cmd \
                or not any("-r" in c and str(work / "baseline_reqs.txt") in c for c in calls):
            bad.append(f"probe: Windows baseline install incomplete: {out}, calls {calls}")
        if any("tail" in st for st in out.get("steps", [])):
            bad.append("probe: baseline install copied pip output into the public observation")
        # a job that provides the baseline (the Linux step) is left alone; a non-AMD host builds nothing here
        calls.clear()
        with mock.patch.object(DP, "_run_logged", fake_run):
            same = DP.ensure_baseline(spec, amd, work, "v0.0.1", False)
            os.environ.pop("DIFFUSION_BENCH_BASELINE_PYTHON", None)
            other = DP.ensure_baseline(spec, {"vendor": "nvidia"}, work, "v0.0.1", False)
        if calls or not same["action"].startswith("none") or not other["action"].startswith("none"):
            bad.append(f"probe: ensure_baseline acted when it should not: {same} {other} {calls}")

    # the plan's baseline files are fetched by the probe (the Windows route has no file step): a downloads name
    # becomes the downloaded path, an already-local path is left alone
    with tempfile.TemporaryDirectory(dir = root) as td:
        got_dl = []

        def fake_dl(repo, file, revision = None, local_dir = None, token = None):
            got_dl.append((repo, file))
            p = Path(local_dir, file)
            p.parent.mkdir(parents = True, exist_ok = True)
            p.write_bytes(b"x")
            return str(p)

        pspec = {"downloads": {"ck.safetensors": {"repo": "org/repo", "file": "ck.safetensors"}}, "cells": [
            {"tag": "c", "backend": "blineui", "options": {"files": {"checkpoint": "ck.safetensors"}}},
            {"tag": "d", "backend": "blineui", "options": {"files": {"checkpoint": str(Path(td, "local.st"))}}}]}
        import huggingface_hub  # noqa: PLC0415

        with mock.patch.object(huggingface_hub, "hf_hub_download", fake_dl):
            try:
                rs, n = DP.resolve_files(pspec, Path(td, "cm"), False)
                c_path = rs["cells"][0]["options"]["files"]["checkpoint"]
                d_path = rs["cells"][1]["options"]["files"]["checkpoint"]
                if n != 1 or not Path(c_path).is_file() or d_path != str(Path(td, "local.st")) or len(got_dl) != 1:
                    bad.append(f"probe: plan files not resolved: n {n}, {c_path}, {d_path}, {got_dl}")
            except Exception as exc:  # noqa: BLE001
                bad.append(f"probe: resolve_files failed: {type(exc).__name__}: {exc}")

    # the observation carries the parity gate's verdict per pair and each NOT_RUN cell's reason (the Windows artifact
    # has the observations only: run 45324044891 had every timed cell NOT_RUN with no reason anywhere)
    with tempfile.TemporaryDirectory(dir = root) as td:
        comp = {"comparisons": [{"id": "cmp1", "family": "sdxl-turbo", "format": "fp16", "target": "amd:gfx1151-windows",
                                 "arms": [{"tag": "s__parity", "stack": "studio", "parity_probe": True},
                                          {"tag": "c__parity", "stack": "blineui", "parity_probe": True}]}]}
        try:
            ps = DP.parity_summary(comp, Path(td), False)
        except Exception as exc:  # noqa: BLE001
            ps = [f"{type(exc).__name__}: {exc}"]
        rec_dir = Path(td, "t1")
        rec_dir.mkdir()
        (rec_dir / "record.json").write_text(json.dumps({"verdict": "NOT_RUN", "reason": "parity gate VOID ..."}))
        facts = DP.cell_facts(Path(td), "t1", None)
        if not isinstance(ps, list) or any(not isinstance(p, dict) or "verdict" not in p for p in ps) \
                or facts.get("reason") != "parity gate VOID ...":
            bad.append(f"probe: parity summary / NOT_RUN reason missing from the observation: {ps} {facts.get('reason')}")

    # model wiring falls back to a junction / hard link where symlinks are refused (Windows runner account)
    sys.path.insert(0, str(TOOLKIT))
    import setup_blineui as SC  # noqa: PLC0415

    with tempfile.TemporaryDirectory(dir = root) as td:
        f = Path(td, "w.safetensors")
        f.write_bytes(b"x" * 16)
        with mock.patch.object(SC.Path, "symlink_to", side_effect = OSError(1314, "privilege not held")), \
                mock.patch.object(SC, "_WINDOWS", True):
            try:
                SC.wire_models({"checkpoints": str(f)}, Path(td, "m"))
                SC.wire_models({"checkpoints": str(f)}, Path(td, "m"))  # idempotent: the existing link is kept
                linked = list(Path(td, "m", "checkpoints").iterdir())
                if len(linked) != 1 or linked[0].read_bytes() != f.read_bytes():
                    bad.append(f"wire_models fallback: {linked}")
            except OSError as exc:
                bad.append(f"wire_models has no fallback when symlinks are refused: {exc}")
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
