"""Criteria: PR 19776 on Windows gfx1151. The shared-pool cap min(HIP free, available RAM) drops the
unused BIOS carve-out (Windows RAM excludes it); the head adds it back, never above HIP free.

Base shows the defect when, with the cap binding (ramhold: this process holds RAM so available < HIP
free), usable == the RAM cap although the real registry carve-out minus WDDM usage is > TOL MiB, AND
on the issue's figures (reporter: registry 32 GiB, available 17002 MiB, real HIP + WDDM) usable is
the RAM cap. Head is fixed when usable == min(HIP free, available + reader) - reserve in both, the
reader engaged, a cap that does not bind costs no carve-out read, and the PR's test file passes.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pr19776_common as C  # noqa: E402

TITLE = "PR 19776: Windows APU carve-out in the shared-pool usable reading (gfx1151, real HIP + WDDM)"
MODE = "differential"
NEEDS = ["rocm", "gpu", "windows", "windows_rocm_wddm", "integrated_gpu"]


def gates(obs: dict) -> list:
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        for sc in ("real", "ramhold", "reporter"):
            c = C.cell(o, sc)
            t = c.get("torch") or {}
            ok = c.get("status") == "ok" and bool(t.get("hip")) and t.get("cuda_available")
            out.append((f"{name}/{sc} cell ran on ROCm torch", bool(ok),
                        f"status={c.get('status')} err={c.get('error')} torch={t.get('version')} hip={t.get('hip')} "
                        f"arch={t.get('gcn_arch')}"))
            u = C.usable(o, sc)
            out.append((f"{name}/{sc} torch probe sized the APU", u is not None,
                        f"rows={C.call(o, sc).get('value')} err={C.call(o, sc).get('error')}"))
        rd = C.cell(o, "real").get("readings") or {}
        uni = (rd.get("rocm_unified_ids") or {}).get("value")
        out.append((f"{name} device is a ROCm unified-memory APU", bool(uni), f"rocm_unified_ids={uni}"))
        rh = C.call(o, "ramhold")
        binds = rh.get("hip_free_mib") is not None and rh.get("avail_before_mib") is not None \
            and rh["hip_free_mib"] > rh["avail_before_mib"]
        out.append((f"{name} ramhold made the RAM cap bind", binds,
                    f"hip_free={rh.get('hip_free_mib')} avail={rh.get('avail_before_mib')} "
                    f"hold={C.cell(o, 'ramhold').get('ramhold')}"))
        reg = C.carve_free_from_readings(o, "ramhold")
        out.append((f"{name} registry carve-out and WDDM usage readable", reg is not None,
                    f"carve-out free (registry - WDDM used) = {reg} MiB"))
        p = o.get("pytest") or {}
        out.append((f"{name} pytest ran", p.get("rc") in (0, 1), f"rc={p.get('rc')} n_passed={p.get('n_passed')}"))
    return out


def table(obs: dict) -> str:
    return C.row_table(obs)


def _within(v, lo, hi, tol = C.TOL):
    return v is not None and lo - tol <= v <= hi + tol


def base_shows_defect(base: dict):
    rh_u = C.usable(base, "ramhold")
    rh_cap = C.ram_cap_range(base, "ramhold")
    carve = C.carve_free_from_readings(base, "ramhold")
    real_shown = rh_cap is not None and carve is not None and carve > C.TOL and _within(rh_u, *rh_cap)
    rp = C.call(base, "reporter")
    rp_u = C.usable(base, "reporter")
    rp_cap = C.REPORTER_AVAIL - 1024
    hip = rp.get("hip_free_mib") or 0
    sim_shown = rp_u is not None and abs(rp_u - min(rp_cap, hip - 1024)) <= C.TOL and hip > C.REPORTER_AVAIL + 1024
    return (real_shown and sim_shown,
            f"real hardware (ramhold): usable {rh_u} == RAM cap {rh_cap} while {carve} MiB of carve-out sat unused: "
            f"{real_shown}; issue figures (reporter): usable {rp_u} == 17002-1024 with HIP free {hip}: {sim_shown}")


def _head_ok(o: dict):
    why = []
    # ramhold: real readings, cap binds.
    rh = C.call(o, "ramhold")
    rh_u = C.usable(o, "ramhold")
    reader = C.reader_value(o, "ramhold")
    hip = rh.get("hip_free_mib")
    a0, a1 = rh.get("avail_before_mib"), rh.get("avail_after_mib")
    ok_rh = False
    if None not in (rh_u, reader, hip, a0, a1):
        lo = min(hip, min(a0, a1) + reader) - 1024
        hi = min(hip, max(a0, a1) + reader) - 1024
        ok_rh = _within(rh_u, lo, hi) and rh.get("carve_out_reads_so_far", 0) >= 1 and rh_u <= hip - 1024
        why.append(f"ramhold usable {rh_u} in [{lo},{hi}] (HIP {hip}, avail {a0}/{a1}, reader {reader}) "
                   f"reads={rh.get('carve_out_reads_so_far')}: {ok_rh}")
    else:
        why.append(f"ramhold missing data usable={rh_u} reader={reader} hip={hip} avail={a0}/{a1}")
    # reporter: issue figures.
    rp = C.call(o, "reporter")
    rp_u = C.usable(o, "reporter")
    rreader = C.reader_value(o, "reporter")
    rhip = rp.get("hip_free_mib")
    ok_rp = False
    if None not in (rp_u, rreader, rhip):
        want = min(rhip, C.REPORTER_AVAIL + rreader) - 1024
        ok_rp = abs(rp_u - want) <= C.TOL and rp_u <= rhip - 1024
        why.append(f"reporter usable {rp_u} vs min(HIP {rhip}, 17002 + reader {rreader}) - 1024 = {want}: {ok_rp}")
    else:
        why.append(f"reporter missing data usable={rp_u} reader={rreader} hip={rhip}")
    # real: if the cap does not bind, no carve-out read and no PowerShell spawn in the probe.
    r = C.call(o, "real")
    ok_real = True
    if r.get("hip_free_mib") is not None and r.get("avail_before_mib") is not None \
            and r["hip_free_mib"] <= r["avail_before_mib"]:
        calls = C.cell(o, "real").get("get_gpu_memory_torch") or []
        ok_real = all(c.get("carve_out_reads_so_far", 0) == 0 and c.get("powershell_spawns", 0) == 0 for c in calls)
        why.append(f"real: cap not binding, carve-out reads/PS spawns in probe all zero: {ok_real}")
    else:
        why.append("real: cap binds as-is (judged like ramhold, not separately)")
    pr_fail = [t for t in C.pytest_failed(o) if "test_amd_apu_unified_memory" in t]
    ok_py = not pr_fail
    why.append(f"PR test file failures: {pr_fail or 'none'}")
    return ok_rh and ok_rp and ok_real and ok_py, "; ".join(why)


def head_is_fixed(head: dict):
    return _head_ok(head)


def state_is_fixed(name: str, obs: dict):
    return _head_ok(obs)
