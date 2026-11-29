#!/usr/bin/env python3
"""RDNA int8 W8A8 (diffusion_native_w8a8_rdna) under a HIP out-of-memory at the Triton launch. Observes only.

  --mode injected   the Triton launcher (kern.w8a8_mm / kern.rotq_rows, the objects _launch_tile / _launch_rotq
                    index) raises, once, exactly what Triton's HIP launcher raises on hipErrorOutOfMemory:
                    RuntimeError("Triton Error [HIP]: Code: 2, Messsage: out of memory"). Scenarios:
                      raced   M=4096 K=4096 N=3072 +bias: a decided race winner (natural, else seeded) OOMs at launch
                      today   M=512  K=3072 N=3072: today's tile (no race under 1024 rows) OOMs at launch
                      rotq    M=512  K=4096: the rotate+quant kernel OOMs at launch
                    after each: one normal call, counting real Triton launches and checking it against the fp64
                    reference.
  --mode real       device memory is filled with torch ballast (stopping before host MemAvailable falls under a
                    floor), then a never-loaded kernel specialisation is launched, so its module load / launch meets
                    a full device. Records whatever happened; then frees the ballast and makes one normal call.

  python rdna_oom.py --checkout <tree> --out obs.json --mode injected|real
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ["UNSLOTH_DIFFUSION_PROBE_CACHE"] = "0"
TRITON_OOM = "Triton Error [HIP]: Code: 2, Messsage: out of memory"
GiB = 1 << 30


class Arm:
    """Wraps a Triton JITFunction: ``fail`` launches raise the HIP OOM, every real launch is counted."""

    def __init__(self, real):
        self.real, self.fail, self.injected, self.launches = real, 0, 0, 0

    def __getitem__(self, grid):
        launcher = self.real[grid]

        def go(*a, **k):
            if self.fail > 0:
                self.fail -= 1
                self.injected += 1
                raise RuntimeError(TRITON_OOM)
            self.launches += 1
            return launcher(*a, **k)

        return go

    def __getattr__(self, name):
        return getattr(self.real, name)


def exc_info(exc):
    if exc is None:
        return None
    return {"type": type(exc).__name__, "is_torch_oom": exc.__class__.__name__ == "OutOfMemoryError",
            "msg": str(exc)[:300], "cause": (f"{type(exc.__cause__).__name__}: {str(exc.__cause__)[:200]}"
                                            if exc.__cause__ is not None else None)}


def mem_available() -> int:
    if not os.path.exists("/proc/meminfo"):
        try:
            import psutil
            return int(psutil.virtual_memory().available)
        except Exception:  # noqa: BLE001 - unknown host memory: treat as at the floor, fill nothing
            return -1
    with open("/proc/meminfo", encoding = "ascii") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    return -1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--mode", choices = ("injected", "real"), required = True)
    ap.add_argument("--host-floor-gib", type = float, default = 10.0)
    args = ap.parse_args()
    backend = args.checkout / "studio" / "backend"
    sys.path.insert(0, str(backend))
    os.chdir(backend)
    obs: dict = {"mode": args.mode}
    try:
        run(args, obs)
    except BaseException as exc:  # noqa: BLE001
        obs["fatal"] = f"{type(exc).__name__}: {exc}"
        obs["fatal_tb"] = traceback.format_exc()[-3000:]
    args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


def run(args, obs: dict) -> None:
    import torch

    from core.inference import diffusion_native_w8a8_rdna as rdna
    from core.inference import diffusion_rdna_int8_tile_race as race

    obs["module_file"] = rdna.__file__
    obs["has_raise_if_oom"] = hasattr(rdna, "_raise_if_oom")
    obs["torch"] = torch.__version__
    obs["hip"] = getattr(torch.version, "hip", None)
    obs["device"] = torch.cuda.get_device_name(0)
    try:
        import triton
        obs["triton"] = triton.__version__
    except Exception as exc:  # noqa: BLE001
        obs["triton"] = f"none: {exc}"
    dev = torch.device("cuda", 0)
    obs["prepare"] = rdna.prepare(dev)
    obs["prepare_state"] = rdna.state()
    obs["race_mode"] = race.race_mode()
    if not obs["prepare"]:
        obs["setup_error"] = f"RDNA Triton path not prepared: {rdna.state()}"
        return
    kern = rdna._kernels()
    mm, rq = Arm(kern.w8a8_mm), Arm(kern.rotq_rows)
    kern.w8a8_mm, kern.rotq_rows = mm, rq
    g = torch.Generator(device = "cpu").manual_seed(0)

    def operands(m, k, n, dtype, bias):
        x = (torch.randn(m, k, generator = g) * 3).to(dtype).to(dev)
        xq, xs = rdna.reference_rotq(x, 256)
        wq = torch.randint(-127, 128, (n, k), generator = g, dtype = torch.int8).to(dev)
        ws = (torch.rand(n, generator = g) * 1e-2 + 1e-4).to(dev)
        b = torch.randn(n, generator = g).to(dtype).to(dev) if bias else None
        return x, xq, xs, wq, ws, b

    def call_mm(ops, dtype):
        _, xq, xs, wq, ws, b = ops
        l0 = mm.launches
        try:
            out = rdna.w8a8_mm(xq, xs, wq, ws, b, dtype)
            torch.cuda.synchronize()
        except BaseException as exc:  # noqa: BLE001
            return {"exc": exc_info(exc), "triton_launches": mm.launches - l0}
        res = {"exc": None, "triton_launches": mm.launches - l0}
        try:
            ref = rdna.reference_mm(xq, xs, wq, ws, b, dtype)
            res["matches_fp64_ref"] = bool(torch.allclose(out.float(), ref.float(), rtol = 2e-2, atol = 1e-2))
            res["max_abs_vs_ref"] = float((out.float() - ref.float()).abs().max())
        except BaseException as exc:  # noqa: BLE001 - a full device cannot hold the reference
            res["ref_error"] = exc_info(exc)
        return res

    def call_rotq(x):
        l0 = rq.launches
        try:
            q, s = rdna.rotq(x, 256)
            torch.cuda.synchronize()
        except BaseException as exc:  # noqa: BLE001
            return {"exc": exc_info(exc), "triton_launches": rq.launches - l0}
        res = {"exc": None, "triton_launches": rq.launches - l0}
        try:
            rqq, rs = rdna.reference_rotq(x, 256)
            res["max_code_diff"] = int((q.int() - rqq.int()).abs().max())
            res["scales_close"] = bool(torch.allclose(s, rs, rtol = 1e-2, atol = 0))
        except BaseException as exc:  # noqa: BLE001
            res["ref_error"] = exc_info(exc)
        return res

    def snap():
        rep = race.report()
        return {"broken": rdna._STATE.get("broken"), "rejected": rep["rejected"], "tile_calls": rep["tile_calls"],
                "today_calls": rep["today_calls"], "races": rep["races"]}

    if args.mode == "injected":
        injected(obs, torch, rdna, race, mm, rq, operands, call_mm, call_rotq, snap)
    else:
        real(obs, args, torch, rdna, race, mm, rq, operands, call_mm, call_rotq, snap, dev)


def injected(obs, torch, rdna, race, mm, rq, operands, call_mm, call_rotq, snap):
    sc: dict = {}
    obs["scenarios"] = sc
    # raced: a decided winner that OOMs at launch
    race.reset()
    rdna._STATE["broken"] = None
    dt = torch.bfloat16
    ops = operands(4096, 4096, 3072, dt, True)
    first = call_mm(ops, dt)
    key = race._key(0, torch.empty(1, dtype = dt), 4096, 3072, 4096, ops[5])
    natural = race._STATE["picks"].get(key)
    s: dict = {"first_call": first, "natural_pick": list(natural) if natural else None,
               "race_info": race.report().get("keys")}
    if natural is None:
        race._STATE["picks"][key] = race.RACE_TILES[0]
        s["seeded_pick"] = list(race.RACE_TILES[0])
    s["winner"] = list(race._STATE["picks"].get(key))
    s["before"] = snap()
    mm.fail = 1
    s["oom_call"] = call_mm(ops, dt)
    s["injected"] = mm.injected
    s["after_oom"] = snap()
    s["pick_after_oom"] = (list(race._STATE["picks"].get(key)) if race._STATE["picks"].get(key) else None)
    s["race_report_after_oom"] = race.report()
    tc0 = race.report()["tile_calls"]
    s["next_call"] = call_mm(ops, dt)
    s["next_call_winner_tile_calls"] = race.report()["tile_calls"] - tc0
    s["after_next"] = snap()
    mm.fail = 0
    sc["raced"] = s

    # today: today's tile (no race under 1024 rows) OOMs at launch
    race.reset()
    rdna._STATE["broken"] = None
    mm.injected = 0
    ops = operands(512, 3072, 3072, dt, False)
    s = {"warm_call": call_mm(ops, dt), "before": snap()}
    mm.fail = 1
    s["oom_call"] = call_mm(ops, dt)
    s["injected"] = mm.injected
    s["after_oom"] = snap()
    s["next_call"] = call_mm(ops, dt)
    s["after_next"] = snap()
    mm.fail = 0
    sc["today"] = s

    # rotq: rotate+quant OOMs at launch
    race.reset()
    rdna._STATE["broken"] = None
    x = (torch.randn(512, 4096) * 3).to(torch.bfloat16).cuda()
    s = {"warm_call": call_rotq(x), "before": snap()}
    rq.fail = 1
    rq.injected = 0
    s["oom_call"] = call_rotq(x)
    s["injected"] = rq.injected
    s["after_oom"] = snap()
    s["next_call"] = call_rotq(x)
    s["after_next"] = snap()
    rq.fail = 0
    sc["rotq"] = s


def real(obs, args, torch, rdna, race, mm, rq, operands, call_mm, call_rotq, snap, dev):
    rdna._STATE["broken"] = None
    dt = torch.float16
    # never-loaded specialisations: mm with K % 64 != 0 (EVEN_K False) and no bias in fp16; rotq with K=8192
    # (32 groups: BLOCK_M 64, ROWS 2), neither covered by the per-card parity probe
    m, k, n = 512, 4128, 3072  # K % 256 != 0: codes made directly, not through the rotation
    xq = torch.randint(-127, 128, (m, k), dtype = torch.int8).to(dev)
    xs = (torch.rand(m, 1) * 1e-2 + 1e-4).to(dev)
    wq = torch.randint(-127, 128, (n, k), dtype = torch.int8).to(dev)
    ws = (torch.rand(n) * 1e-2 + 1e-4).to(dev)
    ops = (None, xq, xs, wq, ws, None)
    x = (torch.randn(512, 8192) * 3).to(dt).to(dev)
    keep_out = torch.empty((512, 3072), device = dev, dtype = dt)
    keep_rq = (torch.empty((512, 8192), device = dev, dtype = torch.int8),
               torch.empty((512, 1), device = dev, dtype = torch.float32))
    torch.cuda.synchronize()
    free0, total = torch.cuda.mem_get_info(dev)
    obs["free_before_gib"], obs["total_gib"] = round(free0 / GiB, 2), round(total / GiB, 2)
    obs["host_avail_before_gib"] = round(mem_available() / GiB, 2)
    hold, stop_reason = [], None
    t0 = time.time()
    for chunk in (1 << 30, 256 << 20, 32 << 20, 4 << 20):
        while True:
            if mem_available() < args.host_floor_gib * GiB:
                stop_reason = "host MemAvailable floor"
                break
            try:
                hold.append(torch.empty(chunk, dtype = torch.uint8, device = dev).fill_(1))
            except torch.cuda.OutOfMemoryError:
                break
            if time.time() - t0 > 600:
                stop_reason = "fill timeout"
                break
        if stop_reason:
            break
    torch.cuda.synchronize()
    free1, _ = torch.cuda.mem_get_info(dev)
    obs["ballast_gib"] = round(sum(t.numel() for t in hold) / GiB, 2)
    obs["free_after_fill_mib"] = round(free1 / (1 << 20), 1)
    obs["host_avail_after_fill_gib"] = round(mem_available() / GiB, 2)
    obs["fill_stop"] = stop_reason or "device OOM"
    obs["fill_s"] = round(time.time() - t0, 1)
    del keep_out, keep_rq  # cached blocks: the ops' own outputs are served without a new hipMalloc
    obs["rotq_full"] = call_rotq(x)
    obs["after_rotq_full"] = snap()
    rdna._STATE["broken"] = None  # judged separately: the GEMM below must not inherit a rotq verdict
    obs["mm_full"] = call_mm(ops, dt)
    obs["after_mm_full"] = snap()
    del hold
    torch.cuda.empty_cache()
    obs["next_mm"] = call_mm(ops, dt)
    obs["next_rotq"] = call_rotq(x)
    obs["after_next"] = snap()


if __name__ == "__main__":
    sys.exit(main())
