#!/usr/bin/env python3
"""Hold GPU-mapped system memory (GTT) on a gfx1151 UMA card so free GTT is about --free-gib: HIP device allocations
in 512 MiB chunks (the 0.5 GiB VRAM carve-out is too small to hold them, so they land in GTT) until sysfs
mem_info_gtt_used reaches total - free. Prints ONE line `HOLDER {json}` with "status": "READY" (or "FAILED"), then
holds until stdin closes. Observes only: the reading after the hold is reported, never assumed."""
from __future__ import annotations

import glob
import json
import sys
import time

G = 1024**3


def sysfs_sum(name: str) -> int:
    tot = 0
    for p in glob.glob(f"/sys/class/drm/card*/device/{name}"):
        try:
            with open(p, encoding = "utf-8") as fh:
                tot += int(fh.read().strip())
        except (OSError, ValueError):
            pass
    return tot


def main() -> int:
    free_gib = float(sys.argv[sys.argv.index("--free-gib") + 1])
    rec: dict = {"want_free_gib": free_gib}
    try:
        import torch
        total = sysfs_sum("mem_info_gtt_total")
        used0 = sysfs_sum("mem_info_gtt_used")
        rec.update(gtt_total_gib = round(total / G, 3), gtt_used_before_gib = round(used0 / G, 3))
        target_used = total - int(free_gib * G)
        held = []
        chunk = 512 << 20
        t0 = time.time()
        while sysfs_sum("mem_info_gtt_used") + chunk <= target_used and time.time() - t0 < 300:
            x = torch.empty(chunk, dtype = torch.uint8, device = "cuda")
            x.fill_(1)  # touch it, so the pages are really placed
            held.append(x)
        torch.cuda.synchronize()
        time.sleep(1.0)
        used = sysfs_sum("mem_info_gtt_used")
        rec.update(held_gib = round(len(held) * chunk / G, 3), gtt_used_after_gib = round(used / G, 3),
                   gtt_free_after_gib = round((total - used) / G, 3),
                   gtt_moved_gib = round((used - used0) / G, 3), status = "READY")
        # a hold that did not move the GTT reading is no hold
        if used - used0 < 0.5 * len(held) * chunk:
            rec["status"] = "FAILED"
            rec["why"] = "HIP allocations did not show in mem_info_gtt_used"
    except Exception as exc:  # noqa: BLE001
        rec.update(status = "FAILED", why = repr(exc)[:500])
    print("HOLDER " + json.dumps(rec), flush = True)
    sys.stdin.read()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
