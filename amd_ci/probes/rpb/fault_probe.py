#!/usr/bin/env python3
"""The root cause in isolation: the vendored conv3d entry on LTX-2.5 decoder conv_in (128 -> 1024, padding (0,1,1))
with the Wan prepack literal input 1x128x123x136x240 (output 4,044,226,560 elements, past int32).

  fault_probe.py --backend <tree>/studio/backend --out J

Base: expect a GPU fault (HIP 700) on launch / sync and a broken context. Head: expect Conv3dIndexRangeError before
any allocation, context still usable. Observes only; JSON to --out."""
import argparse
import json
import sys
import time
import traceback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required = True)
    ap.add_argument("--out", required = True)
    a = ap.parse_args()
    obs = {}
    t0 = time.time()
    try:
        sys.path.insert(0, a.backend)
        import torch
        from core.inference.rocm_triton_conv3d import conv3d as K
        dev = torch.device("cuda", 0)
        x = torch.zeros((1, 128, 123, 136, 240), device = dev, dtype = torch.bfloat16)
        w = torch.zeros((1024, 128, 3, 3, 3), device = dev, dtype = torch.bfloat16)
        b = torch.zeros(1024, device = dev, dtype = torch.bfloat16)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_alloc = torch.cuda.memory_allocated()
        try:
            y = K.conv3d(x, w, b, (1, 1, 1), (0, 1, 1), (1, 1, 1))
            torch.cuda.synchronize()
            obs["launch"] = "returned"
            obs["y_shape"] = list(y.shape)
            del y
        except Exception as exc:  # noqa: BLE001
            obs["launch"] = "raised"
            obs["exc_type"] = type(exc).__name__
            obs["exc"] = str(exc)[:400]
        obs["peak_extra_gib"] = (torch.cuda.max_memory_allocated() - base_alloc) / 2**30
        try:
            v = torch.ones(1, device = dev).add_(1).item()
            torch.cuda.synchronize()
            obs["context_ok"] = v == 2.0
        except Exception as exc:  # noqa: BLE001
            obs["context_ok"] = False
            obs["context_exc"] = str(exc)[:300]
    except Exception as exc:  # noqa: BLE001
        obs["error"] = repr(exc)[:400]
        obs["tb"] = traceback.format_exc()[-2000:]
    obs["seconds"] = round(time.time() - t0, 1)
    with open(a.out, "w", encoding = "utf-8") as fh:
        json.dump(obs, fh)
    sys.stdout.flush()
    import os
    os._exit(0)  # a poisoned context can fault again in teardown


if __name__ == "__main__":
    main()
