#!/usr/bin/env python3
"""cmp_fp32ref.py --dir D --ref fp32cpu.pt --out J: every pair metric among the saved decodes in D.

PSNR on range [-1, 1] (peak-to-peak 2, so 10*log10(4/mse)), max abs, mean abs; both on the clamped output
(what the pipeline turns into pixels, and what the 48.37 dB r15 figure used) and unclamped."""
import argparse
import itertools
import json
import math
import os

import torch


def met(x, r):
    d = x - r
    mse = float((d * d).mean())
    return {"psnr_db": float("inf") if mse == 0 else round(10 * math.log10(4.0 / mse), 3),
            "max_abs": round(float(d.abs().max()), 6), "mean_abs": float(d.abs().mean()),
            "bit_equal": bool(torch.equal(x, r))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required = True)
    ap.add_argument("--out", required = True)
    a = ap.parse_args()
    names = sorted(f[:-3] for f in os.listdir(a.dir) if f.endswith(".pt"))
    t = {}
    for n in names:
        try:
            t[n] = torch.load(os.path.join(a.dir, n + ".pt")).float()
        except Exception as exc:  # noqa: BLE001
            print("load fail", n, repr(exc)[:200])
    res = {"names": list(t), "pairs": {}}
    for x, r in itertools.combinations(list(t), 2):
        if t[x].shape != t[r].shape:
            res["pairs"][f"{x}|{r}"] = {"error": f"shape {list(t[x].shape)} vs {list(t[r].shape)}"}
            continue
        res["pairs"][f"{x}|{r}"] = {"clamped": met(t[x].clamp(-1, 1), t[r].clamp(-1, 1)),
                                    "unclamped": met(t[x], t[r])}
    res["ranges"] = {n: [float(v.min()), float(v.max())] for n, v in t.items()}
    with open(a.out, "w", encoding = "utf-8") as fh:
        json.dump(res, fh, indent = 1)


if __name__ == "__main__":
    main()
