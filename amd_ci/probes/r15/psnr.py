#!/usr/bin/env python3
"""psnr.py REF.pt OTHER.pt [...] --out J: PSNR (range [-1, 1], peak-to-peak 2) and max abs of each OTHER vs REF."""
import json
import math
import sys

import torch


def main():
    args = sys.argv[1:]
    out = args[args.index("--out") + 1]
    files = [a for a in args if a != "--out" and a != out]
    ref = torch.load(files[0]).float()
    res = {"ref": files[0], "rows": {}}
    for f in files[1:]:
        try:
            x = torch.load(f).float()
            if x.shape != ref.shape:
                res["rows"][f] = {"error": f"shape {list(x.shape)} vs {list(ref.shape)}"}
                continue
            mse = float(((x - ref) ** 2).mean())
            res["rows"][f] = {"psnr_db": float("inf") if mse == 0 else round(10 * math.log10(4.0 / mse), 2),
                              "max_abs": float((x - ref).abs().max()), "bit_equal": bool(torch.equal(x, ref))}
        except Exception as exc:  # noqa: BLE001
            res["rows"][f] = {"error": repr(exc)[:300]}
    with open(out, "w", encoding = "utf-8") as fh:
        json.dump(res, fh, indent = 1)


if __name__ == "__main__":
    main()
