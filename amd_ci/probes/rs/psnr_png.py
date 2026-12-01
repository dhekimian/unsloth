#!/usr/bin/env python3
"""PSNR / max abs diff between two PNGs: psnr_png.py A.png B.png -> one JSON line on stdout."""
import json
import math
import sys

import numpy as np
from PIL import Image

a = np.asarray(Image.open(sys.argv[1]).convert("RGB"), dtype = np.float64)
b = np.asarray(Image.open(sys.argv[2]).convert("RGB"), dtype = np.float64)
mse = float(((a - b) ** 2).mean())
print(json.dumps({"a": sys.argv[1], "b": sys.argv[2], "identical": bool(mse == 0.0),
                  "psnr_db": None if mse == 0 else round(10 * math.log10(255.0 ** 2 / mse), 2),
                  "max_abs": int(np.abs(a - b).max())}))
