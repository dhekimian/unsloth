#!/usr/bin/env python3
"""fetch_vae.py DEST: the public unsloth/LTX-2.5-FP8 vae/* with token=False, 5 tries (the Linux job's heredoc)."""
import os
import sys
import time

for k in [k for k in os.environ if "TOKEN" in k]:
    os.environ.pop(k, None)
from huggingface_hub import snapshot_download

for i in range(5):
    try:
        print(snapshot_download("unsloth/LTX-2.5-FP8", allow_patterns = ["vae/*"], local_dir = sys.argv[1],
                                token = False, max_workers = 8))
        break
    except Exception as e:  # noqa: BLE001
        print("retry", i, repr(e)[:300], flush = True)
        time.sleep(20)
else:
    raise SystemExit(3)
