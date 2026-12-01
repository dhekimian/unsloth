"""Download one file of a Hugging Face repo into the hub cache; print MODEL_PATH=<path>."""
import os
import sys
import time

from huggingface_hub import hf_hub_download

for attempt in range(8):
    try:
        repo = sys.argv[1] if len(sys.argv) > 2 else os.environ["MODEL_REPO"]
        name = sys.argv[2] if len(sys.argv) > 2 else os.environ["MODEL_FILE"]
        path = hf_hub_download(repo, name)
        print("bytes", os.path.getsize(path))
        print("MODEL_PATH=" + path)
        sys.exit(0)
    except Exception as exc:  # noqa: BLE001
        print("retry", attempt, repr(exc)[:300], flush=True)
        time.sleep(30)
sys.exit(1)
