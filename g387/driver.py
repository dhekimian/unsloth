"""G387 remote driver (cloud_pool job): installs unsloth / zoo at pinned SHAs, tokenizes wikitext-2 once with the base
model's HF tokenizer (same ids for every arm), then runs each arm in its own process (arm.py), deleting the weights after
each. Adapters are uploaded to a private HF repo; JSON results go to artifacts/.

usage: driver.py --model q27|flash --arms a,b,c [--steps 40] [--ctx 1024]
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--model", required = True)
ap.add_argument("--arms", required = True)
ap.add_argument("--steps", type = int, default = 40)
ap.add_argument("--ctx", type = int, default = 1024)
ap.add_argument("--eval-chunks", type = int, default = 8)
ap.add_argument("--r", type = int, default = 16)
ap.add_argument("--dtype", default = "bf16")
ap.add_argument("--tag", default = "")
ap.add_argument("--u-sha", default = "089ec0e34f72069566081a84476f4e5c243eca2e")
ap.add_argument("--z-sha", default = "0821b48e72882ae93f6116e5cb98de8fee589fbc")
ap.add_argument("--upload-repo", default = "danielhanchen/g387-gguf-lora-adapters")
args = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(os.getcwd(), "artifacts")
os.makedirs(ART, exist_ok = True)
PY = sys.executable
T0 = time.time()
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"

MODELS = {
    "q27": {
        "tok": "unsloth/Qwen3.8-27B",
        "gguf_repo": "unsloth/Qwen3.8-27B-GGUF",
        "gguf": lambda q: (f"Qwen3.8-27B-{q}.gguf", [f"Qwen3.8-27B-{q}.gguf"]),
        "bf16": "unsloth/Qwen3.8-27B",
        "nf4": "unsloth/Qwen3.8-27B-unsloth-bnb-4bit",
        "targets": "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,in_proj_qkv,in_proj_z,out_proj",
    },
    "flash": {
        "tok": "unsloth/Qwen3.8-Flash-Next",
        "gguf_repo": "unsloth/Qwen3.8-Flash-Next-GGUF",
        "gguf": lambda q: (f"{q}/Qwen3.8-Flash-Next-{q}-00001-of-00004.gguf", [f"{q}/*"]),
        "targets": "q_proj,k_proj,v_proj,o_proj,in_proj_qkv,in_proj_z,out_proj,gate_proj,up_proj,down_proj",
    },
}
M = MODELS[args.model]


def sh(cmd, check = True):
    print("+", cmd, flush = True)
    return subprocess.run(cmd, shell = True, check = check)


def disk():
    t, u, f = shutil.disk_usage(".")
    return f / 2**30


uv = shutil.which("uv")
pip = f"{uv} pip install --python {PY}" if uv else f"{PY} -m pip install"
sh(f'{pip} -q --no-deps "unsloth @ git+https://github.com/unslothai/unsloth@{args.u_sha}" '
   f'"unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo@{args.z_sha}"')
sh(f"{PY} -c \"import torch, transformers, trl, peft, bitsandbytes; print('RECORD versions', torch.__version__, "
   f"transformers.__version__, trl.__version__, peft.__version__, bitsandbytes.__version__, torch.cuda.get_device_name())\"", check = False)
sh("nvidia-smi --query-gpu=name,memory.total --format=csv; free -g; nproc; df -h .", check = False)
print(f"RECORD setup_s {time.time() - T0:.0f} disk_free_gb {disk():.0f}", flush = True)

from datasets import load_dataset  # noqa: E402
from huggingface_hub import HfApi, hf_hub_download, snapshot_download  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
import torch  # noqa: E402

tok = AutoTokenizer.from_pretrained(M["tok"])
te = "".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split = "test")["text"])
trn = "".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split = "train")["text"])
ev = tok(te[:2_000_000], add_special_tokens = False)["input_ids"][: args.eval_chunks * args.ctx]
tr = tok(trn[:4_000_000], add_special_tokens = False)["input_ids"][: args.steps * args.ctx]
ids = {"eval": torch.tensor(ev).view(args.eval_chunks, args.ctx), "train": torch.tensor(tr).view(args.steps, args.ctx)}
torch.save(ids, "ids.pt")
print("RECORD ids", {k: tuple(v.shape) for k, v in ids.items()}, "tokenizer", type(tok).__name__, flush = True)

api = HfApi()
try:
    api.create_repo(args.upload_repo, private = True, exist_ok = True)
    UPLOAD = True
except Exception as e:  # noqa: BLE001
    print("RECORD upload disabled", repr(e)[:300], flush = True)
    UPLOAD = False

KEEP = ("RECORD", "Error", "error", "Traceback", "OutOfMemory")
summary = {}
for arm in args.arms.split(","):
    mode, _, quant = arm.partition(":")
    name = f"{args.model}_{quant or mode}{args.tag}"
    t = time.time()
    try:
        if mode == "gguf":
            path = os.path.abspath(f"models/{name}")
            first, pats = M["gguf"](quant)
            snapshot_download(M["gguf_repo"], allow_patterns = pats, local_dir = path)
            extra = ["--gguf", first]
        else:
            path = snapshot_download(M[mode], local_dir = os.path.abspath(f"models/{name}"))
            extra = []
    except Exception as e:  # noqa: BLE001
        print(f"RECORD {name} download failed {e!r}"[:600], flush = True)
        summary[name] = {"status": "DOWNLOAD_FAIL", "error": repr(e)[:400]}
        continue
    dl = time.time() - t
    print(f"RECORD {name} download_s {dl:.0f} disk_free_gb {disk():.0f}", flush = True)
    out = os.path.join(ART, f"{name}.json")
    adir = os.path.abspath(f"adapters/{name}")
    env = dict(os.environ, PYTHONUNBUFFERED = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
    cmd = [PY, "-W", "ignore", os.path.join(HERE, "arm.py"), "--name", name, "--mode", mode, "--path", path,
           "--ids", "ids.pt", "--out", out, "--adapter-dir", adir, "--r", str(args.r), "--dtype", args.dtype, "--targets", M["targets"], *extra]
    print("###", name, flush = True)
    p = subprocess.Popen(cmd, env = env, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, bufsize = 1)
    tail = []
    last = time.time()
    for line in p.stdout:
        tail = (tail + [line.rstrip()])[-60:]
        if any(k in line for k in KEEP) or time.time() - last > 240:
            print(line.rstrip()[:1500], flush = True)
            last = time.time()
    p.wait()
    if p.returncode:
        print("\n".join(tail[-40:]), flush = True)
    try:
        r = json.load(open(out))
    except Exception:  # noqa: BLE001
        r = {"status": f"NO_JSON rc={p.returncode}", "tail": tail[-20:]}
    r["download_s"] = dl
    r["arm_wall_s"] = time.time() - t
    if UPLOAD and os.path.isdir(adir) and r.get("status") == "OK":
        try:
            api.upload_folder(repo_id = args.upload_repo, folder_path = adir, path_in_repo = name)
            r["uploaded"] = f"{args.upload_repo}/{name}"
        except Exception as e:  # noqa: BLE001
            r["upload_error"] = repr(e)[:300]
    json.dump(r, open(out, "w"), indent = 1, default = str)
    summary[name] = {k: r.get(k) for k in ("status", "load_s", "eval_base", "eval_after", "loss_first", "loss_last10", "step_s_median",
                                           "load_peak_alloc_gb", "train_peak_alloc_gb", "train_peak_reserved_gb", "train_rss_peak_gb",
                                           "load_rss_peak_gb", "trainable", "reload_bitwise", "uploaded")}
    print("RECORD done", name, json.dumps(summary[name], default = str), f"total {time.time() - T0:.0f}s", flush = True)
    json.dump(summary, open(os.path.join(ART, f"summary_{args.model}.json"), "w"), indent = 1, default = str)
    shutil.rmtree(path, ignore_errors = True)
    for d in glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--unsloth--*")):
        shutil.rmtree(d, ignore_errors = True)
print(f"RECORD all done {time.time() - T0:.0f}s", flush = True)
