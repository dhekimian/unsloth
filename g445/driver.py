"""G445 cloud driver: per-arm LoRA runs (arm.py) with fresh Inductor / Triton / Unsloth caches per arm.
Trees: base = unsloth / zoo at the given SHAs; head = base + unsloth.patch / zoo.patch (when shipped).
--arm NAME:TREE:REPO:FILE:DTYPE[:STEPS[:BS[:CTX[:ENV=V,ENV2=V]]]]  (FILE empty for a safetensors repo). Arms run in order."""
import argparse, json, os, shutil, subprocess, sys, time
ap = argparse.ArgumentParser()
ap.add_argument("--u-sha", required = True); ap.add_argument("--z-sha", required = True)
ap.add_argument("--arm", action = "append", required = True)
args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
J = os.getcwd(); ART = os.path.join(J, "artifacts"); os.makedirs(ART, exist_ok = True)
PY = sys.executable; T0 = time.time()
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
def sh(cmd, check = True):
    print(f"[{time.time() - T0:6.0f}s] + {cmd}", flush = True)
    return subprocess.run(cmd, shell = True, check = check)
uv = shutil.which("uv")
pip = f"{uv} pip install --python {PY}" if uv else f"{PY} -m pip install"
trees = sorted({a.split(":")[1] for a in args.arm})
for tree in trees:
    for d, repo, sha, patch in ((f"u_{tree}", "unsloth", args.u_sha, "unsloth.patch"), (f"z_{tree}", "unsloth-zoo", args.z_sha, "zoo.patch")):
        sh(f"git init -q {d} && git -C {d} fetch -q --depth 1 https://github.com/unslothai/{repo} {sha} && git -C {d} checkout -q FETCH_HEAD")
        if tree != "base" and os.path.exists(os.path.join(HERE, f"{tree}.{patch}")):
            sh(f"git -C {d} apply {HERE}/{tree}.{patch} && git -C {d} diff --stat | tail -3")
sh(f"{pip} -q --no-deps ./z_base ./u_base 2>&1 | tail -2", check = False)
sh(f"{PY} -c \"import torch, transformers, trl, peft; print('RECORD versions', torch.__version__, transformers.__version__, trl.__version__, peft.__version__, torch.cuda.get_device_name())\"")
sh("rocm-smi --showmeminfo vram 2>/dev/null | head -20; free -g; nproc; df -h . | tail -1", check = False)
from datasets import load_dataset  # noqa: E402
from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402
text = "".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split = "train")["text"])[:6_000_000]
open("text.txt", "w").write(text)
paths = {}
for spec in args.arm:
    p = spec.split(":")
    repo, fname = p[2], p[3]
    if (repo, fname) in paths:
        continue
    t = time.time()
    local = os.path.abspath("m_" + repo.replace("/", "__"))
    if fname:
        hf_hub_download(repo, fname, local_dir = local)
    else:
        snapshot_download(repo, local_dir = local, allow_patterns = ["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.py"])
    paths[(repo, fname)] = local
    print(f"RECORD download {repo} {fname} {time.time() - t:.0f}s", flush = True)
for i, spec in enumerate(args.arm):
    p = spec.split(":") + [""] * 9
    name, tree, repo, fname, dtype = p[:5]
    steps, bs, ctx, extra = p[5] or "12", p[6] or "1", p[7] or "1024", p[8]
    d = os.path.abspath(f"caches/{i}_{name}")
    shutil.rmtree(d, ignore_errors = True); os.makedirs(f"{d}/tmp")
    env = dict(os.environ, PYTHONUNBUFFERED = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1",
               PYTHONPATH = f"{J}/u_{tree}:{J}/z_{tree}",
               TORCHINDUCTOR_CACHE_DIR = f"{d}/inductor", TRITON_CACHE_DIR = f"{d}/triton", UNSLOTH_COMPILE_LOCATION = f"{d}/ucache",
               TORCHINDUCTOR_FX_GRAPH_CACHE = "0", TORCHINDUCTOR_AUTOGRAD_CACHE = "0", TMPDIR = f"{d}/tmp")
    if os.environ.get("G445_ISOLATE_HOME", "0") == "1":
        for k in ("home", "home/.cache", "home/.config", "hf", "miopen_db", "miopen_cache"):
            os.makedirs(f"{d}/{k}", exist_ok = True)
        env.update(HOME = f"{d}/home", XDG_CACHE_HOME = f"{d}/home/.cache", XDG_CONFIG_HOME = f"{d}/home/.config",
                   HF_HOME = f"{d}/hf", MIOPEN_USER_DB_PATH = f"{d}/miopen_db", MIOPEN_CUSTOM_CACHE_DIR = f"{d}/miopen_cache")
    sh(f"echo PRE-ARM real-home caches; du -s $HOME/.cache/* $HOME/.config/miopen $HOME/.triton $HOME/.miopen {os.environ.get('HF_HOME', '')}/* 2>/dev/null | head -30; free -g | head -2", check = False)
    for kv in filter(None, extra.split(",")):
        k, v = kv.split("=", 1); env[k] = v
    out = os.path.join(ART, f"{i}_{name}.json")
    cmd = [PY, "-W", "ignore", os.path.join(HERE, "arm.py"), "--name", name, "--path", paths[(repo, fname)], "--gguf", fname,
           "--text", os.path.abspath("text.txt"), "--out", out, "--steps", steps, "--bs", bs, "--ctx", ctx, "--dtype", dtype]
    print("###", i, name, tree, repo, fname, dtype, steps, bs, ctx, extra, flush = True)
    t = time.time()
    try:
        pr = subprocess.run(cmd, env = env, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True,
                            timeout = int(os.environ.get("G445_ARM_TIMEOUT", "4800")))
        out_s, rc = pr.stdout, pr.returncode
    except subprocess.TimeoutExpired as e:
        out_s = e.stdout.decode(errors = "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        rc = "TIMEOUT"
    class _R: pass
    pr = _R(); pr.returncode = rc
    lines = out_s.splitlines()
    for line in lines:
        if "RECORD" in line or "Error" in line or "Traceback" in line or "ecompil" in line or "cache_size_limit" in line or "Unsloth: " in line:
            print(line[:2000], flush = True)
    if pr.returncode:
        print("\n".join(lines[-60:]), flush = True)
    open(os.path.join(ART, f"{i}_{name}.log.tail"), "w").write("\n".join(lines[-400:]))
    print(f"RECORD arm {name} wall {time.time() - t:.0f}s rc {pr.returncode} total {time.time() - T0:.0f}s", flush = True)
    sh(f"echo POST-ARM isolated caches; du -s {d}/home/.cache/* {d}/home/.config/* {d}/home/.* {d}/miopen_db {d}/miopen_cache {d}/hf/* 2>/dev/null | head -30", check = False)
    shutil.rmtree(d, ignore_errors = True)
print(f"RECORD all done {time.time() - T0:.0f}s", flush = True)
