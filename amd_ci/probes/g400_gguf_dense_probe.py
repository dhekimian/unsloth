#!/usr/bin/env python3
"""Probe for unsloth #20836 (G400): does a packed GGUF LoRA step keep dense 16-bit weights alive for backward on
gfx1151 (ROCm torch 2.11, where gguf_ops() keeps the pure torch reference decode)? Observes only. Per state:
  0. once: make sure the venv can load packed GGUFs (gguf package, transformers >= 5.18); versions recorded
  1. g400_gguf_dense_cell.py on unsloth/Qwen3.5-4B-GGUF Q4_K_M, custom loop, 6 steps of 1 x 1024 tokens
  2. the state's tests/test_gguf_packed_dequant_cache.py when present (head adds it)
JSON to --out, never stdout."""
from __future__ import annotations
import argparse, json, os, re, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True, type = Path)
ap.add_argument("--python", default = sys.executable)
ap.add_argument("--timeout", type = int, default = 3600)
a = ap.parse_args()
ck = str(Path(a.checkout).resolve())
env = dict(os.environ, PYTHONPATH = os.pathsep.join([ck] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])),
           UNSLOTH_DISABLE_AUTO_UPDATES = "1", PYTHONUNBUFFERED = "1", PYTHONIOENCODING = "utf-8", PYTHONUTF8 = "1")
for k in ("UNSLOTH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE", "PYTEST_ADDOPTS", "UNSLOTH_NF4_DEQUANT_CACHE",
          "UNSLOTH_GGUF_TRACED", "UNSLOTH_GGUF_KERNELS", "UNSLOTH_GC_KEEP_LAYERS"):
    env.pop(k, None)
obs = {"state": a.state, "checkout": ck}
work = Path(tempfile.mkdtemp(prefix = f"g400_{a.state}_"))


def save():
    a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")


def run(cmd, timeout, **kw):
    try:
        p = subprocess.run(cmd, capture_output = True, text = True, encoding = "utf-8", errors = "replace", timeout = timeout, **kw)
        return p.returncode, p.stdout or "", p.stderr or ""
    except subprocess.TimeoutExpired as e:
        return "timeout", str(e.stdout or "")[-2000:], ""


for key, rev in (("commit", "HEAD"), ("tree", "HEAD^{tree}")):
    obs[key] = subprocess.run(["git", "rev-parse", rev], cwd = ck, capture_output = True, text = True).stdout.strip()
chk = ("import gguf, transformers; from packaging.version import Version; "
       "assert Version(transformers.__version__.split('+')[0]) >= Version('5.18.0'), transformers.__version__")
rc, _, err = run([a.python, "-c", chk], 600, env = env, cwd = str(work))
obs["stack_ready"] = rc == 0
if rc != 0:
    rc2, o2, e2 = run([a.python, "-m", "pip", "install", "-q", "--disable-pip-version-check", "gguf", "transformers==5.24.1"],
                      1800, env = env, cwd = str(work))
    obs["stack_install"] = {"rc": rc2, "tail": (o2 + e2)[-1500:], "before": err[-500:]}
rc, out, _ = run([a.python, "-c", "import transformers, gguf, torch; print(transformers.__version__, torch.__version__)"],
                 600, env = env, cwd = str(work))
obs["versions"] = out.strip()
save()
cell_out = work / "cell.json"
cenv = dict(env, UNSLOTH_COMPILE_LOCATION = str(work / "ucache"))
rc, out, err = run([a.python, "-u", str(HERE / "g400_gguf_dense_cell.py"), "--repo", "unsloth/Qwen3.5-4B-GGUF",
                    "--gguf", "Qwen3.5-4B-Q4_K_M.gguf", "--out", str(cell_out)], a.timeout, env = cenv, cwd = str(work))
obs["cell"] = json.loads(cell_out.read_text(encoding = "utf-8")) if cell_out.exists() else {"stage": "no_output"}
obs["cell"]["rc"] = rc
obs["cell"]["stderr_tail"] = err[-2500:]
save()
test = "tests/test_gguf_packed_dequant_cache.py"
obs["test_present"] = (Path(ck) / test).exists()
if obs["test_present"]:
    rc, out, err = run([a.python, "-m", "pytest", "-q", "-rfEs", "-p", "no:cacheprovider", "-o", "addopts=", test],
                       1800, cwd = ck, env = env)
    tail = out[-6000:]
    last = tail.strip().splitlines()[-1] if tail.strip() else ""
    cnt = lambda w: int(m.group(1)) if (m := re.search(rf"(\d+) {w}", last)) else 0
    obs["pytest"] = {"rc": rc, "n_passed": cnt("passed"), "n_failed": cnt("failed"), "n_skipped": cnt("skipped"),
                     "n_errors": cnt("error"), "failed": re.findall(r"^(?:FAILED|ERROR) (\S+)", tail, re.M), "tail": tail[-2500:]}
save()
