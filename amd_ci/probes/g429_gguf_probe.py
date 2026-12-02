#!/usr/bin/env python3
"""Probe for unsloth #20836 as MERGED (548d93c6 vs its first parent 83da3ad0), G429. Observes only. Per state:
  0. once: make sure the venv can load packed GGUFs (gguf package, transformers >= 5.18); versions recorded
  1. g429_gguf_cell.py on unsloth/Qwen3.5-4B-GGUF Q4_K_M, custom loop, 6 steps of 1 x 1024 tokens, LoRA r16:
     per-step loss, allocator peak above step start, and calls into the opaque gguf_cached_* op implementations
  2. head only: the same cell with UNSLOTH_NF4_DEQUANT_CACHE=0 (the PR's kill switch; engagement must read 0)
  3. the HEAD's tests/test_gguf_packed_{dequant_cache,cache_gate,fast_lora_replay}.py; on the base they are copied
     in from the head worktree (expected to fail there)
JSON to --out, never stdout."""
from __future__ import annotations
import argparse, json, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = ["tests/test_gguf_packed_dequant_cache.py", "tests/test_gguf_packed_cache_gate.py",
         "tests/test_gguf_packed_fast_lora_replay.py"]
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
work = Path(tempfile.mkdtemp(prefix = f"g429_{a.state}_"))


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


def cell(key, extra_env):
    d = work / key
    d.mkdir(parents = True, exist_ok = True)
    cell_out = d / "cell.json"
    cenv = dict(env, UNSLOTH_COMPILE_LOCATION = str(d / "ucache"), **extra_env)
    rc, out, err = run([a.python, "-u", str(HERE / "g429_gguf_cell.py"), "--repo", "unsloth/Qwen3.5-4B-GGUF",
                        "--gguf", "Qwen3.5-4B-Q4_K_M.gguf", "--out", str(cell_out)], a.timeout, env = cenv, cwd = str(d))
    obs[key] = json.loads(cell_out.read_text(encoding = "utf-8")) if cell_out.exists() else {"stage": "no_output"}
    obs[key]["rc"] = rc
    obs[key]["env"] = extra_env
    obs[key]["stderr_tail"] = err[-2500:]
    save()


cell("cell", {})
if a.state != "base":
    cell("cell_killswitch", {"UNSLOTH_NF4_DEQUANT_CACHE": "0"})

# The head's tests on every state: on the base they are copied from the head worktree.
head_ck = Path(ck).parent / "head"
obs["tests_from"] = {}
for t in TESTS:
    dst = Path(ck) / t
    if a.state == "base":
        src = head_ck / t
        if src.exists():
            shutil.copyfile(src, dst)
            obs["tests_from"][t] = str(src)
        else:
            obs["tests_from"][t] = f"MISSING in {head_ck}"
    else:
        obs["tests_from"][t] = "own tree" if dst.exists() else "MISSING"
present = [t for t in TESTS if (Path(ck) / t).exists()]
obs["tests_present"] = present
if present:
    rc, out, err = run([a.python, "-m", "pytest", "-q", "-rfEs", "-p", "no:cacheprovider", "-o", "addopts=", *present],
                       2400, cwd = ck, env = env)
    tail = out[-8000:]
    last = tail.strip().splitlines()[-1] if tail.strip() else ""
    cnt = lambda w: int(m.group(1)) if (m := re.search(rf"(\d+) {w}", last)) else 0
    obs["pytest"] = {"rc": rc, "n_passed": cnt("passed"), "n_failed": cnt("failed"), "n_skipped": cnt("skipped"),
                     "n_errors": cnt("error"), "failed": re.findall(r"^(?:FAILED|ERROR) (\S+)", tail, re.M),
                     "last": last, "tail": tail[-3000:], "stderr_tail": err[-1500:]}
save()
