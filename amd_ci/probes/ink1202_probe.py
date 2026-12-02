#!/usr/bin/env python3
"""Probe: MoE models with per-expert weight scales on the unslothai/llama.cpp prebuilts, gfx1151 (unsloth#20518).

The checkout is a state directory holding release.json:
  {"arm", "backend": "vulkan" | "rocm", "release": <bNNNNN-mix-sha7> or "", "bin_dir": <built bin dir> or "",
   "ld_extra": [dirs], "models": [keys], "expect": <label>}
A release state downloads app-<release>-<os>-x64-<vulkan | rocm-gfx1151> from unslothai/llama.cpp; a source state
uses bin_dir (built in the same workflow run from upstream tag + the pin-set diff).

Per state, on the one GPU device (Vulkan0 or ROCm0), per model:
  sched   llama-completion -ngl 99 -c 4096, ~560-token prompt, 16 tokens, GGML_SCHED_DEBUG=2 -v: load_tensors
          model buffer per device (never system_info), graph splits, every node the scheduler put on the CPU
          (counted by op), CPU nodes per graph, greedy text hash
  bench   llama-bench -ngl 99 -p 512 -n 128 -r R -o json: per test every repeat (samples_ts), median, spread
and once per state, when the bundle carries it (source builds only):
  tbo     test-backend-ops test -o MUL_MAT_ID -b <dev>: OK / FAIL / unsupported, the scaled cases separately

Observes only; criteria/ink1202_vulkan.py and criteria/ink1202_rocm.py judge. Stdlib only, Linux + Windows.
JSON to --out, never stdout.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

HF = "https://huggingface.co"
UA = {"User-Agent": "amd-ci-probe"}
FILES = {
    "ink_q3": ("unsloth/Inkling-2-Mini-GGUF", "Inkling-2-Mini-UD-Q3_K_XL.gguf"),
    "ink_q4": ("unsloth/Inkling-2-Mini-GGUF", "Inkling-2-Mini-UD-Q4_K_XL.gguf"),
    "gemma26": ("unsloth/gemma-4-26B-A4B-it-GGUF", "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"),
}
PROMPT = ("Write a short Python function that computes the Fibonacci numbers iteratively, then explain how it "
          "works, its time and memory complexity, and how it compares to the recursive version.")
NODE_RE = re.compile(r"node #\s*\d+ \(\s*([^)]+?)\):\s*(.{20}) \(\s*[^)]*\) \[\s*([^\s\]]+)\s")
SPLIT_RE = re.compile(r"## SPLIT #(\d+): (\S+) # (\d+) inputs")
IS_WIN = os.name == "nt"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush = True)


def get_json(url: str, timeout: int = 120):
    with urllib.request.urlopen(urllib.request.Request(url, headers = UA), timeout = timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_range(url: str, dest: Path, start: int, end: int, attempts: int = 6) -> None:
    for attempt in range(1, attempts + 1):
        try:
            req = urllib.request.Request(url, headers = {"Range": f"bytes={start}-{end}", **UA})
            with urllib.request.urlopen(req, timeout = 300) as r, open(dest, "r+b") as f:
                if r.status != 206:
                    raise IOError(f"expected 206, got {r.status}")
                f.seek(start)
                got = 0
                while True:
                    buf = r.read(1 << 22)
                    if not buf:
                        break
                    f.write(buf)
                    got += len(buf)
                if got != end - start + 1:
                    raise IOError(f"short range {got} of {end - start + 1}")
            return
        except Exception as e:  # noqa: BLE001
            if attempt == attempts:
                raise
            log(f"range {start}-{end} of {dest.name} attempt {attempt} failed: {e!r}; retrying")
            time.sleep(5 * attempt)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 24)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fetch_model(key: str, cache: Path, workers: int = 8) -> dict:
    rec_f = cache / f"model_{key}.json"
    if rec_f.is_file():
        rec = json.loads(rec_f.read_text(encoding = "utf-8"))
        if Path(rec["local"]).is_file():
            return rec
    repo, path = FILES[key]
    rev = get_json(f"{HF}/api/models/{repo}/revision/main")["sha"]
    tree = get_json(f"{HF}/api/models/{repo}/tree/{rev}")
    item = [x for x in tree if x["path"] == path][0]
    size = item["size"]
    free = shutil.disk_usage(cache).free
    if free < size + (6 << 30):
        raise RuntimeError(f"disk: need {size / 1e9:.1f} GB + 6 GB, have {free / 1e9:.1f} GB")
    dest = cache / Path(path).name
    url = f"{HF}/{repo}/resolve/{rev}/{path}"
    log(f"download {repo}/{path} @ {rev[:9]} ({size / 1e9:.2f} GB)")
    t0 = time.time()
    with open(dest, "wb") as f:
        f.truncate(size)
    chunk = 128 << 20
    ranges = [(s, min(s + chunk, size) - 1) for s in range(0, size, chunk)]
    with cf.ThreadPoolExecutor(workers) as ex:
        for fut in cf.as_completed([ex.submit(fetch_range, url, dest, s, e) for s, e in ranges]):
            fut.result()
    dl = time.time() - t0
    got = sha256(dest)
    exp = (item.get("lfs") or {}).get("oid")
    rec = {"key": key, "repo": repo, "path": path, "rev": rev, "size": size, "local": str(dest),
           "sha_expected": exp, "sha_got": got, "ok": bool(exp) and got == exp, "download_s": round(dl, 1)}
    log(f"  {dl:.0f} s, sha {'ok' if rec['ok'] else 'MISMATCH'}")
    rec_f.write_text(json.dumps(rec), encoding = "utf-8")
    return rec


def release_bundle(cache: Path, release: str, backend: str) -> Path:
    flavour = "vulkan" if backend == "vulkan" else "rocm-gfx1151"
    src = cache / f"bundle_{release}_{flavour}"
    if (src / ".done").exists():
        return src
    osname = "windows" if IS_WIN else "linux"
    ext = "zip" if IS_WIN else "tar.gz"
    url = (f"https://github.com/unslothai/llama.cpp/releases/download/{release}/"
           f"app-{release}-{osname}-x64-{flavour}.{ext}")
    arc = cache / f"bundle_{release}_{flavour}.{ext}"
    log(f"fetch {url}")
    for attempt in range(1, 5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers = UA), timeout = 1800) as r, \
                    open(arc, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            break
        except Exception as e:  # noqa: BLE001
            if attempt == 4:
                raise
            log(f"bundle fetch attempt {attempt} failed: {e!r}")
            time.sleep(15 * attempt)
    shutil.rmtree(src, ignore_errors = True)
    src.mkdir(parents = True)
    if ext == "zip":
        with zipfile.ZipFile(arc) as z:
            z.extractall(src)
    else:
        with tarfile.open(arc) as t:
            t.extractall(src, **({"filter": "tar"} if hasattr(tarfile, "tar_filter") else {}))
    arc.unlink()
    (src / ".done").write_text("", encoding = "utf-8")
    return src


def find_exe(b: Path, name: str) -> Path | None:
    hits = sorted(b.rglob(name + (".exe" if IS_WIN else "")), key = lambda p: len(p.parts))
    return hits[0] if hits else None


def env_for(exe: Path, ld_extra: list[str], extra: dict | None = None) -> dict:
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([str(exe.parent), *ld_extra, env.get("PATH", "")])
    if not IS_WIN:
        env["LD_LIBRARY_PATH"] = ":".join([str(exe.parent), *ld_extra, env.get("LD_LIBRARY_PATH", "")])
    env.pop("GGML_SCHED_DEBUG", None)
    if extra:
        env.update(extra)
    return env


def bufs(text: str) -> list[dict]:
    return [{"dev": d, "mib": float(m)}
            for d, m in re.findall(r"load_tensors:\s+(\S+) model buffer size\s*=\s*([\d.]+) MiB", text)]


def sum_bufs(lines: list[dict]) -> dict:
    d: dict[str, float] = {}
    for x in lines:
        d[x["dev"]] = round(d.get(x["dev"], 0.0) + x["mib"], 2)
    return d


def sched_summary(path: Path) -> dict:
    ops: Counter = Counter()
    names: Counter = Counter()
    graphs = 0
    max_split = 0
    split_be: Counter = Counter()
    per_graph: list[int] = []
    cur = 0
    with open(path, encoding = "utf-8", errors = "replace") as f:
        for line in f:
            m = SPLIT_RE.search(line)
            if m:
                if m.group(1) == "0":
                    if graphs:
                        per_graph.append(cur)
                    graphs += 1
                    cur = 0
                max_split = max(max_split, int(m.group(1)) + 1)
                split_be[m.group(2)] += 1
                continue
            if "node #" in line:
                m = NODE_RE.search(line)
                if m and m.group(3).upper().startswith("CPU"):
                    ops[m.group(1).strip()] += 1
                    names[re.sub(r"-\d+$", "-N", m.group(2).strip())] += 1
                    cur += 1
    if graphs:
        per_graph.append(cur)
    return {"graphs": graphs, "max_splits": max_split, "split_backends": dict(split_be),
            "cpu_ops": dict(ops.most_common()), "cpu_names": dict(names.most_common(30)),
            "cpu_nodes_per_graph_max": max(per_graph or [0])}


def grep_lines(path: Path, pats: tuple[str, ...], limit: int = 120) -> list[str]:
    out = []
    with open(path, encoding = "utf-8", errors = "replace") as f:
        for line in f:
            if "node #" in line or "## SPLIT" in line:
                continue
            if any(p in line for p in pats):
                out.append(line.rstrip()[:300])
                if len(out) >= limit:
                    break
    return out


def run_sched(comp: Path, model: Path, dev: str, ld_extra: list[str], logs: Path, tag: str, pf: Path) -> dict:
    sl = logs / f"sched_{tag}.log"
    so = logs / f"sched_{tag}.out"
    t0 = time.time()
    with open(sl, "w", encoding = "utf-8") as lf, open(so, "w", encoding = "utf-8") as of:
        p = subprocess.run([str(comp), "-m", str(model), "-dev", dev, "-ngl", "99", "-c", "4096",
                            "-f", str(pf), "-n", "16", "--temp", "0", "--seed", "1", "-no-cnv", "-v"],
                           stdout = of, stderr = lf, env = env_for(comp, ld_extra, {"GGML_SCHED_DEBUG": "2"}),
                           cwd = str(comp.parent), timeout = 2400)
    txt = sl.read_text(encoding = "utf-8", errors = "replace")
    perf = re.findall(r"(prompt eval time|       eval time) =\s*([\d.]+) ms /\s*(\d+) (?:tokens|runs).*?"
                      r"([\d.]+) tokens per second", txt)
    b = bufs(txt)
    res = {"rc": p.returncode, "wall_s": round(time.time() - t0, 1), "buffers": b, "bufs_mib": sum_bufs(b),
           "perf": perf, "text_sha": hashlib.sha256(so.read_bytes()).hexdigest()[:16],
           **sched_summary(sl),
           "grep": grep_lines(sl, ("load_tensors:", "compute buffer size", "Flash Attention", "flash_attn",
                                   "graph splits", "ggml_vulkan:", "ROCm", "using device", "error", "failed"))}
    if p.returncode != 0:
        (logs / f"sched_{tag}.tail.log").write_text("\n".join(txt.splitlines()[-200:]), encoding = "utf-8")
    sl.unlink()  # tens of MB: the summary above is what the criteria read
    return res


def run_bench(bench: Path, model: Path, dev: str, ld_extra: list[str], logs: Path, tag: str, reps: int) -> dict:
    bj = logs / f"bench_{tag}.json"
    t0 = time.time()
    with open(bj, "w", encoding = "utf-8") as of, open(logs / f"bench_{tag}.log", "w", encoding = "utf-8") as lf:
        p = subprocess.run([str(bench), "-m", str(model), "-dev", dev, "-ngl", "99", "-p", "512", "-n", "128",
                            "-r", str(reps), "-o", "json"], stdout = of, stderr = lf,
                           env = env_for(bench, ld_extra), cwd = str(bench.parent), timeout = 3600)
    res: dict = {"rc": p.returncode, "wall_s": round(time.time() - t0, 1), "rows": []}
    try:
        for r in json.loads(bj.read_text(encoding = "utf-8")):
            s = [float(x) for x in (r.get("samples_ts") or [])]
            med = statistics.median(s) if s else r.get("avg_ts")
            res["rows"].append({"n_prompt": r.get("n_prompt"), "n_gen": r.get("n_gen"), "avg_ts": r.get("avg_ts"),
                                "stddev_ts": r.get("stddev_ts"), "samples_ts": s, "median_ts": med,
                                "rel_spread": round((max(s) - min(s)) / med, 4) if s and med else None,
                                "flash_attn": r.get("flash_attn"), "n_gpu_layers": r.get("n_gpu_layers"),
                                "build_commit": r.get("build_commit"), "build_number": r.get("build_number")})
    except Exception as e:  # noqa: BLE001
        res["error"] = repr(e)
    return res


def run_tbo(tbo: Path, dev: str, ld_extra: list[str], logs: Path) -> dict:
    lp = logs / "tbo_mul_mat_id.log"
    t0 = time.time()
    with open(lp, "w", encoding = "utf-8") as lf:
        p = subprocess.run([str(tbo), "test", "-o", "MUL_MAT_ID", "-b", dev], stdout = lf, stderr = subprocess.STDOUT,
                           env = env_for(tbo, ld_extra), cwd = str(tbo.parent), timeout = 2700)
    return {"rc": p.returncode, "wall_s": round(time.time() - t0, 1),
            **tbo_counts(lp.read_text(encoding = "utf-8", errors = "replace"))}


def tbo_counts(txt: str) -> dict:
    txt = re.sub(r"\x1b\[[0-9;]*m", "", txt)
    lines = [l for l in txt.splitlines() if "MUL_MAT_ID(" in l]

    def count(sel):
        c = Counter()
        for l in sel:
            tail = l.rsplit("):", 1)[-1]
            if re.search(r"\bOK\b", tail):
                c["ok"] += 1
            elif "FAIL" in tail:
                c["fail"] += 1
            elif "not supported" in tail:
                c["unsupported"] += 1
        return dict(c)

    # every case prints scale_gran=; 0 = no weight scale, anything else = a scaled (ggml-org #28898) case
    scaled = [l for l in lines if re.search(r"scale_gran=([1-9]\d*)", l)]
    return {"all": count(lines), "scaled": count(scaled), "with_scale_gran_param": sum("scale_gran=" in l for l in lines),
            "fail_lines": [l.strip()[:300] for l in lines if "FAIL" in l][:40],
            "summary": [l.strip() for l in txt.splitlines() if "tests passed" in l or "Backend" in l][-6:]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--cache", default = "")
    ap.add_argument("--reps", type = int, default = 3)
    args = ap.parse_args()
    out = Path(args.out)
    cfg = json.loads((Path(args.checkout) / "release.json").read_text(encoding = "utf-8"))
    backend = cfg["backend"]
    dev = "Vulkan0" if backend == "vulkan" else "ROCm0"
    ld_extra = [str(x) for x in (cfg.get("ld_extra") or [])]
    root = Path(os.environ.get("AMD_CI_WORK") or os.environ.get("RUNNER_TEMP") or ".")
    cache = Path(args.cache) if args.cache else root / "cache"
    cache.mkdir(parents = True, exist_ok = True)
    logs = out.parent / f"logs_{args.state}"
    logs.mkdir(parents = True, exist_ok = True)
    models = list(cfg.get("models") or FILES)
    planned = [f"sched:{m}" for m in models] + [f"bench:{m}" for m in models]
    obs: dict = {"state": args.state, "arm": cfg.get("arm"), "backend": backend, "dev": dev,
                 "release": cfg.get("release") or "", "src": cfg.get("src") or "", "expect": cfg.get("expect"),
                 "host": os.environ.get("COMPUTERNAME") or (os.uname().nodename if hasattr(os, "uname") else ""),
                 "reps": args.reps, "probes_planned": planned, "probes_done": [], "notes": [], "models": {},
                 "per_model": {}}

    def save():
        out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")

    save()
    try:
        if cfg.get("missing"):
            raise RuntimeError(f"state has no binaries: {cfg['missing']}")
        if cfg.get("release"):
            b = release_bundle(cache, cfg["release"], backend)
        else:
            b = Path(cfg["bin_dir"])
            if not b.is_dir():
                raise RuntimeError(f"bin_dir {b} missing")
        comp, bench, tbo = find_exe(b, "llama-completion"), find_exe(b, "llama-bench"), find_exe(b, "test-backend-ops")
        if comp is None or bench is None:
            raise RuntimeError(f"no llama-completion / llama-bench in {b}")
        lib = sorted(b.rglob(("ggml-vulkan.dll" if IS_WIN else "libggml-vulkan.so") if backend == "vulkan"
                             else ("ggml-hip.dll" if IS_WIN else "libggml-hip.so*")), key = lambda p: len(p.parts))
        obs["backend_lib"] = {"name": lib[0].name, "sha": sha256(lib[0])[:16]} if lib else None
        if tbo is not None:
            obs["probes_planned"].append("tbo")
        obs["devices"], obs["device_init"] = [], []
        for attempt in (1, 2):
            try:
                p = subprocess.run([str(comp), "--list-devices"], capture_output = True, text = True, errors = "replace",
                                   env = env_for(comp, ld_extra), cwd = str(comp.parent), timeout = 300)
                txt = p.stdout + p.stderr
                obs["devices"] = [l.strip() for l in txt.splitlines() if re.match(r"\s*(Vulkan|ROCm)\d+:", l)]
                obs["device_init"] = [l.strip()[:300] for l in txt.splitlines()
                                      if l.startswith("ggml_vulkan:") or "ggml_cuda_init" in l or "Device 0:" in l][:8]
                break
            except subprocess.TimeoutExpired:
                obs["notes"].append(f"--list-devices timed out (attempt {attempt}); devices read from the sched log")
        p = subprocess.run([str(comp), "--version"], capture_output = True, text = True, errors = "replace",
                           env = env_for(comp, ld_extra), cwd = str(comp.parent), timeout = 60)
        obs["version"] = " ".join(l for l in (p.stdout + p.stderr).splitlines() if "version" in l)[:200]
        save()
        pf = cache / "prompt_p512.txt"
        if not pf.is_file():
            pf.write_text((PROMPT + " ") * 20, encoding = "utf-8")
        for key in models:
            m = fetch_model(key, cache)
            obs["models"][key] = {k: m[k] for k in ("repo", "path", "rev", "ok", "download_s")}
            pm = obs["per_model"].setdefault(key, {})
            pm["sched"] = run_sched(comp, Path(m["local"]), dev, ld_extra, logs, key, pf)
            if not obs["devices"]:
                # "using device Vulkan0 (AMD Radeon ...) (...)" from the model load, when --list-devices hung
                for l in pm["sched"].get("grep") or []:
                    mm = re.search(r"using device ((?:Vulkan|ROCm)\d+) \((.+?)\)", l)
                    if mm:
                        obs["devices"] = [f"{mm.group(1)}: {mm.group(2)}"]
                        break
            if pm["sched"]["rc"] == 0 and pm["sched"]["bufs_mib"]:
                obs["probes_done"].append(f"sched:{key}")
            save()
            pm["bench"] = run_bench(bench, Path(m["local"]), dev, ld_extra, logs, key, args.reps)
            if pm["bench"]["rc"] == 0 and pm["bench"]["rows"]:
                obs["probes_done"].append(f"bench:{key}")
            save()
        if tbo is not None:
            obs["tbo"] = run_tbo(tbo, dev, ld_extra, logs)
            if obs["tbo"]["all"].get("ok"):
                obs["probes_done"].append("tbo")
            save()
    except Exception as e:  # noqa: BLE001
        obs["notes"].append(f"{type(e).__name__}: {e}")
        save()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
