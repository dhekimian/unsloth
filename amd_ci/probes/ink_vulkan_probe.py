#!/usr/bin/env python3
"""Probe: Inkling-2-Mini on the unslothai/llama.cpp Windows Vulkan prebuilts (Strix Halo user report).

The checkout is a state directory holding release.json: {"release": <bNNNNN-mix-sha7>, "vk_dll": <path or "">}.
The probe fetches that release's windows-x64-vulkan zip and, when vk_dll is set, replaces its ggml-vulkan.dll
(built in the same workflow run from the release's pinned ggml sources, with or without ggml-org #29791).

Per state, Vulkan0 only:
  sched     llama-completion -ngl 99, ~560-token prompt, GGML_SCHED_DEBUG=2: device model buffers, graph splits,
            every node the scheduler put on the CPU (counted by op), greedy text of 32 tokens
  bench     llama-bench -ngl 99: pp512, pp8192, tg128
  server    llama-server plain and with the DSpark drafter (-md, -ngld 99, --spec-type draft-dspark): 2 requests
            x 256 tokens each; timings, draft acceptance, server process CPU seconds per request, buffers
  dsched    the DSpark server once more with GGML_SCHED_DEBUG=2 (64 tokens): CPU nodes of all graphs

Observes only; criteria/ink_vulkan_cpu_fallback.py judges. Stdlib only. JSON to --out, never stdout.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

HF = "https://huggingface.co"
UA = {"User-Agent": "amd-ci-probe"}
FILES = {
    "ink": ("unsloth/Inkling-2-Mini-GGUF", "Inkling-2-Mini-UD-Q4_K_XL.gguf"),
    "dspark": ("unsloth/Inkling-2-Mini-GGUF", "dspark-Inkling-2-Mini-Q8_0.gguf"),
}
PROMPT = ("Write a short Python function that computes the Fibonacci numbers iteratively, then explain how it "
          "works, its time and memory complexity, and how it compares to the recursive version.")
NODE_RE = re.compile(r"node #\s*\d+ \(\s*([^)]+?)\):\s*(.{20}) \(\s*[^)]*\) \[\s*([^\s\]]+)\s")
SPLIT_RE = re.compile(r"## SPLIT #(\d+): (\S+) # (\d+) inputs")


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
    rec_f = cache / f"{key}.json"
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


def bundle(cache: Path, release: str, vk_dll: str, state: str) -> Path:
    src = cache / f"bundle_{release}_vulkan"
    if not (src / ".done").exists():
        osname = "windows" if os.name == "nt" else "linux"
        ext = "zip" if os.name == "nt" else "tar.gz"
        url = (f"https://github.com/unslothai/llama.cpp/releases/download/{release}/"
               f"app-{release}-{osname}-x64-vulkan.{ext}")
        arc = cache / f"bundle_{release}_vulkan.{ext}"
        log(f"fetch {url}")
        with urllib.request.urlopen(urllib.request.Request(url, headers = UA), timeout = 1800) as r, \
                open(arc, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        shutil.rmtree(src, ignore_errors = True)
        src.mkdir(parents = True)
        if ext == "zip":
            with zipfile.ZipFile(arc) as z:
                z.extractall(src)
        else:
            import tarfile
            with tarfile.open(arc) as t:
                t.extractall(src, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
        arc.unlink()
        (src / ".done").write_text("", encoding = "utf-8")
    if not vk_dll:
        return src
    out = cache / f"bundle_{state}"
    shutil.rmtree(out, ignore_errors = True)
    shutil.copytree(src, out)
    hits = sorted(out.rglob("ggml-vulkan.dll" if os.name == "nt" else "libggml-vulkan.so"), key = lambda p: len(p.parts))
    if not hits:
        raise SystemExit(f"no ggml-vulkan.dll in {out}")
    shutil.copyfile(vk_dll, hits[0])
    return out


def find_exe(b: Path, name: str) -> Path:
    hits = sorted(b.rglob(name + (".exe" if os.name == "nt" else "")), key = lambda p: len(p.parts))
    if not hits:
        raise SystemExit(f"no {name} in {b}")
    return hits[0]


def env_for(exe: Path, extra: dict | None = None) -> dict:
    env = dict(os.environ)
    env["PATH"] = f"{exe.parent}{os.pathsep}{env.get('PATH', '')}"
    if os.name != "nt":
        env["LD_LIBRARY_PATH"] = f"{exe.parent}:{env.get('LD_LIBRARY_PATH', '')}"
    env.pop("GGML_SCHED_DEBUG", None)
    if extra:
        env.update(extra)
    return env


def bufs(text: str, marker: str = "load_tensors:") -> list[dict]:
    """Every load_tensors buffer line, in order (target first, then drafter)."""
    out = []
    for dev, mib in re.findall(r"load_tensors:\s+(\S+) model buffer size\s*=\s*([\d.]+) MiB", text):
        out.append({"dev": dev, "mib": float(mib)})
    return out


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
    cpu_nodes_per_graph: list[int] = []
    cur = 0
    with open(path, encoding = "utf-8", errors = "replace") as f:
        for line in f:
            m = SPLIT_RE.search(line)
            if m:
                if m.group(1) == "0":
                    if graphs:
                        cpu_nodes_per_graph.append(cur)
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
        cpu_nodes_per_graph.append(cur)
    return {"graphs": graphs, "max_splits": max_split, "split_backends": dict(split_be),
            "cpu_ops": dict(ops.most_common()), "cpu_names": dict(names.most_common(30)),
            "cpu_nodes_per_graph_max": max(cpu_nodes_per_graph or [0])}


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


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def cpu_seconds(pid: int) -> float | None:
    if os.name == "nt":
        try:
            p = subprocess.run(["powershell", "-NoProfile", "-Command",
                                f"(Get-Process -Id {pid}).TotalProcessorTime.TotalSeconds"],
                               capture_output = True, text = True, timeout = 30)
            return float(p.stdout.strip().replace(",", "."))
        except Exception:  # noqa: BLE001
            return None
    try:
        with open(f"/proc/{pid}/stat", encoding = "utf-8") as f:
            parts = f.read().split(")")[-1].split()
        return (int(parts[11]) + int(parts[12])) / os.sysconf("SC_CLK_TCK")
    except Exception:  # noqa: BLE001
        return None


def server_run(exe: Path, argv: list[str], logp: Path, pidfile: Path, n_req: int, n_predict: int,
               extra_env: dict | None = None, load_timeout: int = 900) -> dict:
    port = free_port()
    cmd = [str(exe), *argv, "--host", "127.0.0.1", "--port", str(port)]
    res: dict = {"cmd": cmd[1:], "ready": False, "requests": []}
    t0 = time.time()
    with open(logp, "w", encoding = "utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout = lf, stderr = subprocess.STDOUT, env = env_for(exe, extra_env),
                                cwd = str(exe.parent))
        pidfile.write_text(str(proc.pid), encoding = "utf-8")
        try:
            while time.time() - t0 < load_timeout and proc.poll() is None:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout = 5) as r:
                        if r.status == 200:
                            res["ready"] = True
                            break
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(2)
            res["load_s"] = round(time.time() - t0, 1)
            for i in range(n_req if res["ready"] else 0):
                body = {"prompt": PROMPT, "n_predict": n_predict, "temperature": 0, "seed": 1, "cache_prompt": False}
                c0 = cpu_seconds(proc.pid)
                w0 = time.time()
                try:
                    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion",
                                                 data = json.dumps(body).encode("utf-8"),
                                                 headers = {"Content-Type": "application/json"})
                    with urllib.request.urlopen(req, timeout = 1800) as r:
                        d = json.loads(r.read().decode("utf-8"))
                    t = d.get("timings") or {}
                    w = time.time() - w0
                    c1 = cpu_seconds(proc.pid)
                    res["requests"].append({
                        "wall_s": round(w, 2),
                        "cpu_s": round(c1 - c0, 2) if c0 is not None and c1 is not None else None,
                        "cpu_util_cores": round((c1 - c0) / w, 2) if c0 is not None and c1 is not None and w else None,
                        "prompt_tps": t.get("prompt_per_second"), "gen_tps": t.get("predicted_per_second"),
                        "n_gen": t.get("predicted_n"), "draft_n": t.get("draft_n"),
                        "draft_n_accepted": t.get("draft_n_accepted"),
                        "text_sha": hashlib.sha256((d.get("content") or "").encode("utf-8")).hexdigest()[:16],
                        "text_head": (d.get("content") or "")[:160]})
                except Exception as e:  # noqa: BLE001
                    res["requests"].append({"error": repr(e)})
        finally:
            if proc.poll() is None:
                proc.kill()
            try:
                proc.wait(timeout = 60)
            except Exception:  # noqa: BLE001
                pass
            res["exit_code"] = proc.returncode
    text = logp.read_text(encoding = "utf-8", errors = "replace")
    res["buffers"] = bufs(text)
    res["log_grep"] = [l for l in text.splitlines() if any(k in l for k in (
        "load_tensors:", "compute buffer size", "draft acceptance", "speculative", "dspark", "DSpark",
        "n_gpu_layers", "offload", "error", "failed", "graph splits"))
        and "node #" not in l and "## SPLIT" not in l][:80]
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--cache", default = "")
    args = ap.parse_args()
    out = Path(args.out)
    cfg = json.loads((Path(args.checkout) / "release.json").read_text(encoding = "utf-8"))
    root = Path(os.environ.get("AMD_CI_WORK") or os.environ.get("RUNNER_TEMP") or ".")
    cache = Path(args.cache) if args.cache else root / "cache"
    cache.mkdir(parents = True, exist_ok = True)
    logs = out.parent / f"logs_{args.state}"
    logs.mkdir(parents = True, exist_ok = True)
    pids = root / "pids"
    pids.mkdir(parents = True, exist_ok = True)
    obs: dict = {"state": args.state, "release": cfg["release"], "vk_dll": cfg.get("vk_dll") or "",
                 "arm": cfg.get("arm"), "host": os.environ.get("COMPUTERNAME") or os.uname().nodename,
                 "probes_planned": ["sched", "bench", "server_plain", "server_dspark", "dsched"],
                 "probes_done": [], "notes": []}

    def save():
        out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")

    save()
    try:
        m = fetch_model("ink", cache)
        d = fetch_model("dspark", cache)
        obs["models"] = {"ink": {k: m[k] for k in ("path", "rev", "ok", "download_s")},
                         "dspark": {k: d[k] for k in ("path", "rev", "ok", "download_s")}}
        b = bundle(cache, cfg["release"], cfg.get("vk_dll") or "", args.state)
        dll = sorted(b.rglob("ggml-vulkan.dll" if os.name == "nt" else "libggml-vulkan.so"), key = lambda p: len(p.parts))
        obs["ggml_vulkan_dll_sha"] = sha256(dll[0])[:16] if dll else None
        comp, bench, srv = find_exe(b, "llama-completion"), find_exe(b, "llama-bench"), find_exe(b, "llama-server")
        p = subprocess.run([str(comp), "--list-devices"], capture_output = True, text = True, errors = "replace",
                           env = env_for(comp), cwd = str(comp.parent), timeout = 180)
        obs["devices"] = [l.strip() for l in (p.stdout + p.stderr).splitlines() if re.match(r"\s*Vulkan\d+:", l)]
        p = subprocess.run([str(comp), "--version"], capture_output = True, text = True, errors = "replace",
                           env = env_for(comp), cwd = str(comp.parent), timeout = 60)
        obs["version"] = " ".join(l for l in (p.stdout + p.stderr).splitlines() if "version" in l)[:200]
        save()

        # sched: CPU-scheduled nodes of a ~560-token prefill and 32 decode steps
        pf = cache / "prompt_p512.txt"
        if not pf.is_file():
            pf.write_text((PROMPT + " ") * 20, encoding = "utf-8")
        sl = logs / "sched_completion.log"
        t0 = time.time()
        with open(sl, "w", encoding = "utf-8") as lf, open(logs / "sched_completion.out", "w", encoding = "utf-8") as of:
            p = subprocess.run([str(comp), "-m", m["local"], "-dev", "Vulkan0", "-ngl", "99", "-c", "4096",
                                "-f", str(pf), "-n", "32", "--temp", "0", "--seed", "1", "-no-cnv", "-v"],
                               stdout = of, stderr = lf, env = env_for(comp, {"GGML_SCHED_DEBUG": "2"}),
                               cwd = str(comp.parent), timeout = 2400)
        txt = sl.read_text(encoding = "utf-8", errors = "replace")
        perf = re.findall(r"(prompt eval time|       eval time) =\s*([\d.]+) ms /\s*(\d+) (?:tokens|runs).*?([\d.]+) tokens per second", txt)
        obs["sched"] = {"rc": p.returncode, "wall_s": round(time.time() - t0, 1), "buffers": bufs(txt),
                        "gpu_bufs_mib": sum_bufs(bufs(txt)), "perf": perf,
                        "text_sha": hashlib.sha256((logs / "sched_completion.out").read_bytes()).hexdigest()[:16],
                        **sched_summary(sl),
                        "grep": grep_lines(sl, ("load_tensors:", "compute buffer size", "Flash Attention",
                                                "graph splits", "error"))}
        sl.unlink()  # 20-80 MB: the summary above is what the criteria read
        obs["probes_done"].append("sched")
        save()

        # bench
        bj = logs / "bench.json"
        t0 = time.time()
        with open(bj, "w", encoding = "utf-8") as of, open(logs / "bench.log", "w", encoding = "utf-8") as lf:
            p = subprocess.run([str(bench), "-m", m["local"], "-dev", "Vulkan0", "-ngl", "99", "-p", "512,8192",
                                "-n", "128", "-r", "2", "-o", "json"], stdout = of, stderr = lf,
                               env = env_for(bench), cwd = str(bench.parent), timeout = 5400)
        try:
            rows = json.loads(bj.read_text(encoding = "utf-8"))
            obs["bench"] = {"rc": p.returncode, "wall_s": round(time.time() - t0, 1),
                            "rows": [{"n_prompt": r.get("n_prompt"), "n_gen": r.get("n_gen"),
                                      "avg_ts": r.get("avg_ts"), "stddev_ts": r.get("stddev_ts")} for r in rows]}
        except Exception as e:  # noqa: BLE001
            obs["bench"] = {"rc": p.returncode, "error": repr(e)}
        if p.returncode == 0:
            obs["probes_done"].append("bench")
        save()

        common = ["-m", m["local"], "-ngl", "99", "-c", "8192", "-np", "1", "-v"]
        spec = ["-md", d["local"], "-ngld", "99", "--spec-type", "draft-dspark"]
        obs["server_plain"] = server_run(srv, common, logs / "server_plain.log", pids / f"{args.state}_p.pid", 2, 256)
        if obs["server_plain"]["ready"]:
            obs["probes_done"].append("server_plain")
        save()
        obs["server_dspark"] = server_run(srv, common + spec, logs / "server_dspark.log",
                                          pids / f"{args.state}_d.pid", 2, 256)
        if obs["server_dspark"]["ready"]:
            obs["probes_done"].append("server_dspark")
        save()
        dl = logs / "server_dspark_sched.log"
        r = server_run(srv, common + spec, dl, pids / f"{args.state}_s.pid", 1, 64,
                       extra_env = {"GGML_SCHED_DEBUG": "2"})
        obs["dsched"] = {"ready": r["ready"], "requests": r["requests"], "buffers": r["buffers"],
                         **sched_summary(dl)}
        dl.unlink()
        if r["ready"]:
            obs["probes_done"].append("dsched")
        save()
    except Exception as e:  # noqa: BLE001
        obs["notes"].append(f"{type(e).__name__}: {e}")
        save()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
