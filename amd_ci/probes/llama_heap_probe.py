#!/usr/bin/env python3
"""Probe: llama.cpp prebuilt crash / numerics checks for unslothai/unsloth#20432 and #20480.

The checkout is a state from lib/release_states.py: a directory with release.json naming an
unslothai/llama.cpp release tag. The probe fetches that release's ROCm asset and runs:

  ppl        llama-perplexity, Qwen3.5-4B Q4_K_M, -c 512 --chunks 4 -b 512 at several -ub
             (few-row MMQ / WMMA, ggml-org #32224, engages for 3..16 src1 columns on gfx1151)
  reporter   #20432 reporter's exact llama-server argv (Swift-1.5 Qwen3.8-27B IQ3_S-mtp, 128k ctx,
             mlock, FA on then FA off): load, warmup, 2 chat requests
  mtp_swift  the same GGUF with its embedded NextN head as MTP drafter (--spec-type draft-mtp,
             n_max 2 = Studio's GPU default), N launches x M chat requests
  mtp_q38    #20432 commenter: Qwen3.8-27B UD-IQ4_XS + MTP/mtp-Qwen3.8-27B-Q4_0.gguf sidecar
  inkling    #20480: Inkling-2-Mini UD-IQ1_S + mmproj-BF16, --jinja reasoning_effort high,
             4 requests x 600 tokens, then again with --reasoning-budget 0

Per launch it records readiness, every request, the exit code (hex on Windows; exits the probe
caused by terminating the server are marked killed_by_probe) and the last 50 log lines.

Observes only; criteria/heap_crash_regression.py judges. Stdlib only, Windows and Linux.
Writes JSON to --out after every launch, never to stdout.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

HF = "https://huggingface.co"
UA = {"User-Agent": "amd-ci-probe"}

FILES = {
    "q35_4b": ("unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf"),
    "swift": ("ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF", "Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"),
    "q38": ("unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B-UD-IQ4_XS.gguf"),
    "q38_mtp": ("unsloth/Qwen3.8-27B-GGUF", "MTP/mtp-Qwen3.8-27B-Q4_0.gguf"),
    "ink": ("unsloth/Inkling-2-Mini-GGUF", "Inkling-2-Mini-UD-IQ1_S.gguf"),
    "ink_mmproj": ("unsloth/Inkling-2-Mini-GGUF", "mmproj-BF16.gguf"),
}
NEEDS = {"ppl": ["q35_4b"], "reporter": ["swift"], "mtp_swift": ["swift"], "mtp_q38": ["q38", "q38_mtp"],
         "inkling": ["ink", "ink_mmproj"]}

LONG = ("You are reviewing a pull request for a Python web service. The service exposes /orders (GET, POST) and "
        "/orders/<id> (GET, PATCH, DELETE). Orders have fields id, customer_id, items (list of sku, qty, unit_price), "
        "status (pending, paid, shipped, cancelled), created_at and updated_at. The PR adds optimistic locking with an "
        "integer version column, moves price calculation into a domain service, replaces raw SQL with SQLAlchemy 2.0 "
        "ORM queries, adds pagination with opaque cursors to GET /orders, and introduces a background job that cancels "
        "pending orders older than 24 hours. The migration file drops and recreates the orders table instead of "
        "altering it, the cursor is a base64 of the raw created_at timestamp, the background job runs in the web "
        "worker process via a thread started at import time, and the domain service rounds each line total to cents "
        "before summing. ")
PROMPTS = [
    "Write a Python function that merges overlapping intervals and explain its complexity.",
    LONG * 4 + "\nList the three most serious problems in this PR and propose concrete fixes with code.",
    "Prove that the square root of 2 is irrational, then explain the proof to a 10 year old.",
    "Implement an LRU cache in C++ with O(1) get and put, with a short usage example.",
]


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


def fetch_model(key: str, cache: Path, workers: int) -> dict:
    """Download one GGUF at the repo's current main commit (pinned once, recorded), verify sha256."""
    rec_f = cache / f"{key}.json"
    if rec_f.is_file():
        rec = json.loads(rec_f.read_text(encoding = "utf-8"))
        if Path(rec["local"]).is_file():
            return rec
    repo, path = FILES[key]
    rev = get_json(f"{HF}/api/models/{repo}/revision/main")["sha"]
    folder = path.rsplit("/", 1)[0] if "/" in path else ""
    tree = get_json(f"{HF}/api/models/{repo}/tree/{rev}/{folder}")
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


def bundle(cache: Path, osname: str, release: str, backend: str) -> Path:
    ext = "zip" if osname == "windows" else "tar.gz"
    out = cache / f"bundle_{release}_{backend}"
    if (out / ".done").exists():
        return out
    url = (f"https://github.com/unslothai/llama.cpp/releases/download/{release}/"
           f"app-{release}-{osname}-x64-{backend}.{ext}")
    arc = cache / f"bundle_{release}_{backend}.{ext}"
    log(f"fetch {url}")
    with urllib.request.urlopen(urllib.request.Request(url, headers = UA), timeout = 1800) as r, \
            open(arc, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    shutil.rmtree(out, ignore_errors = True)
    out.mkdir(parents = True)
    if ext == "zip":
        with zipfile.ZipFile(arc) as z:
            z.extractall(out)
    else:
        with tarfile.open(arc) as t:
            t.extractall(out, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    arc.unlink()
    (out / ".done").write_text("", encoding = "utf-8")
    return out


def find_exe(b: Path, name: str) -> Path:
    name = name + (".exe" if os.name == "nt" else "")
    hits = sorted(b.rglob(name), key = lambda p: len(p.parts))
    if not hits:
        raise SystemExit(f"no {name} in {b}")
    return hits[0]


def bundle_env(exe: Path) -> dict:
    env = dict(os.environ)
    if os.name != "nt":
        env["LD_LIBRARY_PATH"] = f"{exe.parent}:{env.get('LD_LIBRARY_PATH', '')}"
    else:
        env["PATH"] = f"{exe.parent};{env.get('PATH', '')}"
    return env


def run_small(exe: Path, argv: list[str], timeout: int = 180) -> tuple[int | None, str]:
    try:
        p = subprocess.run([str(exe), *argv], capture_output = True, text = True, errors = "replace",
                           env = bundle_env(exe), cwd = str(exe.parent), timeout = timeout)
        return p.returncode, p.stdout + p.stderr
    except Exception as e:  # noqa: BLE001
        return None, repr(e)


def hexrc(rc) -> str | None:
    if rc is None:
        return None
    return f"0x{rc & 0xFFFFFFFF:08X}" if os.name == "nt" else str(rc)


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def post(port: int, body: dict, timeout: int):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data = json.dumps(body).encode("utf-8"),
                                 headers = {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout = timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def gpu_bufs(text: str) -> dict:
    bufs: dict[str, float] = {}
    for dev, mib in re.findall(r"load_tensors:\s+(\S+) model buffer size\s*=\s*([\d.]+) MiB", text):
        bufs[dev] = round(bufs.get(dev, 0.0) + float(mib), 2)
    return bufs


def launch(exe: Path, model_args: list[str], server_args: list[str], reqs: list[dict], logp: Path,
           pidfile: Path, args) -> dict:
    port = free_port()
    cmd = [str(exe), *model_args, "--host", "127.0.0.1", "--port", str(port), *server_args]
    res: dict = {"cmd": cmd[1:], "ready": False, "requests": [], "crashed": False, "phase": "load"}
    t0 = time.time()
    with open(logp, "w", encoding = "utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout = lf, stderr = subprocess.STDOUT, env = bundle_env(exe),
                                cwd = str(exe.parent))
        pidfile.write_text(str(proc.pid), encoding = "utf-8")
        killed = False
        try:
            while time.time() - t0 < args.load_timeout:
                if proc.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout = 5) as r:
                        if r.status == 200:
                            res["ready"] = True
                            break
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(2)
            res["load_s"] = round(time.time() - t0, 1)
            log(f"  server ready={res['ready']} after {res['load_s']} s")
            for i, body in enumerate(reqs if res["ready"] else []):
                res["phase"] = f"request {i}"
                rec: dict = {"i": i}
                t1 = time.time()
                try:
                    r = post(port, body, args.request_timeout)
                    tm = r.get("timings", {})
                    msg = r["choices"][0]["message"]
                    rec.update(predicted_n = tm.get("predicted_n"), prompt_n = tm.get("prompt_n"),
                               tok_s = tm.get("predicted_per_second"), draft_n = tm.get("draft_n"),
                               draft_n_accepted = tm.get("draft_n_accepted"),
                               finish = r["choices"][0].get("finish_reason"),
                               reasoning_chars = len(msg.get("reasoning_content") or ""),
                               content_chars = len(msg.get("content") or ""))
                except Exception as e:  # noqa: BLE001
                    rec["error"] = repr(e)[:300]
                rec["wall"] = round(time.time() - t1, 2)
                res["requests"].append(rec)
                log(f"  req {i}: {rec}")
                if "error" in rec:
                    time.sleep(3)
                    if proc.poll() is not None:
                        break
            if res["ready"] and proc.poll() is None:
                res["phase"] = "done"
        finally:
            if proc.poll() is None:
                killed = True
                proc.terminate()
                try:
                    proc.wait(timeout = 30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            pidfile.unlink(missing_ok = True)
    rc = proc.returncode
    res["exit_code"] = rc
    res["exit_hex"] = hexrc(rc)
    res["killed_by_probe"] = killed
    res["crashed"] = not killed
    text = logp.read_text(encoding = "utf-8", errors = "replace")
    lines = text.splitlines()
    res["tail50"] = lines[-50:]
    res["warmup_seen"] = "warming up the model" in text
    res["gpu_bufs_mib"] = gpu_bufs(text)
    res["reasoning_log"] = [ln[-200:] for ln in lines if "common_reaso" in ln or "reasoning-budget" in ln][-40:]
    res["errors"] = [ln[-300:] for ln in lines if re.search(r"error|abort|assert|exception", ln, re.I)][-15:]
    log(f"  exit {res['exit_hex']} killed_by_probe={killed} phase={res['phase']}")
    return res


def chat(prompt: str, max_tokens: int, seed: int) -> dict:
    return {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "seed": seed,
            "temperature": 0.6, "top_p": 0.95, "top_k": 20, "cache_prompt": True}


def host_facts(work: Path) -> dict:
    facts: dict = {"platform": platform.platform(), "machine": platform.node(),
                   "disk_free_gb": round(shutil.disk_usage(work).free / 1e9, 1)}
    if os.name == "nt":
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                        ("avail", ctypes.c_ulonglong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                        ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]
        m = MS()
        m.l = ctypes.sizeof(MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            facts["mem_total_gb"] = round(m.total / 1e9, 1)
    return facts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--backend", default = "rocm-gfx1151")
    ap.add_argument("--probes", default = "ppl,reporter,mtp_swift,mtp_q38,inkling")
    ap.add_argument("--round-probes", default = "mtp_swift,mtp_q38", help = "probes run by *_rN states")
    ap.add_argument("--ubs", default = "3,4,5,8,16,512")
    ap.add_argument("--launches", type = int, default = 2)
    ap.add_argument("--requests", type = int, default = 3)
    ap.add_argument("--max-tokens", type = int, default = 300)
    ap.add_argument("--workers", type = int, default = 16)
    ap.add_argument("--load-timeout", type = int, default = 900)
    ap.add_argument("--request-timeout", type = int, default = 900)
    ap.add_argument("--data", type = Path, default = Path(__file__).resolve().parent.parent / "data" / "ppl.txt")
    args = ap.parse_args()

    rel = json.loads((args.checkout / "release.json").read_text(encoding = "utf-8"))
    release = rel["release"]
    osname = "windows" if os.name == "nt" else "linux"
    root = Path(os.environ.get("AMD_CI_WORK") or args.out.parent.parent)
    work = root / "heap_work"
    cache = root / "heap_cache"
    pids = root / "pids"
    logs = args.out.parent / "logs"
    for d in (work, cache, pids, logs):
        d.mkdir(parents = True, exist_ok = True)
    is_round = re.search(r"_r\d+$", args.state) is not None
    todo = [p for p in (args.round_probes if is_round else args.probes).split(",") if p]
    obs: dict = {"state": args.state, "arm": rel["arm"], "round": rel["round"], "release": release, "os": osname,
                 "probes_planned": todo, "probes_done": [], "files": {}, "notes": [], "results": {}}

    def dump() -> None:
        args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")

    obs["host"] = host_facts(work)
    dump()
    try:
        b = bundle(cache, osname, release, args.backend)
        srv = find_exe(b, "llama-server")
        ppl = find_exe(b, "llama-perplexity")
    except BaseException as e:  # noqa: BLE001
        obs["notes"].append(f"bundle: {e!r}"[:400])
        dump()
        return 0
    obs["version"] = " | ".join(x for x in run_small(srv, ["--version"])[1].splitlines() if x.strip())[-300:]
    rc, txt = run_small(srv, ["--list-devices"])
    obs["devices"] = re.findall(r"^\s*((?:ROCm|HIP|Vulkan)\d+:.*)$", txt, re.M)
    dump()
    if not obs["devices"]:
        obs["notes"].append("no ROCm device listed: " + txt[-800:])
        dump()
        return 0

    for probe in todo:
        try:
            for k in NEEDS[probe]:
                obs["files"][k] = fetch_model(k, cache, args.workers)
                if not obs["files"][k]["ok"]:
                    raise RuntimeError(f"sha256 mismatch on {k}")
            f = {k: obs["files"][k]["local"] for k in NEEDS[probe]}
            out: dict = {}
            obs["results"][probe] = out
            tag = f"{args.state}_{probe}"
            if probe == "ppl":
                for ub in [int(x) for x in args.ubs.split(",")]:
                    lp = logs / f"{tag}_ub{ub}.log"
                    argv = ["-m", f["q35_4b"], "-f", str(args.data), "-ngl", "99", "-c", "512", "--chunks", "4",
                            "-b", "512", "-ub", str(ub)]
                    t0 = time.time()
                    rc, text = run_small(ppl, argv, timeout = 1200)
                    lp.write_text(text, encoding = "utf-8")
                    m = re.search(r"Final estimate: PPL = ([\d.]+)", text)
                    chunks = re.findall(r"\[(\d+)\]([\d.]+)", text)
                    out[f"ub{ub}"] = {"rc": rc, "rc_hex": hexrc(rc), "ppl": float(m.group(1)) if m else None,
                                      "chunks": [float(v) for _, v in chunks][:8], "wall": round(time.time() - t0, 1),
                                      "gpu_bufs_mib": gpu_bufs(text), "tail": text.splitlines()[-12:]}
                    log(f"ppl ub={ub}: {out[f'ub{ub}']['ppl']} rc={hexrc(rc)}")
                    dump()
            elif probe == "reporter":
                slots = work / "slots"
                slots.mkdir(exist_ok = True)
                base_args = ["--parallel", "1", "--no-context-shift", "-c", "128000", "--batch-size", "2048",
                             "--ubatch-size", "256", "--video-fps", "1", "--video-timestamp-interval", "2000",
                             "--alias", "ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF", "--gpu-layers", "66",
                             "--fit", "off", "--metrics", "--slot-save-path", str(slots), "--jinja",
                             "--verbosity", "4", "--cache-type-k", "q8_0"]
                tail_args = ["--reasoning", "on", "--chat-template-kwargs", '{"preserve_thinking": true}',
                             "--reasoning-budget", "1200", "--ctx-checkpoints", "10", "--load-mode", "mlock"]
                for name, fa, ctv in (("fa_on", "on", "q8_0"), ("fa_off", "off", "f16")):
                    log(f"{tag} {name}")
                    reqs = [chat(PROMPTS[i % len(PROMPTS)], args.max_tokens, 100 + i) for i in range(2)]
                    out[name] = launch(srv, ["-m", f["swift"]],
                                       ["--flash-attn", fa, *base_args, "--cache-type-v", ctv, *tail_args],
                                       reqs, logs / f"{tag}_{name}.log", pids / f"{tag}.pid", args)
                    dump()
            elif probe in ("mtp_swift", "mtp_q38"):
                studio = ["--parallel", "1", "--flash-attn", "on", "--no-context-shift", "-c", "16384",
                          "--batch-size", "2048", "--ubatch-size", "256", "--gpu-layers", "999", "--fit", "off",
                          "--metrics", "--jinja", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
                          "--reasoning", "on", "--chat-template-kwargs", '{"preserve_thinking": true}',
                          "--reasoning-budget", "1200", "--ctx-checkpoints", "10",
                          "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
                margs = ["-m", f["swift"]] if probe == "mtp_swift" else ["-m", f["q38"], "-md", f["q38_mtp"]]
                for li in range(args.launches):
                    log(f"{tag} launch {li}")
                    reqs = [chat(PROMPTS[(li + i) % len(PROMPTS)], args.max_tokens, 1000 * li + i)
                            for i in range(args.requests)]
                    out[f"launch{li}"] = launch(srv, margs, studio, reqs, logs / f"{tag}_l{li}.log",
                                                pids / f"{tag}.pid", args)
                    dump()
            elif probe == "inkling":
                ink = ["-ngl", "99", "-fa", "on", "-c", "32768", "--parallel", "1", "--jinja",
                       "--chat-template-kwargs", '{"reasoning_effort": "high"}', "--mmproj", f["ink_mmproj"]]
                for name, extra in (("default", []), ("budget0", ["--reasoning-budget", "0"])):
                    log(f"{tag} {name}")
                    reqs = [chat(PROMPTS[i % len(PROMPTS)], 600, 7 + i) for i in range(4)]
                    out[name] = launch(srv, ["-m", f["ink"]], ink + extra, reqs, logs / f"{tag}_{name}.log",
                                       pids / f"{tag}.pid", args)
                    dump()
            obs["probes_done"].append(probe)
        except BaseException as e:  # noqa: BLE001
            obs["notes"].append(f"{probe}: {e!r}"[:400])
        dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
