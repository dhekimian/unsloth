#!/usr/bin/env python3
"""Reproduction driver for unslothai/unsloth#20480 (llama-server exit during generation, Windows ROCm).

Runs a list of scenarios. Each scenario starts a fresh process (the Studio backend, or llama-server directly),
loads the model, runs a chat workload, and records what the llama-server child actually ran with: command line,
selected environment variables, loaded GPU libraries, exit code, tokens generated and the native log tail.

Outcomes, per attempt:
  completed         every core turn finished and the same llama-server process was alive at the end
  native_exit_load  llama-server exited on its own while loading
  native_exit_gen   llama-server exited on its own after generation had started
  setup_failure     the attempt never reached generation for a reason other than a native exit
  request_error     a request failed while llama-server stayed alive

Stdlib only; psutil is used when importable.
"""
import argparse
import json
import os
import random
import re
import secrets
import shutil
import socket
import string
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

try:
    import psutil
except Exception:  # noqa: BLE001
    psutil = None

WIN = os.name == "nt"
T0 = time.time()
WATCH_ENV = ("PAL_DISABLE_SDMA", "AMD_SERIALIZE_COPY", "AMD_SERIALIZE_KERNEL", "HIP_PATH", "ROCM_PATH",
             "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "ROCBLAS_TENSILE_LIBPATH", "HSA_ENABLE_SDMA",
             "GGML_CUDA_ENABLE_UNIFIED_MEMORY", "UNSLOTH_LLAMA_CPP_PATH", "UNSLOTH_LLAMA_CPP_BACKEND")
PAL_VARS = ("PAL_DISABLE_SDMA", "AMD_SERIALIZE_COPY")
MODULE_RE = re.compile(r"(amdhip|hiprt|rocblas|hipblas|rocsolver|rocsparse|amd_comgr|amdocl|ggml|llama|mtmd|vulkan|"
                       r"cudart|cublas|nvcuda|libhsa|libamdhip|libroc)", re.I)
EVIDENCE_RE = re.compile(r"(build: |system_info|ggml_cuda_init|ggml_vulkan|ROCm\d|Vulkan\d|using device|offloaded|"
                         r"offloading|load_backend|llama_context: n_ctx|flash_attn|kv_unified|KV buffer size|"
                         r"compute buffer size|model buffer size|chat template, thinking|n_gen =|eval time =|"
                         r"\[studio\]|error|failed|abort|assert|exception)", re.I)
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0}
STRIP_HOOK_ENV = "REPRO_STRIP_CHILD_ENV"
STRIP_ANCHOR = "        env = child_env_without_native_path_secret()\n"
STRIP_PATCH = (STRIP_ANCHOR +
               "        # test-only hook: drop the named variables from the llama-server child environment\n"
               "        for _repro_name in (os.environ.get('" + STRIP_HOOK_ENV + "') or '').split(','):\n"
               "            if _repro_name.strip():\n"
               "                env.pop(_repro_name.strip(), None)\n")


def log(*a):
    print(f"[repro {time.time() - T0:7.0f}s]", *a, flush=True)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http(method, url, body=None, headers=None, timeout=60):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    h = {"Content-Type": "application/json"} if body is not None else {}
    h.update(headers or {})
    req = urllib.request.Request(url, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace")
            status = r.status
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        status = e.code
    except Exception as e:  # noqa: BLE001
        return 0, {"_error": repr(e)}
    try:
        return status, json.loads(raw)
    except Exception:  # noqa: BLE001
        return status, {"_raw": raw[:2000]}


def stream_chat(url, payload, headers, timeout=600, max_seconds=1500):
    """POST a streaming chat completion; count what arrives. Never raises."""
    out = {"http": 0, "content_chunks": 0, "reasoning_chunks": 0, "content_chars": 0, "reasoning_chars": 0,
           "finish_reason": None, "usage": None, "timings": None, "error": None, "elapsed_s": None,
           "first_token_s": None, "content_head": "", "frames": 0}
    t = time.time()
    h = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    h.update(headers or {})
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=h, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out["http"] = r.status
            for raw in r:
                if time.time() - t > max_seconds:
                    out["error"] = f"gave up after {max_seconds}s"
                    break
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except Exception:  # noqa: BLE001
                    continue
                out["frames"] += 1
                if isinstance(obj, dict) and obj.get("error"):
                    out["error"] = json.dumps(obj["error"])[:600]
                if not isinstance(obj, dict):
                    continue
                if obj.get("usage"):
                    out["usage"] = obj["usage"]
                if obj.get("timings"):
                    out["timings"] = obj["timings"]
                for ch in obj.get("choices") or []:
                    d = ch.get("delta") or {}
                    c = d.get("content")
                    rc = d.get("reasoning_content") or d.get("reasoning")
                    if isinstance(c, str) and c:
                        out["content_chunks"] += 1
                        out["content_chars"] += len(c)
                        if len(out["content_head"]) < 160:
                            out["content_head"] += c
                    if isinstance(rc, str) and rc:
                        out["reasoning_chunks"] += 1
                        out["reasoning_chars"] += len(rc)
                    if (c or rc) and out["first_token_s"] is None:
                        out["first_token_s"] = round(time.time() - t, 2)
                    if ch.get("finish_reason"):
                        out["finish_reason"] = ch["finish_reason"]
    except urllib.error.HTTPError as e:
        out["http"] = e.code
        out["error"] = e.read().decode("utf-8", "replace")[:800]
    except Exception as e:  # noqa: BLE001
        out["error"] = repr(e)[:800]
    out["elapsed_s"] = round(time.time() - t, 2)
    out["content_head"] = out["content_head"][:160].replace("\n", " ")
    return out


def kill_tree(pid):
    if pid is None:
        return
    if psutil is not None:
        try:
            p = psutil.Process(pid)
            kids = p.children(recursive=True)
            for k in kids:
                try:
                    k.kill()
                except Exception:  # noqa: BLE001
                    pass
            p.kill()
            psutil.wait_procs([p, *kids], timeout=20)
            return
        except Exception:  # noqa: BLE001
            pass
    if WIN:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
    else:
        try:
            os.killpg(os.getpgid(pid), 9)
        except Exception:  # noqa: BLE001
            pass


def llama_children(pid):
    if psutil is None:
        return []
    try:
        kids = psutil.Process(pid).children(recursive=True)
    except Exception:  # noqa: BLE001
        return []
    res = []
    for k in kids:
        try:
            if "llama-server" in k.name().lower():
                res.append(k)
        except Exception:  # noqa: BLE001
            pass
    return res


def describe_process(p):
    """Command line, watched environment variables and GPU-related loaded modules of a live process."""
    d = {"pid": None, "cmdline": None, "env": None, "env_error": None, "modules": None, "modules_error": None}
    try:
        d["pid"] = p.pid
        d["cmdline"] = p.cmdline()
    except Exception as e:  # noqa: BLE001
        d["cmdline_error"] = repr(e)
    try:
        env = p.environ()
        d["env"] = {k: env.get(k, "<unset>") for k in WATCH_ENV}
    except Exception as e:  # noqa: BLE001
        d["env_error"] = repr(e)
    mods = None
    try:
        mods = sorted({m.path for m in p.memory_maps(grouped=True) if m.path})
    except Exception as e:  # noqa: BLE001
        d["modules_error"] = repr(e)
        if WIN:
            try:
                r = subprocess.run(["powershell", "-NoProfile", "-Command",
                                    f"(Get-Process -Id {p.pid}).Modules | ForEach-Object {{ $_.FileName }}"],
                                   capture_output=True, text=True, timeout=60)
                mods = sorted({ln.strip() for ln in r.stdout.splitlines() if ln.strip()})
            except Exception as e2:  # noqa: BLE001
                d["modules_error"] += " | " + repr(e2)
    if mods is not None:
        d["modules"] = [m for m in mods if MODULE_RE.search(os.path.basename(m))]
    return d


def gpu_state():
    """A cheap reading of GPU use by anything on the box, to spot a co-tenant."""
    s = {}
    if WIN:
        try:
            r = subprocess.run(["powershell", "-NoProfile", "-Command",
                                "(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage','\\GPU Adapter Memory(*)\\Shared Usage'"
                                " -ErrorAction SilentlyContinue).CounterSamples | ForEach-Object { $_.Path + '=' + [math]::Round($_.CookedValue/1MB) }"],
                               capture_output=True, text=True, timeout=45)
            vals = [ln.strip().split("\\")[-2] + "/" + ln.strip().split("\\")[-1] for ln in r.stdout.splitlines() if "=" in ln]
            s["gpu_adapter_memory_mib"] = [v for v in vals if not v.endswith("=0")][:8]
        except Exception as e:  # noqa: BLE001
            s["error"] = repr(e)
    else:
        for card in sorted(Path("/sys/class/drm").glob("card[0-9]")):
            dev = card / "device"
            row = {}
            for f in ("gpu_busy_percent", "mem_info_vram_used", "mem_info_vram_total", "mem_info_gtt_used", "mem_info_gtt_total"):
                try:
                    v = (dev / f).read_text(encoding="utf-8").strip()
                    row[f] = int(v) if f == "gpu_busy_percent" else round(int(v) / 2**20)
                except Exception:  # noqa: BLE001
                    pass
            if row:
                s[card.name] = row
    if psutil is not None:
        others = []
        for p in psutil.process_iter(["name", "pid"]):
            n = (p.info.get("name") or "").lower()
            if "llama-server" in n or n.startswith("sd-") or "sd.exe" in n:
                others.append(f"{p.info['pid']}:{n}")
        s["llama_or_sd_processes"] = others
    return s


def read_text(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return ""


def log_summary(text):
    lines = text.splitlines()
    ends = [ln.strip() for ln in lines if "[studio] attempt end" in ln]
    n_gen = [int(m.group(1)) for ln in lines for m in [re.search(r"n_gen =\s*(\d+)", ln)] if m and "print_timing" in ln]
    evals = [int(m.group(1)) for ln in lines for m in [re.search(r"eval time =.*?/\s*(\d+) tokens", ln)]
             if m and "prompt eval" not in ln]
    evidence = []
    for ln in lines:
        if re.search(r"(build: |ggml_cuda_init|ggml_vulkan_|found \d+ .*devices|using device|offloaded \d+/\d+|"
                     r"system_info|ROCm0 model buffer|Vulkan0 model buffer|CPU_Mapped model buffer|flash_attn  |"
                     r"llama_context: n_ctx  |n_ctx_seq  |kv_unified  |chat template, thinking)", ln):
            evidence.append(ln.strip()[:260])
    return {"attempt_end": ends, "n_gen_prints": n_gen, "eval_token_counts": evals, "evidence": evidence[:40],
            "lines": len(lines)}


def is_native_code(rc):
    if rc is None:
        return False
    if WIN:
        return rc >= 0xC0000000 or rc < 0 or rc == 3
    return rc < 0 or rc in (132, 133, 134, 135, 136, 139)


def hexcode(rc):
    if rc is None:
        return None
    return f"{rc} (0x{rc & 0xFFFFFFFF:08X})" if WIN else str(rc)


# ---------------------------------------------------------------- workload

P1 = "Hi! Can you explain what a GGUF file is and why quantization matters for running models locally?"
P2 = "Now give me a short Python example that reads the first few bytes of a GGUF file and prints its version."
P3 = "Thanks. Summarize everything above in three bullet points."
TITLE = "Write a title of at most six words for this conversation. Reply with the title only.\n\nUser: " + P1


def run_workload(chat_url, headers, model, studio, max_tokens, alive, turns=3):
    """Turns in one conversation, with a short title request after the first, as the Studio UI issues them."""
    results = []
    msgs = []

    def one(name, messages, extra, core=True, cap=None):
        payload = {"model": model, "messages": messages, "stream": True, "max_tokens": cap or max_tokens,
                   "stream_options": {"include_usage": True}}
        payload.update(SAMPLING)
        payload.update(extra)
        r = stream_chat(chat_url, payload, headers)
        r["turn"] = name
        r["core"] = core
        r["server_alive_after"] = alive()
        u = r.get("usage") or {}
        log(f"    {name}: http {r['http']} finish {r['finish_reason']} completion_tokens {u.get('completion_tokens')} "
            f"content_chunks {r['content_chunks']} reasoning_chunks {r['reasoning_chunks']} {r['elapsed_s']}s "
            f"alive {r['server_alive_after']} err {r['error']}")
        results.append(r)
        return r

    think = {"enable_thinking": True, "reasoning_effort": "high"} if studio else {}
    nothink = {"enable_thinking": False} if studio else {}
    for i, prompt in enumerate([P1, P2, P3][:turns]):
        msgs.append({"role": "user", "content": prompt})
        r = one(f"turn{i + 1}", list(msgs), dict(think))
        if not r["server_alive_after"]:
            break
        msgs.append({"role": "assistant", "content": "(answer omitted)" if not r["content_chars"] else r["content_head"]})
        if i == 0:
            one("title", [{"role": "user", "content": TITLE}], dict(nothink), core=False, cap=32)
            if not results[-1]["server_alive_after"]:
                break
    return results


# ---------------------------------------------------------------- scenarios

class Ctx:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out).resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.home = Path(a.home).resolve() if a.home else None
        self.repo = Path(a.repo).resolve() if a.repo else None
        self.llama = dict(x.split("=", 1) for x in a.llama)
        self.password = None
        self.patched = False
        self.model_path = a.model_path
        self.models = dict(x.split("=", 1) for x in a.model)
        self.repos = dict(x.split("=", 1) for x in a.repo_alt)
        self.captured_argv = None

    def base_env(self, sc):
        env = dict(os.environ)
        for k in PAL_VARS + (STRIP_HOOK_ENV,):
            env.pop(k, None)
        for k in sc.get("env_unset", []):
            env.pop(k, None)
        env.update({k: str(v) for k, v in (sc.get("env_set") or {}).items()})
        return env

    def apply_strip_patch(self):
        if self.patched:
            return
        f = self.repo / "studio" / "backend" / "core" / "inference" / "llama_cpp.py"
        src = f.read_text(encoding="utf-8")
        start = src.index("def _llama_server_env_for_binary(")
        pos = src.index(STRIP_ANCHOR, start)
        if pos - start > 3000:
            raise SystemExit("strip hook anchor is not inside _llama_server_env_for_binary")
        f.write_text(src[:pos] + STRIP_PATCH + src[pos + len(STRIP_ANCHOR):], encoding="utf-8", newline="\n")
        self.patched = True
        log("applied the test-only child-env strip hook to", f)


def studio_auth(ctx, base):
    auth_dir = ctx.home / "auth"
    if ctx.password is None:
        boot = None
        for _ in range(30):
            boot = read_text(auth_dir / ".bootstrap_password").strip()
            if boot:
                break
            time.sleep(1)
        secret = read_text(auth_dir / ".desktop_secret").strip()
        if not boot and secret:
            st, r = http("POST", base + "/api/auth/desktop-login", {"secret": secret})
            return r.get("access_token"), f"desktop-login {st}"
        if not boot:
            return None, "no bootstrap password and no desktop secret"
        st, r = http("POST", base + "/api/auth/login", {"username": "unsloth", "password": boot})
        tok = r.get("access_token")
        if not tok:
            return None, f"bootstrap login {st}"
        new = "Rp-" + "".join(secrets.choice(string.ascii_letters + string.digits) for _ in range(20)) + "-9x"
        st, r = http("POST", base + "/api/auth/change-password", {"current_password": boot, "new_password": new},
                     headers={"Authorization": "Bearer " + tok})
        if not r.get("access_token"):
            return None, f"change-password {st} {json.dumps(r)[:200]}"
        ctx.password = new
        ctx.redact = [boot, new]
        return r["access_token"], "bootstrap login + change-password"
    st, r = http("POST", base + "/api/auth/login", {"username": "unsloth", "password": ctx.password})
    return r.get("access_token"), f"login {st}"


def run_studio(ctx, sc, rep, rdir):
    a = ctx.a
    res = {"phase": "start"}
    env = ctx.base_env(sc)
    strip = sc.get("strip_child") or ""
    if strip:
        if sc.get("repo"):
            raise SystemExit("strip_child applies to the release tree only")
        ctx.apply_strip_patch()
        env[STRIP_HOOK_ENV] = strip
    llama_dir = ctx.llama[sc.get("llama", a.default_llama)]
    env["UNSLOTH_STUDIO_HOME"] = str(ctx.home)
    env["UNSLOTH_LLAMA_CPP_PATH"] = llama_dir
    env["PYTHONUNBUFFERED"] = "1"
    res["parent_env_pal"] = {k: env.get(k, "<unset>") for k in PAL_VARS}
    res["strip_child"] = strip
    res["llama_dir"] = llama_dir
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    logs_dir = ctx.home / "logs" / "llama-server"
    before = set(logs_dir.glob("*.log")) if logs_dir.exists() else set()
    backend_log = rdir / "studio_backend.log"
    repo = Path(ctx.repos[sc["repo"]]).resolve() if sc.get("repo") else ctx.repo
    res["repo"] = sc.get("repo") or "release"
    cmd = [a.python, str(repo / "studio" / "backend" / "run.py"), "--host", "127.0.0.1", "--port", str(port), "--api-only"]
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if WIN else 0
    with open(backend_log, "w", encoding="utf-8") as bl:
        proc = subprocess.Popen(cmd, cwd=str(repo / "studio" / "backend"), env=env, stdout=bl, stderr=subprocess.STDOUT,
                                creationflags=flags, start_new_session=not WIN)
    child_holder = {"p": None, "rc": None, "died_at": None}
    try:
        ok = False
        for _ in range(240):
            if proc.poll() is not None:
                break
            st, _r = http("GET", base + "/api/health", timeout=5)
            if st == 200:
                ok = True
                break
            time.sleep(1)
        if not ok:
            res.update(outcome="setup_failure", detail=f"Studio backend did not become healthy (exit {proc.poll()})")
            return res
        res["phase"] = "auth"
        tok, how = studio_auth(ctx, base)
        res["auth"] = how
        if not tok:
            res.update(outcome="setup_failure", detail="auth failed: " + how)
            return res
        hdr = {"Authorization": "Bearer " + tok}
        res["phase"] = "load"
        load = {"model_path": a.model_repo, "gguf_variant": a.variant, "max_seq_length": a.ctx, "speculative_type": "off"}
        load.update(sc.get("load") or {})
        res["load_request"] = load
        res["gpu_state_before"] = gpu_state()
        t = time.time()
        box = {}
        th = threading.Thread(target=lambda: box.update(zip(("st", "r"), http("POST", base + "/api/inference/load", load, hdr, timeout=3600))), daemon=True)
        th.start()
        # watch the llama-server child while the load call blocks
        while th.is_alive():
            kids = llama_children(proc.pid)
            if kids and child_holder["p"] is None:
                child_holder["p"] = kids[0]
            th.join(timeout=2)
        st, r = box.get("st", 0), box.get("r", {})
        res["load_s"] = round(time.time() - t, 1)
        res["load_http"] = st
        keep = ("status", "context_length", "is_vision", "supports_reasoning", "reasoning_style", "detail", "message",
                "speculative_type", "cache_type_kv", "gpu_layers", "n_gpu_layers")
        res["load_response"] = {k: r.get(k) for k in keep if k in r} if isinstance(r, dict) else {}
        logs_now = sorted(set(logs_dir.glob("*.log")) - before) if logs_dir.exists() else []
        if st != 200 or (isinstance(r, dict) and r.get("status") not in (None, "loaded")):
            txt = "\n".join(read_text(p) for p in logs_now)
            s = log_summary(txt)
            codes = [int(m.group(1)) for e in s["attempt_end"] for m in [re.search(r"exit_code=(-?\d+)", e)] if m and "reason=exited" in e]
            native = [c for c in codes if is_native_code(c)]
            res.update(outcome="native_exit_load" if native else "setup_failure",
                       detail=f"load http {st}: {json.dumps(r)[:500]}", exit_codes=[hexcode(c) for c in codes])
            return res
        txt = "\n".join(read_text(p) for p in logs_now)
        codes_load = [int(m.group(1)) for e in log_summary(txt)["attempt_end"] for m in [re.search(r"exit_code=(-?\d+)", e)] if m and "reason=exited" in e]
        res["exit_codes_during_load"] = [hexcode(c) for c in codes_load]
        kids = llama_children(proc.pid)
        if not kids:
            res.update(outcome="setup_failure", detail="model reported loaded but no llama-server child found")
            return res
        child = kids[0]
        child_holder["p"] = child
        res["child"] = describe_process(child)
        if ctx.captured_argv is None and res["child"].get("cmdline"):
            ctx.captured_argv = res["child"]["cmdline"]
            (ctx.out / "studio_llama_server_argv.json").write_text(json.dumps(ctx.captured_argv, indent=1), encoding="utf-8")
        log("    child env:", json.dumps({k: (res["child"].get("env") or {}).get(k) for k in PAL_VARS}),
            "modules:", len(res["child"].get("modules") or []))
        res["phase"] = "generate"
        first_pid = child.pid

        def alive():
            try:
                return child.is_running() and child.status() != psutil.STATUS_ZOMBIE
            except Exception:  # noqa: BLE001
                return False

        hdr2 = dict(hdr)
        hdr2["X-Unsloth-Events"] = "1"
        res["turns"] = run_workload(base + "/v1/chat/completions", hdr2, a.model_repo, True, a.max_tokens, alive, sc.get("turns", 3))
        time.sleep(3)
        still = alive()
        now_kids = [k.pid for k in llama_children(proc.pid)]
        res["child_alive_at_end"] = still
        res["child_pids_at_end"] = now_kids
        res["respawned"] = bool(now_kids) and first_pid not in now_kids
        res["gpu_state_after"] = gpu_state()
        logs_now = sorted(set(logs_dir.glob("*.log")) - before) if logs_dir.exists() else []
        txt = "\n".join(read_text(p) for p in logs_now)
        s = log_summary(txt)
        res["log"] = s
        codes = [int(m.group(1)) for e in s["attempt_end"] for m in [re.search(r"exit_code=(-?\d+)", e)] if m and "reason=exited" in e]
        codes = codes[len(codes_load):]
        res["exit_codes"] = [hexcode(c) for c in codes]
        core = [t for t in res["turns"] if t["core"]]
        gen_tokens = sum(((t.get("usage") or {}).get("completion_tokens") or 0) for t in res["turns"])
        res["completion_tokens_total"] = gen_tokens
        if not still or codes:
            res["outcome"] = "native_exit_gen"
            res["detail"] = f"llama-server left during the workload; exit codes {res['exit_codes']}"
        elif all(t["finish_reason"] in ("stop", "length") and (t["content_chunks"] + t["reasoning_chunks"]) > 0 for t in core) and len(core) == sc.get("turns", 3):
            res["outcome"] = "completed"
        else:
            res["outcome"] = "request_error"
            res["detail"] = "; ".join(f"{t['turn']}: http {t['http']} {t['error']}" for t in res["turns"] if t["error"] or t["http"] != 200)[:800]
        return res
    finally:
        res["phase_at_exit"] = res.get("phase")
        kill_tree(proc.pid)
        time.sleep(2)
        logs_now = sorted(set(logs_dir.glob("*.log")) - before) if logs_dir.exists() else []
        for p in logs_now:
            try:
                shutil.copyfile(p, rdir / p.name)
            except Exception:  # noqa: BLE001
                pass
        res["llama_logs"] = [p.name for p in logs_now]
        # the backend log holds the bootstrap password banner; redact both passwords before it is uploaded
        try:
            t = read_text(backend_log)
            for secret in getattr(ctx, "redact", []):
                t = t.replace(secret, "***")
            t = re.sub(r"(?i)(password[^\n]{0,40}?[:=]\s*)(\S+)", r"\1***", t)
            backend_log.write_text(t, encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass


def run_direct(ctx, sc, rep, rdir):
    a = ctx.a
    res = {"phase": "start"}
    env = ctx.base_env(sc)
    llama_dir = Path(ctx.llama[sc.get("llama", a.default_llama)])
    exe = "llama-server.exe" if WIN else "llama-server"
    cands = [llama_dir / exe, llama_dir / "build" / "bin" / exe, llama_dir / "build" / "bin" / "Release" / exe]
    binary = next((c for c in cands if c.exists()), None)
    if binary is None:
        res.update(outcome="setup_failure", detail=f"no llama-server under {llama_dir}")
        return res
    bindir = str(binary.resolve().parent)
    if WIN:
        env["PATH"] = bindir + os.pathsep + env.get("PATH", "")
    else:
        env["LD_LIBRARY_PATH"] = bindir + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    port = free_port()
    if sc.get("argv") == "studio":
        if not ctx.captured_argv:
            res.update(outcome="setup_failure", detail="no Studio argv was captured to replay")
            return res
        argv, skip = [], 0
        src = ctx.captured_argv[1:]
        for i, tok in enumerate(src):
            if skip:
                skip -= 1
                continue
            if tok in ("--port", "--api-key-file", "--slot-save-path"):
                skip = 1
                continue
            argv.append(tok)
        argv += ["--host", "127.0.0.1", "--port", str(port)]
        for drop in sc.get("drop_flags", []):
            name, n = (drop.split(":") + ["0"])[:2]
            while name in argv:
                i = argv.index(name)
                del argv[i:i + 1 + int(n)]
        argv += sc.get("add_flags", [])
    else:
        model_path = ctx.models.get(sc["model"]) if sc.get("model") else ctx.model_path
        if not model_path:
            res.update(outcome="setup_failure", detail="no model path for this direct launch")
            return res
        res["model"] = sc.get("model") or "default"
        argv = ["-m", model_path, "--alias", "inkling", "-ngl", "99", "-fa", "on", "-c", str(a.ctx), "-np", "4",
                "--host", "127.0.0.1", "--port", str(port)] + sc.get("add_flags", [])
        for flag, value in (sc.get("manual_overrides") or {}).items():
            argv[argv.index(flag) + 1] = str(value)
    res["argv"] = argv
    res["parent_env_pal"] = {k: env.get(k, "<unset>") for k in PAL_VARS}
    res["gpu_state_before"] = gpu_state()
    slog = rdir / "llama-server-direct.log"
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if WIN else 0
    with open(slog, "w", encoding="utf-8") as sl:
        proc = subprocess.Popen([str(binary), *argv], env=env, stdout=sl, stderr=subprocess.STDOUT, creationflags=flags,
                                start_new_session=not WIN, cwd=bindir)
    base = f"http://127.0.0.1:{port}"
    try:
        res["phase"] = "load"
        t = time.time()
        ok = False
        while time.time() - t < 1800:
            if proc.poll() is not None:
                break
            st, _r = http("GET", base + "/health", timeout=5)
            if st == 200:
                ok = True
                break
            time.sleep(2)
        res["load_s"] = round(time.time() - t, 1)
        if not ok:
            rc = proc.poll()
            res.update(outcome="native_exit_load" if is_native_code(rc) else "setup_failure",
                       detail=f"llama-server not healthy; exit {hexcode(rc)}", exit_codes=[hexcode(rc)])
            return res
        if psutil is not None:
            res["child"] = describe_process(psutil.Process(proc.pid))
        res["phase"] = "generate"
        res["turns"] = run_workload(base + "/v1/chat/completions", {}, "inkling", False, a.max_tokens,
                                    lambda: proc.poll() is None, sc.get("turns", 3))
        time.sleep(3)
        rc = proc.poll()
        res["child_alive_at_end"] = rc is None
        res["exit_codes"] = [hexcode(rc)] if rc is not None else []
        res["gpu_state_after"] = gpu_state()
        res["log"] = log_summary(read_text(slog))
        core = [t for t in res["turns"] if t["core"]]
        res["completion_tokens_total"] = sum(((t.get("usage") or {}).get("completion_tokens") or 0) for t in res["turns"])
        if rc is not None:
            res.update(outcome="native_exit_gen", detail=f"llama-server exited during the workload: {hexcode(rc)}")
        elif all(t["finish_reason"] in ("stop", "length") and (t["content_chunks"] + t["reasoning_chunks"]) > 0 for t in core) and len(core) == sc.get("turns", 3):
            res["outcome"] = "completed"
        else:
            res["outcome"] = "request_error"
            res["detail"] = "; ".join(f"{t['turn']}: http {t['http']} {t['error']}" for t in res["turns"] if t["error"] or t["http"] != 200)[:800]
        return res
    finally:
        kill_tree(proc.pid)


def tail(path, n):
    lines = read_text(path).splitlines()
    return lines[-n:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", help="unsloth checkout whose studio/backend/run.py is started")
    ap.add_argument("--home", help="UNSLOTH_STUDIO_HOME")
    ap.add_argument("--python", default=sys.executable, help="Studio venv python")
    ap.add_argument("--llama", action="append", default=[], help="name=dir of a llama.cpp install; repeatable")
    ap.add_argument("--default-llama", default="b12827")
    ap.add_argument("--model-repo", default="unsloth/Inkling-2-Mini-GGUF")
    ap.add_argument("--variant", default="UD-Q8_K_XL")
    ap.add_argument("--model-path", default=None, help="GGUF path for direct launches")
    ap.add_argument("--model", action="append", default=[], help="name=GGUF path of another model for direct launches")
    ap.add_argument("--repo-alt", action="append", default=[], help="name=dir of another unsloth checkout for Studio launches")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--only", default=None, help="comma-separated scenario ids")
    ap.add_argument("--abort-on-first-setup-failure", action="store_true")
    a = ap.parse_args()
    ctx = Ctx(a)
    scenarios = json.loads(Path(a.scenarios).read_text(encoding="utf-8"))
    if a.only:
        want = set(a.only.split(","))
        scenarios = [s for s in scenarios if s["id"] in want]
    log("platform", sys.platform, "psutil", getattr(psutil, "__version__", None), "scenarios", [s["id"] for s in scenarios])
    log("runner env PAL vars before the driver cleans them:", {k: os.environ.get(k, "<unset>") for k in PAL_VARS})
    rows = []
    first = True
    for sc in scenarios:
        for rep in range(1, int(sc.get("reps", 1)) + 1):
            rdir = ctx.out / sc["id"] / f"rep{rep}"
            rdir.mkdir(parents=True, exist_ok=True)
            log(f"=== {sc['id']} rep {rep}/{sc.get('reps', 1)} ({sc['kind']}) {sc.get('note', '')}")
            t = time.time()
            try:
                res = (run_studio if sc["kind"] == "studio" else run_direct)(ctx, sc, rep, rdir)
            except Exception as e:  # noqa: BLE001
                import traceback
                res = {"outcome": "setup_failure", "detail": "driver exception: " + repr(e), "traceback": traceback.format_exc()}
            res.update(scenario=sc["id"], rep=rep, kind=sc["kind"], seconds=round(time.time() - t, 1))
            (rdir / "result.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
            child_env = ((res.get("child") or {}).get("env") or {})
            log(f"  -> {res.get('outcome')} | tokens {res.get('completion_tokens_total')} | exit {res.get('exit_codes')} | "
                f"child PAL_DISABLE_SDMA={child_env.get('PAL_DISABLE_SDMA')} AMD_SERIALIZE_COPY={child_env.get('AMD_SERIALIZE_COPY')} | "
                f"{res.get('seconds')}s | {res.get('detail', '')}")
            if first and res.get("child"):
                log("  child cmdline:", json.dumps(res["child"].get("cmdline")))
                log("  child modules:", json.dumps(res["child"].get("modules")))
                log("  log evidence:\n      " + "\n      ".join((res.get("log") or {}).get("evidence") or []))
            if res.get("outcome") != "completed" or first:
                for name in sorted(os.listdir(rdir)):
                    if name.endswith(".log") and (res.get("outcome") != "completed" or name != "studio_backend.log"):
                        n = 60 if res.get("outcome") != "completed" else 25
                        print(f"----- tail {n} of {sc['id']}/rep{rep}/{name}", flush=True)
                        print("\n".join(ln[:400] for ln in tail(rdir / name, n)), flush=True)
            rows.append(res)
            (ctx.out / "results.json").write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")
            if first and a.abort_on_first_setup_failure and res.get("outcome") == "setup_failure":
                log("first attempt was a setup failure; stopping so the harness can be fixed")
                write_summary(ctx, rows)
                return 2
            first = False
    write_summary(ctx, rows)
    return 0


def write_summary(ctx, rows):
    md = ["| scenario | rep | kind | outcome | completion tokens | n_gen prints | exit codes | child PAL_DISABLE_SDMA | child AMD_SERIALIZE_COPY | load s | total s |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        env = ((r.get("child") or {}).get("env") or {})
        md.append("| {scenario} | {rep} | {kind} | {outcome} | {tok} | {ng} | {ec} | {a} | {b} | {ls} | {s} |".format(
            scenario=r.get("scenario"), rep=r.get("rep"), kind=r.get("kind"), outcome=r.get("outcome"),
            tok=r.get("completion_tokens_total"), ng=(r.get("log") or {}).get("n_gen_prints"), ec=r.get("exit_codes"),
            a=env.get("PAL_DISABLE_SDMA"), b=env.get("AMD_SERIALIZE_COPY"), ls=r.get("load_s"), s=r.get("seconds")))
    text = "\n".join(md) + "\n"
    (ctx.out / "SUMMARY.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    gs = os.environ.get("GITHUB_STEP_SUMMARY")
    if gs:
        with open(gs, "a", encoding="utf-8") as f:
            f.write(text)


if __name__ == "__main__":
    sys.exit(main())
