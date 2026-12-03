#!/usr/bin/env python3
"""Probe: can SGLang (diffusion) and vLLM-Omni be installed and serve one image on this host?

Observes only. Runs once, at the `head` state (other states record that they were skipped by
design: the engines do not depend on the checked-out tree). Writes JSON via --out.
Each engine: fresh venv (Python 3.12 if available), one documented install, one server start,
one generation request, kill. Bounded by subprocess timeouts.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

MODEL = "black-forest-labs/FLUX.2-klein-4B"
MODEL_FALLBACK = "unsloth/FLUX.2-klein-4B"
ENGINE_BUDGET_S = 25 * 60
READY_S = 10 * 60
TAIL = 60

ROOT = Path(os.environ.get("AMD_CI_WORK") or os.environ.get("RUNNER_TEMP") or "/tmp") / "engines"
PIDS = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "amdeng_pids.txt"


def tail(text: str, n: int = TAIL) -> str:
    return "\n".join((text or "").splitlines()[-n:])


def env_base() -> dict:
    e = dict(os.environ)
    for k in list(e):
        if "TOKEN" in k.upper() and k.upper().startswith(("HF", "HUGGING")):
            e.pop(k)
    e["HF_HOME"] = str(ROOT / "hf_home")
    e["UV_EXTRA_INDEX_URL"] = "https://pypi.org/simple"
    e["UV_CACHE_DIR"] = str(ROOT / "uv_cache")
    e["PIP_CACHE_DIR"] = str(ROOT / "pip_cache")
    e["TMPDIR"] = str(ROOT / "tmp")
    e["UV_HTTP_TIMEOUT"] = "300"
    e["PYTHONUNBUFFERED"] = "1"
    return e


def run(cmd, timeout, env=None, cwd=None, log=None) -> dict:
    t0 = time.time()
    try:
        p = subprocess.run(cmd if isinstance(cmd, list) else ["bash", "-lc", cmd], capture_output=True,
                           text=True, timeout=max(30, int(timeout)), env=env or env_base(), cwd=cwd)
        out, rc = (p.stdout or "") + (p.stderr or ""), p.returncode
    except subprocess.TimeoutExpired as e:
        out = ((e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")) + \
              ((e.stderr or b"").decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or ""))
        out += f"\n<<TIMEOUT after {timeout}s>>"
        rc = "timeout"
    except Exception as e:  # noqa: BLE001
        out, rc = repr(e), "exception"
    if log:
        Path(log).write_text(out, encoding="utf-8")
    return {"cmd": cmd if isinstance(cmd, str) else " ".join(map(str, cmd)), "rc": rc,
            "secs": round(time.time() - t0, 1), "tail": tail(out)}


def make_venv(d: Path) -> dict:
    uv = shutil.which("uv")
    if uv:
        r = run([uv, "venv", "--seed", "--python", "3.12", str(d)], 600)
        if r["rc"] == 0:
            r["tool"] = "uv"
            return r
    r = run(["python3", "-m", "venv", str(d)], 300)
    r["tool"] = "venv"
    return r


def pip(venv: Path, args: str) -> str:
    uv = shutil.which("uv")
    if uv:
        return f"{uv} pip install --python {venv}/bin/python {args}"
    return f"{venv}/bin/python -m pip install {args}"


def torch_info(py: Path) -> dict:
    code = ("import json,torch;d={'torch':torch.__version__,'hip':getattr(torch.version,'hip',None),"
            "'cuda':torch.version.cuda,'avail':torch.cuda.is_available()};"
            "d['device']=torch.cuda.get_device_name(0) if d['avail'] else None;"
            "d['arch']=getattr(torch.cuda.get_device_properties(0),'gcnArchName',None) if d['avail'] else None;"
            "print('JSON'+json.dumps(d))")
    r = run([str(py), "-c", code], 300)
    for line in r["tail"].splitlines():
        if line.startswith("JSON"):
            return json.loads(line[4:])
    return {"error": r["tail"][-3000:], "rc": r["rc"]}


def pkg_versions(py: Path, names) -> dict:
    code = ("import json,importlib.metadata as m,sys;out={}\n"
            "for n in sys.argv[1:]:\n"
            "  try: out[n]=m.version(n)\n"
            "  except Exception as e: out[n]=None\n"
            "print('JSON'+json.dumps(out))")
    r = run([str(py), "-c", code, *names], 120)
    for line in r["tail"].splitlines():
        if line.startswith("JSON"):
            return json.loads(line[4:])
    return {"error": r["tail"][-1000:]}


def download_model(py: Path, deadline: float) -> dict:
    code = ("import sys;from huggingface_hub import snapshot_download as s\n"
            "for m in sys.argv[1:]:\n"
            "  try:\n"
            "    p=s(m);print('OK',m,p);break\n"
            "  except Exception as e: print('FAIL',m,repr(e)[:500])\n")
    r = run([str(py), "-c", code, MODEL, MODEL_FALLBACK], max(60, min(15 * 60, deadline - time.time())))
    ok = [ln.split()[1] for ln in r["tail"].splitlines() if ln.startswith("OK ")]
    r["model"] = ok[0] if ok else None
    return r


def http(url: str, payload=None, timeout=10):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def serve_and_request(name: str, cmd: list, port: int, env: dict, deadline: float) -> dict:
    log = ROOT / f"{name}_server.log"
    fh = open(log, "w", encoding="utf-8")
    res: dict = {"cmd": " ".join(cmd)}
    t0 = time.time()
    try:
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, start_new_session=True,
                                cwd=str(ROOT))
    except Exception as e:  # noqa: BLE001
        res.update(started=False, error=repr(e))
        return res
    with open(PIDS, "a", encoding="utf-8") as f:
        f.write(f"{proc.pid}\n")
    ready = False
    ready_deadline = min(time.time() + READY_S, deadline)
    while time.time() < ready_deadline:
        if proc.poll() is not None:
            break
        for path in ("/health", "/v1/models"):
            try:
                st, _ = http(f"http://127.0.0.1:{port}{path}", timeout=5)
                if st == 200:
                    ready = True
                    res["ready_path"] = path
                    break
            except Exception:  # noqa: BLE001
                pass
        if ready:
            break
        time.sleep(10)
    res.update(ready=ready, ready_secs=round(time.time() - t0, 1), exited_rc=proc.poll())
    if ready:
        payload = {"model": env.get("AMDENG_MODEL", MODEL), "prompt": "a red apple on a wooden table",
                   "size": "512x512", "n": 1, "response_format": "b64_json"}
        t1 = time.time()
        try:
            st, body = http(f"http://127.0.0.1:{port}/v1/images/generations", payload,
                            timeout=max(60, min(600, deadline - time.time())))
            j = json.loads(body)
            b64 = ((j.get("data") or [{}])[0] or {}).get("b64_json")
            img = base64.b64decode(b64) if b64 else b""
            res["request"] = {"status": st, "secs": round(time.time() - t1, 1), "image_bytes": len(img),
                              "png": img[:4] == b"\x89PNG", "jpeg": img[:2] == b"\xff\xd8",
                              "keys": list(j)[:10]}
            if img:
                (ROOT.parent / "out").mkdir(exist_ok=True)
                (ROOT.parent / "out" / f"{name}_image.bin").write_bytes(img)
        except urllib.error.HTTPError as e:
            res["request"] = {"status": e.code, "secs": round(time.time() - t1, 1),
                              "error": e.read().decode(errors="replace")[-3000:]}
        except Exception as e:  # noqa: BLE001
            res["request"] = {"error": repr(e)[:2000], "secs": round(time.time() - t1, 1)}
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=30)
    except Exception:  # noqa: BLE001
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:  # noqa: BLE001
            pass
    fh.close()
    res["server_log_tail"] = tail(log.read_text(encoding="utf-8", errors="replace"))
    return res


def engine_sglang(shared: dict) -> dict:
    t0 = time.time()
    deadline = t0 + ENGINE_BUDGET_S
    o: dict = {"route": "sglang v0.5.23 source, python/pyproject_other.toml [runtime_common,diffusion_hip] "
                        "on torch 2.11.0+rocm7.13.0 + torchvision 0.26.0+rocm7.13.0 from repo.amd.com/rocm/whl/gfx1151 "
                        "(no sgl-kernel build; torchaudio omitted: that index has only 2.9.0 builds, none for torch 2.11)"}
    v = ROOT / "venv_sglang"
    o["venv"] = make_venv(v)
    py = v / "bin" / "python"
    src = ROOT / "sglang_src"
    o["clone"] = run(f"git clone -q --depth 1 --branch v0.5.23 https://github.com/sgl-project/sglang.git {src}", 300)
    idx = "https://repo.amd.com/rocm/whl/gfx1151/"
    o["torch_install"] = run(pip(v, f"--index-url {idx} --extra-index-url https://pypi.org/simple "
                                    "--index-strategy unsafe-best-match "
                                    "'torch==2.11.0+rocm7.13.0' 'torchvision==0.26.0+rocm7.13.0'"
                                 if shutil.which("uv") else
                                 f"--index-url {idx} --extra-index-url https://pypi.org/simple "
                                 "'torch==2.11.0+rocm7.13.0' 'torchvision==0.26.0+rocm7.13.0'"),
                             max(60, deadline - time.time()))
    o["torch_after_torch_install"] = torch_info(py)
    if o["clone"]["rc"] == 0:
        (ROOT / "sglang_constraints.txt").write_text(
            (f"torch=={o['torch_after_torch_install'].get('torch')}\ntorchvision==0.26.0+rocm7.13.0\n")
            if o["torch_after_torch_install"].get("torch") else "", encoding="utf-8")
        o["prep"] = run(f"cd {src}/python && rm -f pyproject.toml && cp pyproject_other.toml pyproject.toml", 60)
        o["install"] = run(pip(v, f"-c {ROOT}/sglang_constraints.txt "
                                  + ("--index-strategy unsafe-best-match " if shutil.which("uv") else "")
                                  + f"--extra-index-url {idx} -e '{src}/python[runtime_common,diffusion_hip]'"),
                           max(60, deadline - time.time()), log=ROOT / "sglang_install.log")
    o["versions"] = pkg_versions(py, ["sglang", "torch", "diffusers", "transformers", "sgl-kernel",
                                      "sglang-kernel", "triton", "pytorch-triton-rocm", "torchaudio", "torchvision"])
    o["torch"] = torch_info(py)
    o["import_check"] = run([str(py), "-c", "import sglang, sglang.multimodal_gen; print(sglang.__version__)"], 300)
    installed = (o.get("install") or {}).get("rc") == 0 and o["import_check"]["rc"] == 0
    o["installed"] = installed
    if installed:
        if not shared.get("model"):
            shared["download"] = download_model(py, deadline)
            shared["model"] = shared["download"].get("model")
            deadline += shared["download"]["secs"]  # the download has its own 15 min cap
        model = shared.get("model") or MODEL
        env = env_base()
        env["AMDENG_MODEL"] = model
        o["server"] = serve_and_request(
            "sglang", [str(v / "bin" / "sglang"), "serve", "--model-path", model, "--port", "30010",
                       "--host", "127.0.0.1", "--num-gpus", "1"], 30010, env, deadline)
    o["wall_s"] = round(time.time() - t0, 1)
    return o


def engine_vllm_omni(shared: dict) -> dict:
    t0 = time.time()
    deadline = t0 + ENGINE_BUDGET_S
    o: dict = {"route": "docs ROCm wheel route: vllm==0.30.0+rocm723 (wheels.vllm.ai/rocm/0.30.0/rocm723) + "
                        "vllm-omni==0.30.0"}
    v = ROOT / "venv_vllm_omni"
    o["venv"] = make_venv(v)
    py = v / "bin" / "python"
    extra = "--index-strategy unsafe-best-match " if shutil.which("uv") else ""
    o["install"] = run(pip(v, f"{extra}'vllm==0.30.0+rocm723' --extra-index-url "
                              "https://wheels.vllm.ai/rocm/0.30.0/rocm723 'vllm-omni==0.30.0'"),
                       max(60, deadline - time.time()), log=ROOT / "vllm_omni_install.log")
    o["versions"] = pkg_versions(py, ["vllm", "vllm-omni", "torch", "diffusers", "transformers", "triton",
                                      "pytorch-triton-rocm"])
    o["torch"] = torch_info(py)
    o["import_check"] = run([str(py), "-c", "import vllm, vllm_omni; print(vllm.__version__)"], 300)
    installed = o["install"]["rc"] == 0 and o["import_check"]["rc"] == 0
    o["installed"] = installed
    if installed:
        if not shared.get("model"):
            shared["download"] = download_model(py, deadline)
            shared["model"] = shared["download"].get("model")
            deadline += shared["download"]["secs"]  # the download has its own 15 min cap
        model = shared.get("model") or MODEL
        env = env_base()
        env["AMDENG_MODEL"] = model
        o["server"] = serve_and_request(
            "vllm_omni", [str(v / "bin" / "vllm"), "serve", model, "--omni", "--port", "30011",
                          "--host", "127.0.0.1"], 30011, env, deadline)
    o["wall_s"] = round(time.time() - t0, 1)
    return o


def host_info() -> dict:
    h = {}
    for k, c in {"uname": "uname -a", "python3": "python3 --version", "uv": "uv --version",
                 "py312": "uv python find 3.12 || command -v python3.12",
                 "docker": "docker info --format '{{.ServerVersion}} {{.Driver}}' 2>&1 | tail -3",
                 "kfd": "ls -l /dev/kfd 2>&1", "rocm": "ls /opt 2>&1; cat /opt/rocm/.info/version 2>&1",
                 "disk": f"df -h {ROOT} | tail -1", "mem": "free -g | head -2"}.items():
        r = run(c, 60)
        h[k] = r["tail"][-500:]
    return h


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--engines", default="sglang,vllm_omni")
    args, _ = ap.parse_known_args()
    out = Path(args.out)
    if args.state != "head":
        out.write_text(json.dumps({"state": args.state, "ran": False,
                                   "note": "engines run once, at head; they do not use the checked-out tree"}),
                       encoding="utf-8")
        return 0
    for d in ("hf_home", "tmp"):
        (ROOT / d).mkdir(parents=True, exist_ok=True)
    obs: dict = {"state": args.state, "ran": True, "host": host_info()}
    shared: dict = {}
    want = set(args.engines.split(","))
    obs["engines_requested"] = sorted(want)
    for name, fn in (("sglang", engine_sglang), ("vllm_omni", engine_vllm_omni)):
        if name not in want:
            continue
        try:
            obs[name] = fn(shared)
        except Exception as e:  # noqa: BLE001
            obs[name] = {"probe_exception": repr(e)}
        obs["model_download"] = shared.get("download")
        out.write_text(json.dumps(obs, indent=2), encoding="utf-8")
    obs["model"] = shared.get("model")
    out.write_text(json.dumps(obs, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
