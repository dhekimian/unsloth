#!/usr/bin/env python3
"""PR 20345 probe: does the MiniMax-H3 conditioner page-cache prefetch engage on this host, and what does it do.

Observes only; criteria/h3pf.py judges. Writes JSON to --out, never stdout.

Every measurement runs in a fresh child process with a hard timeout (a hung child cannot burn the job):
  natural   the real Studio code of this checkout, the way video.py drives it: a synthetic conditioner (48 bf16
            Linear 4096x4096 leaves = 1.5 GiB, memory-mapped from a torch.save file via torch.load(mmap=True)) is
            added to a diffusers ComponentsManager with enable_auto_cpu_offload, then
            stream_h3_text_encoder(manager, te, "cuda") is called; exactly as video.py lines 14916 / 15349,
            start_h3_te_prefetch runs only when the mode is "stream_lazy", and keep_h3_te_resident likewise.
            Records the mode, whether a prefetch thread exists, the Studio log lines, and the forward output hash.
  forced    head only: start_h3_te_prefetch is called directly whatever the mode (what the code would do if a
            future placement reached it here), then an idle window (stand-in for the int8 races), then
            keep_h3_te_resident (which stops the prefetch and copies with MADV_DONTNEED release). Arms
            UNSLOTH_H3_TE_PREFETCH=1 / 0, ABBA. The file's pages are evicted first with posix_fadvise(DONTNEED)
            (no root needed) where the OS has it. Samples MemAvailable / device free memory / GTT every 50 ms.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

N_LAYERS = 48
DIM = 4096
SEED = 20345
IDLE_S = 8.0
CHILD_TIMEOUT_S = 270


def _meminfo() -> dict:
    out = {}
    try:
        with open("/proc/meminfo", encoding = "utf-8") as fh:
            for ln in fh:
                k, v = ln.split(":", 1)
                if k in ("MemAvailable", "MemFree", "Cached", "MemTotal"):
                    out[k] = int(v.split()[0]) // 1024
    except OSError:
        try:
            import psutil

            vm = psutil.virtual_memory()
            out = {"MemAvailable": vm.available >> 20, "MemTotal": vm.total >> 20}
        except Exception:  # noqa: BLE001
            pass
    return out


def _gtt_used_mib():
    import glob

    vals = []
    for p in glob.glob("/sys/class/drm/card*/device/mem_info_gtt_used"):
        try:
            vals.append(int(Path(p).read_text(encoding = "utf-8").strip()) >> 20)
        except Exception:  # noqa: BLE001
            pass
    return max(vals) if vals else None


def _status() -> dict:
    out = {}
    try:
        with open("/proc/self/status", encoding = "utf-8") as fh:
            for ln in fh:
                if ln.startswith(("VmRSS", "VmHWM")):
                    k, v = ln.split(":", 1)
                    out[k] = int(v.split()[0]) // 1024
    except OSError:
        pass
    return out


class _Sampler:
    def __init__(self, torch):
        self.torch = torch
        self.mem_avail_min = None
        self.dev_free_min = None
        self.gtt_max = None
        self._stop = threading.Event()
        self._t = threading.Thread(target = self._run, daemon = True)

    def _run(self):
        while not self._stop.is_set():
            a = _meminfo().get("MemAvailable")
            if a is not None:
                self.mem_avail_min = a if self.mem_avail_min is None else min(self.mem_avail_min, a)
            g = _gtt_used_mib()
            if g is not None:
                self.gtt_max = g if self.gtt_max is None else max(self.gtt_max, g)
            try:
                f = int(self.torch.cuda.mem_get_info()[0]) >> 20
                self.dev_free_min = f if self.dev_free_min is None else min(self.dev_free_min, f)
            except Exception:  # noqa: BLE001
                pass
            self._stop.wait(0.05)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join(2)


def _evict(path: Path) -> str:
    if not hasattr(os, "posix_fadvise"):
        return "unavailable (no posix_fadvise on this OS)"
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    return "posix_fadvise DONTNEED"


def _make_weights(work: Path) -> dict:
    import torch

    work.mkdir(parents = True, exist_ok = True)
    meta_p = work / "weights.json"
    pt = work / "te_weights.pt"
    if meta_p.is_file() and pt.is_file():
        return json.loads(meta_p.read_text(encoding = "utf-8"))
    g = torch.Generator().manual_seed(SEED)
    sd = {}
    h = hashlib.sha256()
    for i in range(N_LAYERS):
        w = (torch.randn(DIM, DIM, generator = g) * 0.02).to(torch.bfloat16)
        sd[f"{i}.weight"] = w
        h.update(w.view(torch.int16).numpy().tobytes())
    torch.save(sd, str(pt))
    meta = {"path": str(pt), "bytes": pt.stat().st_size, "param_sha256": h.hexdigest(),
            "layers": N_LAYERS, "dim": DIM}
    meta_p.write_text(json.dumps(meta), encoding = "utf-8")
    return meta


def _param_sha(torch, module) -> str:
    h = hashlib.sha256()
    for i in range(N_LAYERS):
        p = module[i].weight.detach()
        h.update(p.to("cpu").contiguous().view(torch.int16).numpy().tobytes())
    return h.hexdigest()


def child(args) -> dict:
    backend = Path(args.checkout) / "studio" / "backend"
    os.chdir(str(backend))
    sys.path.insert(0, str(backend))
    rec: dict = {"kind": args.child, "arm": os.environ.get("UNSLOTH_H3_TE_PREFETCH", "<unset>")}
    import logging

    lines: list = []

    class _H(logging.Handler):
        def emit(self, r):
            try:
                lines.append(f"{r.levelname} {r.getMessage()}")
            except Exception as e:  # noqa: BLE001
                lines.append(f"unformattable: {e}")

    log = logging.getLogger("h3pf")
    log.setLevel(logging.DEBUG)
    log.addHandler(_H())
    rec["log"] = lines

    meta = json.loads((Path(args.work) / "weights.json").read_text(encoding = "utf-8"))
    pt = Path(meta["path"])
    rec["evict"] = _evict(pt) if args.child == "forced" else "not attempted (natural run)"
    rec["mem_before"] = _meminfo()
    t_proc = time.monotonic()
    import torch

    rec["torch"] = torch.__version__
    rec["hip"] = getattr(torch.version, "hip", None)
    rec["cuda_available"] = torch.cuda.is_available()
    if not rec["cuda_available"]:
        rec["error"] = "no GPU visible to torch"
        return rec
    props = torch.cuda.get_device_properties(0)
    rec["arch"] = getattr(props, "gcnArchName", None) or props.name
    rec["device_name"] = props.name
    rec["props_is_integrated"] = getattr(props, "is_integrated", None)
    free, total = torch.cuda.mem_get_info()
    rec["dev_free_mib"], rec["dev_total_mib"] = int(free) >> 20, int(total) >> 20

    import core.inference.video_minimax_h3_te as te_mod
    from core.inference import host_pinning

    rec["te_module_file"] = te_mod.__file__
    rec["has_prefetch"] = hasattr(te_mod, "start_h3_te_prefetch")
    rec["integrated_status"] = host_pinning.device_integrated_status("cuda")
    rec["host_pinning_allowed"] = host_pinning.host_pinning_allowed("cuda")
    rec["proc_self_maps"] = os.path.exists("/proc/self/maps")
    if rec["has_prefetch"]:
        rec["file_mappings_n"] = len(te_mod._file_mappings())
        rec["prefetch_enabled_env"] = te_mod.h3_te_prefetch_enabled()

    from diffusers import ComponentsManager

    class TE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Sequential(*[torch.nn.Linear(DIM, DIM, bias = False) for _ in range(N_LAYERS)])

    with torch.device("meta"):
        te = TE()
    sd = torch.load(str(pt), mmap = True, weights_only = True)
    te.model.load_state_dict(sd, assign = True)
    te.requires_grad_(False)
    rec["mapped_param"] = te_mod._host_file_ranges([te.model[0].weight], te_mod._file_mappings())[:1] if rec[
        "has_prefetch"] else None
    manager = ComponentsManager()
    manager.add("text_encoder", te)
    manager.enable_auto_cpu_offload(device = "cuda")
    mode = te_mod.stream_h3_text_encoder(manager, te, "cuda", logger = log)
    rec["stream_mode"] = mode

    def _threads():
        return [t.name for t in threading.enumerate() if t.name == "h3-te-prefetch"]

    pf = None
    with _Sampler(torch) as smp:
        t0 = time.monotonic()
        if args.child == "natural":
            # video.py 14916: only the stream_lazy conditioner path starts the prefetch
            if mode == "stream_lazy" and rec["has_prefetch"]:
                pf = te_mod.start_h3_te_prefetch(te, after = None, logger = log)
            rec["threads_after_start"] = _threads()
            rec["prefetch_attr"] = hasattr(te.model, "_unsloth_te_prefetch")
            # video.py 15349: the resident copy is on the same gate
            copied = te_mod.keep_h3_te_resident(te, logger = log) if mode == "stream_lazy" else None
        else:
            pf = te_mod.start_h3_te_prefetch(te, after = None, logger = log)
            rec["threads_after_start"] = _threads()
            rec["prefetch_attr"] = hasattr(te.model, "_unsloth_te_prefetch")
            time.sleep(IDLE_S)  # the int8 race window: the disk is otherwise idle
            t_keep = time.monotonic()
            copied = te_mod.keep_h3_te_resident(te, logger = log)
            rec["keep_s"] = time.monotonic() - t_keep
        rec["ready_s"] = time.monotonic() - t0
        rec["resident_copied_mib"] = copied
        if pf is not None:
            rec["prefetch_read_mib"] = pf.read >> 20
            rec["prefetch_seconds"] = pf.seconds
            rec["prefetch_stopped_early"] = pf.stopped
        rec["started"] = pf is not None
        rec["status_after_keep"] = _status()
        rec["param_sha256"] = _param_sha(torch, te.model)
        x = torch.randn(8, DIM, generator = torch.Generator().manual_seed(1)).to(torch.bfloat16).to("cuda")
        with torch.no_grad():
            y = te.model(x)
        torch.cuda.synchronize()
        rec["out_sha256"] = hashlib.sha256(y.float().cpu().numpy().tobytes()).hexdigest()
        rec["out_absmean"] = float(y.float().abs().mean())
        rec["threads_end"] = _threads()
    rec["mem_avail_min_mib"] = smp.mem_avail_min
    rec["dev_free_min_mib"] = smp.dev_free_min
    rec["gtt_used_max_mib"] = smp.gtt_max
    rec["gtt_used_end_mib"] = _gtt_used_mib()
    rec["mem_after"] = _meminfo()
    rec["status_end"] = _status()
    rec["process_s"] = time.monotonic() - t_proc
    rec["weights_param_sha256"] = meta["param_sha256"]
    return rec


def _run_child(args, kind: str, arm, out_dir: Path, tag: str) -> dict:
    env = {k: v for k, v in os.environ.items()
           if not any(s in k.upper() for s in ("TOKEN", "SECRET", "API_KEY", "PASSWORD"))}
    env["HF_HUB_OFFLINE"] = "1"
    env.pop("UNSLOTH_H3_TE_PREFETCH", None)
    if arm is not None:
        env["UNSLOTH_H3_TE_PREFETCH"] = arm
    res = out_dir / f"{args.state}_{tag}.json"
    logf = out_dir / f"{args.state}_{tag}.log"
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--child", kind, "--state", args.state,
           "--checkout", args.checkout, "--out", str(res), "--work", args.work]
    t = time.monotonic()
    with open(logf, "wb") as fh:
        try:
            rc = subprocess.run(cmd, stdout = fh, stderr = subprocess.STDOUT, env = env,
                                timeout = CHILD_TIMEOUT_S).returncode
            timed_out = False
        except subprocess.TimeoutExpired:
            rc, timed_out = None, True
    rec = {}
    if res.is_file():
        try:
            rec = json.loads(res.read_text(encoding = "utf-8"))
        except Exception as e:  # noqa: BLE001
            rec = {"parse_error": str(e)}
    rec.update({"rc": rc, "timed_out": timed_out, "wall_s": time.monotonic() - t, "tag": tag})
    if rc != 0:
        try:
            rec["log_tail"] = logf.read_text(encoding = "utf-8", errors = "replace")[-3000:]
        except OSError:
            pass
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--child", default = None)
    ap.add_argument("--work", default = None)
    args = ap.parse_args()
    if args.child:
        try:
            rec = child(args)
        except Exception as e:  # noqa: BLE001
            import traceback

            rec = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-4000:]}
        Path(args.out).write_text(json.dumps(rec, indent = 2, default = str), encoding = "utf-8")
        return 0
    out = Path(args.out)
    out_dir = out.parent / "h3pf_runs"
    out_dir.mkdir(parents = True, exist_ok = True)
    args.work = args.work or str(out.parent / "h3pf_work")
    obs: dict = {"platform": sys.platform, "idle_s": IDLE_S}
    t = time.monotonic()
    try:
        obs["weights"] = _make_weights(Path(args.work))
    except Exception as e:  # noqa: BLE001
        obs["error"] = f"weights: {type(e).__name__}: {e}"
        out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
        return 0
    obs["weights_s"] = time.monotonic() - t
    obs["natural"] = _run_child(args, "natural", None, out_dir, "natural")
    obs["has_prefetch"] = obs["natural"].get("has_prefetch")
    if obs["has_prefetch"]:
        obs["forced"] = [_run_child(args, "forced", arm, out_dir, f"forced{i}_{arm}")
                         for i, arm in enumerate(("1", "0", "0", "1"))]
    else:
        obs["_skipped"] = ["forced (no start_h3_te_prefetch in this tree)"]
    out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
