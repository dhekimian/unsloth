#!/usr/bin/env python3
"""PR 19776 cell: one Studio checkout (base or head), one process. Observes only; writes JSON to --out.

Records the raw readings the shared-pool cap uses (HIP free/total, available RAM, DirectX registry
carve-out, WDDM dedicated+shared usage), then calls the real LlamaCppBackend._get_gpu_memory_torch
and _get_gpu_memory, timing each call and counting PowerShell spawns and carve-out reads.

Scenarios:
  real      nothing patched.
  ramhold   real, after this process commits and touches RAM so available RAM drops below HIP free
            (the cap binds with real readings; the head's carve-out reader engages on real hardware).
  reporter  issue #19768's host: registry carve-out patched to 32 GiB and available RAM to 17002 MiB;
            HIP and the WDDM counters stay real.
Optional sizing (--gguf): Studio's own _fit_context_to_vram / _select_gpus fed each usable reading.
Optional real load (--load, with --gguf): LlamaCppBackend.load_model, then the launched argv + context.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import traceback

SPAWNS: list[str] = []
_orig_popen_init = subprocess.Popen.__init__


def _counting_init(self, args, *a, **k):
    try:
        s = args if isinstance(args, str) else " ".join(str(x) for x in args)
    except Exception:
        s = repr(args)
    SPAWNS.append(s[:240])
    return _orig_popen_init(self, args, *a, **k)


subprocess.Popen.__init__ = _counting_init  # type: ignore[method-assign]


def _ps_count() -> int:
    return sum(1 for s in SPAWNS if "powershell" in s.lower() or "pwsh" in s.lower())


def _timed(fn, *a, **k):
    ps0, n0 = _ps_count(), len(SPAWNS)
    t0 = time.perf_counter()
    try:
        val, err = fn(*a, **k), None
    except Exception as e:  # noqa: BLE001
        val, err = None, f"{type(e).__name__}: {e}"
    return {
        "value": val,
        "error": err,
        "seconds": round(time.perf_counter() - t0, 3),
        "powershell_spawns": _ps_count() - ps0,
        "spawns": len(SPAWNS) - n0,
    }


def _jsonable(v):
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, (set, frozenset)):
        return sorted(_jsonable(x) for x in v)
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, float):
        return round(v, 3)
    return v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend-dir", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--scenario", choices = ("real", "ramhold", "reporter"), default = "real")
    ap.add_argument("--ramhold-margin-gib", type = float, default = 8.0)
    ap.add_argument("--gguf", default = None)
    ap.add_argument("--load", action = "store_true")
    ap.add_argument("--gguf-size-bytes", type = int, default = None, help = "model size when --gguf is a header-only range download")
    ap.add_argument("--sizes-gib", default = "8,16,24,32,40,48")
    args = ap.parse_args()
    args.out = os.path.abspath(args.out)
    if args.gguf:
        args.gguf = os.path.abspath(args.gguf)

    obs: dict = {"scenario": args.scenario, "backend_dir": args.backend_dir}
    held = []
    try:
        backend = os.path.abspath(args.backend_dir)
        sys.path.insert(0, backend)
        os.chdir(backend)
        obs["platform"] = {
            "system": platform.system(),
            "machine": platform.machine(),
            "release": platform.release(),
            "python": sys.version.split()[0],
        }
        import torch  # noqa: F401

        obs["torch"] = {
            "version": torch.__version__,
            "hip": getattr(torch.version, "hip", None),
            "cuda": getattr(torch.version, "cuda", None),
            "cuda_available": bool(torch.cuda.is_available()),
        }
        if torch.cuda.is_available():
            obs["torch"]["device_name"] = torch.cuda.get_device_name(0)
            f, t = torch.cuda.mem_get_info(0)
            obs["torch"]["mem_get_info_mib"] = [f // 2**20, t // 2**20]
            obs["torch"]["props_total_mib"] = torch.cuda.get_device_properties(0).total_memory // 2**20
            try:
                obs["torch"]["gcn_arch"] = torch.cuda.get_device_properties(0).gcnArchName
            except Exception:
                pass

        from core.inference.llama_cpp import LlamaCppBackend as B
        import core.inference.llama_cpp as L

        obs["has_new_reader"] = hasattr(B, "_windows_apu_carve_out_free_mib")
        import psutil

        if args.scenario == "ramhold" and torch.cuda.is_available():
            from utils.hardware import trusted_mem_get_info

            hip_free_mib = trusted_mem_get_info(0)[0] // 2**20
            avail0 = psutil.virtual_memory().available // 2**20
            target = hip_free_mib - int(args.ramhold_margin_gib * 1024)
            need = avail0 - target
            obs["ramhold"] = {"hip_free_mib": hip_free_mib, "avail_before_mib": avail0, "target_avail_mib": target}
            if need > 0:
                chunk = 256 * 2**20
                for _ in range(int(need * 2**20 // chunk) + 1):
                    b = bytearray(chunk)
                    b[:: 4096] = b"\x01" * len(b[:: 4096])
                    held.append(b)
                    if psutil.virtual_memory().available // 2**20 <= target:
                        break
            obs["ramhold"]["held_mib"] = len(held) * 256
            obs["ramhold"]["avail_after_mib"] = psutil.virtual_memory().available // 2**20

        if args.scenario == "reporter":
            B._igpu_dedicated_memory_bytes = staticmethod(lambda *a, **k: 32 * 1024**3)
            B._available_system_memory_mib = staticmethod(lambda: 17002)
            obs["patched"] = ["_igpu_dedicated_memory_bytes=32GiB", "_available_system_memory_mib=17002"]

        # Count carve-out reads (head only): wraps the reader, keeps its behaviour.
        reads = {"calls": 0}
        if obs["has_new_reader"]:
            B._WINDOWS_APU_CARVE_OUT_FREE = None
            _orig_reader = B._windows_apu_carve_out_free_mib

            def _counted():
                reads["calls"] += 1
                return _orig_reader()

            B._windows_apu_carve_out_free_mib = staticmethod(_counted)

        obs["readings"] = {
            "psutil_available_mib": psutil.virtual_memory().available // 2**20,
            "psutil_total_mib": psutil.virtual_memory().total // 2**20,
            "available_system_memory_mib": B._available_system_memory_mib(),
            "rocm_unified_ids": _jsonable(_timed(B._rocm_unified_memory_gpu_ids)),
            "integrated_cuda_ids": _jsonable(_timed(B._integrated_cuda_gpu_ids)),
            "registry_carve_out_bytes": _jsonable(_timed(B._igpu_dedicated_memory_bytes, rocm_fallback = False)),
            "wddm_used_bytes": _jsonable(_timed(B._windows_apu_gpu_used_bytes))
            if hasattr(B, "_windows_apu_gpu_used_bytes")
            else None,
        }
        if torch.cuda.is_available():
            from utils.hardware import trusted_mem_get_info

            tf, tt = trusted_mem_get_info(0)
            obs["readings"]["trusted_mem_get_info_mib"] = [tf // 2**20, tt // 2**20]
        if obs["has_new_reader"]:
            B._WINDOWS_APU_CARVE_OUT_FREE = None
            obs["readings"]["carve_out_free_mib_cold"] = _jsonable(_timed(_orig_reader))
            obs["readings"]["carve_out_free_mib_warm"] = _jsonable(_timed(_orig_reader))
            B._WINDOWS_APU_CARVE_OUT_FREE = None
        reads["calls"] = 0

        torch_calls = []
        for i in range(3):
            hip_free = None
            if torch.cuda.is_available():
                from utils.hardware import trusted_mem_get_info

                hip_free = trusted_mem_get_info(0)[0] // 2**20
            avail_b = B._available_system_memory_mib()
            r = _timed(B._get_gpu_memory_torch, None, True)
            avail_a = B._available_system_memory_mib()
            r["carve_out_reads_so_far"] = reads["calls"]
            r["hip_free_mib"] = hip_free
            r["avail_before_mib"], r["avail_after_mib"] = avail_b, avail_a
            if hip_free is not None and avail_b is not None:
                try:
                    r["ram_cap_usable_mib"] = [
                        L._apply_igpu_host_reserve_mib(min(hip_free, a), True) for a in (avail_b, avail_a)
                    ]
                except Exception as e:  # noqa: BLE001
                    r["ram_cap_usable_error"] = repr(e)
            torch_calls.append(_jsonable(r))
        obs["get_gpu_memory_torch"] = torch_calls
        binary = None
        try:
            binary = B._find_llama_server_binary()
        except Exception as e:  # noqa: BLE001
            obs["binary_error"] = repr(e)
        obs["llama_server_binary"] = binary
        try:
            obs["binary_is_vulkan"] = bool(binary and B._is_vulkan_backend(binary))
        except Exception:
            obs["binary_is_vulkan"] = None
        r = _timed(B._get_gpu_memory, binary, for_llama_server = True)
        r["carve_out_reads_so_far"] = reads["calls"]
        obs["get_gpu_memory"] = _jsonable(r)

        rows = torch_calls[0]["value"] or []
        sizing = {}
        if rows:
            idx, free_mib, total_mib = rows[0]
            sel = {}
            for gib in [float(x) for x in args.sizes_gib.split(",") if x]:
                picked = _timed(
                    B._select_gpus, int(gib * 1024**3), [(idx, free_mib)], total_by_idx = {idx: total_mib}
                )
                sel[str(gib)] = _jsonable(picked["value"]) if picked["error"] is None else picked["error"]
            sizing["select_gpus_by_model_gib"] = sel
            if args.gguf and os.path.exists(args.gguf):
                b = B()
                b._read_gguf_metadata(args.gguf)
                size = args.gguf_size_bytes or os.path.getsize(args.gguf)
                native = b._context_length or 32768
                sizing["gguf"] = {"path": args.gguf, "bytes": size, "native_ctx": native}
                fit = _timed(b._fit_context_to_vram, native, free_mib, size)
                sizing["fit_context_to_vram"] = _jsonable(fit)
                gsel = _timed(B._select_gpus, size, [(idx, free_mib)], total_by_idx = {idx: total_mib})
                sizing["select_gpus_gguf"] = _jsonable(gsel["value"]) if gsel["error"] is None else gsel["error"]
        obs["sizing"] = sizing

        if args.load and args.gguf:
            reads["calls"] = 0
            ps0 = _ps_count()
            b = B()
            intent = L.GgufLoadIntent(
                model_identifier = "pr19776-probe",
                gguf_path = args.gguf,
                n_ctx = 0,
                max_seq_length_auto_derived = True,
            )
            t0 = time.perf_counter()
            try:
                ok = b.load_model(intent)
                err = None
            except Exception as e:  # noqa: BLE001
                ok, err = False, f"{type(e).__name__}: {e}"
            load = {
                "ok": bool(ok),
                "error": err,
                "seconds": round(time.perf_counter() - t0, 2),
                "carve_out_reads": reads["calls"],
                "powershell_spawns": _ps_count() - ps0,
                "context_length": getattr(b, "context_length", None),
            }
            proc = getattr(b, "_process", None)
            argv = getattr(proc, "args", None) if proc is not None else None
            if argv is not None:
                argv = [str(x) for x in argv] if not isinstance(argv, str) else argv.split()
                load["argv"] = argv
                for flag in ("-c", "--ctx-size", "-ngl", "--gpu-layers", "--n-gpu-layers", "--fit", "-fit", "--n-cpu-moe"):
                    if flag in argv:
                        load[f"flag{flag}"] = argv[argv.index(flag) + 1]
            obs["load"] = load
            try:
                b.unload_model()
            except Exception as e:  # noqa: BLE001
                obs["load"]["unload_error"] = repr(e)
        obs["carve_out_reads_total"] = reads["calls"]
        obs["powershell_spawns_total"] = _ps_count()
        obs["powershell_spawn_cmds"] = [s for s in SPAWNS if "powershell" in s.lower()][:12]
        obs["status"] = "ok"
    except Exception as e:  # noqa: BLE001
        obs["status"] = "error"
        obs["error"] = f"{type(e).__name__}: {e}"
        obs["traceback"] = traceback.format_exc()[-4000:]
    with open(args.out, "w", encoding = "utf-8") as fh:
        json.dump(_jsonable(obs), fh, indent = 1, default = str)
    del held
    return 0


if __name__ == "__main__":
    sys.exit(main())
