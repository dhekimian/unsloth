#!/usr/bin/env python3
"""bf16 non-causal attention at Studio's 1024^2 DiT joint sequences, head dim 128, batch 1, on this gfx1151:

  studio   the checkout's Studio attention as a diffusion load configures it (apply_attention_backend on this GPU, then
           diffusers dispatch_attention_fn on [B, S, H, D]): torch SDPA (AOTriton) with Studio's gfx1151 k/v copies
  sdpa_bhsd  torch SDPA on contiguous [B, H, S, D] (no copies; the kernel alone)
  flash    flash_attn.flash_attn_func on [B, S, H, D] (Linux: Studio's ROCm flash candidate, Triton AMD backend)
  rocke    rocKE dispatch_attention(...).bind_torch on the same strided [B, S, H, D] tensors (no copies)

Accuracy: max abs and rel L2 vs an fp32 reference of the same bf16 inputs. Timing: interleaved, rotating order, each
sample = --inner calls between two events, median of --reps. rocKE first-call (JIT through comgr) time is recorded.
Writes JSON to --out after every shape.

  python attn_bench.py --backend <checkout>/studio/backend --rocke-root <rocke> --out attn.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("ROCKE_CPP_QUIET_FALLBACK", "1")

# (label, heads, tokens): 1024^2 = 4096 image tokens plus the text stream.
SHAPES = (
    ("FLUX.2 klein 4B (4096+512)", 24, 4608),
    ("FLUX.3 klein (4096+256)", 24, 4352),
    ("Qwen-Image-2.1 (4096+128)", 32, 4224),
    ("Z-Image-Turbo (4096+128)", 30, 4224),
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required = True)
    ap.add_argument("--rocke-root", default = "")
    ap.add_argument("--out", required = True)
    ap.add_argument("--reps", type = int, default = 9)
    ap.add_argument("--inner", type = int, default = 5)
    ap.add_argument("--no-flash", action = "store_true")
    a = ap.parse_args()
    out = Path(a.out)
    rec: dict = {"shapes": [], "platform": sys.platform}

    def save():
        out.write_text(json.dumps(rec, indent = 1, default = str), encoding = "utf-8")

    if sys.platform.startswith("linux") and not a.no_flash:
        os.environ.setdefault("FLASH_ATTENTION_TRITON_AMD_ENABLE", "TRUE")
    sys.path.insert(0, a.backend)
    try:
        import torch
        import torch.nn.functional as F

        rec["torch"] = torch.__version__
        rec["hip"] = getattr(torch.version, "hip", None)
        props = torch.cuda.get_device_properties(0)
        rec["arch"] = (getattr(props, "gcnArchName", "") or "").split(":")[0]
        rec["cus"] = int(getattr(props, "multi_processor_count", 0) or 0)
    except Exception as exc:  # noqa: BLE001
        rec["error"] = repr(exc)[:500]
        save()
        return 0
    dev = torch.device("cuda", 0)
    dt = torch.bfloat16

    dispatch = None
    try:
        from types import SimpleNamespace

        from core.inference import diffusion_attention as da
        from diffusers.models.attention_dispatch import (
            AttentionBackendName,
            _AttentionBackendRegistry,
            dispatch_attention_fn,
        )

        target = SimpleNamespace(device = "cuda", torch_device = "cuda:0", ordinal = 0, dtype = dt)
        rec["studio_engaged"] = da.apply_attention_backend(SimpleNamespace(), None, target = target)
        native = _AttentionBackendRegistry._backends[AttentionBackendName.NATIVE]
        rec["studio_native_contig_kv_wrapper"] = bool(getattr(native, "_unsloth_rocm_contiguous_kv", False))
        try:
            rec["studio_auto_select"] = str(da.select_attention_backend(target, None, speed_active = True))
        except Exception as exc:  # noqa: BLE001
            rec["studio_auto_select"] = "error " + repr(exc)[:200]
        rec["sdp_flags"] = {"flash": torch.backends.cuda.flash_sdp_enabled(),
                            "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
                            "math": torch.backends.cuda.math_sdp_enabled()}
        dispatch = dispatch_attention_fn
    except Exception as exc:  # noqa: BLE001
        rec["studio_error"] = repr(exc)[:500]
        rec["studio_tb"] = traceback.format_exc()[-2000:]

    flash = None
    if not a.no_flash:
        try:
            import flash_attn

            rec["flash_attn"] = getattr(flash_attn, "__version__", "?")
            flash = flash_attn.flash_attn_func
        except Exception as exc:  # noqa: BLE001
            rec["flash_attn"] = "not importable: " + repr(exc)[:200]

    rk = None
    if a.rocke_root:
        try:
            root = Path(a.rocke_root)
            # rocKE's library roots are top-level packages named kernels / builders / dispatch / benchmarks; a Studio
            # venv also carries Hugging Face's ``kernels`` package, which shadows rocKE's unless these come first.
            shadow = {}
            for name in ("kernels", "builders", "dispatch", "benchmarks"):
                try:
                    import importlib.util as _iu

                    spec = _iu.find_spec(name)
                    if spec is not None:
                        shadow[name] = str(spec.origin or list(spec.submodule_search_locations or []))[-160:]
                except Exception as exc:  # noqa: BLE001
                    shadow[name] = "find_spec error " + repr(exc)[:100]
            rec["rocke_shadowed_names"] = shadow
            for mod in [m for m in sys.modules if m.split(".")[0] in ("kernels", "builders", "dispatch", "benchmarks")]:
                sys.modules.pop(mod, None)
            sys.path.insert(0, str(root / "library"))
            sys.path.insert(0, str(root / "platform" / "python"))
            t0 = time.perf_counter()
            from dispatch.attention import AttentionMaskType, AttentionRequest, dispatch_attention

            rk = (AttentionMaskType, AttentionRequest, dispatch_attention)
            rec["rocke_import_s"] = round(time.perf_counter() - t0, 3)
            try:
                from rocke.core.lower_llvm import _resolve_llvm_flavor

                rec["rocke_llvm_flavor"] = _resolve_llvm_flavor()
            except Exception as exc:  # noqa: BLE001
                rec["rocke_llvm_flavor"] = "error " + repr(exc)[:200]
            try:
                from rocke.runtime import comgr as _cg

                for fn in ("loaded_library_path", "library_path", "comgr_library_path"):
                    f = getattr(_cg, fn, None)
                    if callable(f):
                        rec["rocke_comgr"] = str(f())[-200:]
                        break
            except Exception as exc:  # noqa: BLE001
                rec["rocke_comgr"] = "error " + repr(exc)[:200]
        except Exception as exc:  # noqa: BLE001
            rec["rocke_error"] = repr(exc)[:500]
            rec["rocke_tb"] = traceback.format_exc()[-2000:]
    save()

    D = 128
    for label, H, S in SHAPES:
        row: dict = {"label": label, "H": H, "S": S, "D": D, "arms": {}, "acc": {}}
        try:
            g = torch.Generator(device = dev).manual_seed(1000 + H + S)
            # [B, S, H, D] views of one projection output, as a diffusers processor hands them over
            q, k, v = (torch.randn(1, S, H * D, device = dev, dtype = dt, generator = g).view(1, S, H, D)
                       for _ in range(3))
            qh, kh, vh = (t.permute(0, 2, 1, 3).contiguous() for t in (q, k, v))
            scale = D ** -0.5
            arms = {}
            if dispatch is not None:
                arms["studio"] = lambda: dispatch(q, k, v)
            arms["sdpa_bhsd"] = lambda: F.scaled_dot_product_attention(qh, kh, vh)
            if flash is not None:
                arms["flash"] = lambda: flash(q, k, v, softmax_scale = scale)
            if rk is not None:
                try:
                    MT, Req, disp = rk
                    req = Req(batch = 1, nhead_q = H, nhead_k = H, seqlen_q = S, seqlen_k = S, hdim_q = D, hdim_v = D,
                              arch = rec["arch"] or "gfx1151", dtype = "bf16", mask_type = MT.NO_MASK, layout = "dense",
                              tensor_layout = "bshd", num_cus = rec["cus"] or 0)
                    sel = disp(req)
                    row["rocke_kernel"] = sel.spec.kernel_name()
                    o_rk = torch.empty_like(q)
                    t0 = time.perf_counter()
                    binding = sel.bind_torch({"q": q, "k": k, "v": v, "out": o_rk}, fence = False,
                                             softmax_scale = scale)
                    stream = torch.cuda.current_stream().cuda_stream
                    binding.launch(stream = stream)
                    torch.cuda.synchronize()
                    row["rocke_first_call_s"] = round(time.perf_counter() - t0, 3)

                    def _rk(binding = binding, o = o_rk, stream = stream):
                        binding.launch(stream = stream)
                        return o

                    arms["rocke"] = _rk
                except Exception as exc:  # noqa: BLE001
                    row["rocke_error"] = repr(exc)[:600]
                    row["rocke_tb"] = traceback.format_exc()[-2500:]
            # outputs, as [B, S, H, D] fp32
            outs = {}
            with torch.no_grad():
                for nm, fn in arms.items():
                    try:
                        o = fn()
                        torch.cuda.synchronize()
                        o = o.permute(0, 2, 1, 3) if nm == "sdpa_bhsd" else o
                        outs[nm] = o.float()
                    except Exception as exc:  # noqa: BLE001
                        row["arms"][nm] = {"error": repr(exc)[:400]}
                for nm in list(arms):
                    if nm not in outs:
                        arms.pop(nm)
                # fp32 reference, a few heads at a time
                ref = torch.empty(1, S, H, D, device = dev, dtype = torch.float32)
                for h0 in range(0, H, 4):
                    sl = slice(h0, min(H, h0 + 4))
                    r = F.scaled_dot_product_attention(qh[:, sl].float(), kh[:, sl].float(), vh[:, sl].float())
                    ref[:, :, sl] = r.permute(0, 2, 1, 3)
                rn = float(ref.norm())
                for nm, o in outs.items():
                    d = o - ref
                    row["acc"][nm] = {"max_abs": round(float(d.abs().max()), 5),
                                      "rel_l2": float(d.norm() / rn),
                                      "finite": bool(torch.isfinite(o).all())}
                del outs, ref
                torch.cuda.empty_cache()
                # timing
                times = {nm: [] for nm in arms}
                names = list(arms)
                for nm in names:  # warm
                    for _ in range(2):
                        arms[nm]()
                torch.cuda.synchronize()
                for rep in range(a.reps):
                    order = names[rep % len(names):] + names[:rep % len(names)]
                    for nm in order:
                        s, e = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
                        torch.cuda.synchronize()
                        s.record()
                        for _ in range(a.inner):
                            arms[nm]()
                        e.record()
                        torch.cuda.synchronize()
                        times[nm].append(s.elapsed_time(e) / a.inner)
                for nm, ts in times.items():
                    med = statistics.median(ts)
                    row["arms"][nm] = {"ms": round(med, 4), "spread": round((max(ts) - min(ts)) / med, 4),
                                       "tflops": round(4.0 * S * S * D * H / (med * 1e-3) / 1e12, 2)}
                ms = {nm: row["arms"][nm]["ms"] for nm in times}
                inc = [nm for nm in ("studio", "flash") if nm in ms]
                if "rocke" in ms and inc:
                    best = min(inc, key = lambda nm: ms[nm])
                    row["incumbent_best"] = best
                    row["rocke_vs_best_incumbent"] = round(ms[best] / ms["rocke"], 4)
                    if "studio" in ms:
                        row["rocke_vs_studio"] = round(ms["studio"] / ms["rocke"], 4)
                    if "sdpa_bhsd" in ms:
                        row["rocke_vs_sdpa_bhsd"] = round(ms["sdpa_bhsd"] / ms["rocke"], 4)
            arms = {}
            torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001
            row["error"] = repr(exc)[:600]
            row["traceback"] = traceback.format_exc()[-2500:]
        rec["shapes"].append(row)
        save()
        print("SHAPE", json.dumps({x: row.get(x) for x in ("label", "arms", "acc", "rocke_vs_best_incumbent",
                                                            "error", "rocke_error")}), flush = True)
    rec["done"] = True
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
