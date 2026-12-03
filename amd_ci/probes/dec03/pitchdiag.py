"""Item B instrumentation (dec03, gfx1151): why Z-Image-Turbo bf16 renders vary run to run with the ROCm weight pitch.

Observes only:
  * AMDCI_PAD_FILL=zero|nan fills the pad columns right after pad_weights (a read of the pad then shows: zero = no
    change, nan = NaN output);
  * weight integrity: a checksum of every eligible Linear weight before the pad, and of its [:, :K] view and of its pad
    columns after the renders (a write through a contiguity assumption shows as a changed checksum);
  * per-step hashes of the denoiser output (first differing step between processes);
  * an in-process GEMM check on the real padded weights after the renders: F.linear repeated on the render thread
    and on a fresh thread, against the contiguous copy of the same weight.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time

STATE: dict = {"pre": {}, "fill": os.environ.get("AMDCI_PAD_FILL", ""), "steps": [], "cur": None, "pad_calls": 0}


def _ck(t) -> list:
    import torch

    v = t.contiguous().view(torch.int16).to(torch.int64)
    idx = torch.arange(v.numel(), device = v.device, dtype = torch.int64).view_as(v) % 65521
    return [int(v.sum()), int((v * idx).sum() % (1 << 61))]


def _eligible(m):
    import torch

    w = getattr(m, "weight", None)
    return (type(m) is torch.nn.Linear and isinstance(w, torch.Tensor) and w.dim() == 2
            and w.device.type == "cuda" and w.dtype in (torch.bfloat16, torch.float16))


def install(rec: dict) -> None:
    from core.inference import diffusion_rocm_weight_pitch as wp

    orig = wp.pad_weights

    def pad_weights(module, logger = None, family = None):
        import torch

        STATE["pad_calls"] += 1
        names = {}
        try:
            for name, m in module.named_modules():
                if _eligible(m) and m.weight.is_contiguous():
                    names[name] = _ck(m.weight.data)
        except Exception as exc:  # noqa: BLE001
            STATE["pre_error"] = repr(exc)[:300]
        STATE["pre"] = names
        n = orig(module, logger, family = family)
        fill = STATE["fill"]
        filled = 0
        if fill in ("zero", "nan"):
            with torch.no_grad():
                for _name, m in module.named_modules():
                    if not _eligible(m):
                        continue
                    w = m.weight.data
                    N, K = w.shape
                    if w.stride(0) == K:
                        continue
                    pad = w.as_strided((N, w.stride(0) - K), (w.stride(0), 1), w.storage_offset() + K)
                    pad.fill_(0.0 if fill == "zero" else float("nan"))
                    filled += 1
            torch.cuda.synchronize()
        STATE["filled"] = filled
        return n

    wp.pad_weights = pad_weights
    rec["pitchdiag_installed"] = True


def step_hooks(dit) -> None:
    import torch

    def post(_mod, _args, out):
        if STATE["cur"] is None:
            return
        t = out[0] if isinstance(out, (tuple, list)) else getattr(out, "sample", out)
        if isinstance(t, (tuple, list)):
            t = t[0]
        try:
            if isinstance(t, torch.Tensor):
                b = t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
            else:
                b = repr(type(t)).encode()
            STATE["cur"].append(hashlib.sha256(b).hexdigest()[:10])
        except Exception as exc:  # noqa: BLE001
            STATE["cur"].append(f"err:{exc!r}"[:60])

    dit.register_forward_hook(post)


def begin(tag) -> None:
    STATE["cur"] = []
    STATE["steps"].append({"render": tag, "steps": STATE["cur"]})


def end() -> None:
    STATE["cur"] = None


def integrity(dit) -> dict:
    import torch

    out = {"checked": 0, "changed": [], "padded": 0, "missing": 0, "pad_nonfinite": 0, "pad_nonzero": 0}
    torch.cuda.synchronize()
    for name, m in dit.named_modules():
        if not _eligible(m):
            continue
        before = STATE["pre"].get(name)
        if before is None:
            out["missing"] += 1
            continue
        w = m.weight.data
        out["checked"] += 1
        if _ck(w) != before:
            out["changed"].append(name)
        N, K = w.shape
        if w.stride(0) != K:
            out["padded"] += 1
            pad = w.as_strided((N, w.stride(0) - K), (w.stride(0), 1), w.storage_offset() + K)
            out["pad_nonfinite"] += int((~torch.isfinite(pad)).sum())
            out["pad_nonzero"] += int((pad != 0).sum())
    out["changed"] = out["changed"][:40]
    return out


def gemm_check(dit, reps: int = 12, max_layers: int = 10) -> dict:
    """Same weights, same process flags: is F.linear on the padded view repeatable, equal to the contiguous copy, and
    equal from another thread?"""
    import torch
    import torch.nn.functional as F

    res = {"layers": [], "blas": None, "tunable": None}
    try:
        res["blas"] = str(torch.backends.cuda.preferred_blas_library())
    except Exception as exc:  # noqa: BLE001
        res["blas"] = repr(exc)[:100]
    try:
        tn = torch.cuda.tunable
        res["tunable"] = {"enabled": tn.is_enabled(), "tuning": tn.tuning_is_enabled(),
                          "rows": len(tn.get_results() or ())}
    except Exception as exc:  # noqa: BLE001
        res["tunable"] = repr(exc)[:100]
    seen = set()
    for name, m in dit.named_modules():
        if len(res["layers"]) >= max_layers:
            break
        if not _eligible(m):
            continue
        w = m.weight
        N, K = w.shape
        if (N, K) in seen:
            continue
        seen.add((N, K))
        row = {"name": name, "N": int(N), "K": int(K), "ld": int(w.stride(0))}
        for M in (4128, 4096):
            g = torch.Generator(device = w.device).manual_seed(1234 + M)
            x = torch.randn(M, K, device = w.device, dtype = w.dtype, generator = g)
            with torch.no_grad():
                ref = F.linear(x, w)
                diff_rep = 0
                for _ in range(reps):
                    if not torch.equal(F.linear(x, w), ref):
                        diff_rep += 1
                wc = w.detach().contiguous()
                c = F.linear(x, wc)
                box: dict = {}

                def other():
                    with torch.no_grad():
                        box["o"] = F.linear(x, w)
                        torch.cuda.synchronize()

                th = threading.Thread(target = other)
                th.start()
                th.join()
                o = box.get("o")
            torch.cuda.synchronize()
            row[f"M{M}"] = {
                "sha": hashlib.sha256(ref.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:12],
                "repeat_unequal": diff_rep,
                "contig_equal": bool(torch.equal(c, ref)),
                "contig_maxabs": float((c.float() - ref.float()).abs().max()),
                "thread_equal": None if o is None else bool(torch.equal(o, ref)),
                "thread_maxabs": None if o is None else float((o.float() - ref.float()).abs().max()),
            }
        res["layers"].append(row)
    return res


def summary() -> dict:
    return {"fill": STATE["fill"], "filled": STATE.get("filled"), "pad_calls": STATE["pad_calls"],
            "pre_n": len(STATE["pre"]), "pre_error": STATE.get("pre_error"), "steps": STATE["steps"],
            "t": time.time()}
