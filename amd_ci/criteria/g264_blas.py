#!/usr/bin/env python3
"""G264: UNSLOTH_ROCM_PREFER_ROCBLAS honoured both ways on gfx1151, and hipBLASLt as the Core training default there.

Defect (base): UNSLOTH_ROCM_PREFER_ROCBLAS=0 leaves torch on rocBLAS (torch 2.11's own gfx1151 default), so the knob
cannot select hipBLASLt. Fixed (head): after prepare_model_for_training, =0 -> hipBLASLt, =1 -> rocBLAS, unset ->
hipBLASLt on gfx1151, TORCH_BLAS_PREFER_HIPBLASLT=1 / =0 pins win. Route = preferred_blas_library() after prepare.
The timing / parity matrix is reported in the table, not judged here."""
from __future__ import annotations

TITLE = "G264: rocBLAS vs hipBLASLt route for Core training on gfx1151"
MODE = "differential"
NEEDS = ["rocm", "gpu", "exclusive_gpu"]
LT, RB = "_BlasBackend.Cublaslt", "_BlasBackend.Cublas"


def _route(o, case):
    r = ((o or {}).get("routes") or {}).get(case) or {}
    return r.get("pref_after_prepare")


def _med(xs):
    xs = sorted(xs)
    n = len(xs)
    return None if not n else (xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2]))


def base_shows_defect(base):
    got = _route(base, "pr0")
    return got == RB, f"base UNSLOTH_ROCM_PREFER_ROCBLAS=0 -> {got}"


def head_is_fixed(head):
    want = {"pr0": LT, "pr1": RB, "default": LT, "pin1": LT, "pin0": RB}
    got = {k: _route(head, k) for k in want}
    bad = {k: v for k, v in got.items() if v != want[k]}
    return not bad, f"routes {got}" + (f"; wrong {bad}" if bad else "")


def state_is_fixed(name, o):
    if not (o or {}).get("routes"):
        return None
    return head_is_fixed(o)


def gates(obs):
    out = []
    for st in ("base", "head"):
        o = obs.get(st) or {}
        env = ((o.get("env") or {}).get("env")) or {}
        out.append((f"{st}: built its environment", not (o.get("env") or {}).get("error"),
                    str((o.get("env") or {}).get("error") or env)[:300]))
        out.append((f"{st}: ROCm gfx1151 torch", bool(env.get("hip")) and str(env.get("arch", "")).startswith("gfx1151"),
                    f"torch {env.get('torch')} hip {env.get('hip')} arch {env.get('arch')}"))
        rs = o.get("routes") or {}
        done = [k for k, r in rs.items() if r.get("stage") == "done" and r.get("pref_after_prepare")]
        out.append((f"{st}: every route case ran", len(rs) == 5 and len(done) == 5,
                    "; ".join(f"{k}:{r.get('stage')}/{r.get('error', '')}"[:120] for k, r in rs.items())))
        zf = [str(((r.get("versions") or {}).get("unsloth_zoo_file")) or "") for r in rs.values()]
        ck = str(o.get("checkout", "#")).replace("\\", "/").lower()
        out.append((f"{st}: imported this state's unsloth_zoo", bool(zf) and all(ck in z.replace("\\", "/").lower() for z in zf),
                    zf[0] if zf else "none"))
    return out


def _arm_meds(C, arm):
    return [r["median_step_s"] for r in C.get("runs") or [] if r.get("arm") == arm and r.get("median_step_s")]


def table(obs):
    h = obs.get("head") or {}
    rows = ["| cell | R runs | R median s | R A/A spread | P median s | P spread | P gain vs R | L (1 run) gain vs R | R loss0 - fp32 | "
            "P loss0 - fp32 | R grad rel_l2 vs fp32 | P grad rel_l2 vs fp32 | P vs R grad rel_l2 | L vs P grads | warmup0 R / P s | CK JIT lines |",
            "|" + "---|" * 16]
    groups = [("", h.get("matrix") or {})] + [(f"{k} ", (v or {}).get("matrix") or {}) for k, v in (h.get("alt") or {}).items()]
    for label, M in groups:
        for spec, C in M.items():
            R, L, P = _arm_meds(C, "R"), _arm_meds(C, "L"), _arm_meds(C, "P")
            mr, ml, mp = _med(R), _med(L), _med(P)
            sp = lambda xs: (max(xs) - min(xs)) / _med(xs) if xs else None  # noqa: E731

            def first(arm, key, sub = None):
                for r in C.get("runs") or []:
                    if r.get("arm") == arm:
                        v = r.get(key)
                        return (v or {}).get(sub) if sub else v
                return None
            w0 = lambda arm: (first(arm, "warmup_s") or [None])[0]  # noqa: E731
            jit = sum(r.get("ck_jit_lines") or 0 for r in C.get("runs") or [])
            lp = C.get("grads_L_vs_P")
            rows.append(f"| {label}{spec} | {len(R)} | {mr} | {sp(R)} | {mp} | {sp(P)} | "
                        f"{(mr / mp - 1) if mr and mp else None} | {(mr / ml - 1) if mr and ml else None} | "
                        f"{first('R', 'step1_vs_fp32', 'loss_abs_diff')} | {first('P', 'step1_vs_fp32', 'loss_abs_diff')} | "
                        f"{first('R', 'step1_vs_fp32', 'rel_l2')} | {first('P', 'step1_vs_fp32', 'rel_l2')} | "
                        f"{(C.get('grads_vs_R') or {}).get('P')} | {lp[0] if isinstance(lp, list) and lp else lp} | "
                        f"{w0('R')} / {w0('P')} | {jit} |")
    rows.append("")
    rows.append("| state | case | pref after import | pref after prepare | GEMM ms | UserArgs GEMM ms |")
    rows.append("|---|---|---|---|---|---|")
    for st in ("base", "head"):
        for case, r in ((obs.get(st) or {}).get("routes") or {}).items():
            rows.append(f"| {st} | {case} | {r.get('pref_after_import')} | {r.get('pref_after_prepare')} | "
                        f"{r.get('gemm_kernel_ms')} | {r.get('userargs_gemm_ms')} |")
    return "\n".join(rows)
