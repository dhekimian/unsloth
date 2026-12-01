#!/usr/bin/env python3
"""G264 restore: LoRA prepare -> hipBLASLt (default on gfx1151 Linux), then a full-finetune prepare in the same
process. Defect (base): stays hipBLASLt. Fixed (head): back to rocBLAS; a later LoRA prepare switches again."""
from __future__ import annotations
TITLE = "G264 restore: out-of-scope training after a default hipBLASLt switch gets rocBLAS back"
MODE = "differential"
NEEDS = ["rocm", "gpu"]
LT, RB = "_BlasBackend.Cublaslt", "_BlasBackend.Cublas"

def _seq(o):
    return [s.get("pref") for s in (((o or {}).get("child") or {}).get("seq") or [])]

def base_shows_defect(base):
    s = _seq(base)
    return s[:2] == [LT, LT], f"base sequence {s}"

def head_is_fixed(head):
    s = _seq(head)
    return s == [LT, RB, LT], f"head sequence {s}"

def state_is_fixed(name, o):
    if len(_seq(o)) != 3:
        return None
    return head_is_fixed(o)

def gates(obs):
    out = []
    for st in ("base", "head"):
        o = obs.get(st) or {}
        c = o.get("child") or {}
        out.append((f"{st}: child completed", c.get("stage") == "done", str(c.get("error") or c.get("log_tail") or "")[-300:]))
        out.append((f"{st}: ROCm gfx1151 torch", bool(c.get("hip")) and str(c.get("arch", "")).startswith("gfx1151"),
                    f"torch {c.get('torch')} hip {c.get('hip')} arch {c.get('arch')}"))
        ck = str(o.get("checkout", "#")).replace("\\", "/").lower()
        zf = str(c.get("zoo_file") or "").replace("\\", "/").lower()
        out.append((f"{st}: imported this state's unsloth_zoo", bool(zf) and ck in zf, zf))
        out.append((f"{st}: losses finite", all(s.get("loss_finite") for s in c.get("seq") or []) and bool(c.get("seq")), ""))
    return out

def table(obs):
    rows = ["| state | after import | LoRA | full FT | LoRA |", "|---|---|---|---|---|"]
    for st in ("base", "head"):
        c = (obs.get(st) or {}).get("child") or {}
        rows.append(f"| {st} | {c.get('pref_after_import')} | " + " | ".join(map(str, _seq(obs.get(st)))) + " |")
    return "\n".join(rows)
