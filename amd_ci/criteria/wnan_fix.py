#!/usr/bin/env python3
"""Criteria (differential) for probes/wnan_probe.py --base-plan evb --head-plan evh: Windows gfx1151 Qwen-Image-2.1
1024x1024, 8 steps, Studio Auto (int8 DiT, int8 TE), driven without main.py (the post-merge sweep's harness).
Rules fixed before the run:
  * gates: gfx1151; every arm loaded and rendered; the base `ctl` arms ran with neither PAL_DISABLE_SDMA nor
    AMD_SERIALIZE_COPY after Studio's imports, the head `ctl` arms with both (=1 / =3) set by Studio's import
    (the new path ran);
  * base shows the defect: a base `ctl` render raised "NaN or infinite latents";
  * head fixed: every head `ctl` / `ctl512` render finished (no NaN), and every 1024 head `ctl` render's pixel sha256
    equals the Windows known-good render of the same prompt / seed (run 46931380794, arms with the two variables set
    in the environment and with a per-step synchronising trace: identical shas).
The other base arms (one variable each) and the PSNR against the Linux gfx1151 render and the Windows bf16 reference
are reported, not judged."""

from __future__ import annotations

TITLE = "Windows gfx1151 Qwen-Image-2.1 1024 Auto: NaN latents without main.py's ROCm runtime defaults"
MODE = "differential"
NEEDS = ["gpu", "rocm", "windows"]
KNOWN_GOOD = {
    -1: "a35f181197f27dda1b3ee2ed8da921c5c1245de646a8f18efc1edc7e7a0c627c",
    -2: "dee290252d9becbff60eff09bfe8c260088f74ea6225824a6fc27eb737db136c",
    -3: "e7d264b1e3c1b27a7a89a495decdd64ebb34863d30ff615481a1e6f74429283f",
    -4: "47c74b9f154ccc6a567df10e3684df640ddddc9e8dbea7fd67b9eeae64991f40",
}


def _arms(o, name = None):
    arms = (o or {}).get("arms") or {}
    return {t: r for t, r in arms.items() if name is None or r.get("arm") == name}


def _rows(rec):
    return list(rec.get("warm") or []) + list(rec.get("renders") or [])


def _renv(rec):
    e = rec.get("runtime_env_after_import") or {}
    return e.get("PAL_DISABLE_SDMA"), e.get("AMD_SERIALIZE_COPY")


def gates(obs: dict) -> list:
    out = []
    for st in ("base", "head"):
        o = obs.get(st) or {}
        out.append((f"{st}: gfx1151", str((o.get("env") or {}).get("arch") or "").startswith("gfx1151"),
                    str(o.get("env"))))
        arms = _arms(o)
        out.append((f"{st}: arms ran", bool(arms), str(list(arms))))
        for tag, rec in arms.items():
            rows = _rows(rec)
            out.append((f"{st} {tag}: loaded and rendered", rec.get("load_s") is not None and bool(rows),
                        f"verdict {rec.get('verdict')} rc {rec.get('rc')} renders {len(rows)} "
                        f"error {(rec.get('error') or '')[:300]}"))
    b = [_renv(r) for r in _arms(obs.get("base"), "ctl").values()]
    h = [_renv(r) for r in _arms(obs.get("head"), "ctl").values()]
    out.append(("base ctl arms ran without the runtime defaults", bool(b) and all(x == (None, None) for x in b), str(b)))
    out.append(("head ctl arms ran with Studio's defaults (new path engaged)",
                bool(h) and all(x == ("1", "3") for x in h), str(h)))
    return out


def base_shows_defect(base: dict) -> tuple:
    nan = [(t, x.get("i")) for t, r in _arms(base, "ctl").items() for x in _rows(r) if x.get("nonfinite")]
    return bool(nan), f"base ctl NaN renders {nan}"


def head_is_fixed(head: dict) -> tuple:
    bad, mism = [], []
    for name in ("ctl", "ctl512"):
        for t, r in _arms(head, name).items():
            for x in _rows(r):
                if not x.get("ok"):
                    bad.append((t, x.get("i"), (x.get("error") or "")[:120]))
                elif name == "ctl" and KNOWN_GOOD.get(x.get("i")) != x.get("sha"):
                    mism.append((t, x.get("i"), str(x.get("sha"))[:12]))
    n = sum(len(_rows(r)) for nm in ("ctl", "ctl512") for r in _arms(head, nm).values())
    ok = n > 0 and not bad and not mism
    return ok, f"head ctl/ctl512 renders {n}, failed {bad}, sha != known-good {mism}"


def table(obs: dict) -> str:
    L = []
    for st in ("base", "head"):
        o = obs.get(st) or {}
        L.append(f"[{st}] tree {o.get('tree_sha')} env {o.get('env')}")
        for tag, rec in _arms(o).items():
            rows = _rows(rec)
            nan = [x.get("i") for x in rows if x.get("nonfinite")]
            err = [x.get("i") for x in rows if not x.get("ok") and not x.get("nonfinite")]
            s = rec.get("status") or {}
            good = [KNOWN_GOOD.get(x.get("i")) == x.get("sha") for x in rows] if (rec.get("arm_gen") or {}).get(
                "width") == 1024 and rec.get("arm") not in ("dit_bf16", "te_bf16", "bf16_ref") else "-"
            L.append(f"{tag}: NaN at {nan} of {len(rows)}, other errors {err}, known-good sha {good}, "
                     f"walls {[x.get('wall_s') for x in rows]}, tq={s.get('transformer_quant')} "
                     f"teq={s.get('text_encoder_quant')} attn={s.get('attention_backend')} "
                     f"env-after-import {_renv(rec)} arm env {rec.get('arm_env')} load {rec.get('arm_load')} "
                     f"gen {rec.get('arm_gen')} import_main {rec.get('import_main')}")
            if rec.get("verdict") != "ok":
                L.append(f"   error {(rec.get('error') or '')[:400]}")
        L.append(f"[{st}] psnr dB vs Linux gfx1151 / vs Windows bf16 ref: {o.get('psnr')}")
    return "```\n" + "\n".join(L) + "\n```"
