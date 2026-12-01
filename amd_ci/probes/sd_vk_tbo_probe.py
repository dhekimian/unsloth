#!/usr/bin/env python3
"""Probe: ggml test-backend-ops FLASH_ATTN_EXT on Vulkan0 for one unslothai/stable-diffusion.cpp state.

Observes only. Inits the ggml submodule in --checkout, applies that state's own ggml-patches series exactly as
unsloth-sd-prebuilt.yml does, builds test-backend-ops (Vulkan on, static), runs FLASH_ATTN_EXT with
GGML_VK_PIPELINE_STATS=flash_attn (names every FA pipeline compiled). Where the head carries the flip shader and
the OS is Linux, also runs with GGML_VK_FORCE_FA_FLIP=1. JSON only to --out.
"""
from __future__ import annotations

import argparse, json, os, re, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sdvk_common as C  # noqa: E402

ANSI = re.compile(r"\x1b\[[0-9;]*m")
LINE = re.compile(r"^\s+(FLASH_ATTN_EXT\(.*\)):\s+(OK|FAIL|not supported.*)\s*$")


def run_tbo(exe: Path, env: dict, extra: dict, logp: Path, timeout: int) -> dict:
    e = dict(env, GGML_VK_PIPELINE_STATS="flash_attn", **extra)
    r = C.sh([exe, "-o", "FLASH_ATTN_EXT", "-b", "Vulkan0"], timeout=timeout, env=e, tail=10**8)
    text = ANSI.sub("", r.get("out", ""))
    logp.write_text(text, encoding="utf-8", errors="replace")
    ok, fail, unsup = [], [], 0
    for ln in text.splitlines():
        m = LINE.match(ln)
        if not m:
            continue
        if m.group(2) == "OK":
            ok.append(m.group(1))
        elif m.group(2) == "FAIL":
            fail.append(m.group(1))
        else:
            unsup += 1
    pipes = sorted(set(re.findall(r"pipeline stats for (\S+?):", text)))
    summ = re.findall(r"(\d+)/(\d+) tests passed", text)
    return {"rc": r["rc"], "s": r["s"], "n_ok": len(ok), "n_fail": len(fail), "n_unsupported": unsup,
            "failed": fail, "ok_ids_hash": hash_ids(ok), "passed_line": summ[-1] if summ else None,
            "pipelines": pipes, "flip_pipelines": [p for p in pipes if "flip" in p],
            "device": [ln.strip()[:200] for ln in text.splitlines() if re.search(r"ggml_vulkan: \d+ =", ln)][:2],
            "bad": [ln.strip()[:200] for ln in text.splitlines() if C.BAD_RX.search(ln)][:10],
            "tail": text[-1500:]}


def hash_ids(ids):
    import hashlib
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--os", choices=("linux", "windows"), required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--timeout", type=int, default=5400)
    a = ap.parse_args()
    C.WIN = a.os == "windows"
    work = a.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    src = Path(a.checkout).resolve()
    logd = a.out.parent
    log = logd / f"build_{a.state}.log"
    obs: dict = {"state": a.state, "os": a.os, "runner": os.environ.get("RUNNER_NAME")}
    try:
        tc, env = C.toolchain(work, log)
        obs["toolchain"] = {k: tc.get(k) for k in ("compiler", "cmake", "ninja", "glslc_v", "missing", "vulkan_library")}
        if env is None:
            obs["error"] = "toolchain missing"
            return finish(a, obs)
        g = ["git", "-c", "core.autocrlf=false"]
        r = C.sh(g + ["submodule", "update", "--init", "--depth", "1", "ggml"], cwd=src, env=env, log=log, timeout=1800)
        if r["rc"] != 0:
            obs["error"] = "submodule init failed"
            return finish(a, obs)
        pats = sorted((src / "scripts" / "unsloth" / "ggml-patches").glob("*.patch"))
        obs["series"] = [p.name for p in pats]
        obs["series_failures"] = [p.name for p in pats if C.sh(g + ["-C", src / "ggml", "apply", f"../scripts/unsloth/ggml-patches/{p.name}"],
                                                                env=env, log=log)["rc"] != 0]
        if obs["series_failures"]:
            obs["error"] = "series did not apply"
            return finish(a, obs)
        has_flip = (src / "ggml" / "src" / "ggml-vulkan" / "vulkan-shaders" / "flash_attn_cm1_flip.comp").is_file()
        obs["has_flip_shader"] = has_flip
        b = src / "ggml" / "build_vk"
        flags = ["-DCMAKE_BUILD_TYPE=Release", "-DGGML_VULKAN=ON", "-DGGML_BUILD_TESTS=ON", "-DGGML_NATIVE=OFF",
                 "-DGGML_CCACHE=OFF", "-DBUILD_SHARED_LIBS=OFF"]
        if tc.get("vulkan_library"):
            flags.append(f"-DVulkan_LIBRARY={tc['vulkan_library']}")
        r = C.sh(["cmake", "-S", src / "ggml", "-B", b, "-G", "Ninja", *flags], timeout=900, env=env, log=log)
        obs["coopmat_glslc"] = bool(re.search(r"GL_KHR_cooperative_matrix supported by glslc",
                                              log.read_text(encoding="utf-8", errors="replace")))
        t0 = time.time()
        r = C.sh(["cmake", "--build", b, "--config", "Release", "-j", str(os.cpu_count() or 8), "--target", "test-backend-ops"],
                 timeout=5400, env=env, log=log)
        obs["build_rc"], obs["build_s"] = r["rc"], round(time.time() - t0, 1)
        exe = [p for p in b.rglob("test-backend-ops.exe" if C.WIN else "test-backend-ops") if p.is_file()]
        if r["rc"] != 0 or not exe:
            obs["error"] = "build failed: " + r["out"][-1500:]
            return finish(a, obs)
        renv = C.clean_env({"MESA_SHADER_CACHE_DIR": str(work / f"shader_cache_{a.state}"),
                            "XDG_CACHE_HOME": str(work / f"cache_{a.state}")}, base=env)
        obs["default"] = run_tbo(exe[0], renv, {}, logd / f"tbo_{a.state}_default.log", a.timeout)
        if has_flip and not C.WIN:
            obs["force_flip"] = run_tbo(exe[0], renv, {"GGML_VK_FORCE_FA_FLIP": "1"}, logd / f"tbo_{a.state}_forceflip.log", a.timeout)
            obs["force_flip_direct"] = run_tbo(exe[0], renv, {"GGML_VK_FORCE_FA_FLIP": "direct"}, logd / f"tbo_{a.state}_forcedirect.log", a.timeout)
    except Exception as e:  # noqa: BLE001
        import traceback
        obs["error"] = f"{type(e).__name__}: {e}"
        obs["tb"] = traceback.format_exc()[-3000:]
    return finish(a, obs)


def finish(a, obs) -> int:
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(obs, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
