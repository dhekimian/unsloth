"""G565b cloud job (cloud_pool.py run --script): real unsloth/Qwen4-35B-A3B-GGUF LoRA, Core + Studio + LoRA GGUF export.

Shipped next to it: arm.py, reload.py, studio_arm.py. Writes artifacts/*.json and prints G565_SUMMARY.
--plan "TAG:MODE:QUANT:TF:STEPS[:FLAGS];..."  MODE dense|packed; TF a pip spec key (526 | main | 518); FLAGS joined by '+'
  special FLAGS tokens: reload (plain adapter_dir reload after the arm), ppl (llama.cpp perplexity base vs LoRA), tree=X
--studio QUANT runs Studio's worker last.
"""
import argparse, glob, hashlib, json, os, shutil, subprocess, sys, threading, time

ap = argparse.ArgumentParser()
ap.add_argument("--plan", required=True)
ap.add_argument("--repo", default="unsloth/Qwen4-35B-A3B-GGUF")
ap.add_argument("--u-sha", required=True)
ap.add_argument("--z-sha", required=True)
ap.add_argument("--u-ref", default="main")
ap.add_argument("--z-ref", default="main")
ap.add_argument("--u-patch", default="")
ap.add_argument("--z-patch", default="")
ap.add_argument("--targets", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,in_proj_qkv,in_proj_z,out_proj")
ap.add_argument("--optim", default="adamw_8bit")
ap.add_argument("--studio", default="")
ap.add_argument("--studio-steps", type=int, default=6)
ap.add_argument("--llama", default="cuda", help="cuda | cpu | none")
ap.add_argument("--skip-install", action="store_true", help="the stack (torch, trl, peft, ...) is already installed")
args = ap.parse_args()
J = os.path.abspath(os.getcwd())
HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
T0 = time.time()
ART = os.path.join(J, "artifacts")
os.makedirs(ART, exist_ok=True)
S = {"args": vars(args), "arms": {}}
TF = {"526": "transformers==5.26.0", "518": "transformers==5.18.0",
      "main": "git+https://github.com/huggingface/transformers"}


def log(*a):
    print(f"[job {time.time() - T0:6.0f}s]", *a, flush=True)


def save():
    json.dump(S, open(os.path.join(ART, "g565_summary.json"), "w"), indent=1, default=str)


def sh(cmd, check=True, env=None, timeout=None, quiet=False):
    log("+", cmd[:400])
    p = subprocess.Popen(cmd, shell=True, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
    buf, t = [], time.time()
    killer = threading.Timer(timeout, p.kill) if timeout else None
    if killer:
        killer.start()
    for line in p.stdout:
        if not quiet and "hf-to-gguf:blk." not in line:
            print(line, end="", flush=True)
        buf.append(line)
    p.wait()
    if killer:
        killer.cancel()
    out = "".join(buf)
    log(f"  rc={p.returncode} ({time.time() - t:.0f}s)")
    if check and p.returncode != 0:
        S.setdefault("errors", []).append(f"{cmd[:300]}: rc={p.returncode} {out[-1500:]}")
        save()
        raise SystemExit(f"FAILED: {cmd[:300]}")
    return p.returncode, out


# ------------------------------------------------------------------ llama.cpp (converter for the LoRA export + perplexity)
build = {}


def build_llama():
    t = time.time()
    try:
        subprocess.run("git clone -q --depth 1 https://github.com/ggml-org/llama.cpp lcpp", shell=True, check=True, cwd=J)
        build["commit"] = subprocess.run("git -C lcpp log -1 --format='%H %cd'", shell=True, cwd=J, text=True, capture_output=True).stdout.strip()
        if args.llama == "none":
            build["rc"] = "skipped"; return
        for dev in (["-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native"] if args.llama == "cuda" else []) + ["-DGGML_CUDA=OFF -DGGML_NATIVE=ON"]:
            shutil.rmtree(os.path.join(J, "lcpp", "build"), ignore_errors=True)
            r = subprocess.run(f"cmake -S lcpp -B lcpp/build {dev} -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF "
                               "-DCMAKE_BUILD_TYPE=Release > lcpp_cmake.log 2>&1 && cmake --build lcpp/build -j $(nproc) --target llama-completion "
                               "llama-perplexity > lcpp_build.log 2>&1", shell=True, cwd=J)
            build["rc"], build["dev"] = r.returncode, dev
            if r.returncode == 0:
                break
            build.setdefault("failed", []).append(dev)
            subprocess.run(f"tail -15 {J}/lcpp_build.log {J}/lcpp_cmake.log", shell=True)
    except Exception as e:
        build["rc"] = -1; build["error"] = repr(e)
    build["s"] = round(time.time() - t)


bt = threading.Thread(target=build_llama, daemon=True)
bt.start()

# ------------------------------------------------------------------ python stack: pinned commits, fresh inodes
cur_tf = [None]


def install_tf(key):
    if cur_tf[0] == key:
        return
    sh(f"{PY} -m pip install -q '{TF[key]}' 2>&1 | tail -2", check=False)
    sh(f"{PY} -c 'import torch, transformers; print(torch.__version__, transformers.__version__)'", check=False)
    cur_tf[0] = key


if not args.skip_install:
    sh(f"{PY} -m pip install -q 'trl==1.19.0' 'peft==0.22.0' datasets accelerate 'gguf>=0.19' bitsandbytes "
       f"sentencepiece protobuf hf_transfer hf_xet tyro torchao einops psutil msgspec cut_cross_entropy 2>&1 | tail -3", check=False)
for name, url, ref, sha in (("u_head", "https://github.com/unslothai/unsloth", args.u_ref, args.u_sha),
                            ("z_head", "https://github.com/unslothai/unsloth-zoo", args.z_ref, args.z_sha)):
    sh(f"git clone -q {url} {name} && git -C {name} fetch -q origin {ref} && git -C {name} checkout -q {sha} && git -C {name} log -1 --format='%H %s'")
if args.u_patch:
    sh(f"git -C u_head apply {HERE}/{args.u_patch} && git -C u_head diff --stat")
if args.z_patch:
    sh(f"git -C z_head apply {HERE}/{args.z_patch} && git -C z_head diff --stat")
sh(f"{PY} -m pip install -q --no-deps --force-reinstall --no-cache-dir ./z_head ./u_head 2>&1 | tail -2", check=False)
# Unpatched copies of the same commits: arms flagged `base` run them (PYTHONPATH first, own compile dir).
sh("git clone -q u_head u_base && git -C u_base checkout -q -- . && git clone -q z_head z_base && git -C z_base checkout -q -- . "
   "&& git -C u_base diff --stat && git -C z_base diff --stat")


def fp(tree):
    out = {}
    for f in ("unsloth/models/gguf_packed.py", "unsloth/models/gguf_packed_archs.py", "unsloth/models/loader.py", "unsloth/save.py",
              "unsloth_zoo/compiler.py", "unsloth_zoo/frozen_table_store.py"):
        p = os.path.join(J, tree, f)
        if os.path.exists(p):
            out[f] = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
    return out


S["fingerprints"] = {t: fp(t) for t in ("u_head", "z_head", "u_base", "z_base")}
sh("nvidia-smi --query-gpu=name,memory.total --format=csv; free -g; df -h / | tail -1; nproc", check=False)
save()

# ------------------------------------------------------------------ weights into the HF cache (the user's repo-id call reads them there)
GG = {}


def fetch(quant):
    if quant in GG:
        return GG[quant]
    t = time.time()
    _, dl = sh(f"{PY} -c \"import os; os.environ.setdefault('HF_XET_HIGH_PERFORMANCE','1'); from huggingface_hub import snapshot_download; "
               f"p = snapshot_download('{args.repo}', allow_patterns=['{quant}/*']); print('SNAP', p)\"")
    snap = [l.split(" ", 1)[1].strip() + "/" + quant for l in dl.splitlines() if l.startswith("SNAP ")]
    shards = sorted(glob.glob(os.path.join(snap[0], "*.gguf")))
    GG[quant] = {"gguf": f"{quant}/" + os.path.basename(shards[0]), "shards": shards, "download_s": round(time.time() - t),
                 "sizes": [(os.path.basename(p), os.path.getsize(os.path.realpath(p))) for p in shards]}
    S.setdefault("downloads", {})[quant] = {k: v for k, v in GG[quant].items() if k != "shards"}
    log("GGUF", GG[quant])
    save()
    return GG[quant]


# ------------------------------------------------------------------ small chat dataset (FineTome, sharegpt rows) + held-out PPL text
DATA = os.path.join(J, "rows.jsonl")
PPL = os.path.join(J, "ppl_text.txt")
sh(f"{PY} -c \"import json; from datasets import load_dataset; d = load_dataset('mlabonne/FineTome-100k', split='train[:300]'); "
   f"f = open('{DATA}', 'w'); [f.write(json.dumps({{'conversations': r['conversations']}}) + chr(10)) for r in d]; f.close(); print('rows', len(d))\"")
sh(f"{PY} -c \"import json; rows=[json.loads(l) for l in open('{DATA}')][200:300]; "
   f"open('{PPL}','w').write(chr(10).join(m['value'] for r in rows for m in r['conversations']))\"")
save()


def env_for(tag, extra=None, tree="head"):
    e = dict(os.environ, PYTHONPATH=f"{J}/u_{tree}:{J}/z_{tree}", UNSLOTH_DISABLE_AUTO_UPDATES="1",
             UNSLOTH_COMPILE_LOCATION=f"{J}/cc_{tag}", UNSLOTH_LLAMA_CPP_PATH=f"{J}/lcpp")
    e.update(extra or {})
    return e


def dumpart(tag):
    json.dump(S["arms"][tag], open(os.path.join(ART, f"{tag}.json"), "w"), indent=1, default=str)
    save()


def run_arm(tag, mode, quant, steps, flags, timeout=5400, tree="head"):
    g = fetch(quant)
    out = os.path.join(J, "runs", tag)
    shutil.rmtree(out, ignore_errors=True)
    rc, txt = sh(f"{PY} -u -W ignore {HERE}/arm.py --name {tag} --mode {mode} --repo {args.repo} --gguf-file {g['gguf']} --data {DATA} "
                 f"--out {out} --steps {steps} --targets {args.targets} --optim {args.optim} {flags}",
                 env=env_for(tag, tree=tree), check=False, timeout=timeout)
    try:
        r = json.load(open(os.path.join(out, "result.json")))
    except Exception as e:
        r = {"status": "NO_RESULT", "error": repr(e)}
    r["rc"] = rc
    if r.get("status") != "OK":
        r["log_tail"] = txt[-5000:]
    S["arms"][tag] = r
    dumpart(tag)
    return out, r


def run_reload(tag, out):
    ad = os.path.join(out, "adapter")
    if not os.path.isdir(ad):
        return
    rc, txt = sh(f"{PY} -u -W ignore {HERE}/reload.py --adapter {ad} --ref {out}/ref_logits.pt --out {out}/reload.json",
                 env=env_for(tag + "_reload"), check=False, timeout=2400)
    try:
        r = json.load(open(f"{out}/reload.json"))
    except Exception as e:
        r = {"status": "NO_RESULT", "error": repr(e), "tail": txt[-3000:]}
    S["arms"][tag]["reload"] = r
    dumpart(tag)


def run_ppl(tag, out, quant):
    bt.join()
    S["llama_build"] = dict(build)
    shards = GG[quant]["shards"]
    lora = sorted(glob.glob(os.path.join(out, "lora_gguf", "*.gguf")))
    res = {"lora_files": [(os.path.basename(p), os.path.getsize(p)) for p in lora]}
    if build.get("rc") == 0 and lora:
        ngl = "-ngl 999" if "CUDA=ON" in build.get("dev", "") else ""
        for k, extra in (("base", ""), ("lora", f"--lora {lora[0]}")):
            rc, txt = sh(f"{J}/lcpp/build/bin/llama-perplexity -m {shards[0]} {extra} {ngl} -f {PPL} -c 512 -b 512 --chunks 8 "
                         f"-t $(nproc) 2>&1 | grep -E 'Final estimate|error|failed|lora|adapter|does not exist' | tail -12", check=False, timeout=3600)
            m = [l for l in txt.splitlines() if "Final estimate" in l]
            res[k] = {"rc": rc, "final": m[-1] if m else None, "tail": txt[-1500:]}
            save()
        rc, txt = sh(f"{J}/lcpp/build/bin/llama-completion -m {shards[0]} --lora {lora[0]} {ngl} -n 32 --temp 0 -no-cnv -t $(nproc) "
                     f"-p 'Explain in two sentences why the sky is blue.' 2>&1 | tail -8", check=False, timeout=1800)
        res["gen_lora"] = txt[-1200:]
    elif build.get("rc") != 0:
        sh(f"tail -30 {J}/lcpp_build.log {J}/lcpp_cmake.log", check=False)
    S["arms"][tag]["llama_cpp"] = res
    dumpart(tag)


# ------------------------------------------------------------------ plan
for spec in [x for x in args.plan.split(";") if x]:
    parts = spec.split(":")
    tag, mode, quant, tfk, steps = parts[:5]
    toks = parts[5].split("+") if len(parts) > 5 and parts[5] else []
    install_tf(tfk)
    flags = []
    if "ppl" in toks:
        flags.append(f"--ppl-file {PPL} --ppl-chunks 8")
    for t in toks:
        if t.startswith("--"):
            flags.append(t)
    out, r = run_arm(tag, mode, quant, int(steps), " ".join(flags), tree="base" if "base" in toks else "head")
    if "reload" in toks and r.get("status") == "OK":
        run_reload(tag, out)
    if "ppl" in toks:
        run_ppl(tag, out, quant)

if args.studio:
    g = fetch(args.studio)
    if not args.skip_install:
        rc, txt = sh(f"{PY} -m pip install -q -r u_head/studio/backend/requirements/studio.txt 2>&1 | tail -3", check=False)
    install_tf("518")
    sh(f"{PY} -m pip install -q 'trl==1.19.0' 'peft==0.22.0' 2>&1 | tail -2", check=False)
    e = env_for("studio", {"UNSLOTH_STUDIO_HOME": f"{J}/studio_home"})
    rc, txt = sh(f"{PY} -u -W ignore {HERE}/studio_arm.py --backend-dir {J}/u_head/studio/backend --repo {args.repo} "
                 f"--variant {args.studio} --data {DATA} --steps {args.studio_steps} --out {ART}/studio.json", env=e, check=False, timeout=5400)
    try:
        S["arms"]["studio"] = json.load(open(f"{ART}/studio.json"))
    except Exception as ex:
        S["arms"]["studio"] = {"status": "NO_RESULT", "error": repr(ex), "tail": txt[-4000:]}
    save()
    loras = sorted(glob.glob(f"{J}/studio_home/outputs/**/*-lora-*.gguf", recursive=True))
    bt.join()
    if loras and build.get("rc") == 0:
        ngl = "-ngl 999" if "CUDA=ON" in build.get("dev", "") else ""
        rc, txt = sh(f"{J}/lcpp/build/bin/llama-completion -m {g['shards'][0]} --lora {loras[0]} {ngl} -n 32 --temp 0 -no-cnv -t $(nproc) "
                     f"-p 'Explain in two sentences why the sky is blue.' 2>&1 | grep -vE '^llama_model_loader|^print_info|^load_tensors' | tail -12",
                     check=False, timeout=1800)
        S["arms"]["studio"]["llama_cpp_lora"] = {"file": os.path.basename(loras[0]), "rc": rc, "tail": txt[-2000:]}
        save()

S["wall_s"] = round(time.time() - T0)
save()
brief = {}
for k, r in S["arms"].items():
    brief[k] = {x: r.get(x) for x in ("status", "error", "versions", "load_s", "step_median_s", "step_p10_p90", "step0_s", "losses", "trainable_params",
                                      "load_notes", "census", "tables", "gen", "mem", "lora_gguf", "reload", "llama_cpp", "ppl_base", "ppl_lora",
                                      "ref_repeat_max_abs", "ref_adapter_effect_max_abs", "wall_s", "events", "gpu_used_peak_mib", "preflight",
                                      "gguf_file", "architecture", "block_reason", "transformers_ready", "config", "output_files", "step_s")
                if r.get(x) is not None}
    if "lora_gguf" in brief[k]:
        brief[k]["lora_gguf"] = {x: brief[k]["lora_gguf"].get(x) for x in ("ok", "error", "files", "s")}
    if r.get("status") not in ("OK", "complete"):
        brief[k]["log_tail"] = (r.get("log_tail") or r.get("traceback") or r.get("stack") or "")[-2500:]
print("G565_SUMMARY", json.dumps({"downloads": S.get("downloads"), "llama_build": S.get("llama_build"), "fingerprints": S["fingerprints"],
                                  "arms": brief}, default=str)[:80000], flush=True)
