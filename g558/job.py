"""G558 cloud job (cloud_pool.py run --script): real Qwen3.8-Flash-Next GGUF LoRA, Core + Studio, one VM.

Shipped next to it: arm.py, reload.py, studio_arm.py. Writes artifacts/*.json and prints G558_SUMMARY.
args: --phases core518,base,studio,core525,levers [--quant UD-IQ1_S] [--u-head SHA] [--z-head SHA] [--u-main SHA] [--z-main SHA]
"""
import argparse, glob, hashlib, json, os, shutil, subprocess, sys, threading, time

ap = argparse.ArgumentParser()
ap.add_argument("--phases", default="core518,base,studio,core525,levers")
ap.add_argument("--quant", default="UD-IQ1_S")
ap.add_argument("--repo", default="unsloth/Qwen3.8-Flash-Next-GGUF")
ap.add_argument("--u-head", required=True)
ap.add_argument("--z-head", required=True)
ap.add_argument("--u-main", required=True)
ap.add_argument("--z-main", required=True)
ap.add_argument("--u-ref", default="pull/21243/head")
ap.add_argument("--z-ref", default="pull/3277/head")
ap.add_argument("--steps", type=int, default=30)
ap.add_argument("--lever-steps", type=int, default=16)
ap.add_argument("--targets", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,in_proj_qkv,in_proj_z,out_proj")
ap.add_argument("--extra-levers", default="")
ap.add_argument("--skip-install", action="store_true", help="the stack (torch, transformers, ...) is already installed")
ap.add_argument("--no-llama-build", action="store_true", help="clone llama.cpp for the LoRA converter only")
ap.add_argument("--optim", default="adamw_8bit")
ap.add_argument("--a2-steps", type=int, default=0)
ap.add_argument("--b-steps", type=int, default=0)
ap.add_argument("--no-b2", action="store_true")
ap.add_argument("--lever-nocompile", action="store_true")
ap.add_argument("--z-patch", default="", help="diff applied over --z-head as tree z_patch (lever key _TREE=zpatch)")
ap.add_argument("--u-patch", default="", help="diff applied over --u-head before it is installed")
ap.add_argument("--llama-cpu", action="store_true", help="build llama.cpp for the CPU (no CUDA)")
args = ap.parse_args()
J = os.path.abspath(os.getcwd())
HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
T0 = time.time()
ART = os.path.join(J, "artifacts")
os.makedirs(ART, exist_ok=True)
S = {"args": vars(args), "arms": {}}
PH = args.phases.split(",")


def log(*a):
    print(f"[job {time.time() - T0:6.0f}s]", *a, flush=True)


def save():
    json.dump(S, open(os.path.join(ART, "g558_summary.json"), "w"), indent=1, default=str)


def sh(cmd, check=True, env=None, timeout=None, quiet=False):
    log("+", cmd[:400])
    p = subprocess.Popen(cmd, shell=True, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
    buf, t = [], time.time()
    killer = None
    if timeout:
        killer = threading.Timer(timeout, p.kill); killer.start()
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


# ------------------------------------------------------------------ llama.cpp (converter for the LoRA export + a CUDA build for one smoke)
build = {}


def build_llama():
    t = time.time()
    try:
        subprocess.run("git clone -q --depth 1 https://github.com/ggml-org/llama.cpp lcpp", shell=True, check=True, cwd=J)
        build["commit"] = subprocess.run("git -C lcpp log -1 --format='%H %cd'", shell=True, cwd=J, text=True, capture_output=True).stdout.strip()
        if args.no_llama_build:
            build["rc"] = "skipped"; return
        dev = "-DGGML_CUDA=OFF -DGGML_NATIVE=ON" if args.llama_cpu else "-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native"
        r = subprocess.run(f"cmake -S lcpp -B lcpp/build {dev} -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF "
                           "-DCMAKE_BUILD_TYPE=Release > lcpp_cmake.log 2>&1 && cmake --build lcpp/build -j 16 --target llama-completion "
                           "llama-perplexity > lcpp_build.log 2>&1", shell=True, cwd=J)
        build["rc"] = r.returncode
        if r.returncode != 0 and args.llama_cpu:
            # No toolchain on the host: the release's prebuilt Ubuntu x64 CPU binaries.
            import urllib.request
            rel = json.load(urllib.request.urlopen("https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"))
            asset = next(a for a in rel["assets"] if "bin-ubuntu-x64" in a["name"] and a["name"].endswith((".zip", ".tar.gz")))
            build["prebuilt"] = asset["browser_download_url"]
            q = subprocess.run(f"mkdir -p lcpp_bin && cd lcpp_bin && curl -sL -o a '{asset['browser_download_url']}' && "
                               f"(unzip -q a || tar -xzf a) && d=$(dirname $(find $PWD -name llama-perplexity -type f | head -1)) && "
                               f"mkdir -p ../lcpp/build && rm -rf ../lcpp/build/bin && ln -sfn $d ../lcpp/build/bin && ls ../lcpp/build/bin | head",
                               shell=True, cwd=J, text=True, capture_output=True)
            print(q.stdout[-1500:], q.stderr[-1500:], flush=True)
            build["rc"] = q.returncode
    except Exception as e:
        build["rc"] = -1; build["error"] = repr(e)
    build["s"] = round(time.time() - t)


bt = threading.Thread(target=build_llama, daemon=True)
bt.start()

# ------------------------------------------------------------------ python stack: pinned commits, fresh inodes
if not args.skip_install:
    sh(f"{PY} -m pip install -q 'transformers==5.18.0' 'trl==1.19.0' 'peft==0.22.0' datasets accelerate 'gguf>=0.19' bitsandbytes "
       f"sentencepiece protobuf hf_transfer hf_xet tyro torchao einops psutil msgspec cut_cross_entropy 2>&1 | tail -3", check=False)
for name, url, ref, sha in (("u_head", "https://github.com/unslothai/unsloth", args.u_ref, args.u_head),
                            ("z_head", "https://github.com/unslothai/unsloth-zoo", args.z_ref, args.z_head),
                            ("u_main", "https://github.com/unslothai/unsloth", "main", args.u_main),
                            ("z_main", "https://github.com/unslothai/unsloth-zoo", "main", args.z_main)):
    sh(f"git clone -q {url} {name} && git -C {name} fetch -q origin {ref} && git -C {name} checkout -q {sha} && git -C {name} log -1 --format='%H %s'")
if args.u_patch:
    sh(f"git -C u_head apply {HERE}/{args.u_patch} && git -C u_head diff --stat")
sh(f"{PY} -m pip install -q --no-deps --force-reinstall --no-cache-dir ./z_head ./u_head 2>&1 | tail -2", check=False)
if args.z_patch:
    sh(f"git clone -q z_head z_patch && git -C z_patch apply {HERE}/{args.z_patch} && git -C z_patch diff --stat")


def fp(tree):
    out = {}
    for f in ("unsloth/models/gguf_packed.py", "unsloth/models/loader.py", "unsloth_zoo/compiler.py", "unsloth_zoo/frozen_table_store.py"):
        p = os.path.join(J, tree, f)
        if os.path.exists(p):
            out[f] = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
    return out


S["fingerprints"] = {t: fp(t) for t in ("u_head", "z_head", "u_main", "z_main", "z_patch")}
sh(f"{PY} -c 'import torch, transformers, trl, peft; print(torch.__version__, transformers.__version__, trl.__version__, peft.__version__, torch.cuda.get_device_name())'")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv; free -g; df -h / | tail -1; nproc", check=False)
save()

# ------------------------------------------------------------------ weights into the HF cache (the user's repo-id call reads them there)
t = time.time()
_, dl = sh(f"{PY} -c \"import os; os.environ.setdefault('HF_XET_HIGH_PERFORMANCE','1'); from huggingface_hub import snapshot_download; "
           f"p = snapshot_download('{args.repo}', allow_patterns=['{args.quant}/*']); print('SNAP', p)\"")
S["download_s"] = round(time.time() - t)
snap = [l.split(" ", 1)[1].strip() + "/" + args.quant for l in dl.splitlines() if l.startswith("SNAP ")]
shards = sorted(glob.glob(os.path.join(snap[0], "*.gguf"))) if snap else []
S["shards"] = [(os.path.basename(p), os.path.getsize(os.path.realpath(p))) for p in shards]
GGUF = f"{args.quant}/" + os.path.basename(shards[0]) if shards else f"{args.quant}/Qwen3.8-Flash-Next-{args.quant}-00001-of-00003.gguf"
S["gguf_file"] = GGUF
log("GGUF", GGUF, S["shards"], "download", S["download_s"], "s")

# ------------------------------------------------------------------ small chat dataset (FineTome, sharegpt rows)
DATA = os.path.join(J, "rows.jsonl")
sh(f"{PY} -c \"import json; from datasets import load_dataset; d = load_dataset('mlabonne/FineTome-100k', split='train[:300]'); "
   f"f = open('{DATA}', 'w'); [f.write(json.dumps({{'conversations': r['conversations']}}) + chr(10)) for r in d]; f.close(); print('rows', len(d))\"")
save()


def env_for(tree_u, tree_z, tag, extra=None):
    e = dict(os.environ, PYTHONPATH=f"{J}/{tree_u}:{J}/{tree_z}", UNSLOTH_DISABLE_AUTO_UPDATES="1",
             UNSLOTH_COMPILE_LOCATION=f"{J}/cc_{tag}", UNSLOTH_LLAMA_CPP_PATH=f"{J}/lcpp")
    e.update(extra or {})
    return e


def run_arm(tag, mode, tree="head", steps=None, extra_env=None, flags="", timeout=4800):
    out = os.path.join(J, "runs", tag)
    shutil.rmtree(out, ignore_errors=True)
    tu, tz = {"head": ("u_head", "z_head"), "main": ("u_main", "z_main"), "zpatch": ("u_head", "z_patch")}[tree]
    rc, txt = sh(f"{PY} -u -W ignore {HERE}/arm.py --name {tag} --mode {mode} --repo {args.repo} --gguf-file {GGUF} --data {DATA} "
                 f"--out {out} --steps {steps or args.steps} --targets {args.targets} --optim {args.optim} {flags}",
                 env=env_for(tu, tz, tag, extra_env), check=False, timeout=timeout)
    try:
        r = json.load(open(os.path.join(out, "result.json")))
    except Exception as e:
        r = {"status": "NO_RESULT", "error": repr(e), "tail": txt[-3000:]}
    r["rc"] = rc
    if r.get("status") != "OK":
        r["log_tail"] = txt[-4000:]
    S["arms"][tag] = r
    json.dump(r, open(os.path.join(ART, f"{tag}.json"), "w"), indent=1, default=str)
    save()
    return out, r


def run_reload(tag, out, explicit=False):
    ad = os.path.join(out, "adapter")
    if not os.path.isdir(ad):
        return
    key = "reload_explicit" if explicit else "reload"
    extra = f" --gguf-file {GGUF}" if explicit else ""
    rc, txt = sh(f"{PY} -u -W ignore {HERE}/reload.py --adapter {ad} --ref {out}/ref_logits.pt --out {out}/{key}.json{extra}",
                 env=env_for("u_head", "z_head", tag + "_" + key), check=False, timeout=2400)
    try:
        r = json.load(open(f"{out}/{key}.json"))
    except Exception as e:
        r = {"status": "NO_RESULT", "error": repr(e), "tail": txt[-3000:]}
    S["arms"][tag][key] = r
    json.dump(S["arms"][tag], open(os.path.join(ART, f"{tag}.json"), "w"), indent=1, default=str)
    save()


def llama_smoke(tag, out):
    bt.join()
    S["llama_build"] = dict(build)
    lora = sorted(glob.glob(os.path.join(out, "lora_gguf", "*.gguf")))
    if build.get("rc") != 0 or not lora or not shards:
        if build.get("rc") != 0:
            sh(f"tail -30 {J}/lcpp_build.log {J}/lcpp_cmake.log", check=False)
        return
    res = {}
    for k, extra in (("base", ""), ("lora", f"--lora {lora[0]}")):
        rc, txt = sh(f"{J}/lcpp/build/bin/llama-completion -m {shards[0]} {extra} -ngl 999 -n 48 --temp 0 -no-cnv "
                     f"-p 'Explain in two sentences why the sky is blue.' 2>&1 | tail -25", check=False, timeout=900)
        res[k] = {"rc": rc, "tail": txt[-1500:]}
    S["arms"][tag]["llama_cpp"] = res
    json.dump(S["arms"][tag], open(os.path.join(ART, f"{tag}.json"), "w"), indent=1, default=str)
    save()


# ------------------------------------------------------------------ phases
if "core518" in PH:
    out, r = run_arm("A1_tf518_dense", "dense")
    if r.get("status") != "OK" and "out of memory" in (r.get("error", "") + r.get("log_tail", "")).lower():
        log("A1 OOM with experts: retry r16 attention + GDN only")
        args.targets = "q_proj,k_proj,v_proj,o_proj,in_proj_qkv,in_proj_z,out_proj"
        out, r = run_arm("A1b_tf518_dense_noexp", "dense")
    run_reload("A1_tf518_dense" if "A1_tf518_dense" in S["arms"] and S["arms"]["A1_tf518_dense"].get("status") == "OK" else "A1b_tf518_dense_noexp", out)
    llama_smoke(list(S["arms"])[-1], out)
    run_arm("A2_tf518_packed", "packed", steps=args.a2_steps or None)
if "base" in PH:
    run_arm("A0_tf518_dense_main", "dense", tree="main", steps=2, flags="--no-export --no-save --no-gen", timeout=1800)
    run_arm("A0p_tf518_packed_main", "packed", tree="main", steps=2, flags="--no-export --no-save --no-gen", timeout=2400)
if "studio" in PH:
    if not args.skip_install:
        rc, txt = sh(f"{PY} -m pip install -q -r u_head/studio/backend/requirements/studio.txt 2>&1 | tail -3", check=False)
        sh(f"{PY} -m pip install -q 'transformers==5.18.0' 'trl==1.19.0' 'peft==0.22.0' 2>&1 | tail -2", check=False)
    e = env_for("u_head", "z_head", "studio", {"UNSLOTH_STUDIO_HOME": f"{J}/studio_home"})
    rc, txt = sh(f"{PY} -u -W ignore {HERE}/studio_arm.py --backend-dir {J}/u_head/studio/backend --repo {args.repo} "
                 f"--variant {args.quant} --data {DATA} --out {ART}/studio.json", env=e, check=False, timeout=5400)
    try:
        S["arms"]["studio"] = json.load(open(f"{ART}/studio.json"))
    except Exception as ex:
        S["arms"]["studio"] = {"status": "NO_RESULT", "error": repr(ex), "tail": txt[-4000:]}
    save()
if "export_exp" in PH:
    # Expert LoRA export on the real model, then llama.cpp (base GGUF + LoRA GGUF) perplexity vs PyTorch's.
    PPL = os.path.join(J, "ppl_text.txt")
    sh(f"{PY} -c \"import json; rows=[json.loads(l) for l in open('{DATA}')][200:300]; "
       f"open('{PPL}','w').write(chr(10).join(m['value'] for r in rows for m in r['conversations']))\"")
    out, r = run_arm("E1_tf518_dense_exp", "dense", steps=args.a2_steps or 6, flags=f"--ppl-file {PPL} --ppl-chunks 8 --no-gen")
    bt.join()
    S["llama_build"] = dict(build)
    lora = sorted(glob.glob(os.path.join(out, "lora_gguf", "*.gguf")))
    res = {"lora_files": [(os.path.basename(p), os.path.getsize(p)) for p in lora]}
    if build.get("rc") == 0 and lora and shards:
        for k, extra in (("base", ""), ("lora", f"--lora {lora[0]}")):
            rc, txt = sh(f"{J}/lcpp/build/bin/llama-perplexity -m {shards[0]} {extra} -f {PPL} -c 512 -b 512 --chunks 8 "
                         f"-t $(nproc) 2>&1 | grep -E 'Final estimate|error|failed|lora|adapter|load_tensors' | tail -12", check=False, timeout=5400)
            m = [l for l in txt.splitlines() if "Final estimate" in l]
            res[k] = {"rc": rc, "final": m[-1] if m else None, "tail": txt[-1500:]}
            save()
        rc, txt = sh(f"{J}/lcpp/build/bin/llama-completion -m {shards[0]} --lora {lora[0]} -n 32 --temp 0 -no-cnv -t $(nproc) "
                     f"-p 'Explain in two sentences why the sky is blue.' 2>/dev/null | tail -5", check=False, timeout=1800)
        res["gen_lora"] = txt[-800:]
    elif build.get("rc") != 0:
        sh(f"tail -30 {J}/lcpp_build.log {J}/lcpp_cmake.log", check=False)
    S["arms"]["E1_tf518_dense_exp"]["llama_cpp"] = res
    json.dump(S["arms"]["E1_tf518_dense_exp"], open(os.path.join(ART, "E1_tf518_dense_exp.json"), "w"), indent=1, default=str)
    save()
if "small" in PH:
    full_targets = args.targets
    args.targets = "q_proj,k_proj,v_proj,o_proj,in_proj_qkv,in_proj_z,out_proj"
    out, r = run_arm("S1_tf518_dense_attn", "dense", steps=4)
    run_reload("S1_tf518_dense_attn", out)
    run_reload("S1_tf518_dense_attn", out, explicit=True)
    args.targets = full_targets
if "core525" in PH:
    sh(f"{PY} -m pip install -q 'transformers==5.25.1' 2>&1 | tail -2", check=False)
    sh(f"{PY} -c 'import torch, transformers; print(torch.__version__, transformers.__version__)'", check=False)
    out, r = run_arm("B1_tf525_dense", "dense", steps=args.b_steps or None)
    run_reload("B1_tf525_dense", out)
    if not args.no_b2:
        run_arm("B2_tf525_packed", "packed", steps=args.b_steps or None, flags="--no-export")
if "levers" in PH:
    fl = "--no-export --no-save --no-gen"
    run_arm("L_aa1", "packed", steps=args.lever_steps, flags="--no-export --no-save --gen-repeat 3")
    run_arm("L_aa2", "packed", steps=args.lever_steps, flags=fl)
    for spec in [x for x in args.extra_levers.split(";") if x]:
        tag, kv = spec.split(":", 1)
        ev = dict(p.split("=", 1) for p in kv.split(","))
        run_arm(tag, "packed", tree=ev.pop("_TREE", "head"), steps=args.lever_steps, flags=fl, extra_env=ev)
    auto_mode = None
    for tb in S["arms"]["L_aa1"].get("tables", []):
        auto_mode = tb.get("mode")
    for alt in [m for m in ("gpu", "disk", "ram") if m != auto_mode][:2]:
        run_arm(f"L_table_{alt}", "packed", steps=args.lever_steps, flags=fl, extra_env={"UNSLOTH_FROZEN_TABLE": alt})
    run_arm("L_aa3", "packed", steps=args.lever_steps, flags=fl)
    if args.lever_nocompile:
        run_arm("L_nocompile", "packed", steps=args.lever_steps, flags=fl, extra_env={"UNSLOTH_COMPILE_DISABLE": "1"})

S["wall_s"] = round(time.time() - T0)
save()
brief = {}
for k, r in S["arms"].items():
    brief[k] = {x: r.get(x) for x in ("status", "error", "load_s", "step_median_s", "step0_s", "losses", "trainable_params", "load_notes", "tables",
                                      "gen", "mem", "lora_gguf", "reload", "reload_explicit", "llama_cpp", "gather_bench", "wall_s", "step_s", "events", "gpu_used_peak_mib")
                if r.get(x) is not None}
    if "lora_gguf" in brief[k]:
        brief[k]["lora_gguf"] = {x: brief[k]["lora_gguf"].get(x) for x in ("ok", "error", "files", "s")}
print("G558_SUMMARY", json.dumps({"download_s": S.get("download_s"), "gguf": GGUF, "llama_build": S.get("llama_build"), "arms": brief}, default=str)[:60000], flush=True)
