"""G564 AMD gfx1151 exclusive job: which grouped-GEMM class gives UNSLOTH_MOE_GROUPED_TRITON=1's win on the real
Qwen3.8-Flash-Next UD-IQ1_S packed LoRA, then base vs head (table edit) on it and on bf16 Qwen3-30B-A3B LoRA.
All arms: unsloth main + zoo main with the G564 measurement hook (g564_census.diff: env row override + class census).
Arm order: AA1, one arm per class found off, T1 (=1), AA2, [head, AA3], then bf16 base1, head, base2.
Writes artifacts/*.json and g564_summary.json."""
import argparse, glob, hashlib, json, os, re, shutil, subprocess, sys, threading, time

ap = argparse.ArgumentParser()
ap.add_argument("--u-sha", required=True)
ap.add_argument("--z-sha", required=True)
ap.add_argument("--repo", default="unsloth/Qwen3.8-Flash-Next-GGUF")
ap.add_argument("--quant", default="UD-IQ1_S")
ap.add_argument("--bf16-repo", default="unsloth/Qwen3-30B-A3B")
ap.add_argument("--steps", type=int, default=16)
ap.add_argument("--bf16-steps", type=int, default=12)
ap.add_argument("--min-gain", type=float, default=0.03)
args = ap.parse_args()
J = os.path.abspath(os.getcwd())
HERE = os.path.dirname(os.path.abspath(__file__))
G558 = os.path.join(os.path.dirname(HERE), "g558")
PY = sys.executable
T0 = time.time()
ART = os.path.join(J, "artifacts"); os.makedirs(ART, exist_ok=True)
S = {"args": vars(args), "arms": {}, "kprobe": {}}
ROW = '    (11, 5): {"lora": -1, "many": 0, "few": 0, "dw": 0, "dw_few": 0},\n'


def log(*a):
    print(f"[job {time.time() - T0:6.0f}s]", *a, flush=True)


def save():
    json.dump(S, open(os.path.join(ART, "g564_summary.json"), "w"), indent=1, default=str)


def sh(cmd, check=True, env=None, timeout=None):
    log("+", cmd[:400])
    p = subprocess.Popen(cmd, shell=True, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
    buf, t = [], time.time()
    killer = threading.Timer(timeout, p.kill) if timeout else None
    if killer: killer.start()
    for line in p.stdout:
        print(line, end="", flush=True); buf.append(line)
    p.wait()
    if killer: killer.cancel()
    log(f"  rc={p.returncode} ({time.time() - t:.0f}s)")
    if check and p.returncode:
        S.setdefault("errors", []).append(f"{cmd[:300]}: rc={p.returncode}"); save()
        raise SystemExit(f"FAILED: {cmd[:300]}")
    return p.returncode, "".join(buf)


# ------------------------------------------------------------------ trees
sh(f"git clone -q https://github.com/unslothai/unsloth u && git -C u checkout -q {args.u_sha} && git -C u log -1 --format='%H %s'")
sh(f"git clone -q https://github.com/unslothai/unsloth-zoo z && git -C z checkout -q {args.z_sha} && git -C z log -1 --format='%H %s'")
sh(f"{PY} -m pip install -q --no-deps --force-reinstall --no-cache-dir ./z ./u 2>&1 | tail -2", check=False)
sh(f"git clone -q z z_cen && git -C z_cen apply {HERE}/g564_census.diff && git -C z_cen diff --stat")
MU = "unsloth_zoo/temporary_patches/moe_utils.py"
assert ROW in open(f"{J}/z_cen/{MU}").read(), "ROCm (11, 5) row changed on main"


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


S["fingerprints"] = {"z": sha(f"{J}/z/{MU}"), "z_cen": sha(f"{J}/z_cen/{MU}")}
sh(f"{PY} -c 'import torch, transformers, trl, peft; print(torch.__version__, transformers.__version__, trl.__version__, peft.__version__, torch.cuda.get_device_name())'")
save()

# ------------------------------------------------------------------ downloads (both at once, before any timed arm)
DL = {}


def download(key, repo, patterns):
    t = time.time()
    rc, out = sh(f"{PY} -c \"import os; os.environ.setdefault('HF_XET_HIGH_PERFORMANCE','1'); from huggingface_hub import snapshot_download; "
                 f"p = snapshot_download('{repo}', allow_patterns={patterns!r}); print('SNAP', p)\"", check=False)
    DL[key] = {"rc": rc, "s": round(time.time() - t), "snap": [l.split(' ', 1)[1].strip() for l in out.splitlines() if l.startswith("SNAP ")]}


th = [threading.Thread(target=download, args=("gguf", args.repo, [f"{args.quant}/*"])),
      threading.Thread(target=download, args=("bf16", args.bf16_repo, ["*.json", "*.safetensors", "tokenizer*", "*.txt", "*.jinja"]))]
for t in th: t.start()
DATA = os.path.join(J, "rows.jsonl")
sh(f"{PY} -c \"import json; from datasets import load_dataset; d = load_dataset('mlabonne/FineTome-100k', split='train[:300]'); "
   f"f = open('{DATA}', 'w'); [f.write(json.dumps({{'conversations': r['conversations']}}) + chr(10)) for r in d]; f.close(); print('rows', len(d))\"")
for t in th: t.join()
S["downloads"] = DL; save()
log("DOWNLOADS", DL)
shards = sorted(glob.glob(os.path.join(DL["gguf"]["snap"][0], args.quant, "*.gguf")))
GGUF = f"{args.quant}/" + os.path.basename(shards[0])


def env_for(ztree, tag, extra=None):
    e = dict(os.environ, PYTHONPATH=f"{J}/u:{J}/{ztree}", UNSLOTH_DISABLE_AUTO_UPDATES="1",
             UNSLOTH_COMPILE_LOCATION=f"{J}/cc_{tag}", UNSLOTH_G564_CENSUS=f"{ART}/census_{tag}.json")
    e.update(extra or {})
    return e


def kprobe(tag, ztree, extra=None, shapes=None):
    out = f"{ART}/kprobe_{tag}.json"
    sh(f"{PY} -u {HERE}/kprobe.py --out {out}" + (f" --shapes '{shapes}'" if shapes else ""), env=env_for(ztree, "kp_" + tag, extra),
       check=False, timeout=1800)
    try:
        S["kprobe"][tag] = json.load(open(out))
    except Exception as e:
        S["kprobe"][tag] = {"error": repr(e)}
    save()


def census(tag):
    try:
        return json.load(open(f"{ART}/census_{tag}.json"))
    except Exception as e:
        return {"error": repr(e)}


def gguf_arm(tag, ztree="z_cen", extra=None):
    out = os.path.join(J, "runs", tag); shutil.rmtree(out, ignore_errors=True)
    rc, txt = sh(f"{PY} -u -W ignore {G558}/arm.py --name {tag} --mode packed --repo {args.repo} --gguf-file {GGUF} --data {DATA} "
                 f"--out {out} --steps {args.steps} --optim adamw_torch --no-export --no-save --no-gen",
                 env=env_for(ztree, tag, extra), check=False, timeout=4800)
    try:
        r = json.load(open(os.path.join(out, "result.json")))
    except Exception as e:
        r = {"status": "NO_RESULT", "error": repr(e)}
    if r.get("status") != "OK":
        r["log_tail"] = txt[-4000:]
    r["rc"], r["tree"], r["tree_sha"], r["census"] = rc, ztree, sha(f"{J}/{ztree}/{MU}"), census(tag)
    S["arms"][tag] = r
    json.dump(r, open(os.path.join(ART, f"{tag}.json"), "w"), indent=1, default=str); save()
    log("ARM", tag, r.get("status"), "median", r.get("step_median_s"), "losses", (r.get("losses") or [])[:8])
    return r


def bf16_arm(tag, ztree="z_cen", extra=None):
    out = os.path.join(J, "runs", tag); shutil.rmtree(out, ignore_errors=True)
    rc, txt = sh(f"{PY} -u -W ignore {HERE}/bf16_arm.py --name {tag} --repo {args.bf16_repo} --data {DATA} --out {out} "
                 f"--steps {args.bf16_steps}", env=env_for(ztree, tag, extra), check=False, timeout=3600)
    try:
        r = json.load(open(os.path.join(out, "result.json")))
    except Exception as e:
        r = {"status": "NO_RESULT", "error": repr(e)}
    if r.get("status") != "OK":
        r["log_tail"] = txt[-4000:]
    r["rc"], r["tree"], r["tree_sha"], r["census"] = rc, ztree, sha(f"{J}/{ztree}/{MU}"), census(tag)
    S["arms"][tag] = r
    json.dump(r, open(os.path.join(ART, f"{tag}.json"), "w"), indent=1, default=str); save()
    log("ARM", tag, r.get("status"), "median", r.get("step_median_s"), "losses", (r.get("losses") or [])[:8])
    return r


# ------------------------------------------------------------------ kernel probe (base auto, forced =1)
kprobe("base", "z_cen")
kprobe("t1", "z_cen", {"UNSLOTH_MOE_GROUPED_TRITON": "1"})

# ------------------------------------------------------------------ GGUF: isolate the class
aa1 = gguf_arm("G_aa1")
cen = aa1.get("census", {})
off = set()
for k, v in (cen.get("policy") or {}).items():
    if v == 0:
        off.add(k.split("|")[0])
for k in (cen.get("calls") or {}):
    if k.endswith("limit=0"):
        off.add(k.split()[0])
off.discard("lora")
S["off_kinds_seen"] = sorted(off); save()
log("OFF KINDS SEEN", sorted(off), "census", json.dumps(cen)[:3000])
kinds = sorted(off) or ["many", "dw"]
shapes = []
for k, v in (cen.get("calls") or {}).items():
    m = re.match(r"(\w+) E=(\d+) K=(\d+) N=(\d+) limit=", k)
    if m and m.group(1) in ("many", "few"):
        shapes.append(f"{m.group(2)},{m.group(3)},{m.group(4)},{max(v[2], 1)}")
if shapes:
    kprobe("base_census_shapes", "z_cen", shapes=";".join(sorted(set(shapes))[:6]))
for k in kinds:
    gguf_arm(f"G_{k}", extra={"UNSLOTH_G564_ROWS": json.dumps({k: -1})})
gguf_arm("G_t1", extra={"UNSLOTH_MOE_GROUPED_TRITON": "1"})
aa2 = gguf_arm("G_aa2")

meds = [r.get("step_median_s") for r in (aa1, aa2) if r.get("step_median_s")]
win = []
if len(meds) == 2:
    mean = sum(meds) / 2; spread = (max(meds) - min(meds)) / mean
    bar = max(args.min_gain, 2 * spread)
    gains = {k: 1 - S["arms"][f"G_{k}"]["step_median_s"] / mean for k in kinds if S["arms"][f"G_{k}"].get("step_median_s")}
    t1g = 1 - S["arms"]["G_t1"]["step_median_s"] / mean if S["arms"]["G_t1"].get("step_median_s") else None
    win = [k for k, g in gains.items() if g >= bar]
    if not win and t1g is not None and t1g >= bar:
        win = list(kinds)
    S["decision"] = {"aa_mean": mean, "aa_spread": spread, "bar": bar, "gains": gains, "t1_gain": t1g, "winners": win}
else:
    S["decision"] = {"error": "A/A arm missing", "winners": []}
save()
log("DECISION", S["decision"])

# ------------------------------------------------------------------ head = the table edit for the winners
if win:
    shutil.rmtree(f"{J}/z_head", ignore_errors=True)
    shutil.copytree(f"{J}/z_cen", f"{J}/z_head")
    s = open(f"{J}/z_head/{MU}").read()
    row = dict(lora=-1, many=0, few=0, dw=0, dw_few=0)
    for k in win:
        row[k] = -1
    new = "    (11, 5): {" + ", ".join(f'"{k}": {v}' for k, v in row.items()) + "},\n"
    s = s.replace(ROW, new); open(f"{J}/z_head/{MU}", "w").write(s)
    S["head_row"] = new.strip(); S["fingerprints"]["z_head"] = sha(f"{J}/z_head/{MU}"); save()
    kprobe("head", "z_head")
    gguf_arm("G_head", ztree="z_head")
gguf_arm("G_aa3")

# ------------------------------------------------------------------ bf16 MoE, base vs head (A/A around the head)
if DL.get("bf16", {}).get("rc") == 0:
    bf16_arm("B_base1")
    if win:
        bf16_arm("B_head", ztree="z_head")
    bf16_arm("B_base2")
    if not win:
        bf16_arm("B_t1", extra={"UNSLOTH_MOE_GROUPED_TRITON": "1"})

S["wall_s"] = round(time.time() - T0); save()
brief = {k: {x: r.get(x) for x in ("status", "error", "step_median_s", "step_p10_p90", "step0_s", "losses", "tree_sha", "train_peak_alloc_gb", "generic_calls")
             if r.get(x) is not None} for k, r in S["arms"].items()}
for k, r in S["arms"].items():
    brief[k]["census_calls"] = (r.get("census") or {}).get("calls")
    brief[k]["mem"] = (r.get("mem") or {}).get("train_peak")
print("G564_SUMMARY", json.dumps({"decision": S.get("decision"), "off": S.get("off_kinds_seen"), "head_row": S.get("head_row"),
                                  "arms": brief, "kprobe": {k: {"all_ok": v.get("all_ok"), "policy": v.get("policy")} for k, v in S["kprobe"].items()}},
                                 default=str)[:60000], flush=True)
