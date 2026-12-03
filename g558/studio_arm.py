"""G558: Studio's GGUF training path, headless: the route's GGUF preflight (resolve_training_gguf +
gguf_training_block_reason + gguf_training_transformers_ready), the route's worker config, and Studio's real
training worker (run_training_process in a spawned process, as the parent runs it).

usage: studio_arm.py --backend-dir <u>/studio/backend --repo R --variant UD-IQ1_S --data rows.jsonl --out out.json
"""
import argparse, json, multiprocessing as mp, os, subprocess, sys, threading, time, traceback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend-dir", required=True)
    ap.add_argument("--repo", default="unsloth/Qwen3.8-Flash-Next-GGUF")
    ap.add_argument("--variant", default="UD-IQ1_S")
    ap.add_argument("--data", required=True)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--ga", type=int, default=2)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--gguf-path", default="", help="a local .gguf (first shard): Studio's local-folder selection")
    args = ap.parse_args()
    args.out = os.path.abspath(args.out)
    data = os.path.abspath(args.data)
    sys.path.insert(0, args.backend_dir)
    os.chdir(args.backend_dir)
    R = {"status": "init", "events": []}
    peak = {"gpu_used_mib": 0}

    def gpu_sampler():
        while True:
            try:
                o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
                peak["gpu_used_mib"] = max(peak["gpu_used_mib"], int(o.split()[0]))
            except Exception:
                pass
            time.sleep(1)

    threading.Thread(target=gpu_sampler, daemon=True).start()
    try:
        from utils.models.gguf_training import gguf_architecture, gguf_training_block_reason, resolve_training_gguf
        from utils.transformers_version import gguf_training_transformers_ready
        from core.training.training import _build_training_worker_config
        from core.training.worker import run_training_process

        if args.gguf_path:
            args.repo = os.path.dirname(os.path.abspath(args.gguf_path))
            gguf_file = resolve_training_gguf(args.repo, None, None)
        else:
            gguf_file = resolve_training_gguf(args.repo, args.variant, None)
        R["gguf_file"] = gguf_file
        R["architecture"] = gguf_architecture(gguf_file) if gguf_file else None
        R["block_reason"] = gguf_training_block_reason(gguf_file) if gguf_file else "not found"
        R["transformers_ready"] = gguf_training_transformers_ready()
        print("PREFLIGHT", json.dumps({k: R[k] for k in ("gguf_file", "architecture", "block_reason", "transformers_ready")}, default=str), flush=True)
        if gguf_file is None or R["block_reason"]:
            raise RuntimeError(f"preflight refused: {R['block_reason']}")
        home = os.environ.get("UNSLOTH_STUDIO_HOME", os.path.expanduser("~/.unsloth/studio"))
        out_dir = os.path.join(home, "outputs", "g558_flash_gguf")
        values = {
            "model_name": args.repo,
            "model_format": "gguf",
            "gguf_file": gguf_file,
            "training_type": "LoRA/QLoRA",
            "load_in_4bit": False,  # the route sets this for every GGUF run
            "max_seq_length": args.seq,
            "local_datasets": [data],
            "hf_dataset": "",
            "format_type": "sharegpt",
            "max_steps": args.steps,
            "batch_size": args.batch,
            "gradient_accumulation_steps": args.ga,
            "warmup_steps": 0,
            "learning_rate": "2e-4",
            "lora_r": 16,
            "lora_alpha": 16,
            "random_seed": 3407,
            "output_dir": out_dir,
            "save_steps": 0,
            "allow_external_output_dir": True,
            "model_known_cached": True,
        }
        config = _build_training_worker_config(values)
        R["config"] = {k: config.get(k) for k in ("model_name", "model_format", "gguf_file", "load_in_4bit", "max_seq_length", "optim",
                                                  "target_modules", "lora_r", "packing", "train_on_completions", "gradient_checkpointing")}
        ctx = mp.get_context("spawn")
        events, stops = ctx.Queue(), ctx.Queue()
        proc = ctx.Process(target=run_training_process, kwargs={"event_queue": events, "stop_queue": stops, "config": config}, daemon=False)
        t0 = time.time()
        proc.start()
        losses, step_t, last = {}, [], None
        R["status"] = "timeout"
        while time.time() - t0 < args.timeout:
            try:
                ev = events.get(timeout=2)
            except Exception:
                if not proc.is_alive():
                    R["status"] = f"worker_exit_{proc.exitcode}"
                    break
                continue
            kind = ev.get("type")
            if kind != "progress":
                e = {k: str(v)[:1500] for k, v in ev.items() if k in ("type", "error", "message", "status", "output_dir", "status_message")}
                R["events"].append(e)
                print("EVENT", json.dumps(e)[:1600], flush=True)
            else:
                step, loss = ev.get("step"), ev.get("loss")
                msg = ev.get("status_message")
                if msg and (not R["events"] or R["events"][-1].get("status_message") != msg):
                    R["events"].append({"type": "progress", "status_message": str(msg)[:400]})
                    print("PROGRESS", str(msg)[:400], flush=True)
                if step and loss is not None and step not in losses:
                    losses[step] = loss
                    now = time.time()
                    if last is not None:
                        step_t.append(round(now - last, 2))
                    last = now
                    print(f"step {step} loss {loss}", flush=True)
            if kind in ("complete", "error"):
                R["status"] = kind
                if kind == "error":
                    print("ERROR:", ev.get("error"), ev.get("stack", ""), flush=True)
                    R["stack"] = str(ev.get("stack", ""))[-5000:]
                break
        proc.join(timeout=600)
        R["losses"], R["step_s"], R["wall_s"] = losses, step_t, round(time.time() - t0, 1)
        R["output_dir"] = out_dir
        files = []
        for root, _, fs in os.walk(out_dir):
            for f in fs:
                p = os.path.join(root, f)
                files.append((os.path.relpath(p, out_dir), os.path.getsize(p)))
        R["output_files"] = sorted(files)[:80]
    except BaseException as e:
        R["status"] = "FAIL"
        R["error"] = f"{type(e).__name__}: {e}"[:3000]
        R["traceback"] = traceback.format_exc()[-5000:]
        traceback.print_exc()
    R["gpu_used_peak_mib"] = peak["gpu_used_mib"]
    json.dump(R, open(args.out, "w"), indent=1, default=str)
    print("STUDIO", json.dumps({k: v for k, v in R.items() if k not in ("traceback", "stack")}, default=str)[:4000], flush=True)


if __name__ == "__main__":
    main()
