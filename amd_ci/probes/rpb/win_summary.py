#!/usr/bin/env python3
"""Step-log summaries for the Windows job: the Linux job's inline `python -c` / grep one-liners as one file, because
PowerShell 5.1 mangles embedded double quotes in native-command arguments. Prints only; never fails the step.

  win_summary.py ltx NAME JSON LOG      counts (Code: 700, prebuild child specs, GPU fault) + the JSON summary
  win_summary.py cmp JSON               clamped metric per pair
  win_summary.py sweep JSON             n / ok / routes / worst + NOTOK and large cases
  win_summary.py fault JSON             the JSON as is
  win_summary.py pytest LOG             FAILED / ERROR / passed / failed lines (last 20)
  win_summary.py alive OUT_JSONL TAG    one tiny GPU op in a fresh process: did the device survive the last arm"""
import json
import re
import sys
import time


def text(path):
    try:
        with open(path, "r", encoding = "utf-8", errors = "replace") as fh:
            return fh.read()
    except OSError as exc:
        return f"<unreadable: {exc}>"


def load(path):
    with open(path, "r", encoding = "utf-8") as fh:
        return json.load(fh)


def ltx(name, jpath, lpath):
    log = text(lpath)
    print(f"{name} hip700={log.count('Code: 700')} specs_logged={log.count('prebuild child: [')} "
          f"faults={log.count('GPU fault')}")
    d = load(jpath)
    print({k: d.get(k) for k in ("wrapped", "prebuild_queued", "ready_after_load_s", "manifest_keys",
                                 "manifest_refused", "error")})
    for x in d.get("decodes", []):
        print("  ", x.get("phase"), x["s"], round(x["peak_gib"] or 0, 2), x["counts"].get("routed"), "/",
              x["counts"].get("conv3d_calls"), x["sha"])


def cmp(jpath):
    d = load(jpath)
    for k, v in d["pairs"].items():
        print(k, v.get("clamped", v))


def sweep(jpath):
    d = load(jpath)
    print(d["n"], "ok", d["n_ok"], d["routes"], "worst", d["worst_rel_l2"], "fault", d["fault"])
    for c in d["cases"]:
        if not c.get("ok"):
            print("  NOTOK", c)
    for c in d["cases"]:
        if c["kind"].startswith("large"):
            print("  ", c)


def pytest_lines(lpath):
    rx = re.compile(r"^(FAILED|ERROR)|passed|failed")
    print("\n".join([ln for ln in text(lpath).splitlines() if rx.search(ln)][-20:]))


def alive(out, tag):
    rec = {"tag": tag, "t": time.time()}
    try:
        import torch
        v = torch.ones(1, device = "cuda").add_(1).item()
        torch.cuda.synchronize()
        rec.update(ok = v == 2.0, device = torch.cuda.get_device_name(0))
    except Exception as exc:  # noqa: BLE001
        rec.update(ok = False, exc = repr(exc)[:300])
    print("gpu alive after", tag, rec.get("ok"), rec.get("exc", ""))
    with open(out, "a", encoding = "utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    try:
        {"ltx": ltx, "cmp": cmp, "sweep": sweep, "fault": lambda p: print(text(p)), "pytest": pytest_lines,
         "alive": alive}[cmd](*args)
    except Exception as exc:  # noqa: BLE001
        print(f"summary {cmd} failed: {exc!r}"[:400])
    return 0


if __name__ == "__main__":
    sys.exit(main())
