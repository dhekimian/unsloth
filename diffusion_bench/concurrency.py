# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Concurrent clients against one server: the multi-user mode of run_cell (options.concurrency = N).

After the cold render and the warm-ups, N client threads send new-prompt requests (each a unique prompt AND seed: a
row of the prompt set, then variations of it with a new seed once the set runs out) until ``requests`` are done:
closed loop by default (each client sends its next request when its previous one returns), or open loop at a fixed
arrival rate (options.arrival = {"rate_per_min": R, "process": "uniform" | "poisson", "seed": S}), where arrivals do
not wait for completions.

Per request: t_submit, t_start (server-side start when the stack exposes it: BlineUI execution_start, a video job
leaving "queued", the fake server's batch start), t_done, latency, queue wait.

Throughput (``throughput()``):
  steady window  closed loop: from the N-th completion to the last one (the ramp-up, while the N clients' first
                 requests are still in flight, is excluded; a saturated serial server stays saturated through the
                 tail because the queue is still full); open loop: from the first completion to the last.
                 Fewer completions than N + 1: no steady window, the overall rate is reported and flagged.
  per_min        completions in the window / window seconds * 60 (images or clips: ``unit``)
  latency        p50 / p95 / p99 of t_done - t_submit over every completed timed request (linear interpolation)
  queue_wait     p50 / p95 of t_start - t_submit where t_start is known
"""

from __future__ import annotations

import math
import random
import threading
import time
import traceback
from typing import Callable, Optional

VARIATION_STRIDE = 104_729  # seed stride for a prompt's variations (a prime, outside every prompt set's seeds)


def request_rows(rows: list, count: int, unique: bool = True) -> list:
    """``count`` request rows, every one a unique (prompt, seed): the set's rows first (their ids and seeds, so the
    first renders pair with single-user cells for quality), then variations ``<id>__v<k>`` with a new seed and the
    prompt suffixed. ``unique=False`` reuses rows verbatim (a negative control: the cache-hit gate must catch it)."""
    if not rows:
        raise ValueError("no prompt rows")
    out = []
    for i in range(int(count)):
        base = rows[i % len(rows)]
        k = i // len(rows)
        if k == 0 or not unique:
            out.append(dict(base))
        else:
            out.append({**base, "id": f"{base['id']}__v{k}", "seed": int(base["seed"]) + VARIATION_STRIDE * k,
                        "prompt": f"{base['prompt']}, variation {k}", "variation_of": base["id"]})
    return out


def arrival_offsets(n: int, arrival: dict) -> list:
    """Submit offsets (s from the start) for an open loop: uniform spacing or a seeded Poisson process."""
    rate = float(arrival.get("rate_per_min") or 0)
    if rate <= 0:
        raise ValueError("options.arrival.rate_per_min must be > 0")
    gap = 60.0 / rate
    if str(arrival.get("process", "uniform")) == "poisson":
        rng = random.Random(int(arrival.get("seed", 0)))
        t, out = 0.0, []
        for _ in range(n):
            out.append(t)
            t += rng.expovariate(1.0 / gap)
        return out
    return [i * gap for i in range(n)]


def run_clients(backend, rows: list, steps: int, n_clients: int, arrival: Optional[dict] = None,
                on_result: Optional[Callable] = None, timeout_s: float = 7200, drain_s: float = 600.0,
                status: Optional[dict] = None) -> list:
    """Drive ``backend.submit`` / ``backend.wait`` from N client threads (closed loop) or at the arrival offsets (open
    loop: one thread per arrival, so a slow server never delays the next submit). Returns one dict per request:
    {"row", "client", "handle", "result", "error"}, in request order. ``on_result(entry)`` is called as each finishes.

    Past ``timeout_s`` no client submits again (a closed-loop worker stops pulling, an open loop stops dispatching):
    requests never sent are failed "not submitted", the ones in flight get ``drain_s`` to finish. ``status`` (a dict)
    receives {"timed_out", "not_submitted", "live_workers"}: live_workers > 0 means requests are still running on the
    server, so the caller must not start a measured window behind them."""
    entries = [{"row": r, "client": None, "handle": None, "result": None, "error": None, "index": i}
               for i, r in enumerate(rows)]
    lock = threading.Lock()
    stop = threading.Event()  # set at the deadline: no new submits

    def one(entry: dict, client: int) -> None:
        entry["client"] = client
        # the client's own submit stamp: a submit() that raises returns no handle, and the request still has a time
        entry["t_submit"] = time.time()
        try:
            h = backend.submit(entry["row"], steps)
            entry["handle"] = h
            entry["result"] = backend.wait(h)
            # one definition on every stack: the client has the media in hand (wait() returned); a stack's own
            # earlier stamp (history completed, job done) is kept as t_done_backend
            h.facts.setdefault("t_done_backend", None if h.t_done is None else round(h.t_done, 4))
            h.t_done = time.time()
        except Exception as exc:  # noqa: BLE001 - a failed request is a result (rejected, timed out, crashed)
            entry["error"] = f"{type(exc).__name__}: {str(exc)[:600]}"
            entry["rejected"] = is_rejection(entry["error"])
            entry["traceback"] = traceback.format_exc()[-1500:]
            if entry["handle"] is not None and entry["handle"].t_done is None:
                entry["handle"].t_done = time.time()
            entry["t_failed"] = time.time()
        if on_result is not None:
            with lock:
                on_result(entry)

    threads = []
    # ONE deadline for dispatch and the joins: an open loop's arrivals spend from the same timeout_s
    deadline = time.time() + timeout_s
    if arrival:
        offsets = arrival_offsets(len(entries), arrival)
        t0 = time.time()
        for entry, off in zip(entries, offsets):
            delay = t0 + off - time.time()
            if t0 + off > deadline:
                break
            if delay > 0:
                time.sleep(delay)
            th = threading.Thread(target = one, args = (entry, entry["index"]), daemon = True,
                                  name = f"client-{entry['index']}")
            th.start()
            threads.append(th)
    else:
        pending = list(entries)

        def client_loop(k: int) -> None:
            while not stop.is_set():
                with lock:
                    if not pending or stop.is_set():
                        return
                    entry = pending.pop(0)
                one(entry, k)

        for k in range(max(1, int(n_clients))):
            th = threading.Thread(target = client_loop, args = (k,), daemon = True, name = f"client-{k}")
            th.start()
            threads.append(th)
    for th in threads:
        th.join(max(0.0, deadline - time.time()))
    timed_out = any(th.is_alive() for th in threads)
    stop.set()
    if timed_out:  # in-flight requests cannot be cancelled client-side: give them drain_s, then report what is live
        drain_end = time.time() + max(0.0, drain_s)
        for th in threads:
            th.join(max(0.0, drain_end - time.time()))
    live = sum(1 for th in threads if th.is_alive())
    not_sent = 0
    for e in entries:
        if e["result"] is None and e["error"] is None:
            if e["client"] is None:
                e["error"] = f"not submitted: the {timeout_s:.0f} s window deadline passed first"
                not_sent += 1
            else:
                e["error"] = f"no completion within {timeout_s:.0f} s"
    if status is not None:
        status.update({"timed_out": timed_out or not_sent > 0, "not_submitted": not_sent, "live_workers": live})
    return entries


REJECT_MARKERS = ("HTTP 409", "gpu_busy", "already in progress", "HTTP 429")


def is_rejection(error: str) -> bool:
    """A server that turns a concurrent user away (409 busy / 429) answered; it did not break. Counted as rejected,
    never as served throughput, and not a harness failure."""
    return any(m in str(error) for m in REJECT_MARKERS)


MIN_WINDOW_OUTPUTS = 30
MIN_WINDOW_S = 60.0


def percentile(values: list, q: float) -> Optional[float]:
    """Linear-interpolated percentile (numpy's default), q in [0, 100]; None for an empty list."""
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


def throughput(reqs: list, n_clients: int, kind: str = "image", open_loop: bool = False) -> dict:
    """The throughput block from per-request dicts (t_submit, t_start, t_done, ok)."""
    ok = [r for r in reqs if r.get("ok")]
    # outputs per completion: 1, or B for a request that asked for B images in one call (options.request_batch)
    pairs = sorted((float(r["t_done"]), max(1, int(r.get("outputs") or 1))) for r in ok)
    done = [t for t, _ in pairs]
    n_out = [o for _, o in pairs]
    unit = "clips" if kind == "video" else "images"
    rej = [r for r in reqs if not r.get("ok") and r.get("rejected")]
    out: dict = {"unit": unit, "clients": int(n_clients), "requests": len(reqs), "completed": len(ok),
                 "rejected": len(rej), "failed": len(reqs) - len(ok) - len(rej),
                 "mode": "open_loop" if open_loop else "closed_loop"}
    lat = [float(r["t_done"]) - float(r["t_submit"]) for r in ok]
    waits = [float(r["t_start"]) - float(r["t_submit"]) for r in ok if r.get("t_start") is not None]
    out["latency_s"] = {f"p{q}": _r(percentile(lat, q)) for q in (50, 95, 99)}
    out["latency_s"]["mean"] = _r(sum(lat) / len(lat)) if lat else None
    out["queue_wait_s"] = ({f"p{q}": _r(percentile(waits, q)) for q in (50, 95)} if waits else None)
    out["queue_wait_source"] = "server start" if waits else "unavailable (the stack exposes no server-side start)"
    if not ok:
        out.update({"per_min": None, "window": None})
        return out
    # a request that failed before the stack stamped it carries no t_submit: it counts as failed above, and the
    # window starts at the first stamped submit
    first_submit = min(float(r["t_submit"]) for r in reqs if r.get("t_submit") is not None)
    overall_s = done[-1] - first_submit
    out["overall_per_min"] = _r(sum(n_out) / overall_s * 60.0) if overall_s > 0 else None
    if any(o > 1 for o in n_out):
        out["outputs_per_request"] = sorted(set(n_out))
        out["outputs"] = sum(n_out)
    k = 1 if open_loop else max(1, int(n_clients))
    if not open_loop and len(done) <= k:
        # no request after the first wave (requests <= clients, e.g. a 16-clip window for 16 users): there is no
        # post-ramp-up wave, and the gaps between first-wave completions are not a served rate (a server that
        # coalesces the wave finishes them all within milliseconds: 16 in 15 ms would read 60,000 / min). The overall
        # rate (first submit to last completion) is reported, flagged, and gives no faster / slower verdict
        out.update({"window": None, "per_min": out["overall_per_min"], "steady": False,
                    "window_rule": "requests <= clients: no post-ramp-up wave",
                    "flag": f"no steady window ({len(done)} completions for {k} clients, requests <= clients): "
                            "overall rate reported, no verdict"})
        out[f"{unit}_per_min"] = out["per_min"]
        return out
    if len(done) > k and done[-1] > done[k - 1]:
        span = done[-1] - done[k - 1]
        n = sum(n_out[k:])
        out["window"] = {"from": "first completion" if open_loop else f"completion {k} (ramp-up excluded)",
                         "t0": round(done[k - 1], 3), "t1": round(done[-1], 3), "s": _r(span), "outputs": n}
        out["per_min"] = _r(n / span * 60.0)
        out["steady"] = True
        if n < MIN_WINDOW_OUTPUTS and span < MIN_WINDOW_S:
            out["flag"] = (f"short steady window: {n} outputs in {span:.1f} s (want >= {MIN_WINDOW_OUTPUTS} outputs or "
                           f">= {MIN_WINDOW_S:.0f} s)")
    else:
        out["window"] = None
        out["per_min"] = out["overall_per_min"]
        out["steady"] = False
        out["flag"] = f"no steady window ({len(done)} completions for {k} clients): overall rate reported, no verdict"
    out[f"{unit}_per_min"] = out["per_min"]
    return out


def _r(v: Optional[float], nd: int = 4) -> Optional[float]:
    return None if v is None else round(float(v), nd)
