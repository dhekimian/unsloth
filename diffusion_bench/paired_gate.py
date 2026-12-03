# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""Paired non-inferiority gate for accuracy re-gates (lower score = better, e.g. LPIPS vs a reference).

Both arms are scored against the SAME reference on the same prompts and seeds; the floor arm is a change that is
known to be acceptable (fp32 path, kernel swap, the base build). With d_i = cand_i - floor_i:

  mean test  PASS iff the one-sided (1 - alpha) upper confidence bound of mean(d) <= eps
  tail test  PASS iff the mean of the k largest d_i <= eps_tail (k = 1: the single worst sample)
  verdict    PASS iff both pass; INCONCLUSIVE when fewer than min_n paired samples survive; FAIL otherwise

The upper bound is the larger of a Student t bound and a seeded paired percentile bootstrap bound: at n = 16 the
percentile bootstrap under-covers and the t bound is off for skewed LPIPS differences, so the gate takes the more
conservative of the two (both are reported). eps is fixed before the run; it replaces the old margin
"hi <= |mean(A/A)|", which is ~0 when the A/A repeat is bit-identical and turns the gate into a superiority test.

  python diffusion_bench/paired_gate.py scores.json CAND FLOOR      # rows + per_prompt from score.py
"""

from __future__ import annotations

import json
import math
import sys
from typing import Mapping, Optional, Sequence, Union

import numpy as np

EPS = 0.01        # mean LPIPS a candidate may lose to the floor arm (pre-registered, round-7 I3)
EPS_TAIL = 0.10   # worst-sample LPIPS loss; same ceiling as the step-cache tail guard (diffusion_cache.py)
K = 1             # tail = the single worst paired difference
ALPHA = 0.05      # one-sided 95% upper bound
MIN_N = 8         # fewer paired samples: INCONCLUSIVE
N_BOOT = 20000
SEED = 0

Scores = Union[Mapping, Sequence[float]]

# Direction per score.py metric. The gate measures LOSS: d = cand - floor for lower-is-better, floor - cand for
# higher-is-better. SELF_SCORE is a render scored against itself (score.py: PSNR of identical images is 99.0).
LOWER_IS_BETTER = {"lpips", "mean_abs", "max_abs"}
HIGHER_IS_BETTER = {"ssim", "psnr"}
SELF_SCORE = {"lpips": 0.0, "mean_abs": 0.0, "max_abs": 0.0, "ssim": 1.0, "psnr": 99.0}


def metric_direction(metric: str, higher_is_better: Optional[bool] = None) -> bool:
    """True if higher is better. An explicit higher_is_better wins; else from the name; unknown names raise."""
    if higher_is_better is not None:
        return bool(higher_is_better)
    if metric in HIGHER_IS_BETTER:
        return True
    if metric in LOWER_IS_BETTER:
        return False
    raise ValueError(f"unknown direction for metric {metric!r}: pass higher_is_better (CLI: --higher-is-better / "
                     f"--lower-is-better)")


# ---------------------------------------------------------------------------------------------- Student t
def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularized incomplete beta (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: float) -> float:
    tail = 0.5 * _betai(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - tail if t >= 0 else tail


def t_ppf(p: float, df: float) -> float:
    """Student t quantile by bisection on t_cdf (stdlib only; |error| < 1e-10)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    if p < 0.5:
        return -t_ppf(1.0 - p, df)
    lo, hi = 0.0, 1.0
    while t_cdf(hi, df) < p:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------------------------- pairing
def _valid(v) -> bool:
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)


def pair_up(cand: Scores, floor: Scores) -> tuple:
    """(ids, d, dropped): mappings pair by id (missing / None / NaN on either side dropped), sequences by position."""
    if isinstance(cand, Mapping) and isinstance(floor, Mapping):
        keys = sorted(set(cand) | set(floor), key = str)
        ids = [i for i in keys if _valid(cand.get(i)) and _valid(floor.get(i))]
        dropped = [i for i in keys if i not in set(ids)]
        return ids, np.array([cand[i] - floor[i] for i in ids], dtype = np.float64), dropped
    if isinstance(cand, Mapping) or isinstance(floor, Mapping):
        raise TypeError("pass both arms as id->score mappings or both as sequences")
    if len(cand) != len(floor):
        raise ValueError(f"unpaired arms: {len(cand)} vs {len(floor)} scores")
    keep = [i for i in range(len(cand)) if _valid(cand[i]) and _valid(floor[i])]
    dropped = [i for i in range(len(cand)) if i not in set(keep)]
    return keep, np.array([cand[i] - floor[i] for i in keep], dtype = np.float64), dropped


# ---------------------------------------------------------------------------------------------- gate
def upper_bounds(d: np.ndarray, alpha: float = ALPHA, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    n = len(d)
    mean = float(d.mean())
    sd = float(d.std(ddof = 1)) if n > 1 else 0.0
    upper_t = mean + t_ppf(1.0 - alpha, n - 1) * sd / math.sqrt(n) if n > 1 else math.inf
    boot = d[np.random.default_rng(seed).integers(0, n, (n_boot, n))].mean(1)
    upper_boot = float(np.quantile(boot, 1.0 - alpha))
    return {"mean": mean, "sd": sd, "upper_t": float(upper_t), "upper_boot": upper_boot}


def paired_gate(cand: Scores, floor: Scores, *, eps: float = EPS, eps_tail: float = EPS_TAIL, k: int = K,
                alpha: float = ALPHA, min_n: int = MIN_N, n_boot: int = N_BOOT, seed: int = SEED,
                method: str = "max", higher_is_better: bool = False) -> dict:
    """Non-inferiority of cand against floor (lower = better). method: "max" (default, the larger of the t and
    bootstrap bounds), "t" or "bootstrap". higher_is_better=True (SSIM, PSNR) gates on d = floor - cand, so d is
    always the candidate's loss and eps / eps_tail are in the metric's own units. Returns a JSON-able dict; "verdict" is PASS / FAIL / INCONCLUSIVE."""
    if method not in ("max", "t", "bootstrap"):
        raise ValueError(f"unknown method {method!r}")
    if k < 1:
        raise ValueError("k must be >= 1")
    ids, d, dropped = pair_up(cand, floor)
    if higher_is_better:
        d = -d
    n = len(d)
    out = {"n": n, "dropped": [str(i) for i in dropped], "eps": eps, "eps_tail": eps_tail, "k": k, "alpha": alpha,
           "method": method, "direction": "higher_is_better" if higher_is_better else "lower_is_better",
           "n_boot": n_boot, "seed": seed, "min_n": min_n}
    if n < max(min_n, 2, k):
        out.update(verdict = "INCONCLUSIVE", reason = f"{n} paired samples < minimum {max(min_n, 2, k)}")
        return out
    ub = upper_bounds(d, alpha, n_boot, seed)
    upper = {"max": max(ub["upper_t"], ub["upper_boot"]), "t": ub["upper_t"], "bootstrap": ub["upper_boot"]}[method]
    order = np.argsort(-d, kind = "stable")[:k]
    worst = [{"id": str(ids[j]), "d": round(float(d[j]), 6)} for j in order]
    tail_stat = float(d[order].mean())
    mean_pass, tail_pass = upper <= eps, tail_stat <= eps_tail
    reasons = []
    if not mean_pass:
        reasons.append(f"mean bound {upper:.5f} > eps {eps}")
    if not tail_pass:
        reasons.append(f"worst-{k} {tail_stat:.5f} > eps_tail {eps_tail} ({worst[0]['id']})")
    out.update(verdict = "PASS" if mean_pass and tail_pass else "FAIL", reason = "; ".join(reasons) or "within eps",
               mean_diff = round(ub["mean"], 6), sd_diff = round(ub["sd"], 6), upper = round(upper, 6),
               upper_t = round(ub["upper_t"], 6), upper_boot = round(ub["upper_boot"], 6), mean_pass = mean_pass,
               tail = {"stat": round(tail_stat, 6), "worst": worst, "pass": tail_pass},
               worse_rows = f"{int((d > 0).sum())}/{n}")
    return out


def gate_from_per_prompt(per_prompt: Mapping, cand_tag: str, floor_tag: str, metric: str = "lpips",
                         higher_is_better: Optional[bool] = None, **kw) -> dict:
    """score.py's per_prompt ({tag: [{"id", metric, ...}]}) -> paired_gate on one cell pair."""
    missing = [t for t in (cand_tag, floor_tag) if t not in per_prompt]
    if missing:
        return {"verdict": "INCONCLUSIVE", "n": 0, "reason": f"no scores for {', '.join(missing)}"}
    hib = metric_direction(metric, higher_is_better)
    pick = lambda tag: {s["id"]: s.get(metric) for s in per_prompt[tag] if "error" not in s}  # noqa: E731
    res = paired_gate(pick(cand_tag), pick(floor_tag), higher_is_better = hib, **kw)
    res["metric"] = metric
    return res


def gate_rows(rows: Sequence[Mapping], per_prompt: Mapping, cand: str, floor: str, metric: str = "lpips",
              higher_is_better: Optional[bool] = None, **kw) -> dict:
    """Paired gate on two cells of a score.py result, checking they share ONE reference. rows carry each cell's
    resolved "ref" and "verdict". A floor that IS the candidate's reference cell (--ref FLOOR) has no self-scores,
    so it scores 0 on each of the candidate's prompts; arms resolved to different references are INCONCLUSIVE."""
    hib = metric_direction(metric, higher_is_better)
    by_tag = {r["tag"]: r for r in rows}
    missing = [t for t in (cand, floor) if t not in by_tag]
    if missing:
        return {"verdict": "INCONCLUSIVE", "n": 0, "reason": f"no cell {', '.join(missing)}"}
    c_ref, f_ref = by_tag[cand].get("ref"), by_tag[floor].get("ref")
    pp = dict(per_prompt)
    if c_ref == floor:
        if by_tag[floor].get("verdict") != "ok":
            return {"verdict": "INCONCLUSIVE", "n": 0, "reason": f"reference cell {floor} did not run ok"}
        if metric not in SELF_SCORE:
            return {"verdict": "INCONCLUSIVE", "n": 0, "reason": f"no self-score for {metric!r} (floor is the reference)"}
        pp[floor] = [{"id": s["id"], metric: SELF_SCORE[metric]} for s in per_prompt.get(cand, []) if "error" not in s]
    elif not c_ref or c_ref != f_ref:
        return {"verdict": "INCONCLUSIVE", "n": 0, "ref": {cand: c_ref, floor: f_ref},
                "reason": f"arms scored against different references ({cand}: {c_ref}, {floor}: {f_ref})"}
    res = gate_from_per_prompt(pp, cand, floor, metric, hib, **kw)
    res["ref"] = c_ref
    return res


def main(argv: Optional[list] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scores", help = "scores.json written by score.py")
    ap.add_argument("cand")
    ap.add_argument("floor")
    ap.add_argument("--metric", default = "lpips", help = "score key; direction from the name "
                    "(lpips / mean_abs / max_abs lower, ssim / psnr higher); eps is in the metric's units")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--higher-is-better", dest = "hib", action = "store_const", const = True, default = None)
    g.add_argument("--lower-is-better", dest = "hib", action = "store_const", const = False)
    ap.add_argument("--eps", type = float, default = EPS)
    ap.add_argument("--eps-tail", type = float, default = EPS_TAIL)
    ap.add_argument("-k", type = int, default = K)
    ap.add_argument("--min-n", type = int, default = MIN_N)
    ap.add_argument("--method", default = "max", choices = ("max", "t", "bootstrap"))
    a = ap.parse_args(argv)
    try:
        metric_direction(a.metric, a.hib)
    except ValueError as exc:
        ap.error(str(exc))
    with open(a.scores) as f:
        scores = json.load(f)
    res = gate_rows(scores.get("rows") or [], scores["per_prompt"], a.cand, a.floor, a.metric, a.hib, eps = a.eps,
                    eps_tail = a.eps_tail, k = a.k, min_n = a.min_n, method = a.method)
    print(json.dumps(res, indent = 1))
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
