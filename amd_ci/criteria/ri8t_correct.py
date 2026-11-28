#!/usr/bin/env python3
"""Correctness-only criteria for probes/ri8t_probe.py on a shared gfx1151 (no timing is judged): the gates of
ri8t_measure (smoke, kernel oracle, stress, engagement, byte-identical renders); wall times in the table are not
evidence here (the card may have had a co-tenant)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("ri8t_measure", Path(__file__).with_name("ri8t_measure.py"))
_m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m)

TITLE = "gfx1151 (shared card, correctness only): RDNA int8 GEMM tile race at the final branch head"
MODE = "regression"
NEEDS = ["gpu", "rocm", "windows", "nvidia", "multi_gpu"]


def gates(obs: dict) -> list:
    return _m.gates(obs)


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "correctness only (shared card)"


def table(obs: dict) -> str:
    return _m.table(obs).replace("VERDICT", "(timing not judged on a shared card)")
