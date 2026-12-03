#!/usr/bin/env python3
"""Probe (SwiGLU / GeGLU fp16 dg overflow): copies the PR's test file into this state's checkout (the base lacks
it by construction) and runs it with the generic pytest probe from the repo root. Observes only; JSON to --out."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEST = "tests/test_glu_fp16_backward_overflow.py"

ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True, type = Path)
ap.add_argument("--python", default = sys.executable)
a, rest = ap.parse_known_args()
ck = Path(a.checkout).resolve()
shutil.copyfile(HERE / "g458_glu_tests" / Path(TEST).name, ck / TEST)
sys.exit(subprocess.run([a.python if False else sys.executable, str(HERE / "pytest_probe.py"), "--state", a.state,
                         "--checkout", str(ck), "--out", str(a.out), "--python", a.python, "--subdir", ".",
                         "--tests", TEST]).returncode)
