#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Workflow steps that give a job the baseline UI's git URL without any public log naming it.

A repository variable in a workflow's ``env:`` (the old ``BASELINE_REPO: ${{ vars.BASELINE_REPO }}``) is not a
secret: Actions prints its value unmasked in the env block of every step (AMD CI, Nov 21). Instead the URL is
resolved inside one step from the repository's numeric GitHub id, every spelling of it is registered with
``::add-mask::`` before anything can print it (masks are job-wide), and only then is it written to GITHUB_ENV.

  resolve_step_bash() / resolve_step_pwsh()     the step text (Windows: PowerShell 5.1, `shell: powershell`) (6-space indented list item)
  insert_resolve_steps(workflow_text)           one step after every job's checkout, bash or pwsh by its runner
  public_leaks(workflow_text)                   lines that would print the name or the variable (must be empty)
"""

from __future__ import annotations

import re

BASELINE_REPO_ID = 589831718  # api.github.com/repositories/<id>: the baseline UI's repository
CONVROT_REPO_ID = 1213946756  # the int8 ConvRot quantizer's repository
CONVROT_SHA = "d6797787e6bdb1a1fb0094d588a26f8e71a1c757"
CONVROT_PATH = "quant_int8_convrot.py"
STEP_NAME = "Baseline repository (resolved by id, masked)"

# python3 -c body: print ::add-mask:: for every spelling of the URL in $U (owner, name, the word without "UI",
# its cases, "<Word>-Org"), longest first so a short mask never splits a longer one
_MASK_PY = ("import os, re; u = os.environ['U'].strip().rstrip('/'); u0 = u.removesuffix('.git'); "
            "fn = u0.split('github.com/')[-1]; o, _, n = fn.partition('/'); w = re.sub('(?i)ui$', '', n); "
            "vs = {u, u0, u0 + '.git', fn, o, n, n.lower(), n.upper(), w, w.lower(), w.upper(), w.capitalize(), "
            "w.capitalize() + '-Org', o.lower()}; "
            "[print('::add-mask::' + v) for v in sorted(vs, key = len, reverse = True) if len(v) >= 4]")

_RESOLVE_PY = ("import json, os, sys, urllib.request as r; "
               "h = {'Authorization': 'Bearer ' + os.environ['GH_TOKEN']} if os.environ.get('GH_TOKEN') else {}; "
               "q = r.Request('https://api.github.com/repositories/' + sys.argv[1], headers = h); "
               "print(json.load(r.urlopen(q, timeout = 30))['clone_url'])")


def bash_resolve(var: str, repo_id: int, fatal: bool = True) -> str:
    """Bash lines (10-space indent) that set $var to the clone URL of repo_id and mask it; nothing is echoed."""
    fail = (f'{{ echo "FATAL: repository id {repo_id} did not resolve"; exit 3; }}' if fatal
            else f'echo "WARN: repository id {repo_id} did not resolve"')
    return (f'          U=""\n'
            f'          for i in 1 2 3 4 5; do\n'
            f'            U=$(python3 -c "{_RESOLVE_PY}" {repo_id} 2>/dev/null) && [ -n "$U" ] && break\n'
            f'            sleep 15\n'
            f'          done\n'
            f'          if [ -n "$U" ]; then U="$U" python3 -c "{_MASK_PY}"; else {fail}; fi\n'
            f'          {var}="$U"\n')


def resolve_step_bash() -> str:
    return (f"      - name: {STEP_NAME}\n"
            "        shell: bash\n"
            "        env:\n"
            "          GH_TOKEN: ${{ github.token }}\n"
            "        run: |\n"
            "          set +x\n"
            + bash_resolve("BASELINE_REPO", BASELINE_REPO_ID)
            + '          echo "BASELINE_REPO=$BASELINE_REPO" >> "$GITHUB_ENV"\n\n')


def resolve_step_pwsh() -> str:
    return (f"      - name: {STEP_NAME}\n"
            "        shell: powershell\n"
            "        env:\n"
            "          GH_TOKEN: ${{ github.token }}\n"
            "        run: |\n"
            "          [Net.ServicePointManager]::SecurityProtocol = 'Tls12'\n"
            '          $h = @{}\n'
            '          if ($env:GH_TOKEN) { $h["Authorization"] = "Bearer $($env:GH_TOKEN)" }\n'
            '          $u = ""\n'
            '          for ($i = 0; $i -lt 5 -and -not $u; $i++) {\n'
            f'            try {{ $u = (Invoke-RestMethod -Headers $h -TimeoutSec 30 "https://api.github.com/repositories/{BASELINE_REPO_ID}").clone_url }} catch {{ Start-Sleep 15 }}\n'
            '          }\n'
            f'          if (-not $u) {{ Write-Output "FATAL: repository id {BASELINE_REPO_ID} did not resolve"; exit 3 }}\n'
            "          $u0 = $u.TrimEnd('/') -replace '\\.git$', ''\n"
            "          $fn = ($u0 -split 'github.com/')[-1]; $o, $n = $fn -split '/', 2; $w = $n -replace '(?i)ui$', ''\n"
            "          $c = if ($w) { $w.Substring(0, 1).ToUpper() + $w.Substring(1).ToLower() } else { '' }\n"
            "          $vs = @($u, $u0, \"$u0.git\", $fn, $o, $n, $n.ToLower(), $n.ToUpper(), $w, $w.ToLower(), $w.ToUpper(), $c, \"$c-Org\", $o.ToLower())\n"
            "          $vs | Where-Object { $_ -and $_.Length -ge 4 } | Select-Object -Unique | Sort-Object Length -Descending | ForEach-Object { Write-Output \"::add-mask::$_\" }\n"
            '          Add-Content -Path $env:GITHUB_ENV -Value "BASELINE_REPO=$u"\n\n')


_CHECKOUT = re.compile(r"^      - uses: actions/checkout@v\d+\n(?:        .*\n)*", re.MULTILINE)


def insert_resolve_steps(text: str) -> str:
    """The resolve step after every job's checkout step (pwsh when the job's runs-on names Windows, else bash).
    Idempotent."""
    if STEP_NAME in text:
        return text
    out, last = [], 0
    for m in _CHECKOUT.finditer(text):
        runs_on = re.findall(r"^\s*runs-on:.*$", text[:m.start()], re.MULTILINE)
        windows = bool(runs_on) and "windows" in runs_on[-1].lower()
        out.append(text[last:m.end()] + (resolve_step_pwsh() if windows else resolve_step_bash()))
        last = m.end()
    out.append(text[last:])
    return "".join(out)


def drop_env_variable(text: str) -> str:
    """Remove the old top-level ``BASELINE_REPO: ${{ vars.BASELINE_REPO }}`` (and its comment line)."""
    text = re.sub(r"[ \t]*# the baseline UI's git URL[^\n]*\n", "", text)
    return re.sub(r"[ \t]*BASELINE_REPO: \$\{\{ *vars\.BASELINE_REPO *\}\}\n", "", text)


def public_leaks(text: str) -> list:
    """What would put the name in a public log: a repository variable for it anywhere in the workflow (an env value
    is printed unmasked in every step header), a job with a checkout but no resolve step, or a resolve step that
    exports the URL before it registers the masks."""
    out = [f"{i}: {ln.strip()[:120]}" for i, ln in enumerate(text.splitlines(), 1) if "vars.BASELINE_REPO" in ln]
    n_checkout, n_steps = len(_CHECKOUT.findall(text)), text.count(f"- name: {STEP_NAME}")
    if n_steps < n_checkout:
        out.append(f"{n_checkout} checkout steps but {n_steps} masked resolve steps")
    for seg in text.split(f"- name: {STEP_NAME}")[1:]:
        seg = seg.split("\n      - ", 1)[0]
        m, e = seg.find("add-mask::"), seg.find("GITHUB_ENV")
        if m < 0 or e < 0 or e < m:
            out.append("a resolve step exports BASELINE_REPO before masking it (or does neither)")
    return out
