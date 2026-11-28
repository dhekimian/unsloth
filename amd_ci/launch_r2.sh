#!/usr/bin/env bash
# Round 2: head = origin/main + the studio-rocm-int8-gemm-triton branch diff. Linux (exclusive group) and Windows.
#   bash scripts/ri8t_overlay/launch_r2.sh <tag> [linux|windows|both]
set -euo pipefail
WS=/mnt/disks/unslothai/ubuntu/workspace_81
TAG=${1:?tag}
WHICH=${2:-both}
BASE=4e072d327aae939ca45bba379ff410fa1df78a85
WT=$WS/wt_rocm_int8_triton
OV=$WS/scripts/ri8t_overlay
git -C "$WT" diff "$BASE" HEAD -- studio > "$OV/patches/ri8t_head.diff"
TESTS="tests/test_diffusion_rdna_int8_tile_race.py,tests/test_diffusion_native_w8a8_rdna.py"
ARGS="--items smoke,oracle,stress,bench,q21,klein,krea --tests $TESTS --pre-existing tests/test_diffusion_native_w8a8_rdna.py::test_layer_probes_the_card_its_weight_is_on --bench-tree head --q21-plan B1:base,H1:head,H2:head,B2:base,B3:base,H3:head,N1:head:norace"
cd "$WS"
if [ "$WHICH" != windows ]; then
  D=ci_ri8t_${TAG}_lnx; B=amd-ci-ri8t-${TAG}-lnx
  rm -rf "${D:?}"
  python amd_ci/scaffold.py --pr 0 --out "$D" --branch "$B" --patch "$OV/patches/ri8t_head.diff" --patch-base $BASE \
    --overlay "$OV" --probe amd_ci/probes/ri8t_probe.py --criteria amd_ci/criteria/ri8t_measure.py \
    --probe-args "$ARGS" --no-suites --timeout-minutes 340 | tail -3
  python amd_ci/push_queue.py submit --dir "$D" --branch "$B" --no-wait | tail -1
fi
if [ "$WHICH" != linux ]; then
  ARGS="--items smoke,oracle,stress,bench,q21 --tests $TESTS --pre-existing tests/test_diffusion_native_w8a8_rdna.py::test_layer_probes_the_card_its_weight_is_on --bench-tree head --q21-plan B1:base,F1:head:force,F2:head:force,B2:base,B3:base,F3:head:force,H1:head"
  D=ci_ri8t_${TAG}_win; B=amd-ci-ri8t-${TAG}-win
  rm -rf "${D:?}"
  python amd_ci/scaffold.py --pr 0 --out "$D" --branch "$B" --windows --patch "$OV/patches/ri8t_head.diff" \
    --patch-base $BASE --overlay "$OV" --probe amd_ci/probes/ri8t_probe.py --criteria amd_ci/criteria/ri8t_measure.py \
    --probe-args "$ARGS" --timeout-minutes 340 >/dev/null
  python - "$D" "$B" "$ARGS" <<'EOF'
import re, sys
from pathlib import Path
d, b, args = sys.argv[1:]
w = next(Path(d, ".github", "workflows").glob("*.yml"))
mine = w.read_text(encoding = "utf-8")
sha = re.search(r'PATCH_SHA256: "([0-9a-f]+)"', mine).group(1)
s = Path("ci_rv28_wfull/.github/workflows/amd-ci-rv28-wfull-win.yml").read_text(encoding = "utf-8")
s = s.replace("amd-ci-rv28-wfull-win", b).replace("d8667e1bf8ddaa180550dc79cd60411eeb804959",
                                                   "4e072d327aae939ca45bba379ff410fa1df78a85")
s = s.replace("amd_ci/patches/rv28.diff", "amd_ci/patches/ri8t_head.diff")
s = s.replace("70324a24d38f765d9eb792ee20805abac826ca0d013328d18367562cd755cfc0", sha)
s = s.replace("probes/rv28_probe.py", "probes/ri8t_probe.py").replace("criteria/rv28_measure.py", "criteria/ri8t_measure.py")
s = s.replace("-- --items smoke,h3vae,wan --n 8 --wan-arms H1,P1,P2,H2", "-- " + args)
s = s.replace("timeout-minutes: 340", "timeout-minutes: 340")
assert "rv28" not in s
w.write_text(s, encoding = "utf-8")
EOF
  python amd_ci/lib/lint_workflow.py "$D"/.github/workflows/*.yml | tail -1
  python amd_ci/push_queue.py submit --dir "$D" --branch "$B" --no-wait | tail -1
fi
