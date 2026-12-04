#!/usr/bin/env python3
"""What this host can and cannot answer.

Every report this toolkit produces ends with a "Not tested here" section, built
from here rather than from whoever wrote the probe remembering. Two of four PR
comments in the session that motivated this toolkit would have overstated their
reach without one, because the interesting paths were Windows-only or NVIDIA-only
and nothing in the run says so on its own.

A capability is a claim about the HOST, not about a probe. Probes declare which
capabilities they need; anything they need that the host lacks is reported as
untested instead of silently passing.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class Capability:
    name: str
    present: bool
    detail: str = ""


# Things a probe may ask for. The reason strings are what end up in a report, so
# they say why the host cannot answer, not merely that it cannot.
KNOWN_GAPS = {
    "windows": (
        "needs a Windows host; THIS job ran on Linux. Not a property of the pool: "
        "devlab-dispatch also carries four Windows 11 Strix Halo boxes, and "
        "`runs-on: [self-hosted, Windows, strix-halo, devlab-dispatch]` with "
        "`shell: powershell` matches them in seconds. Re-run the job there rather "
        "than reporting this as unreachable"
    ),
    "windows_rocm_wddm": (
        "needs Windows ROCm. `rocm_windows_free_is_untrusted()` is "
        "`sys.platform == 'win32' and IS_ROCM`, so on Linux the WDDM free cap is "
        "never applied and `trusted_mem_get_info` is a pure passthrough. The "
        "Windows runners themselves ARE reachable now (see `windows`); what is "
        "unmeasured is whether a ROCm-enabled torch is installed on them, so a "
        "job that wants this must `--require rocm` on Windows and let the gate FAIL"
    ),
    "docker": "needs a docker CLI on PATH; this host has none",
    "windows_docker": (
        "needs Docker on Windows. Measured on all four Windows AMD runners "
        "(X2-LA01-S05-D01, X2-LA01-S04-D02, DESKTOP-O81NVEC, DESKTOP-52OM6HM): "
        "`docker` is not installed, `docker : The term 'docker' is not recognized`. "
        "Windows on this pool is reachable for NON-Docker workloads only; anything "
        "containerised has to stay on the Linux runners"
    ),
    "multi_gpu": "needs at least two GPUs; this runner has one",
    "multi_gpu_amd": "needs at least two AMD GPUs for HIP to amd-smi remapping",
    "multi_gpu_spoofed": (
        "the real GPU wearing other numbers. Shared memory, shared compute, no "
        "parallelism. Wiring only, never sharding, throughput or collectives"
    ),
    "nvidia": "needs an NVIDIA GPU; this runner is AMD",
    "nvidia_spoofed": (
        "the AMD GPU presented as NVIDIA by lib/nvidia_identity.py: torch.version, the "
        "device name / capability and nvidia-smi are fabricated. Vendor detection, "
        "nvidia-smi parsing and capability gates only, never NVIDIA kernels, CUDA-only "
        "wheels (bitsandbytes CUDA, flash-attn, xformers, vLLM CUDA), NVML or performance"
    ),
    "exclusive_gpu": (
        "the GPU job ran with `scaffold.py --shared-gpu`: no `amd-ci-gfx1151-gpu` concurrency "
        "group, so another job may have shared the card. Decisions, dtypes, losses and crashes "
        "hold; timing, throughput and peak-memory comparisons are not evidence"
    ),
    "mig": "needs a MIG-capable NVIDIA GPU",
    "gpu_partitions": "needs a partitionable accelerator (MI300 class)",
    "xpu": "needs an Intel GPU",
    "mlx": "needs Apple Silicon",
    "discrete_gpu": "needs a discrete GPU; this runner is a unified-memory APU",
    "amdvlk": "needs the proprietary AMD Vulkan driver; this runner has RADV (mesa)",
    "exfat_or_smb": "needs a filesystem that refuses symlinks",
    "no_symlink_privilege": "needs Windows outside developer mode",
}


# Capabilities that are read out of torch. If torch is missing they are all
# False, which is indistinguishable from the hardware genuinely lacking them.
TORCH_DERIVED = frozenset({
    "rocm", "nvidia", "gpu", "multi_gpu", "multi_gpu_amd", "integrated_gpu",
    "discrete_gpu", "windows_rocm_wddm", "mig", "gpu_partitions", "xpu",
})


@dataclass
class HostProfile:
    system: str = ""
    machine: str = ""
    python: str = ""
    torch: str | None = None
    hip: str | None = None
    cuda: str | None = None
    gpu_count: int = 0
    gpu_names: list[str] = field(default_factory = list)
    gpu_archs: list[str] = field(default_factory = list)
    is_integrated: list[Any] = field(default_factory = list)
    vulkan_icds: list[str] = field(default_factory = list)
    capabilities: dict[str, bool] = field(default_factory = dict)
    # False when torch could not be imported, so every GPU-derived capability
    # below is a detection failure and not an observation about the hardware.
    torch_detection: bool = True
    # How many of gpu_count are fabricated by the HIP device multiplier. Non-zero
    # means torch's device list is not the hardware, and multi_gpu is forced False
    # below no matter what torch reported.
    spoofed_devices: int = 0
    # "nvidia" when lib/nvidia_identity.py is active: torch.version and the device
    # names above were read from the ORIGINALS it stashes, and `nvidia` is forced False.
    spoofed_vendor: str = ""
    # True under `scaffold.py --shared-gpu` (AMD_CI_SHARED_GPU=1): the card may have a
    # co-tenant, so `exclusive_gpu` is False and the report says so unconditionally.
    shared_gpu: bool = False
    # Read once in detect(), so capabilities_for() stays a pure function of the
    # profile and selftest can exercise the Windows/Docker rule on a host whose
    # own docker presence is irrelevant to the runner being described.
    docker_cli: bool = False
    # Win32_VideoController names, read when torch reported no device on Windows.
    windows_video_controllers: list[str] = field(default_factory = list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent = 2)


# Windows has no rocminfo, so without a ROCm torch the video controller name is
# the only arch signal. Only parts this pool carries; unknown names map to nothing.
WINDOWS_VIDEO_CONTROLLER_ARCHS = {
    "8060S": "gfx1151",  # Radeon 8060S, Strix Halo
    "8050S": "gfx1151",  # Radeon 8050S, Strix Halo
    # R9700 adaptation: the discrete RDNA4 card on the staging Windows VM.
    "R9700": "gfx1201",  # Radeon AI PRO R9700, Navi 48, RDNA4
}


def archs_from_windows_video_controllers(names: list[str]) -> list[str]:
    """Map Win32_VideoController names to gfx targets, dropping the unknown."""
    out: list[str] = []
    for name in names:
        for part, arch in WINDOWS_VIDEO_CONTROLLER_ARCHS.items():
            if part in name:
                out.append(arch)
                break
    return out


def windows_video_controllers() -> list[str]:
    """GPU names as Windows reports them, or [] anywhere that is not Windows."""
    if platform.system() != "Windows":
        return []
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"],
            capture_output = True, text = True, timeout = 30)
    except Exception:  # noqa: BLE001
        return []
    return [line.strip() for line in r.stdout.splitlines() if line.strip()]


def detect(require_torch: bool = True) -> HostProfile:
    p = HostProfile(
        system = platform.system(),
        machine = platform.machine(),
        python = platform.python_version(),
    )
    try:
        import torch
        p.torch = torch.__version__
        # Under the NVIDIA identity spoof these are fabricated; read the stashed originals.
        p.hip = getattr(torch.version, "_amd_ci_real_hip", torch.version.hip)
        p.cuda = getattr(torch.version, "_amd_ci_real_cuda", torch.version.cuda)
        get_props = getattr(torch.cuda, "_amd_ci_real_get_device_properties",
                            torch.cuda.get_device_properties)
        if torch.cuda.is_available():
            p.gpu_count = torch.cuda.device_count()
            for i in range(p.gpu_count):
                props = get_props(i)
                p.gpu_names.append(props.name)
                p.gpu_archs.append(getattr(props, "gcnArchName", "") or "")
                p.is_integrated.append(getattr(props, "is_integrated", None))
    except Exception as e:  # noqa: BLE001
        p.torch_detection = False
        if require_torch:
            p.torch = f"unavailable: {type(e).__name__}: {e}"

    # Arch from the video controller when torch saw nothing. gpu_count stays 0:
    # a name is not a usable device.
    if p.system == "Windows" and not p.gpu_archs:
        p.windows_video_controllers = windows_video_controllers()
        p.gpu_archs = archs_from_windows_video_controllers(p.windows_video_controllers)
        if not p.gpu_names:
            p.gpu_names = list(p.windows_video_controllers)

    try:
        import glob
        p.vulkan_icds = sorted(
            f.rsplit("/", 1)[-1] for f in glob.glob("/usr/share/vulkan/icd.d/*.json")
        )
    except Exception:  # noqa: BLE001
        pass

    p.docker_cli = shutil.which("docker") is not None
    p.spoofed_devices = detect_spoofed_devices()
    p.spoofed_vendor = os.environ.get("AMD_CI_SPOOFED_VENDOR", "").strip().lower()
    p.shared_gpu = os.environ.get("AMD_CI_SHARED_GPU", "").strip() == "1"
    p.capabilities = capabilities_for(p)
    return p


def detect_spoofed_devices() -> int:
    """How many of torch's devices are fabricated by the HIP device multiplier."""
    try:
        from . import device_multiplier as _dm
    except Exception:  # noqa: BLE001
        try:
            import device_multiplier as _dm  # type: ignore[no-redef]
        except Exception:  # noqa: BLE001
            return 0
    return _dm.spoofed_count()


def capabilities_for(p: "HostProfile") -> dict[str, bool]:
    """The capability rules, as a pure function of an observed profile.

    Split out of detect() so the spoof rule below is exercised directly by selftest.
    A test that rebuilds this dict by hand tests its own arithmetic and passes
    happily while the shipped rule is broken; that happened once.
    """
    # A spoofed device must never satisfy multi_gpu. detect() reads
    # torch.cuda.device_count(), and under the HIP device multiplier that is 2 on a
    # one-GPU box -- which would drop the multi-GPU line from "Not tested here" and
    # turn a wiring run into something that reads as hardware validation. The real
    # count is what the capabilities are computed from; see lib/device_multiplier.py.
    real_gpu_count = max(0, p.gpu_count - p.spoofed_devices)

    rocm = bool(p.hip)
    # A spoofed NVIDIA identity must never satisfy `nvidia`, whatever torch.version said.
    nvidia = bool(p.cuda) and not rocm and not p.spoofed_vendor
    integrated = any(bool(x) for x in p.is_integrated)
    return {
        "linux": p.system == "Linux",
        "windows": p.system == "Windows",
        "rocm": rocm,
        "nvidia": nvidia,
        "gpu": real_gpu_count > 0,
        "multi_gpu": real_gpu_count > 1,
        "multi_gpu_amd": rocm and real_gpu_count > 1,
        "integrated_gpu": integrated,
        "discrete_gpu": real_gpu_count > 0 and not integrated,
        "windows_rocm_wddm": rocm and p.system == "Windows",
        # Windows is reachable on this pool; Docker on Windows is not. Kept as two
        # separate capabilities on purpose: collapsing them back into one "windows"
        # gap would either overstate the reach of a Windows run or understate the
        # reach of the pool. Both are computed, never asserted.
        "docker": p.docker_cli,
        "windows_docker": p.system == "Windows" and p.docker_cli,
        "vulkan": any("radeon" in i or "amd" in i for i in p.vulkan_icds),
        "amdvlk": False,
        "mig": False,
        "gpu_partitions": False,
        "xpu": _has("xpu"),
        "mlx": p.system == "Darwin" and p.machine == "arm64",
        "exfat_or_smb": False,
        "no_symlink_privilege": False,
        "exclusive_gpu": real_gpu_count > 0 and not p.shared_gpu,
        "amd_smi": shutil.which("amd-smi") is not None,
        "rocm_smi": shutil.which("rocm-smi") is not None,
    }


def _has(attr: str) -> bool:
    try:
        import torch
        mod = getattr(torch, attr, None)
        return bool(mod and mod.is_available())
    except Exception:  # noqa: BLE001
        return False


def untested_section(profile: HostProfile, needed: list[str]) -> str:
    """Render the gaps between what a probe wanted and what the host is.

    Never returns empty. `needed` is authored by the criteria module, so an
    under-declared NEEDS produces no gaps, and a section that simply vanished
    read as "this run was unbounded" on exactly the reports that were most
    bounded. The empty case is therefore rendered as the claim it actually is,
    with NEEDS shown so a reader can see what was asserted and disagree.
    """
    missing = [n for n in needed if not profile.capabilities.get(n, False)]

    # Stated unconditionally when active: a reader must not have to notice that
    # multi_gpu happens to be in NEEDS to learn the device list was fabricated.
    spoof: list[str] = []
    if profile.spoofed_devices:
        n = profile.spoofed_devices
        spoof = ["", f"- **{n} of the {profile.gpu_count} devices torch reported "
                     f"{'is' if n == 1 else 'are'} FABRICATED** by the HIP device "
                     f"multiplier: {KNOWN_GAPS['multi_gpu_spoofed']}."]
    if profile.spoofed_vendor:
        spoof += ["", f"- **The {profile.spoofed_vendor.upper()} identity is FABRICATED**: "
                      f"{KNOWN_GAPS['nvidia_spoofed']}."]

    if profile.shared_gpu:
        spoof += ["", f"- **The GPU was SHARED**: {KNOWN_GAPS['exclusive_gpu']}."]

    if missing or spoof:
        lines = ["### Not tested here", ""]
        for name in missing:
            if name in TORCH_DERIVED and not profile.torch_detection:
                # Saying "this host has no ROCm" about a machine that plainly does,
                # because torch failed to import, is a false claim rather than a gap.
                lines.append(f"- **{name}**: UNDETERMINED. torch could not be imported in the "
                             f"reporting environment, so this was never measured. Not a "
                             f"statement about the hardware.")
            else:
                lines.append(f"- **{name}**: {KNOWN_GAPS.get(name, 'not available on this host')}")
        return "\n".join(lines + spoof)

    if not needed:
        return ("### Not tested here\n\n"
                "- The criteria module declares no `NEEDS`, so no bounds could be computed. "
                "This is not the same as a result that holds everywhere: treat its reach as "
                "unknown until `NEEDS` is filled in.")
    return ("### Not tested here\n\n"
            f"- Nothing. This host satisfied every capability the criteria declared "
            f"(`NEEDS = {needed}`). That is a claim about the DECLARATION, not proof the "
            f"change was exercised everywhere it matters; check `NEEDS` covers the change.")


if __name__ == "__main__":
    print(detect().to_json())
