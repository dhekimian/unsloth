import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


def observe(root):
    from core.inference import video
    from utils.hardware import amd, hardware

    nodes = root / "nodes"
    dri = root / "dri"
    dri.mkdir()
    pci = ["0000:03:00.0", "0000:04:00.0"]
    for i in range(2):
        node = nodes / str(i + 1)
        node.mkdir(parents=True)
        (node / "properties").write_text(
            f"simd_count 64\nvendor_id 4098\ndrm_render_minor {128 + i}\n",
            encoding="utf-8",
        )
        (dri / f"renderD{128 + i}").touch()
    smi = {"available": True, "devices": [
        {"index": 0, "visible_ordinal": 0, "vram_used_gb": 4.0, "vram_total_gb": 24.0},
    ]}
    runtime = [{"index": 0, "visible_ordinal": 0, "used_gb": 6.0, "total_gb": 8.0}]
    with patch.dict("os.environ") as env:
        for key in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
            env.pop(key, None)
        with patch.multiple(
            hardware,
            create=True,
            IS_ROCM=True,
            get_device=lambda: hardware.DeviceType.CUDA,
            get_physical_gpu_count=lambda: 1,
            _KFD_TOPOLOGY_NODES=str(nodes),
            _DRI_DIR=str(dri),
            _rocm_kfd_gpu_pci_ids=lambda: pci,
            _rocm_linux_amdgpu_cards=lambda: [(bdf, i, "") for i, bdf in enumerate(pci)],
            _linux_amd_pci_topology=lambda: tuple((bdf, "0x744c") for bdf in pci),
            _rocm_linux_sysfs_vram_by_pci_gb=lambda: dict(zip(pci, [(4.0, 24.0), (6.0, 8.0)])),
            _rocm_linux_sysfs_vram_gb=lambda: (10.0, 32.0),
            _rocm_linux_sysfs_gpu_busy_pct=lambda: None,
            _rocm_linux_sysfs_temp_c=lambda: None,
            _rocm_linux_sysfs_power_w=lambda: None,
            _torch_get_physical_gpu_count=lambda: 1,
            _torch_get_device_inventory=lambda ids: runtime,
            _torch_get_per_device_info=lambda ids: runtime,
            _rocm_amd_smi_count_cache=None,
        ), patch.object(amd, "amd_kfd_gpu_gfx_targets", return_value=["gfx1100", "gfx1102"]), \
             patch.object(video, "_user_reserve_bytes", return_value=0):
            healthy = hardware.get_visible_gpu_utilization(no_context=True)["devices"]
            (dri / "renderD128").unlink()
            filtered = hardware.get_visible_gpu_utilization(no_context=True)["devices"]
            with patch.object(hardware, "_smi_query", return_value=smi), \
                 patch.object(amd, "get_physical_gpu_count", return_value=2), \
                 patch.object(amd, "get_hip_id_by_gpu_index", return_value={0: 0, 1: 1}):
                visible = hardware.get_visible_gpu_utilization()
                budget = video._h3_card_memory_bytes("cuda", 0)
            with patch.object(hardware, "_smi_query", return_value=None), \
                 patch.object(hardware, "_rocm_amd_smi_count_cache", None), \
                 patch.object(amd, "get_physical_gpu_count", return_value=1), \
                 patch.object(amd, "get_hip_id_by_gpu_index", return_value=None):
                aggregate = hardware.get_gpu_utilization()
    return {
        "healthy_totals_gib": [d["vram_total_gb"] for d in healthy],
        "filtered_totals_gib": [d["vram_total_gb"] for d in filtered],
        "h3_free_total_bytes": budget,
        "visible": visible,
        "training": aggregate,
        "source": hardware.__file__,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--state", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--simulate-only", action="store_true")
    args = parser.parse_args()
    backend = (args.checkout / "studio/backend").resolve()
    sys.path.insert(0, str(backend))
    with TemporaryDirectory(dir=args.out.resolve().parent) as temp:
        obs = observe(Path(temp))
    assert Path(obs["source"]).resolve().is_relative_to(backend)
    if not args.simulate_only:
        import torch

        count = torch.cuda.device_count()
        obs["live"] = {
            "hip": torch.version.hip,
            "count": count,
            "arch": torch.cuda.get_device_properties(0).gcnArchName if count else None,
        }
    args.out.write_text(json.dumps(obs, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
