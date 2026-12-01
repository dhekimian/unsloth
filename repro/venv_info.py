"""Print what the Studio venv holds: torch build, HIP version, device."""
from importlib.metadata import version

for name in ("unsloth", "unsloth_zoo", "torch", "psutil", "huggingface_hub"):
    try:
        print(name, version(name))
    except Exception as exc:  # noqa: BLE001
        print(name, "MISSING", repr(exc)[:80])
try:
    import torch

    print("torch.version.hip", getattr(torch.version, "hip", None), "cuda_available", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("device0", torch.cuda.get_device_name(0))
except Exception as exc:  # noqa: BLE001
    print("torch import failed", repr(exc)[:300])
