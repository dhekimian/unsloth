"""Build the vendored thenoise FLUX.2 decoder (probes/sv/tn, Apache-2.0) from a loaded diffusers AutoencoderKLFlux2.

Only the decoder half and post_quant_conv are copied (the same tensors, cast to the decoder's dtype). Engagement
counters wrap every comfy_kitchen entry point fused.py calls plus pointwise, and the registry's backend choice.
"""
from __future__ import annotations

import collections
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COUNTS: collections.Counter = collections.Counter()


def _import():
    tn = str(HERE / "tn")
    if tn not in sys.path:
        sys.path.insert(0, tn)
    from thenoise.vae import flux2, fused
    return flux2, fused


def install_counters():
    flux2, fused = _import()
    if getattr(fused, "_sv_counted", False):
        return flux2, fused

    def wrap(mod, name):
        fn = getattr(mod, name)

        def counted(*a, **k):
            COUNTS[name] += 1
            return fn(*a, **k)
        setattr(mod, name, counted)
    for name in ("fp16_conv3d", "group_norm_silu_pad3d", "group_norm_stats3d", "pointwise"):
        wrap(fused, name)
    for name in ("pointwise", "group_norm_only", "strip_conv", "strip_down", "fused_available"):
        if hasattr(flux2, name):
            # flux2 imported these names by value: point them at the counted fused ones.
            setattr(flux2, name, getattr(fused, name))
    try:
        from comfy_kitchen.registry import registry
        orig = registry.get_capable_backend

        def gcb(func_name, kwargs = None):
            b = orig(func_name, kwargs)
            COUNTS[f"backend:{func_name}:{b}"] += 1
            return b
        registry.get_capable_backend = gcb
    except Exception as exc:  # noqa: BLE001
        COUNTS[f"registry_wrap_error:{type(exc).__name__}"] += 1
    fused._sv_counted = True
    return flux2, fused


def build(vae, dtype, device, fused_flag = True):
    """thenoise AutoencoderKLFlux2 whose decoder carries ``vae``'s decoder + post_quant_conv weights."""
    import torch

    flux2, fused = install_counters()
    cfg = vae.config
    dec_ch = int(list(cfg.block_out_channels)[0])
    m = flux2.AutoencoderKLFlux2(channels = 4 * int(cfg.latent_channels), decoder_ch = dec_ch, fused = fused_flag)
    tree = m.state_dict()
    src = {}
    for k, v in vae.state_dict().items():
        mk = flux2._musubi_key(k)
        if mk.startswith("decoder."):
            src[mk] = v
    src = flux2._restore_1x1_convs(src, tree)
    want = {k for k in tree if k.startswith("decoder.")}
    missing = sorted(want - set(src))
    unexpected = sorted(set(src) - want)
    bad_shape = sorted(k for k in want & set(src) if tuple(src[k].shape) != tuple(tree[k].shape))
    if missing or unexpected or bad_shape:
        raise RuntimeError(f"weight map mismatch: missing={missing[:8]} unexpected={unexpected[:8]} shape={bad_shape[:8]}")
    m.decoder.load_state_dict({k[len("decoder."):]: v for k, v in src.items()}, strict = True)
    dec = m.decoder.to(device = device, dtype = dtype).eval()
    del m.encoder
    return dec, {"decoder_ch": dec_ch, "n_tensors": len(src),
                 "fused_available": bool(fused.fused_available(torch.device(device), dtype))}
