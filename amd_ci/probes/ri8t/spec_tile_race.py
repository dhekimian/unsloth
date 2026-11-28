"""Studio RDNA W8A8 int8 GEMM: every tile of the gfx1151 tile race vs today's tile, through the real custom op.

    python kernel_oracle.py kernel_oracle_specs/studio_rdna_int8_tile_race.py --spec-arg backend=<tree>/studio/backend \\
        --inductor-config emulate_precision_casts=True [--spec-arg small=1]

ours   = torch.ops.unsloth_studio.native_rdna_w8a8_mm (opaque custom op) with the race's pick pinned to one RACE_TILES
         entry for the case's key, so the dispatch path is the product's (``_launch_mm`` -> race.pick -> ``_launch_tile``)
golden = the same op with today's tile pinned (the kernel Studio ships): ours must equal it bit for bit
stock  = ``reference_mm_stock`` (torch._int_mm + the fp32 row / column scale epilogue), compiled by Inductor
ref    = fp64: exact integer products (float64 is exact below 2**53), then the scales and bias in fp64
"""

import sys
from pathlib import Path


def cases(args):
    import torch

    backend = Path(args["backend"])
    if not backend.is_absolute() and not backend.is_dir():
        backend = Path(__file__).resolve().parents[1] / backend  # a workspace-relative tree on a remote worker
    sys.path.insert(0, str(backend))
    from core.inference import diffusion_native_w8a8_rdna as rdna
    from core.inference import diffusion_rdna_int8_tile_race as race

    if not torch.cuda.is_available() or rdna._kernels() is None or rdna._ops() is None:
        raise SystemExit("studio_rdna_int8_tile_race: needs a GPU with Triton and torch.library.custom_op")
    op = rdna._ops().mm
    gen = torch.Generator().manual_seed(1234)
    # (name, M, N, K, bias, out dtype)
    shapes = [("q21_qkv_4118x12288x4096", 4118, 12288, 4096, False, torch.bfloat16),
              ("q21_out_4118x4096x4096", 4118, 4096, 4096, False, torch.bfloat16),
              ("q21_mlp_in_4118x24576x4096", 4118, 24576, 4096, False, torch.bfloat16),
              ("q21_mlp_down_4118x4096x12288", 4118, 4096, 12288, False, torch.bfloat16),
              ("odd_rows_bias_4101x3072x3072", 4101, 3072, 3072, True, torch.bfloat16),
              ("fp16_bias_1040x256x768", 1040, 256, 768, True, torch.float16),
              ("fp32_out_1040x384x1024", 1040, 384, 1024, True, torch.float32)]  # fmt: skip
    if args.get("small") == "1":
        shapes = [s for s in shapes if s[1] <= 1040] + [("small_q21_like_2048x1024x4096", 2048, 1024, 4096, False,
                                                         torch.bfloat16)]
    for name, m, n, k, bias, dt in shapes:
        dev = torch.device("cuda", torch.cuda.current_device())
        xq = torch.randint(-127, 128, (m, k), generator = gen, dtype = torch.int8).to(dev)
        xq[3] = 0
        wq = torch.randint(-127, 128, (n, k), generator = gen, dtype = torch.int8).to(dev)
        xs = (torch.rand(m, 1, generator = gen) * 1e-2 + 1e-4).to(dev)
        ws = (torch.rand(n, generator = gen) * 1e-2 + 1e-4).to(dev)
        b = (torch.randn(n, generator = gen) * 0.5).to(dt).to(dev) if bias else None
        key = (int(dev.index), n, k, race.row_bucket(m), str(dt), bias)
        today = rdna._mm_cfg(m, k)
        ref = (xq.double() @ wq.double().t()) * xs.double() * ws.double().reshape(1, -1)
        if bias:
            ref = ref + b.double()

        def pinned(tile, xq = xq, xs = xs, wq = wq, ws = ws, b = b, dt = dt, key = key):
            def f():
                race._STATE["picks"][key] = tile
                return op(xq, xs, wq, ws, b, dt)
            return f

        def stock(xq = xq, xs = xs, wq = wq, ws = ws, b = b, dt = dt):
            return rdna.reference_mm_stock(xq, xs, wq, ws, b, dt)

        golden = pinned(None)
        for tile in race.RACE_TILES:
            if tile == tuple(today):
                continue
            tag = "x".join(map(str, tile))
            yield dict(name = f"{name}__{tag}", ours = pinned(tile), stock = stock, golden = golden, ref = ref,
                       expect = "golden", inference = True,
                       note = f"race tile {tag} vs today's {list(today)}; golden = today's tile through the same op")
