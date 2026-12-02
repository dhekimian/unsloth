TITLE = "Linux ROCm VRAM attribution when a render node is absent"
MODE = "differential"
NEEDS = ["gpu", "rocm", "multi_gpu"]
GIB = 2**30


def gates(obs):
    rows = []
    for state, result in obs.items():
        if state.startswith("_"):
            continue
        live = result.get("live", {})
        rows.append((f"{state}: real Strix Halo runtime", bool(
            live.get("hip") and live.get("count") and (live.get("arch") or "").startswith("gfx1151")
        ), str(live)))
        healthy = result.get("healthy_totals_gib")
        rows.append((f"{state}: intact two-card fixture", healthy == [24.0, 8.0], str(healthy)))
    return rows


def _metrics(result):
    return (
        result.get("filtered_totals_gib"),
        result.get("h3_free_total_bytes"),
        [d["vram_total_gb"] for d in result.get("visible", {}).get("devices", [])],
        result.get("training", {}).get("vram_total_gb"),
    )


def table(obs):
    lines = ["| State | Context-free GiB | H3 free/total bytes | Visible GiB | Training total GiB |",
             "|---|---|---|---|---|"]
    for state, result in obs.items():
        if not state.startswith("_"):
            lines.append("| " + " | ".join(map(str, (state, *_metrics(result)))) + " |")
    return "\n".join(lines)


def base_shows_defect(base):
    return _metrics(base) == ([24.0, 8.0], [20 * GIB, 24 * GIB], [24.0], 32.0)


def head_is_fixed(head):
    return _metrics(head) == ([], [2 * GIB, 8 * GIB], [8.0], 8.0)
