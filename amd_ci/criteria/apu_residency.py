TITLE = "Image admission beside chat using live Strix Halo memory telemetry"
MODE = "differential"
NEEDS = ["gpu", "rocm", "multi_gpu", "nvidia", "mig", "mlx", "windows"]


def gates(obs):
    return [
        (f"{name} uses real Linux ROCm Strix Halo telemetry",
         state.get("architecture") == "gfx1151"
         and state.get("telemetry", {}).get("backend") == "rocm"
         and state.get("telemetry", {}).get("index_kind") == "physical"
         and len(state.get("apus", [])) == 1 and len(state.get("cases", {})) == 10,
         f"arch={state.get('architecture')}; RAM MiB={state.get('ram_mib')}")
        for name, state in obs.items() if not name.startswith("_")
    ]


def base_shows_defect(base):
    cases = base["cases"]
    return (cases["small_fit"]["fit"] and cases["small_fit"]["chat_kept"]
            and cases["fits_fit"]["budget"]["reason"] == "would_stream"
            and not cases["fits_fit"]["fit"] and not cases["fits_fit"]["chat_kept"]
            and bool(cases["fits_always"]["refusal"]) and cases["fits_always"]["chat_kept"])


def head_is_fixed(head):
    cases = head["cases"]
    return (all(cases[key]["fit"] and cases[key]["chat_kept"] and not cases[key]["refusal"]
                for key in ("fits_fit", "fits_always"))
            and all(cases[key]["budget"]["reason"] == "short" and cases[key]["refusal"]
                    and cases[key]["chat_kept"]
                    for key in ("reserve_always", "oversized_always", "video_reserve_always")))


def table(obs):
    lines = ["| state | case | reason | free MiB | chat kept | refused |",
             "|---|---|---|---|---|---|"]
    for name, state in obs.items():
        if not name.startswith("_"):
            for label, case in state.get("cases", {}).items():
                budget = case["budget"]
                lines.append(f"| {name} | {label} | {budget['reason']} | {budget.get('free_mib', 'unknown')} | "
                             f"{case['chat_kept']} | {bool(case['refusal'])} |")
    return "\n".join(lines)
