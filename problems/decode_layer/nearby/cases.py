CASES = [
    f"batch {t}, ctx 80000, layer {layer}, page 1, spread agentic, dist soft"
    for t in (24, 32, 33, 40, 48, 64)
    for layer in ("sliding", "full")
]

PROFILE_CASES = [
    f"batch {t}, ctx 80000, layer {layer}, page 1, spread agentic, dist soft"
    for t in (32, 33)
    for layer in ("sliding", "full")
]
