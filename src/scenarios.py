"""Traffic demand: seeded Poisson arrivals on every entry arm -> SUMO route files.

A scenario is (name, load level, profile, seed). The same seed always gives the same vehicles,
so every controller is compared on exactly the same traffic.
"""
import numpy as np
from config import NET_DIR, LOADS, DEMAND_TIME
from network import ARMS, TURNS, edge

ENTRIES = {"W": "main", "E": "main", "N1": "side", "S1": "side", "N2": "side", "S2": "side"}
ADJ = {}
for j, arms in ARMS.items():
    for nb in arms.values():
        ADJ.setdefault(j, set()).add(nb)
        ADJ.setdefault(nb, set()).add(j)


def path(a, b):
    """Unique node path between two outer nodes (the corridor graph is a tree)."""
    stack = [[a]]
    while stack:
        p = stack.pop()
        if p[-1] == b:
            return p
        stack += [p + [n] for n in ADJ[p[-1]] if n not in p]


def destinations(src):
    """Destination probabilities. Arterial: 70% through, 30% split over the 4 cross streets.
    Cross street: 60% through, 20% right, 20% left; a turn into the corridor towards the other
    junction goes 50% to the far arterial end and 25% to each cross street there."""
    if ENTRIES[src] == "main":
        far = "E" if src == "W" else "W"
        p = {far: 0.70}
        for x in ("N1", "S1", "N2", "S2"):
            p[x] = 0.075
        return p
    j = next(k for k, a in ARMS.items() if src in a.values())
    arms = ARMS[j]
    d_in = next(d for d, nb in arms.items() if nb == src)
    s, l, r = (arms[x] for x in TURNS[d_in])
    p = {s: 0.6}
    for tgt, share in ((l, 0.2), (r, 0.2)):
        if tgt in ARMS:  # heading to the other junction
            other = ARMS[tgt]
            far = "E" if tgt == "J2" else "W"
            p[far] = p.get(far, 0) + 0.5 * share
            for x in (other["n"], other["s"]):
                p[x] = p.get(x, 0) + 0.25 * share
        else:
            p[tgt] = p.get(tgt, 0) + share
    return p


def rate_multiplier(profile, src, t):
    if profile == "asym" and src in ("W", "E"):
        return 1.3 if src == "W" else 0.6
    if profile == "surge":  # 0.6 -> 1.6 (at 15 min) -> 0.6
        return 0.6 + 1.0 * (1 - abs(t - DEMAND_TIME / 2) / (DEMAND_TIME / 2))
    return 1.0


def generate(name, load, profile, seed, demand_time=DEMAND_TIME, rate_fn=None, base_rates=None):
    """Write the route file for one scenario and return (path, number of vehicles).
    Optional `rate_fn(src, t)` replaces the built-in profiles and `base_rates` the LOADS table
    (used for the long prediction runs of Step 4)."""
    rng = np.random.default_rng(seed)
    vehicles = []
    for src, kind in ENTRIES.items():
        base = (base_rates or LOADS[load])[kind] / 3600.0  # veh/s
        dests = destinations(src)
        names, probs = list(dests), np.array(list(dests.values()))
        probs = probs / probs.sum()
        # Poisson process with time-varying rate (thinning, 1-s resolution)
        for t in range(demand_time):
            lam = base * (rate_fn(src, t) if rate_fn else rate_multiplier(profile, src, t))
            for _ in range(rng.poisson(lam)):
                dst = names[rng.choice(len(names), p=probs)]
                nodes = path(src, dst)
                route = " ".join(edge(a, b) for a, b in zip(nodes, nodes[1:]))
                vehicles.append((t + rng.random(), route))
    vehicles.sort()
    out = NET_DIR / f"{name}.rou.xml"
    lines = ['<routes>',
             '  <vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="5" minGap="2.5" maxSpeed="13.89"/>']
    for i, (t, route) in enumerate(vehicles):
        lines.append(f'  <vehicle id="v{i}" type="car" depart="{t:.2f}" departLane="best" '
                     f'departSpeed="max"><route edges="{route}"/></vehicle>')
    lines.append("</routes>")
    out.write_text("\n".join(lines))
    return out, len(vehicles)


if __name__ == "__main__":
    from config import TRAIN_SCENARIOS, VAL_SCENARIOS, TEST_SCENARIOS
    for sc in TRAIN_SCENARIOS + VAL_SCENARIOS + TEST_SCENARIOS:
        print(sc, generate(*sc)[1], "vehicles")
