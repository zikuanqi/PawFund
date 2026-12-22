"""Transparent, low-cost deployment of a simulated sponsor match pool.

Pure Python, no solver dependency: a greedy marginal-utility allocation with a
fair floor and per-campaign needs.  The utility is ``priority * log1p(x/25)``,
so extra ringgit help most where unmet need is high and returns diminish.
"""

from __future__ import annotations

import math


def utility(allocations: list[float], campaigns: list[dict]) -> float:
    return float(sum(c["priority"] * math.log1p(max(0.0, x) / 25.0) for c, x in zip(campaigns, allocations)))


def allocate_budget(budget: float, campaigns: list[dict], tick: float = 5.0, floor: float = 40.0) -> dict:
    budget = max(0.0, float(budget))
    n = len(campaigns)
    alloc = [0.0] * n
    needs = [float(c["need_rm"]) for c in campaigns]
    # Greedy in ringgit ticks, with a fair floor for every active campaign when affordable.
    usable_budget = math.floor(budget / tick) * tick
    if usable_budget >= floor * n:
        for i in range(n):
            initial = min(floor, needs[i], usable_budget)
            alloc[i] = initial
    remaining = max(0.0, usable_budget - sum(alloc))
    while remaining >= tick - 1e-9:
        best_i, best_gain = None, -1.0
        for i, c in enumerate(campaigns):
            if alloc[i] + tick > needs[i] + 1e-9:
                continue
            gain = c["priority"] * (math.log1p((alloc[i] + tick) / 25.0) - math.log1p(alloc[i] / 25.0))
            if gain > best_gain:
                best_i, best_gain = i, gain
        if best_i is None:
            break
        alloc[best_i] += tick
        remaining -= tick
    # Equal split comparison: same allocation to each campaign, capped at need.
    equal = [0.0] * n
    rem = usable_budget
    active = list(range(n))
    while active and rem >= tick - 1e-9:
        share = min(rem / len(active), tick)
        progressed = False
        for i in list(active):
            if rem < tick - 1e-9:
                break
            if equal[i] + tick <= needs[i] + 1e-9:
                equal[i] += tick
                rem -= tick
                progressed = True
            else:
                active.remove(i)
        if not progressed:
            break
    u_smart = utility(alloc, campaigns)
    u_equal = utility(equal, campaigns)
    rows = []
    for c, x, e in zip(campaigns, alloc, equal):
        rows.append({
            "id": c["id"], "name": c["name"], "priority": c["priority"],
            "need_rm": c["need_rm"], "allocated_rm": x, "equal_rm": e,
            "funded_fraction": x / max(float(c["need_rm"]), 1.0),
        })
    return {
        "budget": budget, "usable_budget": usable_budget, "unallocated": max(0.0, budget - usable_budget),
        "rows": rows, "utility_smart": u_smart, "utility_equal": u_equal,
        "utility_lift_pct": (u_smart / u_equal - 1.0) * 100.0 if u_equal > 0 else 0.0,
    }
