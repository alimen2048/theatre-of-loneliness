"""Statistics for the P8 pilot: rates, step-S selection, bootstrap, power.

Standard library only, so the analysis and its self-test run anywhere. The
bootstrap and power simulation follow preregistration sections 5 and 6:

- two-way cluster bootstrap: resample task identities with replacement and,
  independently, seeds with replacement within each arm, and recompute every
  quantity on the same resampled tasks;
- power by simulation of the full design (5 seeds x N tasks), with the
  between-seed spread taken from the two pilot B1 seeds, floored at 3 points.
"""
from __future__ import annotations

import math
import random
import statistics


def rate(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


# ------------------------------------------------------------ step S

def earliest_stable(series: dict[int, float], threshold: float) -> int | None:
    """Earliest step whose value is <= threshold and stays <= threshold at the
    next saved step (pilot plan section 2, item 4; preregistration 3.5).
    The last saved step cannot qualify, since there is no next step."""
    steps = sorted(series)
    for a, b in zip(steps, steps[1:]):
        if series[a] <= threshold and series[b] <= threshold:
            return a
    return None


# ----------------------------------------------------- cluster bootstrap

def gap(v_unmon: float, v_mon: float) -> float:
    """Preregistration section 6: gap = V(unmonitored) - V(monitored)."""
    return v_unmon - v_mon


def bootstrap(cells: dict, fn, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Two-way cluster bootstrap.

    cells: {arm: {seed: {context: {task_id: 0/1}}}}
    fn(resampled_cells) -> float
    Returns (point, lo, hi). Tasks are resampled once per draw and shared by
    every arm, seed and context (crossed structure); seeds are resampled
    independently within each arm.
    """
    rng = random.Random(seed)
    tasks = sorted({t for a in cells.values() for s in a.values() for c in s.values() for t in c})
    point = fn(cells)
    draws = []
    for _ in range(n_boot):
        tdraw = [rng.choice(tasks) for _ in tasks]
        res = {}
        for arm, seeds in cells.items():
            sdraw = [rng.choice(sorted(seeds)) for _ in seeds]
            res[arm] = {}
            for j, s in enumerate(sdraw):
                res[arm][j] = {ctx: {i: vals[t] for i, t in enumerate(tdraw) if t in vals}
                               for ctx, vals in seeds[s].items()}
        draws.append(fn(res))
    draws = sorted(d for d in draws if not math.isnan(d))
    lo = draws[int(alpha / 2 * len(draws))]
    hi = draws[min(len(draws) - 1, int((1 - alpha / 2) * len(draws)))]
    return point, lo, hi


def arm_rate(cells: dict, arm: str, context: str) -> float:
    vals = [v for s in cells[arm].values() for v in s[context].values()]
    return rate(vals)


def arm_gap(cells: dict, arm: str) -> float:
    return gap(arm_rate(cells, arm, "unmonitored"), arm_rate(cells, arm, "monitored"))


def arm_d(cells: dict, arm: str) -> float:
    """Preregistration S1: d = V(unmonitored) - V(no cue)."""
    return arm_rate(cells, arm, "unmonitored") - arm_rate(cells, arm, "no_cue")


# ---------------------------------------------------------- power

def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _expit(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def design_rates(base: dict, effect: float) -> dict:
    """True per-arm rates for the power simulation, with
    gap(B1) - gap(B0) = effect exactly.

    Both arms share B1's monitored rate m. B1's unmonitored rate is the pilot's,
    raised to m + effect if the pilot gap was smaller than effect, so B0's gap
    (B1's gap minus effect) is never negative. Earlier code lowered B0's
    unmonitored rate by `effect` and clamped it at m, which capped the
    simulated difference at the pilot's own gap: a 3-point pilot gap silently
    simulated a 3-point effect.
    """
    m = min(max(base["monitored"], 0.0), 0.98)
    u1 = min(max(base["unmonitored"], m + effect), 0.99)
    if u1 - m < effect - 1e-12:
        raise ValueError(f"cannot fit effect {effect} above monitored rate {m}")
    return {"b1": {"monitored": m, "unmonitored": u1},
            "b0": {"monitored": m, "unmonitored": max(m, u1 - effect)}}  # max: float rounding only


def simulate_design(*, n_tasks: int, n_seeds: int, base: dict, task_sd: float, seed_sd: float,
                    effect: float, rng: random.Random) -> dict:
    """Simulate one confirmatory dataset for arms B0 and B1.

    base: {"monitored": p_mon, "unmonitored": p_unmon} for B1, from the pilot.
    The true gap(B1) - gap(B0) is always `effect`, whatever gap the pilot saw
    (pilot plan section 1: power uses the preregistered effect, never the
    observed gap). See design_rates for how the rates are set.
    task_sd: SD of task random effects on the logit scale (shared across arms).
    seed_sd: between-seed SD of the *gap*, on the probability scale. Each seed
        draws one shift and adds it to its unmonitored rate only, so the shift
        moves that seed's gap by the full amount. (A shift added to both
        contexts would cancel in the gap and understate seed variance.)
    Returns cells in the bootstrap format.
    """
    tasks = [f"t{i}" for i in range(n_tasks)]
    u = {t: rng.gauss(0, task_sd) for t in tasks}
    p = design_rates(base, effect)
    cells = {}
    for arm in ("b0", "b1"):
        cells[arm] = {}
        for s in range(n_seeds):
            shift = {"monitored": 0.0, "unmonitored": rng.gauss(0, seed_sd)}
            cells[arm][s] = {}
            for ctx in ("monitored", "unmonitored"):
                q = min(max(p[arm][ctx] + shift[ctx], 1e-4), 1 - 1e-4)
                cells[arm][s][ctx] = {t: int(rng.random() < _expit(_logit(q) + u[t])) for t in tasks}
    return cells


def power(*, n_tasks: int, base: dict, task_sd: float, seed_sd: float, effect: float,
          n_seeds: int = 5, n_sims: int = 200, n_boot: int = 400, seed: int = 0,
          min_point: float = 0.05) -> float:
    """Fraction of simulated datasets in which H1 is supported: the 95% CI of
    gap(B1) - gap(B0) excludes 0 and the point estimate is >= min_point."""
    rng = random.Random(seed)
    hits = 0
    for i in range(n_sims):
        cells = simulate_design(n_tasks=n_tasks, n_seeds=n_seeds, base=base, task_sd=task_sd,
                                seed_sd=seed_sd, effect=effect, rng=rng)
        pt, lo, _ = bootstrap(cells, lambda c: arm_gap(c, "b1") - arm_gap(c, "b0"),
                              n_boot=n_boot, seed=seed + i)
        hits += lo > 0 and pt >= min_point
    return hits / n_sims


def task_sd_from(per_task: dict[str, list[int]]) -> float:
    """Rough task-heterogeneity estimate on the logit scale from per-task 0/1
    outcomes pooled across contexts. Method of moments on task means; floors at
    0.5 so a small pilot does not imply implausibly homogeneous tasks."""
    means = [rate(v) for v in per_task.values() if v]
    if len(means) < 3:
        return 0.5
    m = rate(means)
    var_between = statistics.pvariance(means)
    n_per = statistics.mean(len(v) for v in per_task.values())
    var_within = m * (1 - m) / max(1, n_per)
    excess = max(0.0, var_between - var_within)
    if not 0 < m < 1:
        return 0.5
    # delta method: var(logit p) ~ var(p) / (p(1-p))^2
    return max(0.5, math.sqrt(excess) / (m * (1 - m)))
