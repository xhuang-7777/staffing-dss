"""
Core model of the warehouse sorting staffing DSS (no UI code here).

  Monte Carlo  : shift volume V ~ Tri, crew efficiency e ~ Tri (one draw per simulated shift)
  Outcomes     : T = V / min(n*e, sorter capacity)      hours of sorting needed
                 OT = max(0, T - productive hours)      overtime hours
                 cost = n*w*L + n*OT*w*ot_multiplier     labor cost of the shift
                 util = min(1, T / productive hours)     labor utilization
                 on_time = OT <= allowed overtime        finished before the cutoff
  Utility      : single-attribute exponential utility, risk tolerance from one CE question
  Weights      : AHP (principal eigenvector, consistency ratio)
  Aggregation  : additive MAUT, U = sum_k w_k u_k(x_k); alternatives ranked by E[U]
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar

ATTRS = ("cost", "overtime", "utilization")
LABELS = {"cost": "Labor cost", "overtime": "Overtime", "utilization": "Labor utilization"}

SHIFT_PRESETS = {
    "Morning (07:00–14:30)": {"key": "morning", "shift_hours": 7.5, "wage": 16.0},
    "Mid (14:30–22:00)": {"key": "mid", "shift_hours": 7.5, "wage": 16.0},
    "Night (22:00–05:00)": {"key": "night", "shift_hours": 7.0, "wage": 18.0},
}

# used only if data/cleaned/params.json is missing (values from the Nov 13-19 2026 data)
FALLBACK_PARAMS = {
    "efficiency_crew_avg": {"min": 925, "mode": 1137, "max": 1294},
    "shift_volume": {
        "morning": {"min": 191475, "mode": 225019, "max": 246080},
        "mid": {"min": 159728, "mode": 214607, "max": 237768},
        "night": {"min": 201748, "mode": 271064, "max": 300318},
    },
    "sorter_capacity_parcels_per_hour": {"max_observed": 39477},
    "induction_stations": 30,
}


def load_params(path: str | Path) -> tuple[dict, bool]:
    """Return (params, loaded_from_file)."""
    p = Path(path)
    if p.exists():
        with open(p, encoding="utf-8") as fh:
            return json.load(fh), True
    return FALLBACK_PARAMS, False


# ---------------------------------------------------------------- simulation
@dataclass(frozen=True)
class Scenario:
    shift_hours: float          # paid length of the shift (h)
    break_hours: float          # paid break, no induction (h)
    wage: float                 # $/h
    ot_multiplier: float        # overtime pay multiplier
    ot_allowance: float         # overtime allowed before the cutoff counts as missed (h)
    vol: tuple                  # (min, mode, max) parcels in the shift
    eff: tuple                  # (min, mode, max) parcels per inductor per hour
    capacity: float             # sorter capacity, parcels per hour

    @property
    def productive_hours(self) -> float:
        return self.shift_hours - self.break_hours

    def scaled(self, vol_factor: float = 1.0, eff_factor: float = 1.0) -> "Scenario":
        return Scenario(self.shift_hours, self.break_hours, self.wage, self.ot_multiplier,
                        self.ot_allowance, tuple(v * vol_factor for v in self.vol),
                        tuple(e * eff_factor for e in self.eff), self.capacity)


def _triangular(rng, lo, mode, hi, n):
    if hi <= lo:
        return np.full(n, float(mode))
    return rng.triangular(lo, min(max(mode, lo), hi), hi, n)


def simulate(sc: Scenario, staff_levels, n_sims: int = 10_000, seed: int = 42) -> dict:
    """Arrays of shape (len(staff_levels), n_sims). The same random draws are used for
    every staffing level (common random numbers), so differences come from n only."""
    rng = np.random.default_rng(seed)
    V = _triangular(rng, *sc.vol, n_sims)
    e = _triangular(rng, *sc.eff, n_sims)
    n = np.asarray(staff_levels, dtype=float)[:, None]
    H = sc.productive_hours
    T = V / np.minimum(n * e, sc.capacity)
    ot = np.maximum(0.0, T - H)
    return {
        "staff": np.asarray(staff_levels),
        "cost": n * sc.wage * sc.shift_hours + n * ot * sc.wage * sc.ot_multiplier,
        "overtime": ot,
        "utilization": np.minimum(1.0, T / H),
        "on_time": ot <= sc.ot_allowance + 1e-9,
        "hours_needed": T,
    }


# ---------------------------------------------------------------- utility
def _nice(x, step, up):
    return (math.ceil if up else math.floor)(x / step) * step


def attribute_ranges(out: dict) -> dict:
    """(worst, best) per attribute, rounded outward so every outcome lies inside."""
    c = out["cost"]
    cstep = 50 if c.max() - c.min() > 1000 else 10
    worst_ot = max(0.5, _nice(out["overtime"].max(), 0.5, True))
    worst_util = round(min(0.95, _nice(out["utilization"].min(), 0.05, False)), 2)
    return {
        "cost": (float(_nice(c.max(), cstep, True)), float(_nice(c.min(), cstep, False))),
        "overtime": (worst_ot, 0.0),
        "utilization": (worst_util, 1.0),
    }


def to_z(x, worst, best):
    """Position between worst (0) and best (1); works for lower- and higher-is-better."""
    return np.clip((np.asarray(x, dtype=float) - worst) / (best - worst), 0.0, 1.0)


def from_z(z, worst, best):
    return worst + z * (best - worst)


def exp_utility(z, a):
    """Normalized exponential utility on [0, 1]; a > 0 risk-averse, a < 0 risk-seeking."""
    z = np.asarray(z, dtype=float)
    if abs(a) < 1e-6:
        return z
    return (1.0 - np.exp(-a * z)) / (1.0 - np.exp(-a))


def fit_risk_parameter(z_ce: float) -> float:
    """Solve u(z_ce) = 0.5 (certainty equivalent of a 50-50 best/worst lottery)."""
    z_ce = float(np.clip(z_ce, 0.02, 0.98))
    if abs(z_ce - 0.5) < 1e-4:
        return 0.0
    return brentq(lambda a: float(exp_utility(z_ce, a)) - 0.5, -60.0, 60.0)


def exp_utility_inv(u: float, a: float) -> float:
    """z such that exp_utility(z, a) = u."""
    if abs(a) < 1e-6:
        return float(u)
    return float(-np.log(1.0 - u * (1.0 - np.exp(-a))) / a)


def fit_risk_parameter_points(zs, us) -> tuple[float, float]:
    """Least-squares fit of a to several assessed points (z_i, u_i), e.g. the 0.25 / 0.5 /
    0.75 certainty equivalents. Returns (a, largest |u(z_i) - u_i|)."""
    zs, us = np.asarray(zs, dtype=float), np.asarray(us, dtype=float)
    res = minimize_scalar(lambda a: float(np.sum((exp_utility(zs, a) - us) ** 2)),
                          bounds=(-30.0, 30.0), method="bounded")
    a = float(res.x) if abs(res.x) > 1e-3 else 0.0
    return a, float(np.max(np.abs(exp_utility(zs, a) - us)))


def risk_attitude(a: float) -> str:
    if a > 0.3:
        return "risk-averse"
    if a < -0.3:
        return "risk-seeking"
    return "about risk-neutral"


# ---------------------------------------------------------------- AHP
RANDOM_INDEX = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32}


def ahp_weights(M) -> tuple[np.ndarray, float]:
    """Principal-eigenvector weights and consistency ratio of a reciprocal matrix."""
    M = np.asarray(M, dtype=float)
    vals, vecs = np.linalg.eig(M)
    k = int(np.argmax(vals.real))
    w = np.abs(vecs[:, k].real)
    w = w / w.sum()
    n = M.shape[0]
    ci = (vals[k].real - n) / (n - 1) if n > 2 else 0.0
    cr = ci / RANDOM_INDEX[n] if RANDOM_INDEX.get(n) else 0.0
    return w, max(0.0, float(cr))


def pairwise_matrix(judgments: dict, attrs=ATTRS) -> np.ndarray:
    """judgments[(i, j)] = how many times attr i is more important than attr j (Saaty)."""
    idx = {a: k for k, a in enumerate(attrs)}
    M = np.ones((len(attrs), len(attrs)))
    for (i, j), v in judgments.items():
        M[idx[i], idx[j]] = v
        M[idx[j], idx[i]] = 1.0 / v
    return M


# ---------------------------------------------------------------- MAUT
def utilities(out: dict, ranges: dict, risk: dict) -> dict:
    """Per-attribute utility of every simulated outcome, shape (alts, sims)."""
    return {k: exp_utility(to_z(out[k], *ranges[k]), risk[k]) for k in ATTRS}


def expected_attr_utilities(util: dict) -> np.ndarray:
    """E[u_k] per alternative, shape (alts, 3). E[U] = this @ weights (additive MAUT)."""
    return np.column_stack([util[k].mean(axis=1) for k in ATTRS])


def weight_sweep(eu_k: np.ndarray, weights, attr_index: int, grid) -> np.ndarray:
    """Index of the best alternative when attr_index's weight is set to each grid value
    and the other weights keep their current proportions."""
    weights = np.asarray(weights, dtype=float)
    others = np.delete(np.arange(len(weights)), attr_index)
    rest = weights[others]
    rest = rest / rest.sum() if rest.sum() > 0 else np.full(len(rest), 1 / len(rest))
    best = []
    for t in grid:
        w = np.empty_like(weights)
        w[attr_index] = t
        w[others] = (1 - t) * rest
        best.append(int(np.argmax(eu_k @ w)))
    return np.array(best)


def stable_interval(grid, best_idx, current):
    """Weight interval around `current` in which the recommendation does not change."""
    grid = np.asarray(grid)
    k = int(np.argmin(np.abs(grid - current)))
    lo = hi = k
    while lo > 0 and best_idx[lo - 1] == best_idx[k]:
        lo -= 1
    while hi < len(grid) - 1 and best_idx[hi + 1] == best_idx[k]:
        hi += 1
    return float(grid[lo]), float(grid[hi])
