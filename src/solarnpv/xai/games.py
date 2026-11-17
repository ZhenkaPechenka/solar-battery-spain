"""Exact Shapley and Banzhaf values from ONE shared cache of the characteristic function.

This is the Python counterpart of the `build_v_cache` idea from the author's Master's
thesis: the characteristic function v(S) is evaluated exactly once per coalition S and
stored; both indices are then *linear read-outs* of the same cache. Consequences:

  * Shapley and Banzhaf are always computed from identical numbers (no sampling noise
    between them), so differences in ranking come from the index, not from re-evaluation;
  * the cache can be exported (CSV) and re-used by another implementation (e.g. R) as a
    cross-check;
  * with n <= ~12 players everything is exact (2^n evaluations), no Monte Carlo.

v may be scalar- or vector-valued (e.g. one value per explained instance); the indices
are computed column-wise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from solarnpv.config import SEED


def coalition_members(mask: int, n: int) -> tuple[int, ...]:
    return tuple(i for i in range(n) if mask >> i & 1)


def _weight_matrices(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Linear operators mapping the cache vector v (length 2^n) to Shapley / Banzhaf values."""
    size = 1 << n
    shap = np.zeros((n, size))
    banz = np.zeros((n, size))
    fact = [math.factorial(k) for k in range(n + 1)]
    sizes = np.array([bin(m).count("1") for m in range(size)])
    for i in range(n):
        bit = 1 << i
        for s in range(size):
            if s & bit:
                continue
            k = sizes[s]
            w = fact[k] * fact[n - k - 1] / fact[n]
            shap[i, s | bit] += w
            shap[i, s] -= w
            banz[i, s | bit] += 1.0
            banz[i, s] -= 1.0
    banz /= 2 ** (n - 1)
    return shap, banz


@dataclass
class CoalitionCache:
    """All 2^n coalition values of a cooperative game, evaluated once."""

    players: list[str]
    values: np.ndarray                      # shape (2^n,) or (2^n, m)
    name: str = "game"
    seed: int = SEED
    n_evaluations: int = 0
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.players)

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, players: Sequence[str], v: Callable[[tuple[int, ...]], float | np.ndarray],
              name: str = "game", seed: int = SEED, **meta) -> "CoalitionCache":
        """Evaluate v on every coalition exactly once (coalitions given as tuples of player indices)."""
        n = len(players)
        if n > 16:
            raise ValueError("exact enumeration limited to 16 players")
        vals = [np.asarray(v(coalition_members(m, n)), dtype=float) for m in range(1 << n)]
        return cls(list(players), np.stack(vals), name=name, seed=seed, n_evaluations=len(vals), meta=meta)

    @classmethod
    def from_values(cls, players: Sequence[str], values: np.ndarray, name: str = "game", **meta) -> "CoalitionCache":
        values = np.asarray(values, dtype=float)
        if values.shape[0] != 1 << len(players):
            raise ValueError("values must have 2^n rows (one per coalition bitmask)")
        return cls(list(players), values, name=name, n_evaluations=values.shape[0], meta=meta)

    # ------------------------------------------------------------------ indices
    def _apply(self, op: np.ndarray) -> np.ndarray:
        v = self.values - self.values[0]          # normalise so that v(empty) = 0
        return op @ v

    def shapley(self) -> np.ndarray:
        return self._apply(_weight_matrices(self.n)[0])

    def banzhaf(self) -> np.ndarray:
        return self._apply(_weight_matrices(self.n)[1])

    def banzhaf_normalized(self) -> np.ndarray:
        """Banzhaf rescaled to sum to v(N) - v(empty), the usual way to compare it with Shapley."""
        b = self.banzhaf()
        total = self.grand_value()
        s = b.sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(np.abs(s) > 1e-12, b * total / s, np.nan)

    def grand_value(self) -> np.ndarray:
        return self.values[-1] - self.values[0]

    def efficiency_gap(self) -> float:
        """max |sum(Shapley) - (v(N) - v(empty))| - must be ~0 (efficiency axiom)."""
        return float(np.max(np.abs(self.shapley().sum(axis=0) - self.grand_value())))

    def value(self, coalition: Sequence[str]) -> np.ndarray:
        mask = sum(1 << self.players.index(p) for p in coalition)
        return self.values[mask]

    # ------------------------------------------------------------------ I/O
    def to_frame(self) -> pd.DataFrame:
        """Long table: mask, coalition, value(s) - the exchange format for the R cross-check."""
        vals = self.values.reshape(self.values.shape[0], -1)
        df = pd.DataFrame(vals, columns=[f"v{j}" for j in range(vals.shape[1])])
        df.insert(0, "coalition", [";".join(self.players[i] for i in coalition_members(m, self.n))
                                   for m in range(1 << self.n)])
        df.insert(0, "mask", range(1 << self.n))
        return df


def summarize(cache: CoalitionCache, aggregate: str = "mean_abs") -> pd.DataFrame:
    """Per-player table of both indices; vector games are aggregated across instances."""
    phi, beta, beta_n = cache.shapley(), cache.banzhaf(), cache.banzhaf_normalized()

    def agg(x):
        if x.ndim == 1:
            return x
        return np.nanmean(np.abs(x), axis=1) if aggregate == "mean_abs" else np.nanmean(x, axis=1)

    df = pd.DataFrame({"shapley": agg(phi), "banzhaf": agg(beta), "banzhaf_normalized": agg(beta_n)},
                      index=cache.players)
    df["rank_shapley"] = df["shapley"].abs().rank(ascending=False, method="min").astype(int)
    df["rank_banzhaf"] = df["banzhaf"].abs().rank(ascending=False, method="min").astype(int)
    return df.sort_values("rank_shapley")


def compare_rankings(a: Sequence[float], b: Sequence[float], k: int = 3) -> dict:
    """Agreement between two importance vectors (by absolute value)."""
    a, b = np.abs(np.asarray(a)), np.abs(np.asarray(b))
    tau = kendalltau(a, b).statistic
    rho = spearmanr(a, b).statistic
    top_a, top_b = set(np.argsort(-a)[:k]), set(np.argsort(-b)[:k])
    return {"kendall_tau": float(tau), "spearman_rho": float(rho), f"top{k}_overlap": len(top_a & top_b) / k}
