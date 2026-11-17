"""Optimal hourly dispatch of PV + battery as one linear programme (scipy / HiGHS).

Why scipy-HiGHS instead of cvxpy/pulp: the same HiGHS solver, no extra install, and the
sparse matrix formulation solves a full year (8760 h x 9 variables) in about a second,
which keeps Monte-Carlo and the cooperative games tractable.

Information assumption: day-ahead prices are known one day ahead, so each day is
optimised independently (battery starts every day empty) - no year-long perfect foresight.

Per hour t (all >= 0, kWh in the hour):
  pv_load, pv_batt, pv_grid, curtail, batt_load, batt_grid, grid_load, grid_batt, soc
  pv_t      = pv_load + pv_batt + pv_grid + curtail
  load_t    = pv_load + batt_load + grid_load
  soc_t     = soc_{t-1} + eta*(pv_batt + grid_batt) - (batt_load + batt_grid)/eta
  charge, discharge <= P ; soc <= E ; pv_grid + batt_grid <= grid limit
minimise  sum import_price*(grid_load+grid_batt) - export_price*(pv_grid+batt_grid)
          + wear_cost*(batt_load+batt_grid)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linprog

VARS = ["pv_load", "pv_batt", "pv_grid", "curtail", "batt_load", "batt_grid", "grid_load", "grid_batt", "soc"]
NV = len(VARS)


@dataclass
class DispatchResult:
    flows: pd.DataFrame          # one column per variable, kWh per hour
    objective: float             # EUR (cost; negative = net revenue)
    status: str


def dispatch(pv: np.ndarray, load: np.ndarray, import_price: np.ndarray, export_price: np.ndarray,
             index: pd.DatetimeIndex, *, batt_kwh: float = 0.0, batt_kw: float = 0.0, rte: float = 0.9,
             grid_limit_kw: float = np.inf, curtail_negative: bool = True, allow_grid_charging: bool = False,
             wear_cost: float = 0.0) -> DispatchResult:
    """Prices in EUR/kWh, energies in kWh per hour."""
    T = len(pv)
    if batt_kwh <= 0 or batt_kw <= 0:
        return _no_battery(pv, load, import_price, export_price, index, grid_limit_kw, curtail_negative)

    eta = np.sqrt(rte)
    idx = lambda v, t: v * T + t  # noqa: E731  variable-major layout
    c = np.zeros(NV * T)
    c[idx(6, 0):idx(6, 0) + T] = import_price                      # grid_load
    c[idx(7, 0):idx(7, 0) + T] = import_price                      # grid_batt
    c[idx(2, 0):idx(2, 0) + T] = -export_price                     # pv_grid
    c[idx(5, 0):idx(5, 0) + T] = -export_price + wear_cost         # batt_grid
    c[idx(4, 0):idx(4, 0) + T] += wear_cost                        # batt_load

    I = sp.identity(T, format="csr")
    Z = sp.csr_matrix((T, T))
    # PV balance and load balance
    A_pv = sp.hstack([I, I, I, I, Z, Z, Z, Z, Z])
    A_ld = sp.hstack([I, Z, Z, Z, I, Z, I, Z, Z])
    # SOC dynamics, reset at the start of every day: soc_t - soc_{t-1}*[same day] - eta*charge + discharge/eta = 0
    day = index.normalize()
    same_day_prev = np.r_[False, day[1:] == day[:-1]]
    shift = sp.diags(same_day_prev[1:].astype(float), -1, shape=(T, T), format="csr")
    A_soc = sp.hstack([Z, -eta * I, Z, Z, I / eta, I / eta, Z, -eta * I, I - shift])
    A_eq = sp.vstack([A_pv, A_ld, A_soc]).tocsc()
    b_eq = np.r_[pv, load, np.zeros(T)]

    # power limits and export limit
    A_ch = sp.hstack([Z, I, Z, Z, Z, Z, Z, I, Z])
    A_dis = sp.hstack([Z, Z, Z, Z, I, I, Z, Z, Z])
    A_exp = sp.hstack([Z, Z, I, Z, Z, I, Z, Z, Z])
    A_ub = sp.vstack([A_ch, A_dis, A_exp]).tocsc()
    gl = grid_limit_kw if np.isfinite(grid_limit_kw) else 1e9
    b_ub = np.r_[np.full(T, batt_kw), np.full(T, batt_kw), np.full(T, gl)]

    ub = np.full((NV, T), np.inf)
    ub[8] = batt_kwh
    if not allow_grid_charging:
        ub[7] = 0.0
    if not curtail_negative:
        ub[3] = 0.0
    bounds = list(zip(np.zeros(NV * T), ub.ravel()))
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if res.status != 0:
        if not curtail_negative:  # the export limit can make 'no curtailment' infeasible -> allow it
            return dispatch(pv, load, import_price, export_price, index, batt_kwh=batt_kwh, batt_kw=batt_kw,
                            rte=rte, grid_limit_kw=grid_limit_kw, curtail_negative=True,
                            allow_grid_charging=allow_grid_charging, wear_cost=wear_cost)
        raise RuntimeError(f"dispatch LP failed: {res.message}")
    flows = pd.DataFrame(res.x.reshape(NV, T).T, columns=VARS, index=index).clip(lower=0)
    return DispatchResult(flows, float(res.fun), res.message)


def _no_battery(pv, load, import_price, export_price, index, grid_limit_kw, curtail_negative) -> DispatchResult:
    """Closed form without storage: PV covers load first, surplus exported up to the limit."""
    pv_load = np.minimum(pv, load)
    surplus = pv - pv_load
    gl = grid_limit_kw if np.isfinite(grid_limit_kw) else np.inf
    can_export = surplus if not curtail_negative else np.where(export_price >= 0, surplus, 0.0)
    pv_grid = np.minimum(can_export, gl)
    curtail = surplus - pv_grid
    grid_load = load - pv_load
    zeros = np.zeros_like(pv)
    flows = pd.DataFrame({"pv_load": pv_load, "pv_batt": zeros, "pv_grid": pv_grid, "curtail": curtail,
                          "batt_load": zeros, "batt_grid": zeros, "grid_load": grid_load, "grid_batt": zeros,
                          "soc": zeros}, index=index)
    obj = float(np.sum(import_price * grid_load) - np.sum(export_price * pv_grid))
    return DispatchResult(flows, obj, "closed form (no battery)")
