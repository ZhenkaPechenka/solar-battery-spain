"""Who creates the project's value? NPV attribution as a cooperative game.

Players: PV array, Battery, Grid export (connection + right to sell), Subsidy.
v(S) = value metric of the plant built with only the components in S; v(empty) = 0.

  * PV absent      -> no modules/inverter/installation cost, no production.
  * Battery absent -> no storage (0 h).
  * Grid absent    -> export limit 0 (surplus curtailed); no grid-connection cost.
  * Subsidy absent -> no up-front grant.

Three characteristic functions (robustness check):
  'NPV base'        NPV at the base discount rate, base price scenario;
  'NPV low prices'  NPV under the low-price scenario (cannibalisation risk);
  'Net benefit'     undiscounted 25-year net cash flow.
Interpretation: Shapley splits each synergy equally among the complementary players
(PV is worthless without either load or grid export); Banzhaf measures each player's
average marginal effect over all coalitions without forcing the parts to add up, so the
two indices diverge exactly where strong complementarities exist.
The physical dispatch is cached per (PV, battery, grid, scenario) so each configuration is
simulated once even though 3 games x 16 coalitions are evaluated.
"""

from __future__ import annotations

import copy
from functools import lru_cache

import pandas as pd

from solarnpv.sim.economics import cashflows, year_one
from solarnpv.sim.system import SystemConfig
from solarnpv.xai.games import CoalitionCache, compare_rankings, summarize

PLAYERS = ["PV array", "Battery", "Grid export", "Subsidy"]


def npv_games(cfg: SystemConfig, pv_profile: pd.Series, prices_by_scenario: dict[str, pd.DataFrame],
              price_index_by_scenario: dict[str, dict[int, float]], subsidy_eur: float,
              load_kwh=None) -> dict:
    @lru_cache(maxsize=None)
    def run(pv: bool, batt: bool, grid: bool, scenario: str):
        c = copy.deepcopy(cfg)
        c.kwp = cfg.kwp if pv else 0.0
        if not batt:
            c.battery_hours, c.battery_kw = 0.0, 0.0
        elif not pv:
            c.battery_kw = cfg.battery_kw  # keep the designed battery even without PV
        c.grid_limit_kw = cfg.grid_limit_kw if grid else 0.0
        c.grid_connection_eur = cfg.grid_connection_eur if grid else 0.0
        c.subsidy_eur = 0.0
        prices = prices_by_scenario[scenario]
        c_nb = copy.deepcopy(c)
        c_nb.battery_hours, c_nb.battery_kw = 0.0, 0.0
        y_pv = year_one(c_nb, pv_profile, prices, load_kwh)
        y_full = year_one(c, pv_profile, prices, load_kwh) if c.battery_kwh > 0 else y_pv
        return cashflows(c, y_pv, y_full, price_index_by_scenario[scenario])

    def v_factory(metric: str, scenario: str):
        def v(S):
            if not S:
                return 0.0
            pv, batt, grid, sub = (i in S for i in range(4))
            if not (pv or batt or grid):  # subsidy alone: nothing is built, nothing is paid
                return 0.0
            fin = run(pv, batt, grid, scenario)
            s = subsidy_eur if sub else 0.0
            return (fin.npv if metric == "npv" else fin.net_benefit) + s
        return v

    games = {
        "NPV base": CoalitionCache.build(PLAYERS, v_factory("npv", "base"), name="npv_base"),
        "NPV low prices": CoalitionCache.build(PLAYERS, v_factory("npv", "low"), name="npv_low"),
        "Net benefit (undiscounted)": CoalitionCache.build(PLAYERS, v_factory("net", "base"), name="net"),
    }
    rows, comps = [], []
    for name, g in games.items():
        s = summarize(g)
        s["game"] = name
        rows.append(s.reset_index(names="player"))
        comps.append({"game": name, "grand_coalition_value": float(g.grand_value()),
                      "efficiency_gap": g.efficiency_gap(), **compare_rankings(s["shapley"], s["banzhaf"], k=2)})
    coalitions = pd.concat({n: g.to_frame() for n, g in games.items()}, names=["game", "row"]).reset_index(level=0)
    return {"games": games, "summary": pd.concat(rows, ignore_index=True), "comparison": pd.DataFrame(comps),
            "coalitions": coalitions}
