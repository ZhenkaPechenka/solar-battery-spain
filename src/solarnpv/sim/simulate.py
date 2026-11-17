"""End-to-end simulation for one location: PVGIS -> dispatch -> 25-year finance -> risk -> verdict.

Used by the pipeline, the notebook and the Streamlit app.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd

from solarnpv.config import PROCESSED_DIR, PROJECT_START_YEAR, SEED
from solarnpv.data import pvgis
from solarnpv.sim import assumptions as A
from solarnpv.sim.economics import FinancialResult, cashflows, required_subsidy, year_one
from solarnpv.sim.system import SystemConfig

SCENARIOS = ("low", "base", "high")


# --------------------------------------------------------------------------- inputs
def load_projections() -> pd.DataFrame:
    path = PROCESSED_DIR / "price_projections.parquet"
    if not path.exists():
        raise FileNotFoundError("price projections missing - run `python -m solarnpv.pipeline forecast` first")
    return pd.read_parquet(path)


def scenario_prices(proj: pd.DataFrame, scenario: str, year: int = PROJECT_START_YEAR) -> pd.DataFrame:
    p = proj[(proj["scenario"] == scenario) & (proj["year"] == year)][["spot", "pvpc"]]
    return p.sort_index()


def price_index(proj: pd.DataFrame, scenario: str, pv_profile: pd.Series, mode: str) -> dict[int, float]:
    """Year-on-year multiplier of the value of PV output, relative to the first year.
    Production-weighted spot (sale) or PVPC (self-consumption). Flat after the last projected year."""
    col = "spot" if mode == "sale" else "pvpc"
    w = pv_profile.to_numpy()
    out = {}
    for y, g in proj[proj["scenario"] == scenario].groupby("year"):
        v = g.sort_index()[col].to_numpy()[: len(w)]
        out[int(y)] = float(np.sum(v * w[: len(v)]) / np.sum(w[: len(v)]))
    base = out[min(out)]
    return {y: v / base for y, v in out.items()}


def pv_profile_for(cfg: SystemConfig, year: int = PROJECT_START_YEAR) -> tuple[pd.Series, dict]:
    mounting = "free" if cfg.site == "ground" else "building" if cfg.extra.get("integrated") else "free"
    hourly = pvgis.fetch_hourly(cfg.lat, cfg.lon, tilt=cfg.tilt, azimuth=cfg.azimuth,
                                loss_pct=100 * A.get("pvgis_system_loss"), mounting=mounting)
    ty = pvgis.typical_year(hourly, year=year)
    return ty["p_kw"], pvgis.location_summary(hourly)


# --------------------------------------------------------------------------- core
@dataclass
class SimulationResult:
    cfg: SystemConfig
    resource: dict
    year_one_pv: dict
    year_one_full: dict
    finance: FinancialResult
    price_index: dict
    scenario: str

    def kpis(self) -> dict:
        f = self.finance
        return {"kWp": self.cfg.kwp, "battery_kWh": self.cfg.battery_kwh, "capex_eur": f.capex["total"],
                "specific_yield_kwh_kwp": self.resource["specific_yield_kwh_kwp"],
                "npv_eur": f.npv, "irr": f.irr, "lcoe_eur_mwh": f.lcoe_eur_mwh, "payback_years": f.payback_years,
                "net_benefit_eur": f.net_benefit, "capture_price_eur_mwh": self.year_one_full.get("capture_price_eur_mwh"),
                "curtailed_share": self.year_one_full["curtailed_kwh"] / max(self.year_one_full["pv_kwh"], 1e-9),
                "self_consumption_share": self.year_one_full["self_consumed_kwh"] / max(self.year_one_full["pv_kwh"], 1e-9)}


def simulate(cfg: SystemConfig, scenario: str = "base", proj: pd.DataFrame | None = None,
             pv_profile: pd.Series | None = None, resource: dict | None = None, load_kwh=None,
             **finance_overrides) -> SimulationResult:
    proj = load_projections() if proj is None else proj
    if pv_profile is None:
        pv_profile, resource = pv_profile_for(cfg)
    prices = scenario_prices(proj, scenario)
    pv_profile = pd.Series(pv_profile.to_numpy()[: len(prices)], index=prices.index)
    cfg_nb = copy.deepcopy(cfg)
    cfg_nb.battery_hours, cfg_nb.battery_kw = 0.0, 0.0
    y_pv = year_one(cfg_nb, pv_profile, prices, load_kwh)
    y_full = year_one(cfg, pv_profile, prices, load_kwh) if cfg.battery_kwh > 0 else y_pv
    pidx = price_index(proj, scenario, pv_profile, cfg.mode)
    fin = cashflows(cfg, y_pv, y_full, pidx, **finance_overrides)
    return SimulationResult(cfg, resource or {}, y_pv, y_full, fin, pidx, scenario)


# --------------------------------------------------------------------------- risk
def _scaled_cashflows(res: SimulationResult, *, price_mult=1.0, yield_mult=1.0, capex_mult=1.0, **kw) -> FinancialResult:
    """Re-run the 25-year model with revenue scaled (price/yield) - avoids re-dispatching.
    Valid because multiplying all prices by k scales the dispatch objective by k (same optimum)."""
    s = price_mult * yield_mult
    y_pv = {**res.year_one_pv, "net_value": res.year_one_pv["net_value"] * s,
            "sales_revenue": res.year_one_pv.get("sales_revenue", 0.0) * s, "pv_kwh": res.year_one_pv["pv_kwh"] * yield_mult}
    y_full = {**res.year_one_full, "net_value": res.year_one_full["net_value"] * s,
              "sales_revenue": res.year_one_full.get("sales_revenue", 0.0) * s, "pv_kwh": res.year_one_full["pv_kwh"] * yield_mult}
    cfg = copy.deepcopy(res.cfg)
    cfg.capex_multiplier = res.cfg.capex_multiplier * capex_mult
    return cashflows(cfg, y_pv, y_full, res.price_index, **kw)


def monte_carlo(res: SimulationResult, n: int = 1000, seed: int = SEED) -> pd.DataFrame:
    """Joint uncertainty (distributions are ASSUMPTIONS, documented in the README)."""
    rng = np.random.default_rng(seed)
    y_cv = (res.resource.get("yield_std_kwh_kwp", 0) or 0) / max(res.resource.get("specific_yield_kwh_kwp", 1), 1)
    draws = pd.DataFrame({
        "price_mult": rng.lognormal(mean=0.0, sigma=0.25, size=n),        # market price level
        "yield_mult": rng.normal(1.0, max(y_cv, 0.01), size=n),           # inter-annual resource (PVGIS std)
        "capex_mult": rng.uniform(0.85, 1.15, size=n),
        "opex_pct": rng.uniform(0.005, 0.015, size=n),
        "discount_rate": rng.uniform(0.04, 0.08, size=n),
        "degradation": rng.uniform(0.003, 0.007, size=n),
    })
    npv, irrs = [], []
    for d in draws.itertuples():
        f = _scaled_cashflows(res, price_mult=d.price_mult, yield_mult=d.yield_mult, capex_mult=d.capex_mult,
                              opex_pct=d.opex_pct, discount_rate=d.discount_rate, degradation=d.degradation)
        npv.append(f.npv)
        irrs.append(f.irr)
    draws["npv"], draws["irr"] = npv, irrs
    return draws


TORNADO_RANGES = {
    "Electricity price level (-25% / +25%)": ("price_mult", 0.75, 1.25),
    "CAPEX (-15% / +15%)": ("capex_mult", 0.85, 1.15),
    "Discount rate (8% / 4%)": ("discount_rate", 0.08, 0.04),
    "O&M (1.5% / 0.5% of CAPEX)": ("opex_pct", 0.015, 0.005),
    "Specific yield (-1 sd / +1 sd)": ("yield_mult", None, None),
    "Degradation (0.7% / 0.3% per year)": ("degradation", 0.007, 0.003),
}


def tornado(res: SimulationResult) -> pd.DataFrame:
    base = res.finance.npv
    y_cv = (res.resource.get("yield_std_kwh_kwp", 0) or 0) / max(res.resource.get("specific_yield_kwh_kwp", 1), 1)
    rows = []
    for label, (param, lo, hi) in TORNADO_RANGES.items():
        if param == "yield_mult":
            lo, hi = 1 - y_cv, 1 + y_cv
        npv_lo = _scaled_cashflows(res, **{param: lo}).npv
        npv_hi = _scaled_cashflows(res, **{param: hi}).npv
        rows.append({"parameter": label, "npv_low_case": npv_lo, "npv_high_case": npv_hi,
                     "swing": abs(npv_hi - npv_lo), "base_npv": base})
    return pd.DataFrame(rows).sort_values("swing", ascending=False)


# --------------------------------------------------------------------------- verdict
def verdict(cfg: SystemConfig, proj: pd.DataFrame, pv_profile: pd.Series, resource: dict,
            target_irr: float = 0.06, load_kwh=None) -> dict:
    """NPV grid over price x CAPEX scenarios and the subsidy needed to reach `target_irr`."""
    grid = []
    for sc in SCENARIOS:
        res = simulate(cfg, sc, proj, pv_profile, resource, load_kwh)
        for label, mult in (("CAPEX -20%", 0.8), ("CAPEX base", 1.0), ("CAPEX +20%", 1.2)):
            f = _scaled_cashflows(res, capex_mult=mult)
            grid.append({"price_scenario": sc, "capex_case": label, "npv": f.npv, "irr": f.irr,
                         "required_subsidy": required_subsidy(f, target_irr)})
    g = pd.DataFrame(grid)
    base = g[(g.price_scenario == "base") & (g.capex_case == "CAPEX base")].iloc[0]
    share_pos = float((g["npv"] > 0).mean())
    if base.npv > 0 and share_pos >= 2 / 3:
        text = "Makes economic sense: positive NPV in the base case and in most price/CAPEX combinations."
    elif base.npv > 0:
        text = "Marginal: positive NPV in the base case but fragile to lower prices or higher costs."
    else:
        text = (f"Does not pay off in the base case; an up-front subsidy of about "
                f"{base.required_subsidy:,.0f} EUR would be needed to reach a {target_irr:.0%} return.")
    return {"grid": g, "text": text, "share_positive": share_pos, "base_required_subsidy": float(base.required_subsidy),
            "target_irr": target_irr}
