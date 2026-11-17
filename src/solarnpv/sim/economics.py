"""From hourly dispatch to 25-year cash flows: NPV, IRR, LCOE, payback, required subsidy.

Revenue logic
-------------
* 'sale' mode: every kWh exported earns the day-ahead price minus the market
  representative's fee and the generator grid toll; IVPEE is charged on sales.
* 'selfconsumption' mode (RD 244/2019, simplified compensation): value = the household's
  bill without the plant minus the bill with it. Imports cost PVPC + excise tax + VAT;
  surplus is credited at the surplus price but the credit cannot exceed the month's
  energy cost (regulatory cap).
Values are nominal EUR, before income tax (stated limitation).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from solarnpv.sim import assumptions as A
from solarnpv.sim.dispatch import dispatch
from solarnpv.sim.system import SystemConfig, capex_breakdown, synthetic_load_profile


# --------------------------------------------------------------------------- one operating year
def year_one(cfg: SystemConfig, pv_kw_per_kwp: pd.Series, prices: pd.DataFrame,
             load_kwh: np.ndarray | None = None) -> dict:
    """Dispatch the plant over one year of hourly prices.

    pv_kw_per_kwp: hourly specific production (typical year, same length/index as prices).
    prices: columns 'spot' and 'pvpc' in EUR/MWh (hourly, same index).
    """
    idx = prices.index
    pv = pv_kw_per_kwp.to_numpy()[: len(idx)] * cfg.kwp
    spot = prices["spot"].to_numpy() / 1000.0                     # EUR/kWh
    rte = A.get("battery_roundtrip_efficiency")
    batt_cost_per_kwh = capex_breakdown(cfg)["battery"] / max(cfg.battery_kwh, 1e-9)
    wear = batt_cost_per_kwh / A.get("battery_cycles_to_80pct") if cfg.battery_kwh > 0 else 0.0

    if cfg.mode == "sale":
        load = np.zeros_like(pv)
        fees = (A.get("market_representation_fee") + A.get("generation_grid_toll")) / 1000.0
        export_price = spot - fees
        import_price = spot + 0.05  # only relevant if grid charging is enabled (assumed 50 EUR/MWh adder)
    else:
        load = load_kwh if load_kwh is not None else synthetic_load_profile(cfg.annual_load_kwh, idx)
        taxes = (1 + A.get("electricity_excise_tax")) * (1 + A.get("vat_electricity"))
        import_price = prices["pvpc"].to_numpy() / 1000.0 * taxes
        export_price = spot                                           # proxy for the regulated surplus price
    res = dispatch(pv, load, import_price, export_price, idx, batt_kwh=cfg.battery_kwh, batt_kw=cfg.battery_kw,
                   rte=rte, grid_limit_kw=cfg.grid_limit_kw, curtail_negative=cfg.curtail_negative,
                   allow_grid_charging=cfg.allow_grid_charging, wear_cost=wear)
    f = res.flows
    exported = (f["pv_grid"] + f["batt_grid"]).to_numpy()
    out = {"flows": f, "pv_kwh": float(pv.sum()), "exported_kwh": float(exported.sum()),
           "curtailed_kwh": float(f["curtail"].sum()), "self_consumed_kwh": float((f["pv_load"] + f["batt_load"]).sum()),
           "battery_throughput_kwh": float((f["batt_load"] + f["batt_grid"]).sum())}
    if cfg.mode == "sale":
        gross = float(np.sum(exported * export_price) - np.sum(f["grid_batt"].to_numpy() * import_price))
        out["sales_revenue"] = float(np.sum(exported * spot))
        out["capture_price_eur_mwh"] = 1000 * out["sales_revenue"] / max(exported.sum(), 1e-9)
        out["net_value"] = gross
    else:
        month = idx.month
        energy_cost_without = pd.Series(load * prices["pvpc"].to_numpy() / 1000.0).groupby(month).sum()
        energy_cost_with = pd.Series((f["grid_load"] + f["grid_batt"]).to_numpy() * prices["pvpc"].to_numpy() / 1000.0).groupby(month).sum()
        credit = pd.Series(exported * export_price).groupby(month).sum().clip(lower=0)
        credit = np.minimum(credit, energy_cost_with)               # compensation cap per billing month
        taxes = (1 + A.get("electricity_excise_tax")) * (1 + A.get("vat_electricity"))
        bill_without = float(energy_cost_without.sum() * taxes)
        bill_with = float((energy_cost_with - credit).sum() * taxes)
        out.update(bill_without=bill_without, bill_with=bill_with, surplus_credit=float(credit.sum() * taxes))
        out["net_value"] = bill_without - bill_with
        out["capture_price_eur_mwh"] = 1000 * float(np.sum(exported * spot)) / max(exported.sum(), 1e-9)
    return out


# --------------------------------------------------------------------------- 25 years
@dataclass
class FinancialResult:
    cashflows: pd.DataFrame
    npv: float
    irr: float
    lcoe_eur_mwh: float
    payback_years: float
    discounted_payback_years: float
    net_benefit: float
    capex: dict


def ivpee_rate(year: int) -> float:
    if year <= 2027:
        return A.get("ivpee_2027")
    return A.get("ivpee_2028_onwards")


def cashflows(cfg: SystemConfig, y1_pv_only: dict, y1_full: dict, price_index: dict[int, float],
              *, discount_rate: float | None = None, opex_pct: float | None = None,
              degradation: float | None = None, start_year: int = 2027,
              lifetime: int | None = None) -> FinancialResult:
    """Project yearly cash flows.

    y1_pv_only / y1_full: year_one() results without / with the battery, so the battery's
    contribution can follow its own ageing (capacity fade, replacement in year 10).
    price_index: multiplier on year-one market value per calendar year (from the price scenario).
    """
    r = A.get("discount_rate_nominal") if discount_rate is None else discount_rate
    opex_pct = A.get("opex_pct_capex") if opex_pct is None else opex_pct
    deg = A.get("module_degradation_annual") if degradation is None else degradation
    deg1 = A.get("module_degradation_first_year")
    life = int(A.get("project_lifetime") if lifetime is None else lifetime)
    infl = A.get("inflation")
    capex = capex_breakdown(cfg)
    c = A.derived_costs()

    pv_value1 = y1_pv_only["net_value"]
    batt_value1 = y1_full["net_value"] - pv_value1
    sales1 = y1_full.get("sales_revenue", 0.0)
    rows = [{"year": start_year - 1, "t": 0, "capex": -capex["total"], "subsidy": cfg.subsidy_eur,
             "revenue": 0.0, "opex": 0.0, "replacements": 0.0, "taxes": 0.0, "energy_kwh": 0.0}]
    cal_life = A.get("battery_calendar_life_to_80pct")
    for t in range(1, life + 1):
        year = start_year + t - 1
        pv_factor = (1 - deg1) * (1 - deg) ** (t - 1)
        age = (t - 1) % int(cal_life)                                 # battery replaced every 10 years
        soh = 1 - 0.2 * age / cal_life
        pidx = price_index.get(year, price_index[max(price_index)])
        revenue = (pv_value1 * pv_factor + batt_value1 * soh) * pidx
        taxes = -ivpee_rate(year) * sales1 * pv_factor * pidx if cfg.mode == "sale" else 0.0
        opex = -opex_pct * (capex["total"] - capex["vat"]) * (1 + infl) ** (t - 1)
        repl = 0.0
        if t == int(A.get("inverter_replacement_year")):
            repl -= cfg.inverter_kw * c["inverter_eur_per_kw"] * (1 + (A.VAT if cfg.mode == "selfconsumption" else 0))
        if cfg.battery_kwh > 0 and t > 1 and (t - 1) % int(cal_life) == 0:
            repl -= capex["battery"] * (1 - A.get("battery_cost_decline")) ** (t - 1) * \
                (1 + (A.VAT if cfg.mode == "selfconsumption" else 0))
        rows.append({"year": year, "t": t, "capex": 0.0, "subsidy": 0.0, "revenue": revenue, "opex": opex,
                     "replacements": repl, "taxes": taxes, "energy_kwh": y1_full["pv_kwh"] * pv_factor})
    cf = pd.DataFrame(rows).set_index("t")
    cf["net"] = cf[["capex", "subsidy", "revenue", "opex", "replacements", "taxes"]].sum(axis=1)
    disc = (1 + r) ** -cf.index.to_numpy()
    cf["discounted"] = cf["net"] * disc
    cf["cumulative"] = cf["net"].cumsum()
    cf["cumulative_discounted"] = cf["discounted"].cumsum()

    npv = float(cf["discounted"].sum())
    costs_pv = float(-(cf["capex"] + cf["subsidy"] + cf["opex"] + cf["replacements"]).mul(disc).sum())
    energy_pv = float((cf["energy_kwh"] * disc).sum())
    return FinancialResult(
        cashflows=cf, npv=npv, irr=irr(cf["net"].to_numpy()),
        lcoe_eur_mwh=1000 * costs_pv / energy_pv if energy_pv > 0 else np.nan,
        payback_years=_payback(cf["cumulative"]), discounted_payback_years=_payback(cf["cumulative_discounted"]),
        net_benefit=float(cf["net"].sum()), capex=capex)


def npv_at(net: np.ndarray, rate: float) -> float:
    return float(np.sum(net * (1 + rate) ** -np.arange(len(net))))


def irr(net: np.ndarray) -> float:
    """Internal rate of return; NaN if the cash flows never change sign or no root in (-99%, 100%)."""
    if not (np.any(net < 0) and np.any(net > 0)):
        return np.nan
    f = lambda rate: npv_at(net, rate)  # noqa: E731
    lo, hi = -0.99, 1.0
    if f(lo) * f(hi) > 0:
        return np.nan
    return float(brentq(f, lo, hi, xtol=1e-10))


def _payback(cum: pd.Series) -> float:
    """Years until cumulative cash flow turns positive (linear interpolation); inf if never."""
    vals = cum.to_numpy()
    for t in range(1, len(vals)):
        if vals[t] >= 0 > vals[t - 1]:
            return float(t - 1 + -vals[t - 1] / (vals[t] - vals[t - 1]))
    return float("inf") if vals[-1] < 0 else 0.0


def required_subsidy(fin: FinancialResult, target_irr: float) -> float:
    """Up-front subsidy that lifts the IRR to `target_irr`.
    Because the subsidy is paid at t=0, it equals -NPV(target_irr) of the unsubsidised flows."""
    net = fin.cashflows["net"].to_numpy().copy()
    net[0] -= fin.cashflows["subsidy"].iloc[0]
    return max(0.0, -npv_at(net, target_irr))
