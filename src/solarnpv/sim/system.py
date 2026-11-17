"""Plant definition, sizing from available area, and CAPEX build-up.

All unit costs come from `assumptions.derived_costs()` (verified distributor prices +
the turnkey benchmark); scale effects and VAT treatment are explicit, labelled assumptions.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from solarnpv.sim import assumptions as A


@dataclass
class SystemConfig:
    lat: float
    lon: float
    site: str = "ground"              # 'ground' | 'roof'
    mode: str = "sale"                # 'sale' (sell everything) | 'selfconsumption'
    area_m2: float | None = 500.0     # available area; ignored if kwp is given
    kwp: float | None = None          # PV peak power (DC)
    tilt: float = 30.0
    azimuth: float = 0.0              # PVGIS convention: 0 = south, -90 = east, 90 = west
    battery_hours: float = 0.0        # 0 / 2 / 4 h at the battery's rated power
    battery_kw: float | None = None   # default: 50% of PV peak power (assumption)
    grid_limit_kw: float | None = None  # export limit (connection capacity); default = inverter AC power
    curtail_negative: bool = True     # switch off when the export price is negative
    allow_grid_charging: bool = False
    annual_load_kwh: float = 4000.0   # self-consumption only
    subsidy_eur: float = 0.0
    grid_connection_eur: float = 0.0  # get a quote from the distribution company; 0 = not modelled
    capex_multiplier: float = 1.0     # scenario lever on equipment + installation cost
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.kwp is None:
            self.kwp = kwp_from_area(self.area_m2 or 0.0, self.site)
        if self.battery_kw is None:
            self.battery_kw = 0.5 * self.kwp if self.battery_hours > 0 else 0.0
        if self.grid_limit_kw is None:
            self.grid_limit_kw = self.inverter_kw

    @property
    def battery_kwh(self) -> float:
        return float(self.battery_kw * self.battery_hours)

    @property
    def inverter_kw(self) -> float:
        return float(self.kwp)  # DC/AC ratio 1.0 (assumption, conservative for clipping)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["battery_kwh"] = self.battery_kwh
        return d


def module_power_density_w_m2() -> float:
    return A.get("module_power_wp") / A.get("module_area_m2")


def kwp_from_area(area_m2: float, site: str) -> float:
    """Ground: modules cover `ground_cover_ratio` of the land; roof: `roof_usable_fraction`."""
    frac = A.get("ground_cover_ratio") if site == "ground" else A.get("roof_usable_fraction")
    n_modules = math.floor(area_m2 * frac / A.get("module_area_m2"))
    return n_modules * A.get("module_power_wp") / 1000.0


def capex_breakdown(cfg: SystemConfig) -> dict[str, float]:
    """CAPEX in EUR. VAT: households in self-consumption cannot recover it (included);
    a seller registered for VAT recovers it (excluded) - assumption stated in README."""
    c = A.derived_costs()
    b = A.get("soft_cost_scale_exponent")
    kwp = cfg.kwp
    modules = kwp * 1000 * c["module_eur_per_wp"]
    structure = kwp * 1000 * c["structure_eur_per_wp"]
    inverter = cfg.inverter_kw * c["inverter_eur_per_kw"]
    soft = kwp * c["soft_cost_eur_per_kwp_at_5kwp"] * (max(kwp, 5.0) / 5.0) ** (-b) if kwp > 0 else 0.0
    pv_total = modules + structure + inverter + soft
    floor = kwp * c["utility_pv_eur_per_kwp"]
    if pv_total < floor:                      # never cheaper than utility-scale benchmark
        soft += floor - pv_total
    kwh = cfg.battery_kwh
    if kwh > 0:
        retail = c["battery_eur_per_kwh"] + c["bms_eur_per_15kwh"] / 15.0
        per_kwh = max(c["utility_battery_eur_per_kwh"], retail * (max(kwh, 10.0) / 10.0) ** (-b))
        battery = kwh * per_kwh
    else:
        battery = 0.0
    out = {"modules": modules, "structure": structure, "inverter": inverter, "installation_soft": soft,
           "battery": battery, "grid_connection": cfg.grid_connection_eur}
    out = {k: v * (cfg.capex_multiplier if k != "grid_connection" else 1.0) for k, v in out.items()}
    vat = A.VAT if cfg.mode == "selfconsumption" else 0.0
    out["vat"] = vat * sum(out.values())
    out["total"] = sum(out.values())
    return out


def synthetic_load_profile(annual_kwh: float, hours: np.ndarray) -> np.ndarray:
    """Residential hourly load (ASSUMPTION, used only when no real profile is uploaded):
    night base, morning and evening peaks, +25% in Jan/Feb/Jul/Aug/Dec (heating / cooling)."""
    ts = hours
    h = ts.hour.to_numpy()
    shape = 0.6 + 0.6 * np.exp(-((h - 8) ** 2) / 4) + 1.2 * np.exp(-((h - 21) ** 2) / 6)
    season = np.where(np.isin(ts.month.to_numpy(), [1, 2, 7, 8, 12]), 1.25, 1.0)
    prof = shape * season
    return annual_kwh * prof / prof.sum()
