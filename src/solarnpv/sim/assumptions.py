"""Typed access to data/reference/assumptions.csv (the single source of every number).

Each value carries its status (verified / derived / partly verified / assumption), source,
URL and access date; the README table and the app's 'Sources' tab are generated from it.
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from solarnpv.config import REFERENCE_DIR

ASSUMPTIONS_FILE = REFERENCE_DIR / "assumptions.csv"
VAT = 0.21  # also listed in the registry as vat_electricity (same general rate applies to equipment)


@lru_cache(maxsize=1)
def table() -> pd.DataFrame:
    return pd.read_csv(ASSUMPTIONS_FILE)


def get(key: str) -> float:
    row = table().loc[table()["key"] == key]
    if row.empty:
        raise KeyError(f"assumption '{key}' not in {ASSUMPTIONS_FILE.name}")
    return float(row["value"].iloc[0])


def ex_vat(price_incl_vat: float) -> float:
    return price_incl_vat / (1 + VAT)


def derived_costs() -> dict[str, float]:
    """Unit costs (EUR, excl. VAT) derived transparently from the verified price points."""
    module_eur_per_wp = get("module_price_ex_vat") / get("module_power_wp")
    battery_eur_per_kwh = ex_vat(get("battery_module_5kwh_price_incl_vat")) / 5.0
    bms_eur = ex_vat(get("battery_bms_price_incl_vat"))
    inverter_eur_per_kw = ex_vat(get("inverter_10kw_price_incl_vat")) / 10.0
    structure_eur_per_wp = ex_vat(get("structure_ground_6_panels_price_incl_vat")) / (6 * get("module_power_wp"))
    # Installation & soft costs = turnkey benchmark (5 kWp, VAT-inclusive) minus equipment for 5 kWp
    turnkey_5kwp_ex_vat = ex_vat(get("turnkey_residential_pv_price"))
    equipment_5kwp = 5000 * (module_eur_per_wp + structure_eur_per_wp) + ex_vat(get("inverter_6kw_price_incl_vat"))
    soft_5kwp_per_kwp = (turnkey_5kwp_ex_vat - equipment_5kwp) / 5.0
    usd = get("usd_to_eur")
    return {
        "module_eur_per_wp": module_eur_per_wp,
        "structure_eur_per_wp": structure_eur_per_wp,
        "inverter_eur_per_kw": inverter_eur_per_kw,
        "battery_eur_per_kwh": battery_eur_per_kwh,
        "bms_eur_per_15kwh": bms_eur,
        "soft_cost_eur_per_kwp_at_5kwp": soft_5kwp_per_kwp,
        "turnkey_eur_per_kwp_at_5kwp": turnkey_5kwp_ex_vat / 5.0,
        "utility_pv_eur_per_kwp": get("utility_pv_total_installed_cost_2024") * usd,
        "utility_battery_eur_per_kwh": get("utility_battery_cost_2024") * usd,
    }


def as_markdown(statuses: tuple[str, ...] | None = None) -> str:
    t = table()
    if statuses:
        t = t[t["status"].isin(statuses)]
    lines = ["| Parameter | Value | Unit | Status | Source (accessed) |", "|---|---|---|---|---|"]
    for r in t.itertuples():
        src = f"[{r.source}]({r.url})" if isinstance(r.url, str) and r.url else r.source
        lines.append(f"| `{r.key}` | {r.value} | {r.unit} | {r.status} | {src} ({r.accessed}) |")
    return "\n".join(lines)
