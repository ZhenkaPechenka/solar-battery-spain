"""PVGIS (JRC) hourly PV production for any point in Europe/Africa.

API: https://re.jrc.ec.europa.eu/api/v5_3/seriescalc  (no key; SARAH3 + ERA5, 2005-2023)
We request 1 kWp, so the output is a *specific yield* (kWh/kWp) that the simulation scales.
"""

from __future__ import annotations

from urllib.parse import urlencode

import numpy as np
import pandas as pd

from solarnpv.config import TIMEZONE
from solarnpv.data.http import DataSourceError, cached_get

PVGIS_BASE = "https://re.jrc.ec.europa.eu/api/v5_3"
PVGIS_YEARS = (2014, 2023)  # last 10 years in the SARAH3 database (verified range 2005-2023)


def _validate(payload):
    if "outputs" not in payload:
        raise ValueError(f"PVGIS error payload: {str(payload)[:200]}")


def fetch_hourly(lat: float, lon: float, *, tilt: float = 30, azimuth: float = 0, loss_pct: float = 14,
                 mounting: str = "free", years: tuple[int, int] = PVGIS_YEARS, optimal: bool = False) -> pd.DataFrame:
    """Hourly AC output for a 1 kWp system.

    azimuth: PVGIS convention, 0 = south, -90 = east, 90 = west.
    mounting: 'free' (open rack, ground or ventilated roof) or 'building' (integrated).
    Returns columns: p_kw (per kWp), poa_wm2, temp_c, wind_ms, index = UTC timestamps.
    """
    q = {
        "lat": round(lat, 4), "lon": round(lon, 4), "pvcalculation": 1, "peakpower": 1, "loss": loss_pct,
        "mountingplace": mounting, "startyear": years[0], "endyear": years[1], "outputformat": "json",
        "components": 0, "pvtechchoice": "crystSi",
    }
    if optimal:
        q["optimalangles"] = 1
    else:
        q["angle"], q["aspect"] = tilt, azimuth
    url = f"{PVGIS_BASE}/seriescalc?{urlencode(q)}"
    payload = cached_get(url, "pvgis", validate=_validate)
    return parse_seriescalc(payload)


def parse_seriescalc(payload: dict) -> pd.DataFrame:
    rows = payload["outputs"]["hourly"]
    df = pd.DataFrame(rows)
    if df.empty:
        raise DataSourceError("PVGIS returned no hourly rows")
    ts = pd.to_datetime(df["time"], format="%Y%m%d:%H%M", utc=True)
    out = pd.DataFrame({
        "p_kw": df["P"].to_numpy() / 1000.0,  # W per kWp -> kW per kWp
        "poa_wm2": df["G(i)"].to_numpy(),
        "temp_c": df["T2m"].to_numpy(),
        "wind_ms": df["WS10m"].to_numpy(),
    }, index=ts)
    out.attrs["meta"] = {"inputs": payload.get("inputs", {})}
    return out


def typical_year(hourly: pd.DataFrame, year: int = 2023) -> pd.DataFrame:
    """Average the multi-year series into one representative 8760-h year in local time.

    Each local (month, day, hour) slot is the mean over all available years, so the profile
    is a P50 estimate rather than one particular weather year. Feb 29 is dropped.
    """
    local = hourly.tz_convert(TIMEZONE)
    key = pd.MultiIndex.from_arrays([local.index.month, local.index.day, local.index.hour], names=["m", "d", "h"])
    mean = hourly.set_axis(key).groupby(level=[0, 1, 2]).mean()
    mean = mean[~((mean.index.get_level_values("m") == 2) & (mean.index.get_level_values("d") == 29))]
    idx = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")  # naive local wall-clock year
    idx = idx[~((idx.month == 2) & (idx.day == 29))]
    full = pd.MultiIndex.from_arrays([idx.month, idx.day, idx.hour], names=["m", "d", "h"])
    out = mean.reindex(full)
    # DST: the spring-forward hour has no observation -> interpolate
    out = out.interpolate(limit_direction="both")
    out.index = idx
    return out


def annual_yields(hourly: pd.DataFrame) -> pd.Series:
    """kWh/kWp per calendar year: used for inter-annual variability in Monte Carlo."""
    local = hourly.tz_convert(TIMEZONE)
    y = local["p_kw"].groupby(local.index.year).sum()
    return y[y.index.map(lambda yr: (local.index.year == yr).sum() >= 8700)]


def location_summary(hourly: pd.DataFrame) -> dict:
    """Headline resource metrics for the UI: yield, irradiation, sunny days, temperature losses."""
    ty = typical_year(hourly)
    daily_poa = ty["poa_wm2"].resample("D").sum() / 1000  # kWh/m2/day
    yields = annual_yields(hourly)
    return {
        "specific_yield_kwh_kwp": float(ty["p_kw"].sum()),
        "yield_std_kwh_kwp": float(yields.std()) if len(yields) > 1 else np.nan,
        "poa_kwh_m2_year": float(daily_poa.sum()),
        "sun_hours_poa": float(daily_poa.sum()),          # peak-sun-hours equivalent (kWh/m2 = h at 1 kW/m2)
        "sunny_days": int((daily_poa >= 4.0).sum()),     # days with >= 4 peak-sun-hours (definition, not a met. statistic)
        "mean_temp_c": float(ty["temp_c"].mean()),
        "monthly_yield": ty["p_kw"].resample("MS").sum().set_axis(range(1, 13)).to_dict(),
    }
