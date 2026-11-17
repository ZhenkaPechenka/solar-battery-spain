"""Red Eléctrica REData API (no key): prices, generation mix and demand.

Checked behaviour (Nov 2026):
  * mercados/precios-mercados-tiempo-real, time_trunc=hour, one month per request:
      id 600 'Precio mercado spot' at 15-min resolution (repeated values before the
      Oct-2025 switch to 15-min MTU) and id 1001 'PVPC' hourly (retail price excl. taxes).
  * generacion/estructura-generacion, time_trunc=day, one year per request.
  * demanda/evolucion, time_trunc=day.
  * balance/balance-electrico, time_trunc=day: storage (pumped hydro, batteries).
Hourly generation by technology is *not* served by REData (needs ESIOS + token).
"""

from __future__ import annotations

import time

import pandas as pd

from solarnpv.config import HIST_END_YEAR, HIST_START_YEAR, INTERIM_DIR, TIMEZONE
from solarnpv.data.http import DataSourceError, cached_get

REE_BASE = "https://apidatos.ree.es/es/datos"
HEADERS = {"Accept": "application/json", "Content-Type": "application/json"}


def _validate(payload):
    if "included" not in payload:
        raise ValueError(f"REE error payload: {str(payload)[:200]}")


def _get(path: str, start: str, end: str, trunc: str) -> dict:
    url = f"{REE_BASE}/{path}?start_date={start}&end_date={end}&time_trunc={trunc}"
    payload = cached_get(url, "ree", headers=HEADERS, validate=_validate)
    time.sleep(0.05)  # be polite on cache misses
    return payload


def _series(payload: dict) -> dict[str, pd.Series]:
    out = {}
    for item in payload["included"]:
        vals = item["attributes"].get("values", [])
        if not vals:
            continue
        s = pd.Series({pd.Timestamp(v["datetime"]): v["value"] for v in vals}, dtype=float)
        out[item["attributes"]["title"]] = s
    return out


def _to_local_index(s: pd.Series) -> pd.Series:
    # REE timestamps carry +01:00 / +02:00 offsets (DST) -> go through UTC
    idx = pd.to_datetime(pd.Index(s.index), utc=True).tz_convert(TIMEZONE)
    return pd.Series(s.to_numpy(), index=idx).sort_index()


def fetch_prices(year_from: int = HIST_START_YEAR, year_to: int = HIST_END_YEAR) -> pd.DataFrame:
    """Hourly day-ahead spot price and PVPC (EUR/MWh), local time index."""
    spot, pvpc = [], []
    last = min(pd.Timestamp(f"{year_to}-12-01"), pd.Timestamp.today().normalize().replace(day=1) - pd.offsets.MonthBegin(1))
    for month_start in pd.date_range(f"{year_from}-01-01", last, freq="MS"):
        end = month_start + pd.offsets.MonthEnd(0)
        p = _get("mercados/precios-mercados-tiempo-real", f"{month_start:%Y-%m-%d}T00:00",
                 f"{end:%Y-%m-%d}T23:59", "hour")
        ser = {item["id"]: item for item in p["included"]}
        for pid, bucket in (("600", spot), ("1001", pvpc)):
            if pid in ser:
                vals = ser[pid]["attributes"]["values"]
                bucket.append(pd.Series({pd.Timestamp(v["datetime"]): v["value"] for v in vals}, dtype=float))
    if not spot:
        raise DataSourceError("REE returned no spot prices")
    s = _to_local_index(pd.concat(spot))
    s = s[~s.index.duplicated()].resample("h").mean()      # 15-min -> hourly mean
    v = _to_local_index(pd.concat(pvpc)) if pvpc else pd.Series(dtype=float)
    v = v[~v.index.duplicated()].resample("h").mean() if len(v) else v
    df = pd.DataFrame({"spot": s, "pvpc": v})
    return df


GEN_COLUMNS = {
    "Hidráulica": "hydro", "Nuclear": "nuclear", "Carbón": "coal", "Ciclo combinado": "ccgt",
    "Eólica": "wind", "Solar fotovoltaica": "solar_pv", "Solar térmica": "solar_thermal",
    "Otras renovables": "other_renewables", "Cogeneración": "cogeneration",
    "Residuos no renovables": "waste_nonren", "Residuos renovables": "waste_ren",
"Generación total": "total",
}


def fetch_generation_daily(year_from: int = HIST_START_YEAR, year_to: int = HIST_END_YEAR) -> pd.DataFrame:
    """Daily national generation by technology (MWh)."""
    frames = []
    for y in range(year_from, year_to + 1):
        p = _get("generacion/estructura-generacion", f"{y}-01-01T00:00", f"{y}-12-31T23:59", "day")
        ser = _series(p)
        frames.append(pd.DataFrame({GEN_COLUMNS.get(k, k): v for k, v in ser.items()}))
    df = pd.concat(frames)
    df.index = pd.to_datetime(pd.Index(df.index), utc=True).tz_convert(TIMEZONE).normalize().tz_localize(None)
    df = df[~df.index.duplicated()].sort_index()
    return df[[c for c in GEN_COLUMNS.values() if c in df.columns]]


def fetch_demand_daily(year_from: int = HIST_START_YEAR, year_to: int = HIST_END_YEAR) -> pd.Series:
    out = []
    for y in range(year_from, year_to + 1):
        p = _get("demanda/evolucion", f"{y}-01-01T00:00", f"{y}-12-31T23:59", "day")
        ser = _series(p)
        out.append(next(iter(ser.values())))
    s = pd.concat(out)
    s.index = pd.to_datetime(pd.Index(s.index), utc=True).tz_convert(TIMEZONE).normalize().tz_localize(None)
    return s[~s.index.duplicated()].sort_index().rename("demand_mwh")


def fetch_storage_daily(year_from: int = HIST_START_YEAR, year_to: int = HIST_END_YEAR) -> pd.DataFrame:
    """Daily storage operation from the electricity balance (MWh): pumped hydro + batteries.
    discharge = turbinación bombeo + entrega batería; charge = |consumo bombeo| + |carga batería|."""
    frames = []
    for y in range(year_from, year_to + 1):
        p = _get("balance/balance-electrico", f"{y}-01-01T00:00", f"{y}-12-31T23:59", "day")
        grp = next(g for g in p["included"] if g["attributes"]["title"] == "Almacenamiento")
        cols = {}
        for c in grp["attributes"]["content"]:
            vals = c["attributes"]["values"]
            cols[c["attributes"]["title"]] = pd.Series({pd.Timestamp(v["datetime"]): v["value"] for v in vals}, dtype=float)
        df = pd.DataFrame(cols)
        col = lambda name: df[name].fillna(0) if name in df else pd.Series(0.0, index=df.index)  # noqa: E731
        out = pd.DataFrame({  # battery series only exist in recent years
            "storage_discharge_mwh": col("Turbinación bombeo") + col("Entrega batería"),
            "storage_charge_mwh": col("Consumo bombeo").abs() + col("Carga batería").abs(),
        })
        frames.append(out)
    df = pd.concat(frames)
    df.index = pd.to_datetime(pd.Index(df.index), utc=True).tz_convert(TIMEZONE).normalize().tz_localize(None)
    return df[~df.index.duplicated()].sort_index()


def load_all(refresh: bool = False) -> dict[str, pd.DataFrame]:
    """Download (or read cache) and store parsed parquet files in data/interim/."""
    targets = {
        "prices_hourly": lambda: fetch_prices(HIST_START_YEAR, HIST_END_YEAR + 1),
        "generation_daily": fetch_generation_daily,
        "demand_daily": lambda: fetch_demand_daily().to_frame(),
        "storage_daily": fetch_storage_daily,
    }
    out = {}
    for name, fn in targets.items():
        path = INTERIM_DIR / f"{name}.parquet"
        if path.exists() and not refresh:
            out[name] = pd.read_parquet(path)
            continue
        df = fn()
        df.to_parquet(path)
        out[name] = df
    return out
