"""Exogenous price drivers that are not in REE: gas price (MIBGAS) and temperature (Open-Meteo).

* MIBGAS publishes one Excel workbook per year (no key); sheet 'Trading Data PVB(&VTP)',
  day-ahead product GDAES_D+1 reference price (EUR/MWh) by delivery day.
* Open-Meteo archive API (no key, ERA5): daily mean 2 m temperature for five large
  cities; their average is used as a national temperature proxy (assumption).
"""

from __future__ import annotations

import io
from urllib.parse import urlencode

import pandas as pd

from solarnpv.config import HIST_START_YEAR, INTERIM_DIR
from solarnpv.data.http import DataSourceError, cached_get

MIBGAS_URL = "https://www.mibgas.es/en/file-access/MIBGAS_Data_{y}.xlsx?path=AGNO_{y}/XLS"


def _validate_xlsx(content: bytes):
    if not content[:2] == b"PK":  # xlsx = zip container
        raise ValueError("MIBGAS did not return an xlsx file")


def fetch_gas_daily(year_from: int = HIST_START_YEAR, year_to: int | None = None) -> pd.Series:
    year_to = year_to or pd.Timestamp.today().year
    out = []
    for y in range(year_from, year_to + 1):
        content = cached_get(MIBGAS_URL.format(y=y), "mibgas", as_json=False, validate=_validate_xlsx)
        xls = pd.ExcelFile(io.BytesIO(content))
        # Sheet name changed over the years ('Trading Data PVB' -> 'Trading Data PVB&VTP');
        # the day-ahead product GDAES_D+1 and its reference price exist in every year.
        sheet = next((s for s in xls.sheet_names if s in ("Trading Data PVB&VTP", "Trading Data PVB")), None)
        if sheet is None:
            raise DataSourceError(f"MIBGAS {y}: PVB trading sheet not found in {xls.sheet_names}")
        df = pd.read_excel(xls, sheet_name=sheet)
        price_col = next((c for c in df.columns if "Reference Price" in str(c)), None)
        if price_col is None:
            raise DataSourceError(f"MIBGAS {y}: reference price column not found")
        da = df[df["Product"].astype(str).str.startswith("GDAES_D+1")]
        s = pd.Series(pd.to_numeric(da[price_col], errors="coerce").to_numpy(),
                      index=pd.to_datetime(da["First Day Delivery"]), name="gas_eur_mwh")
        out.append(s.dropna())
    s = pd.concat(out).sort_index()
    return s[~s.index.duplicated()]


CITIES = {  # coordinates of city centres (public knowledge)
    "Madrid": (40.4168, -3.7038), "Barcelona": (41.3874, 2.1686), "Valencia": (39.4699, -0.3763),
    "Sevilla": (37.3891, -5.9845), "Bilbao": (43.2630, -2.9350),
}


def fetch_temperature_daily(year_from: int = HIST_START_YEAR, end: str | None = None) -> pd.Series:
    end = end or (pd.Timestamp.today().normalize() - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    series = []
    for name, (lat, lon) in CITIES.items():
        q = {"latitude": lat, "longitude": lon, "start_date": f"{year_from}-01-01", "end_date": end,
             "daily": "temperature_2m_mean", "timezone": "Europe/Madrid"}
        payload = cached_get("https://archive-api.open-meteo.com/v1/archive?" + urlencode(q), "openmeteo")
        d = payload["daily"]
        series.append(pd.Series(d["temperature_2m_mean"], index=pd.to_datetime(d["time"]), name=name))
    return pd.concat(series, axis=1).mean(axis=1).rename("temp_c")


def load_all(refresh: bool = False) -> dict[str, pd.DataFrame]:
    out = {}
    for name, fn in {"gas_daily": fetch_gas_daily, "temperature_daily": fetch_temperature_daily}.items():
        path = INTERIM_DIR / f"{name}.parquet"
        if path.exists() and not refresh:
            out[name] = pd.read_parquet(path)
            continue
        df = fn().to_frame()
        df.to_parquet(path)
        out[name] = df
    return out
