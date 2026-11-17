"""Hourly day-ahead price model driven by fundamentals, and 3-5 year price projections.

Honest framing: nobody can forecast hourly prices 5 years out from the price series alone,
because prices depend on future gas prices and on how much solar is built. We therefore
fit a *conditional* model, price = f(drivers, calendar), validate it out-of-time, and
project prices under explicit driver scenarios. LightGBM cannot extrapolate beyond the
range seen in training (e.g. solar shares above the historical maximum), so projections
with unprecedented solar shares are conservative; this is stated in the README.

Drivers (daily, national): gas price (MIBGAS), demand, solar / wind / hydro / nuclear
shares of generation, storage discharge / charge as a share of generation (pumped hydro +
batteries, REE balance), mean temperature.
Calendar: hour, day of week, month.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from solarnpv.config import HIST_END_YEAR, INTERIM_DIR, PROCESSED_DIR, SEED, TIMEZONE

DRIVERS = ["gas", "demand_gwh", "solar_share", "wind_share", "hydro_share", "nuclear_share",
           "storage_discharge_share", "storage_charge_share", "temp_c"]
CALENDAR = ["hour", "dow", "month"]
FEATURES = DRIVERS + CALENDAR
# Feature groups = players of the explanation games
PLAYERS = {
    "Gas price": ["gas"], "Demand": ["demand_gwh"], "Solar share": ["solar_share"], "Wind share": ["wind_share"],
    "Hydro share": ["hydro_share"], "Nuclear share": ["nuclear_share"], "Storage": ["storage_discharge_share", "storage_charge_share"],
    "Temperature": ["temp_c"], "Calendar": CALENDAR,
}
# Economic priors as monotone constraints: more gas/demand -> higher price; more renewables -> lower.
MONOTONE = {"gas": 1, "demand_gwh": 1, "solar_share": -1, "wind_share": -1, "hydro_share": -1, "nuclear_share": -1}

LGB_PARAMS = dict(n_estimators=600, learning_rate=0.03, num_leaves=63, min_child_samples=50, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.9, reg_lambda=1.0, random_state=SEED, verbose=-1,
                  monotone_constraints=[MONOTONE.get(f, 0) for f in FEATURES], deterministic=True,
                  force_row_wise=True)


# --------------------------------------------------------------------------- dataset
def daily_drivers() -> pd.DataFrame:
    gen = pd.read_parquet(INTERIM_DIR / "generation_daily.parquet")
    dem = pd.read_parquet(INTERIM_DIR / "demand_daily.parquet")["demand_mwh"]
    gas = pd.read_parquet(INTERIM_DIR / "gas_daily.parquet")["gas_eur_mwh"]
    tmp = pd.read_parquet(INTERIM_DIR / "temperature_daily.parquet")["temp_c"]
    total = gen["total"]
    d = pd.DataFrame(index=gen.index)
    d["solar_share"] = (gen.get("solar_pv", 0) + gen.get("solar_thermal", 0)) / total
    d["wind_share"] = gen["wind"] / total
    d["hydro_share"] = gen["hydro"] / total
    d["nuclear_share"] = gen["nuclear"] / total
    sto = pd.read_parquet(INTERIM_DIR / "storage_daily.parquet").reindex(gen.index)
    d["storage_discharge_share"] = sto["storage_discharge_mwh"] / total
    d["storage_charge_share"] = sto["storage_charge_mwh"] / total
    d["demand_gwh"] = dem.reindex(d.index) / 1000
    d["gas"] = gas.reindex(d.index).ffill(limit=5)        # weekends/holidays: last traded price
    d["temp_c"] = tmp.reindex(d.index)
    return d.dropna()


def hourly_dataset() -> pd.DataFrame:
    prices = pd.read_parquet(INTERIM_DIR / "prices_hourly.parquet")
    d = daily_drivers()
    p = prices.copy()
    local_day = p.index.tz_convert(TIMEZONE).tz_localize(None).normalize() if p.index.tz is not None else p.index.normalize()
    p["date"] = local_day
    df = p.join(d, on="date", how="inner")
    lt = df.index.tz_convert(TIMEZONE) if df.index.tz is not None else df.index
    df["hour"], df["dow"], df["month"], df["year"] = lt.hour, lt.dayofweek, lt.month, lt.year
    return df.dropna(subset=["spot"] + DRIVERS)


# --------------------------------------------------------------------------- models
def fit_lgbm(train: pd.DataFrame) -> lgb.LGBMRegressor:
    m = lgb.LGBMRegressor(**LGB_PARAMS)
    m.fit(train[FEATURES], train["spot"])
    return m


def baseline_profile(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Seasonal climatology: last training year's mean price by (month, hour)."""
    last = train[train["year"] == train["year"].max()]
    prof = last.groupby(["month", "hour"])["spot"].mean()
    return prof.reindex(pd.MultiIndex.from_arrays([test["month"], test["hour"]])).to_numpy()


def baseline_linear(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Linear regression on the same drivers + hour dummies (a strong, transparent baseline)."""
    from sklearn.linear_model import Ridge

    def design(df):
        X = df[DRIVERS].copy()
        return X.join(pd.get_dummies(df["hour"], prefix="h", dtype=float))

    m = Ridge(alpha=1.0).fit(design(train), train["spot"])
    return m.predict(design(test).reindex(columns=design(train).columns, fill_value=0))


def time_series_cv(df: pd.DataFrame, test_years: list[int] | None = None) -> pd.DataFrame:
    """Expanding-window CV by calendar year: train on all years < Y, test on Y."""
    test_years = test_years or [y for y in sorted(df["year"].unique()) if y >= 2022 and y <= HIST_END_YEAR]
    rows = []
    for y in test_years:
        tr, te = df[df["year"] < y], df[df["year"] == y]
        if len(tr) == 0 or len(te) == 0:
            continue
        preds = {"LightGBM": fit_lgbm(tr).predict(te[FEATURES]), "Linear (drivers)": baseline_linear(tr, te),
                 "Seasonal profile (last year)": baseline_profile(tr, te)}
        for name, p in preds.items():
            err = te["spot"].to_numpy() - p
            rows.append({"test_year": y, "model": name, "MAE": np.nanmean(np.abs(err)),
                         "RMSE": float(np.sqrt(np.nanmean(err ** 2))), "n_hours": len(te)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- projections
SCENARIOS = {
    # multipliers / growth applied to the reference year's drivers (ASSUMPTIONS, see README)
    "low":  {"gas_mult": 0.7, "solar_growth_mult": 1.5, "label": "Low prices: cheap gas, fast solar build-out"},
    "base": {"gas_mult": 1.0, "solar_growth_mult": 1.0, "label": "Base: gas at last-12-month level, solar on trend"},
    "high": {"gas_mult": 1.3, "solar_growth_mult": 0.0, "label": "High prices: expensive gas, solar share frozen"},
}


def solar_share_trend(d: pd.DataFrame) -> tuple[float, float]:
    """Linear trend of the annual solar share (share points per year) fitted on history."""
    annual = d["solar_share"].groupby(d.index.year).mean()
    annual = annual[annual.index <= HIST_END_YEAR]
    slope, intercept = np.polyfit(annual.index.to_numpy(), annual.to_numpy(), 1)
    return float(slope), float(annual.iloc[-1])


def project_prices(model: lgb.LGBMRegressor, years: list[int], scenario: str = "base") -> pd.DataFrame:
    """Hourly price projections: reference-year daily drivers re-levelled by scenario."""
    sc = SCENARIOS[scenario]
    d = daily_drivers()
    ref_year = HIST_END_YEAR
    ref = d[d.index.year == ref_year].copy()
    gas_level = d["gas"].iloc[-365:].mean()                      # last 12 months of data
    slope, share_ref = solar_share_trend(d)
    out = []
    for y in years:
        dd = ref.copy()
        dd.index = [pd.Timestamp(year=y, month=t.month, day=min(t.day, 28) if t.month == 2 and t.day == 29 else t.day)
                    for t in dd.index]
        dd = dd[~dd.index.duplicated()]
        target_share = share_ref + slope * sc["solar_growth_mult"] * (y - ref_year)
        dd["solar_share"] = dd["solar_share"] * target_share / ref["solar_share"].mean()
        dd["gas"] = dd["gas"] * sc["gas_mult"] * gas_level / ref["gas"].mean()
        hours = pd.date_range(f"{y}-01-01", f"{y}-12-31 23:00", freq="h")
        hours = hours[~((hours.month == 2) & (hours.day == 29))]
        h = pd.DataFrame(index=hours)
        h = h.join(dd, on=h.index.normalize())
        h[["hour", "dow", "month"]] = np.c_[hours.hour, hours.dayofweek, hours.month]
        h = h.ffill().bfill()
        h["spot"] = model.predict(h[FEATURES])
        h["year"], h["scenario"] = y, scenario
        out.append(h)
    return pd.concat(out)


def pvpc_adder(df: pd.DataFrame) -> pd.Series:
    """Regulated components in PVPC (tolls, charges, other costs) = PVPC - spot,
    averaged by (month, hour) over the last full year. Used to build future retail prices."""
    last = df[df["year"] == HIST_END_YEAR].dropna(subset=["pvpc"])
    return (last["pvpc"] - last["spot"]).groupby([last["month"], last["hour"]]).mean()


def save_projections(model, df: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    adder = pvpc_adder(df)
    frames = []
    for sc in SCENARIOS:
        p = project_prices(model, years, sc)
        p["pvpc"] = p["spot"] + adder.reindex(pd.MultiIndex.from_arrays([p["month"], p["hour"]])).to_numpy()
        frames.append(p[["spot", "pvpc", "year", "scenario"] + DRIVERS])
    out = pd.concat(frames)
    out.to_parquet(PROCESSED_DIR / "price_projections.parquet")
    return out
