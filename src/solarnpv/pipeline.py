"""Reproducible pipeline. Run everything with:  python -m solarnpv.pipeline all

Steps (each can be run alone):  geo | data | forecast | explain | case | household | heatmap | figures
All outputs land in data/processed/ and reports/figures/.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from solarnpv import geo
from solarnpv.config import HIST_END_YEAR, PROCESSED_DIR, PROJECTION_YEARS, SEED, set_global_seed

# Demo location for the README case study: a regional preset, NOT the author's family plot
# (keep private coordinates out of a public repository; run the app locally for those).
CASE_PRESET = "Castilla-La Mancha (Toledo)"
CASE_PARAMS = dict(site="ground", mode="sale", area_m2=2000.0, tilt=30.0, azimuth=0.0)


def step_geo():
    geo.build_reference()


def step_data():
    from solarnpv.data import drivers, ree
    drivers.load_all()
    ree.load_all()


def step_forecast():
    from solarnpv.forecast import model as M
    set_global_seed()
    df = M.hourly_dataset()
    df.to_parquet(PROCESSED_DIR / "model_dataset.parquet")
    cv = M.time_series_cv(df)
    cv.to_csv(PROCESSED_DIR / "cv_metrics.csv", index=False)
    print(cv.pivot_table(index="model", columns="test_year", values="MAE").round(1))
    final = M.fit_lgbm(df[df["year"] <= HIST_END_YEAR])
    final.booster_.save_model(str(PROCESSED_DIR / "lgbm_price_model.txt"))
    proj = M.save_projections(final, df, PROJECTION_YEARS)
    print(proj.groupby(["scenario", "year"])["spot"].mean().unstack().round(1))


def step_explain():
    from solarnpv.forecast import model as M
    from solarnpv.xai import price_explain as X
    set_global_seed()
    df = pd.read_parquet(PROCESSED_DIR / "model_dataset.parquet")
    train, test = df[df["year"] < HIST_END_YEAR], df[df["year"] == HIST_END_YEAR]
    model = M.fit_lgbm(train)   # explain an out-of-time setting: train <= Y-1, explain year Y
    res = X.explain(model, X.sample(test, 300), X.sample(train, 60, seed=SEED + 1))
    for g, s in res["summaries"].items():
        print(f"\n{g}\n", s.round(2))
    print(res["comparisons"])
    # numerical cross-check against shap.TreeExplainer (11 single-feature players, 2048 coalitions)
    cc = X.crosscheck_treeshap(model, X.sample(test, 20, seed=SEED + 2), X.sample(train, 20, seed=SEED + 3))
    print("TreeSHAP cross-check:", cc)


def _case_config():
    from solarnpv.sim.system import SystemConfig
    p = geo.preset_locations()[CASE_PRESET]
    return SystemConfig(lat=p["lat"], lon=p["lon"], **CASE_PARAMS), p


def step_case():
    """Case study: battery 0/2/4 h, NPV attribution games, Monte Carlo, tornado, verdict."""
    import copy

    from solarnpv.sim import simulate as S
    from solarnpv.xai.npv_game import npv_games
    set_global_seed()
    proj = S.load_projections()
    cfg0, place = _case_config()
    profile, resource = S.pv_profile_for(cfg0)
    rows, results = [], {}
    for hours in (0, 2, 4):
        cfg = copy.deepcopy(cfg0)
        cfg.battery_hours = hours
        cfg.battery_kw = 0.5 * cfg.kwp if hours else 0.0
        r = S.simulate(cfg, "base", proj, profile, resource)
        results[hours] = r
        rows.append({"battery_hours": hours, **r.kpis()})
    kp = pd.DataFrame(rows)
    kp.to_csv(PROCESSED_DIR / "case_battery_options.csv", index=False)
    print(kp.round(3).T)

    best_h = int(kp.loc[kp["npv_eur"].idxmax(), "battery_hours"])
    best = results[best_h]
    best.finance.cashflows.to_csv(PROCESSED_DIR / "case_cashflows.csv")
    mc = S.monte_carlo(best, n=1000)
    mc.to_csv(PROCESSED_DIR / "case_monte_carlo.csv", index=False)
    tor = S.tornado(best)
    tor.to_csv(PROCESSED_DIR / "case_tornado.csv", index=False)
    ver = S.verdict(best.cfg, proj, profile, resource, target_irr=0.06)
    ver["grid"].to_csv(PROCESSED_DIR / "case_verdict_grid.csv", index=False)

    # NPV attribution game on the 2-hour configuration (so that the battery is a real player)
    cfg2 = results[2].cfg
    prices = {sc: S.scenario_prices(proj, sc) for sc in ("base", "low")}
    pidx = {sc: S.price_index(proj, sc, pd.Series(profile.to_numpy()[:8760], index=prices[sc].index), cfg2.mode)
            for sc in ("base", "low")}
    prof = pd.Series(profile.to_numpy()[:8760], index=prices["base"].index)
    subsidy = 0.15 * results[2].finance.capex["total"]   # illustrative grant = 15% of CAPEX (assumption)
    game = npv_games(cfg2, prof, prices, pidx, subsidy)
    game["summary"].to_csv(PROCESSED_DIR / "npv_game_summary.csv", index=False)
    game["comparison"].to_csv(PROCESSED_DIR / "npv_game_comparison.csv", index=False)
    game["coalitions"].to_csv(PROCESSED_DIR / "npv_game_coalitions.csv", index=False)
    print(game["summary"].round(0))

    summary = {"place": place, "params": CASE_PARAMS, "kwp": cfg0.kwp, "best_battery_hours": best_h,
               "resource": {k: v for k, v in resource.items() if k != "monthly_yield"},
               "monthly_yield": resource["monthly_yield"], "kpis_best": best.kpis(),
               "mc_p_npv_positive": float((mc["npv"] > 0).mean()),
               "mc_npv_p10_p50_p90": [float(x) for x in mc["npv"].quantile([.1, .5, .9])],
               "verdict": ver["text"], "required_subsidy_base": ver["base_required_subsidy"],
               "illustrative_subsidy": subsidy}
    (PROCESSED_DIR / "case_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


def step_household():
    """Rooftop self-consumption for a household (same location), with and without a battery."""
    import copy

    from solarnpv.sim import simulate as S
    from solarnpv.sim.system import SystemConfig
    proj = S.load_projections()
    p = geo.preset_locations()[CASE_PRESET]
    base = SystemConfig(lat=p["lat"], lon=p["lon"], site="roof", mode="selfconsumption", area_m2=25.0,
                        annual_load_kwh=4000.0)
    profile, resource = S.pv_profile_for(base)
    rows = []
    for hours in (0, 2):
        for sc in ("low", "base", "high"):
            cfg = copy.deepcopy(base)
            cfg.battery_hours = hours
            cfg.battery_kw = 0.5 * cfg.kwp if hours else 0.0
            r = S.simulate(cfg, sc, proj, profile, resource)
            y = r.year_one_full
            rows.append({"battery_hours": hours, "price_scenario": sc, **r.kpis(),
                         "bill_without_eur": y["bill_without"], "bill_with_eur": y["bill_with"],
                         "required_subsidy_6pct": S.required_subsidy(r.finance, 0.06)})
    df = pd.DataFrame(rows)
    df.to_csv(PROCESSED_DIR / "case_household.csv", index=False)
    print(df.round(3).T)


def step_heatmap(hours: int = 0):
    """NPV / IRR for a standard plant at one point per province (Spain map)."""
    from solarnpv.sim import simulate as S
    from solarnpv.sim.system import SystemConfig
    proj = S.load_projections()
    pts = geo.province_points()
    rows = []
    for r in pts.itertuples():
        loc = geo.locate(r.lat, r.lon)
        cfg = SystemConfig(lat=r.lat, lon=r.lon, battery_hours=hours, **CASE_PARAMS)
        try:
            res = S.simulate(cfg, "base", proj)
        except Exception as e:  # noqa: BLE001 - keep going, record the failure
            print("skip", r.province, e)
            continue
        rows.append({"NUTS_ID": r.NUTS_ID, "province": r.province, "ccaa": r.ccaa, "lat": r.lat, "lon": r.lon,
                     "mainland_market": loc["mainland_market"], **res.kpis()})
        print(f"{r.province:30s} yield={res.resource['specific_yield_kwh_kwp']:7.0f}  NPV={res.finance.npv:10.0f}")
    pd.DataFrame(rows).to_csv(PROCESSED_DIR / "heatmap_provinces.csv", index=False)


def step_figures():
    from solarnpv import figures
    figures.make_all()


STEPS = {"geo": step_geo, "data": step_data, "forecast": step_forecast, "explain": step_explain,
         "case": step_case, "household": step_household, "heatmap": step_heatmap, "figures": step_figures}


def main(argv: list[str]) -> None:
    names = list(STEPS) if not argv or argv[0] == "all" else argv
    for name in names:
        t = time.time()
        print(f"\n=== {name} ===")
        STEPS[name]()
        print(f"--- {name} done in {time.time() - t:.0f}s")


if __name__ == "__main__":
    np.set_printoptions(suppress=True)
    pd.set_option("display.width", 200)
    main(sys.argv[1:])
