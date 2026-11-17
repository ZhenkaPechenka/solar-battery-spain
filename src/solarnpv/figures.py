"""Static figures for the README (matplotlib). Interactive versions live in the Streamlit app."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from solarnpv import geo
from solarnpv.config import FIGURES_DIR, HIST_END_YEAR, INTERIM_DIR, PROCESSED_DIR, TIMEZONE

# Categorical palette (fixed order, colour-blind checked); grey = neutral / unknown
BLUE, ORANGE, AQUA, YELLOW, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#9b9a94"
INK, INK2 = "#0b0b0b", "#52514e"
SCEN_COLORS = {"low": AQUA, "base": BLUE, "high": ORANGE}
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight", "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#d6d5d0", "axes.grid": True, "grid.color": "#ecebe7",
    "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False, "font.size": 10,
})


def _save(fig, name):
    fig.savefig(FIGURES_DIR / f"{name}.png")
    plt.close(fig)


def fig_market_history():
    prices = pd.read_parquet(INTERIM_DIR / "prices_hourly.parquet")
    gas = pd.read_parquet(INTERIM_DIR / "gas_daily.parquet")["gas_eur_mwh"]
    lt = prices.index.tz_convert(TIMEZONE)
    s = pd.Series(prices["spot"].to_numpy(), index=lt.tz_localize(None))
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1.4, 1]})
    m = s.resample("MS").mean()
    axes[0].plot(m.index, m.values, color=BLUE, lw=2, label="Day-ahead price (monthly mean)")
    axes[0].plot(gas.resample("MS").mean().index, gas.resample("MS").mean().values, color=ORANGE, lw=2,
                 label="Gas MIBGAS day-ahead (monthly mean)")
    axes[0].set(ylabel="EUR/MWh", title="Spanish power and gas prices, 2019-2025")
    axes[0].legend(loc="upper right")
    years = [y for y in (2019, 2021, 2023, HIST_END_YEAR) if y in set(s.index.year)]
    cols = [GREY, YELLOW, AQUA, BLUE]
    for y, c in zip(years, cols):
        sy = s[s.index.year == y]
        prof = sy.groupby(sy.index.hour).mean()
        axes[1].plot(prof.index, prof.values / sy.mean(), color=c, lw=2, label=str(y))
    axes[1].axhline(1, color=INK2, lw=0.8, ls="--")
    axes[1].set(xlabel="Hour of day", ylabel="Price / annual mean",
                title="The midday 'solar dip' deepens year after year")
    axes[1].legend(ncol=2)
    _save(fig, "01_market_history")


def capture_prices(ref_profile: pd.Series) -> pd.DataFrame:
    """Solar capture price per year: spot weighted by a typical PV profile (Madrid, PVGIS)."""
    prices = pd.read_parquet(INTERIM_DIR / "prices_hourly.parquet")
    lt = prices.index.tz_convert(TIMEZONE).tz_localize(None)
    s = pd.Series(prices["spot"].to_numpy(), index=lt).dropna()
    key = pd.MultiIndex.from_arrays([s.index.month, s.index.day, s.index.hour])
    prof = ref_profile.copy()
    prof.index = pd.MultiIndex.from_arrays([prof.index.month, prof.index.day, prof.index.hour])
    w = prof.reindex(key).to_numpy()
    df = pd.DataFrame({"spot": s.to_numpy(), "w": w, "year": s.index.year}).dropna()
    out = df.groupby("year").apply(lambda g: pd.Series({"baseload": g["spot"].mean(),
                                                          "capture": np.average(g["spot"], weights=g["w"])}),
                                   include_groups=False)
    out["capture_ratio"] = out["capture"] / out["baseload"]
    return out


def fig_capture(ref_profile: pd.Series):
    cp = capture_prices(ref_profile)
    cp = cp[cp.index <= HIST_END_YEAR]
    cp.to_csv(PROCESSED_DIR / "capture_prices.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    x = np.arange(len(cp))
    axes[0].bar(x - 0.2, cp["baseload"], 0.4, color=GREY, label="Baseload (all hours)")
    axes[0].bar(x + 0.2, cp["capture"], 0.4, color=BLUE, label="Solar capture price")
    axes[0].set_xticks(x, cp.index)
    axes[0].set(ylabel="EUR/MWh", title="What a solar plant actually earns vs the average price")
    axes[0].legend()
    axes[1].plot(cp.index, cp["capture_ratio"], color=BLUE, marker="o", lw=2)
    for yv, v in cp["capture_ratio"].items():
        axes[1].annotate(f"{v:.0%}", (yv, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9)
    axes[1].yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    axes[1].set(title="Capture ratio = capture / baseload (cannibalisation)", ylim=(0, 1.15))
    _save(fig, "02_capture_price")


def fig_cv():
    cv = pd.read_csv(PROCESSED_DIR / "cv_metrics.csv")
    piv = cv.pivot_table(index="test_year", columns="model", values="MAE")
    order = ["Seasonal profile (last year)", "Linear (drivers)", "LightGBM"]
    piv = piv[[c for c in order if c in piv.columns]]
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(piv))
    for i, (col, c) in enumerate(zip(piv.columns, [GREY, ORANGE, BLUE])):
        ax.bar(x + (i - 1) * 0.27, piv[col], 0.27, color=c, label=col)
    ax.set_xticks(x, piv.index)
    ax.set(ylabel="MAE (EUR/MWh)", xlabel="Out-of-time test year (trained on all previous years)",
           title="Time-series cross-validation: hourly price error")
    ax.legend()
    _save(fig, "03_cv_mae")


def fig_projections():
    p = pd.read_parquet(PROCESSED_DIR / "price_projections.parquet")
    hist = pd.read_parquet(PROCESSED_DIR / "model_dataset.parquet")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    hy = hist.groupby("year")["spot"].mean()
    hy = hy[hy.index <= HIST_END_YEAR]
    axes[0].plot(hy.index, hy.values, color=INK, marker="o", lw=2, label="History")
    for sc, g in p.groupby("scenario"):
        a = g.groupby("year")["spot"].mean()
        axes[0].plot(a.index, a.values, color=SCEN_COLORS[sc], marker="o", lw=2, label=f"Projection: {sc}")
    axes[0].set(ylabel="EUR/MWh", title="Annual mean day-ahead price: history and scenarios")
    axes[0].legend()
    for sc, g in p[p["year"] == p["year"].min()].groupby("scenario"):
        prof = g.groupby(g.index.hour)["spot"].mean()
        axes[1].plot(prof.index, prof.values, color=SCEN_COLORS[sc], lw=2, label=sc)
    axes[1].set(xlabel="Hour of day", ylabel="EUR/MWh", title=f"Projected daily price shape, {int(p['year'].min())}")
    axes[1].legend()
    _save(fig, "04_price_projections")


def fig_xai_price():
    s = pd.read_csv(PROCESSED_DIR / "xai_price_summary.csv")
    g1 = s[s["game"] == "G1 interventional"].set_index("player")
    g1 = g1.sort_values("shapley")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    y = np.arange(len(g1))
    axes[0].barh(y + 0.2, g1["shapley"], 0.4, color=BLUE, label="Shapley")
    axes[0].barh(y - 0.2, g1["banzhaf"], 0.4, color=ORANGE, label="Banzhaf")
    axes[0].set_yticks(y, g1.index)
    axes[0].set(xlabel="Mean |contribution| to the hourly price (EUR/MWh)",
                title="Drivers of the price: Shapley vs Banzhaf (same cache)")
    axes[0].legend(loc="lower right")
    mid = s[s["game"] == "G1 interventional, 10-17 h"].set_index("player")["shapley_mean_signed"].reindex(g1.index)
    allh = g1["shapley_mean_signed"]
    axes[1].barh(y + 0.2, allh, 0.4, color=GREY, label="All hours")
    axes[1].barh(y - 0.2, mid, 0.4, color=BLUE, label="Solar hours (10-17 h)")
    axes[1].axvline(0, color=INK2, lw=0.8)
    axes[1].set_yticks(y, g1.index)
    axes[1].set(xlabel="Mean signed Shapley contribution vs background (EUR/MWh)",
                title=f"Direction of the push on prices, {HIST_END_YEAR}")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    _save(fig, "05_xai_price_drivers")


def fig_xai_robustness():
    s = pd.read_csv(PROCESSED_DIR / "xai_price_summary.csv")
    games = s["game"].unique()
    players = s[s["game"] == games[0]].sort_values("rank_shapley")["player"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, col, title in ((axes[0], "rank_shapley", "Shapley rank"), (axes[1], "rank_banzhaf", "Banzhaf rank")):
        m = s.pivot_table(index="player", columns="game", values=col).reindex(index=players, columns=games)
        im = ax.imshow(m.to_numpy(), cmap="Blues_r", vmin=1, vmax=len(players), aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.iat[i, j]
                ax.text(j, i, f"{int(v)}", ha="center", va="center", color="white" if v <= 3 else INK, fontsize=9)
        ax.set_xticks(range(len(games)), [g.replace(" (global)", "\n(global)").replace(", ", "\n") for g in games],
                      fontsize=8)
        ax.set_yticks(range(len(players)), players)
        ax.set_title(f"{title} under each characteristic function")
        ax.grid(False)
    _save(fig, "06_xai_robustness")


def fig_case():
    cf = pd.read_csv(PROCESSED_DIR / "case_cashflows.csv")
    mc = pd.read_csv(PROCESSED_DIR / "case_monte_carlo.csv")
    tor = pd.read_csv(PROCESSED_DIR / "case_tornado.csv")
    opts = pd.read_csv(PROCESSED_DIR / "case_battery_options.csv")
    summ = json.loads((PROCESSED_DIR / "case_summary.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax = axes[0, 0]
    ax.bar(cf["year"], cf["net"] / 1e3, color=[ORANGE if v < 0 else BLUE for v in cf["net"]])
    ax.plot(cf["year"], cf["cumulative"] / 1e3, color=INK, lw=2, label="Cumulative (undiscounted)")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set(ylabel="kEUR", title="Cash flows of the best configuration")
    ax.legend()
    ax = axes[0, 1]
    x = np.arange(len(opts))
    ax.bar(x, opts["npv_eur"] / 1e3, color=[BLUE if v >= 0 else ORANGE for v in opts["npv_eur"]], width=0.5)
    for xi, (n, i) in enumerate(zip(opts["npv_eur"], opts["irr"])):
        ax.annotate(f"IRR {i:.1%}" if pd.notna(i) else "IRR n/a", (xi, n / 1e3), textcoords="offset points",
                    xytext=(0, 6 if n >= 0 else -14), ha="center", fontsize=9)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, [f"{int(h)} h battery" if h else "PV only" for h in opts["battery_hours"]])
    ax.set(ylabel="NPV (kEUR)", title="Battery options: 0 / 2 / 4 hours")
    ax = axes[1, 0]
    t = tor.iloc[::-1]
    base = t["base_npv"].iloc[0] / 1e3
    yy = np.arange(len(t))
    worst = np.minimum(t["npv_low_case"], t["npv_high_case"]) / 1e3
    best = np.maximum(t["npv_low_case"], t["npv_high_case"]) / 1e3
    ax.barh(yy, worst - base, left=base, color=ORANGE, label="Unfavourable end of the range")
    ax.barh(yy, best - base, left=base, color=BLUE, label="Favourable end of the range")
    ax.axvline(base, color=INK, lw=1)
    ax.set_yticks(yy, t["parameter"], fontsize=8)
    ax.set(xlabel="NPV (kEUR)", title="Sensitivity (tornado)")
    ax.legend(loc="lower right")
    ax = axes[1, 1]
    ax.hist(mc["npv"] / 1e3, bins=40, color=BLUE, alpha=0.9)
    ax.axvline(0, color=ORANGE, lw=2)
    ax.set(xlabel="NPV (kEUR)", ylabel="Draws",
           title=f"Monte Carlo (n={len(mc)}): P(NPV>0) = {summ['mc_p_npv_positive']:.0%}")
    fig.suptitle(f"Case study: {summ['place']['municipality']} ({summ['place']['ccaa']}), "
                 f"{summ['kwp']:.0f} kWp ground-mounted, selling to the grid", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, "07_case_study")


def fig_npv_game():
    s = pd.read_csv(PROCESSED_DIR / "npv_game_summary.csv")
    games = s["game"].unique()
    fig, axes = plt.subplots(1, len(games), figsize=(15, 4.2), sharey=True)
    for ax, g in zip(np.atleast_1d(axes), games):
        d = s[s["game"] == g].set_index("player").reindex(["PV array", "Battery", "Grid export", "Subsidy"])
        y = np.arange(len(d))
        ax.barh(y + 0.2, d["shapley"] / 1e3, 0.4, color=BLUE, label="Shapley")
        ax.barh(y - 0.2, d["banzhaf"] / 1e3, 0.4, color=ORANGE, label="Banzhaf")
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_yticks(y, d.index)
        ax.set(xlabel="kEUR", title=g)
    np.atleast_1d(axes)[0].legend(loc="lower right")
    fig.suptitle("Who creates the value? NPV attribution between plant components", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, "08_npv_attribution")


def fig_map():
    hm = pd.read_csv(PROCESSED_DIR / "heatmap_provinces.csv")
    prov = geo.provinces().merge(hm, on=["NUTS_ID"], how="left", suffixes=("", "_hm"))
    main = prov[~prov["ccaa"].isin(["Canarias"])]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    for ax, col, title, cmap, fmt in (
            (axes[0], "specific_yield_kwh_kwp", "Specific yield (kWh/kWp/year, PVGIS)", "YlOrBr", "{:.0f}"),
            (axes[1], "npv_eur", "NPV of the reference plant (kEUR)", "Blues", None)):
        vals = main[col] / (1e3 if col == "npv_eur" else 1)
        main.assign(v=vals).plot(column="v", cmap=cmap, legend=True, ax=ax, edgecolor="white", linewidth=0.6,
                                 missing_kwds={"color": "#eeeeee"}, legend_kwds={"shrink": 0.6})
        ax.set_axis_off()
        ax.set_title(title)
    fig.suptitle("Spain: the same 2,000 m2 ground plant in every province (mainland + Balearics)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    _save(fig, "09_spain_map")


def make_all():
    from solarnpv.data import pvgis
    madrid = pvgis.typical_year(pvgis.fetch_hourly(40.4168, -3.7038), year=2023)["p_kw"]
    for fn in (fig_market_history, lambda: fig_capture(madrid), fig_cv, fig_projections, fig_xai_price,
               fig_xai_robustness, fig_case, fig_npv_game, fig_map):
        try:
            fn()
        except FileNotFoundError as e:
            print("skip figure:", e)
