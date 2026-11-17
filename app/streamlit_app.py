"""Streamlit dashboard: PV + battery profitability for any location in Spain.

Run:  streamlit run app/streamlit_app.py   (after `python -m solarnpv.pipeline all`)
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from solarnpv import geo  # noqa: E402
from solarnpv.config import PROCESSED_DIR  # noqa: E402
from solarnpv.sim import assumptions as A  # noqa: E402
from solarnpv.sim import simulate as S  # noqa: E402
from solarnpv.sim.system import SystemConfig  # noqa: E402

BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#9b9a94"
st.set_page_config(page_title="Solar + battery in Spain", page_icon="☀️", layout="wide")


# --------------------------------------------------------------------------- cached data
@st.cache_data(show_spinner=False)
def municipalities():
    return geo.municipalities()


@st.cache_data(show_spinner=False)
def presets():
    return geo.preset_locations()


@st.cache_data(show_spinner=False)
def projections():
    return S.load_projections()


@st.cache_data(show_spinner="Fetching PVGIS hourly data for this point…")
def pv_profile(lat, lon, tilt, azimuth, site):
    cfg = SystemConfig(lat=lat, lon=lon, tilt=tilt, azimuth=azimuth, site=site, kwp=1.0)
    prof, res = S.pv_profile_for(cfg)
    return prof, res


def run(cfg: SystemConfig, scenario: str, load_kwh=None, **fin):
    prof, res = pv_profile(cfg.lat, cfg.lon, cfg.tilt, cfg.azimuth, cfg.site)
    return S.simulate(cfg, scenario, projections(), prof, res, load_kwh, **fin)


def eur(x):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:,.0f} €"


# --------------------------------------------------------------------------- sidebar: location
st.sidebar.title("☀️ Location")
if "locations" not in st.session_state:
    st.session_state.locations = []

how = st.sidebar.radio("Choose a location by", ["Preset", "Region / province / municipality", "Coordinates", "Map click"])
lat = lon = None
label = ""
if how == "Preset":
    name = st.sidebar.selectbox("Preset", list(presets()))
    p = presets()[name]
    lat, lon, label = p["lat"], p["lon"], name
elif how == "Region / province / municipality":
    m = municipalities()
    reg = st.sidebar.selectbox("Autonomous community", sorted(m["ccaa"].dropna().unique()))
    prov = st.sidebar.selectbox("Province", sorted(m.loc[m["ccaa"] == reg, "province"].unique()))
    muni = st.sidebar.selectbox("Municipality", sorted(m.loc[m["province"] == prov, "municipality"].unique()))
    r = m[(m["province"] == prov) & (m["municipality"] == muni)].iloc[0]
    lat, lon, label = float(r.lat), float(r.lon), f"{muni} ({prov})"
elif how == "Coordinates":
    lat = st.sidebar.number_input("Latitude", 27.5, 44.0, 39.87, format="%.4f")
    lon = st.sidebar.number_input("Longitude", -18.5, 4.5, -4.0, format="%.4f")
    label = f"{lat:.3f}, {lon:.3f}"
else:
    import folium
    from streamlit_folium import st_folium
    st.sidebar.caption("Click on the map in the main panel.")

st.title("Is a solar plant with a battery worth it here?")
st.caption("Geo-referenced techno-economic simulation for any location in Spain: PVGIS hourly production, "
           "LP battery dispatch on projected day-ahead prices, 25-year cash flows, risk and explainability.")

if how == "Map click":
    fmap = folium.Map(location=[40.2, -3.7], zoom_start=6, tiles="cartodbpositron")
    for loc in st.session_state.locations:
        folium.Marker([loc["lat"], loc["lon"]], tooltip=loc["label"]).add_to(fmap)
    out = st_folium(fmap, height=380, use_container_width=True, key="pick")
    if out and out.get("last_clicked"):
        lat, lon = out["last_clicked"]["lat"], out["last_clicked"]["lng"]
        label = f"{lat:.3f}, {lon:.3f}"
    else:
        st.info("Click anywhere in Spain to select a location.")
        st.stop()

where = geo.locate(lat, lon)
if where["province"] is None:
    st.error("This point is outside Spain (or offshore). Pick another location.")
    st.stop()
st.sidebar.success(f"{label}\n\n{where['province']} · {where['ccaa']}")

# --------------------------------------------------------------------------- sidebar: plant
st.sidebar.title("⚙️ Plant")
site = st.sidebar.radio("Installation", ["ground", "roof"], horizontal=True)
mode = st.sidebar.radio("Use of the energy", ["sale", "selfconsumption"], horizontal=True,
                        format_func=lambda x: "Sell to grid" if x == "sale" else "Self-consumption")
area = st.sidebar.number_input("Available area (m²)", 10.0, 1_000_000.0, 2000.0 if site == "ground" else 25.0, step=5.0)
tilt = st.sidebar.slider("Tilt (°)", 0, 60, 30)
azimuth = st.sidebar.slider("Orientation (° from south; −90 = east, +90 = west)", -90, 90, 0, step=5)
batt_h = st.sidebar.select_slider("Battery duration", options=[0, 2, 4], value=0, format_func=lambda h: f"{h} h")
batt_frac = st.sidebar.slider("Battery power (% of PV kWp)", 10, 100, 50) / 100 if batt_h else 0.5
cfg_tmp = SystemConfig(lat=lat, lon=lon, site=site, area_m2=area)
grid_limit = st.sidebar.number_input("Grid connection limit (kW)", 0.0, 100_000.0, float(round(cfg_tmp.kwp, 1)))
curtail = st.sidebar.checkbox("Switch off at negative prices", True)
load_kwh, annual_load = None, 4000.0
if mode == "selfconsumption":
    annual_load = st.sidebar.number_input("Annual consumption (kWh)", 500.0, 1_000_000.0, 4000.0, step=100.0)
    up = st.sidebar.file_uploader("Optional: hourly consumption CSV (8760 values, kWh)", type="csv")
    if up is not None:
        vals = pd.read_csv(up).select_dtypes("number").iloc[:, 0].to_numpy()
        if len(vals) >= 8760:
            load_kwh = vals[:8760]
        else:
            st.sidebar.warning("Need at least 8760 hourly values; using the synthetic profile.")
    else:
        st.sidebar.caption("Without a file, a synthetic residential profile is used (assumption).")

st.sidebar.title("💶 Economics")
scenario = st.sidebar.selectbox("Price scenario", ["base", "low", "high"])
subsidy = st.sidebar.number_input("Up-front subsidy (€)", 0.0, 10_000_000.0, 0.0, step=500.0)
grid_cost = st.sidebar.number_input("Grid connection cost (€)", 0.0, 10_000_000.0, 0.0, step=500.0,
                                    help="Ask the distribution company for a quote; not included by default.")
disc = st.sidebar.slider("Discount rate", 0.02, 0.12, float(A.get("discount_rate_nominal")), 0.005, format="%.3f")
target_irr = st.sidebar.slider("Target IRR (for the required subsidy)", 0.02, 0.15, 0.06, 0.005, format="%.3f")

cfg = SystemConfig(lat=lat, lon=lon, site=site, mode=mode, area_m2=area, tilt=tilt, azimuth=azimuth,
                   battery_hours=batt_h, grid_limit_kw=grid_limit, curtail_negative=curtail,
                   annual_load_kwh=annual_load, subsidy_eur=subsidy, grid_connection_eur=grid_cost)
cfg.battery_kw = batt_frac * cfg.kwp if batt_h else 0.0

if mode == "sale" and not where["mainland_market"]:
    st.warning("Canarias, Ceuta and Melilla are separate electricity systems: the mainland day-ahead price used "
               "for 'Sell to grid' does not apply there. Results are indicative only.")
if cfg.kwp <= 0:
    st.error("The area is too small for even one module.")
    st.stop()

if st.sidebar.button("➕ Add to comparison (max 5)"):
    if len(st.session_state.locations) >= 5:
        st.sidebar.warning("Comparison is limited to 5 locations.")
    else:
        st.session_state.locations.append({"label": label, "lat": lat, "lon": lon})
if st.session_state.locations and st.sidebar.button("🗑️ Clear comparison"):
    st.session_state.locations = []

# --------------------------------------------------------------------------- simulate
with st.spinner("Simulating 8,760 hours and 25 years…"):
    res = run(cfg, scenario, load_kwh, discount_rate=disc)
k = res.kpis()
f = res.finance

tabs = st.tabs(["📊 Result", "🎲 Risk", "📍 Compare locations", "🗺️ Spain map", "🔍 Price drivers (XAI)",
                "🧩 Who creates the value?", "📚 Sources & assumptions"])

with tabs[0]:
    c = st.columns(6)
    c[0].metric("PV size", f"{cfg.kwp:,.1f} kWp")
    c[1].metric("Investment", eur(f.capex["total"]))
    c[2].metric("NPV (25 y)", eur(f.npv))
    c[3].metric("IRR", "n/a" if not np.isfinite(f.irr) else f"{f.irr:.1%}")
    c[4].metric("LCOE", f"{f.lcoe_eur_mwh:,.0f} €/MWh")
    c[5].metric("Payback", "never" if not np.isfinite(f.payback_years) else f"{f.payback_years:.1f} y")
    req = S.required_subsidy(f, target_irr)
    msg = (f"**Verdict ({scenario} prices):** NPV {'positive' if f.npv > 0 else 'negative'}. "
           f"Subsidy needed for a {target_irr:.1%} IRR: **{eur(req)}**.")
    (st.success if f.npv > 0 else st.warning)(msg)

    left, right = st.columns(2)
    cf = f.cashflows.reset_index()
    fig = go.Figure()
    fig.add_bar(x=cf["year"], y=cf["net"], marker_color=[ORANGE if v < 0 else BLUE for v in cf["net"]], name="Net cash flow")
    fig.add_scatter(x=cf["year"], y=cf["cumulative"], mode="lines", line=dict(color="#0b0b0b", width=2), name="Cumulative")
    fig.update_layout(title="Cash flows (€)", height=360, margin=dict(t=40, b=10), legend=dict(orientation="h"))
    left.plotly_chart(fig, width="stretch")

    capex = {kk: v for kk, v in f.capex.items() if kk != "total" and v > 0}
    fig = px.pie(names=list(capex), values=list(capex.values()), hole=0.5, title="Investment breakdown",
                 color_discrete_sequence=[BLUE, ORANGE, AQUA, "#eda100", "#e87ba4", "#008300", GREY])
    fig.update_layout(height=360, margin=dict(t=40, b=10))
    right.plotly_chart(fig, width="stretch")

    fl = res.year_one_full["flows"]
    monthly = fl.resample("MS").sum()[["pv_load", "batt_load", "pv_grid", "batt_grid", "curtail"]]
    monthly.index = monthly.index.strftime("%b")
    fig = px.bar(monthly, title="Year-one energy use (kWh/month)", height=360,
                 color_discrete_sequence=[BLUE, AQUA, ORANGE, "#eda100", GREY])
    left.plotly_chart(fig, width="stretch")
    day = fl.loc[fl.index.month == 7].iloc[24 * 14: 24 * 15]
    prices = S.scenario_prices(projections(), scenario)
    fig = go.Figure()
    for col, color in (("pv_grid", ORANGE), ("batt_grid", "#eda100"), ("pv_batt", AQUA), ("pv_load", BLUE)):
        fig.add_bar(x=day.index.hour, y=day[col], name=col, marker_color=color)
    fig.add_scatter(x=day.index.hour, y=prices.loc[day.index, "spot"] / 1000 * day[["pv_grid", "pv_batt"]].sum(axis=1).max()
                    / max(prices.loc[day.index, "spot"].abs().max() / 1000, 1e-9),
                    name="price (scaled)", line=dict(color="#0b0b0b", dash="dot"))
    fig.update_layout(barmode="stack", title="A July day: optimal dispatch (kWh) vs price shape", height=360)
    right.plotly_chart(fig, width="stretch")
    st.caption(f"Resource (PVGIS SARAH3, 2014-2023): {res.resource['specific_yield_kwh_kwp']:,.0f} kWh/kWp/year, "
               f"{res.resource['poa_kwh_m2_year']:,.0f} kWh/m² on the panel plane, {res.resource['sunny_days']} days "
               f"with ≥ 4 peak-sun-hours, mean air temperature {res.resource['mean_temp_c']:.1f} °C. "
               f"Capture price year 1: {k['capture_price_eur_mwh']:,.0f} €/MWh; curtailed {k['curtailed_share']:.1%}.")

with tabs[1]:
    if st.button("Run Monte Carlo (1,000 draws) and tornado"):
        mc = S.monte_carlo(res, n=1000)
        tor = S.tornado(res)
        a, b = st.columns(2)
        fig = px.histogram(mc, x="npv", nbins=40, title=f"NPV distribution - P(NPV>0) = {(mc['npv'] > 0).mean():.0%}",
                           color_discrete_sequence=[BLUE])
        fig.add_vline(x=0, line_color=ORANGE)
        a.plotly_chart(fig, width="stretch")
        t = tor.iloc[::-1]
        fig = go.Figure()
        worst = np.minimum(t["npv_low_case"], t["npv_high_case"])
        best = np.maximum(t["npv_low_case"], t["npv_high_case"])
        fig.add_bar(y=t["parameter"], x=worst - f.npv, base=f.npv, orientation="h", name="unfavourable", marker_color=ORANGE)
        fig.add_bar(y=t["parameter"], x=best - f.npv, base=f.npv, orientation="h", name="favourable", marker_color=BLUE)
        fig.update_layout(barmode="overlay", title="Tornado: NPV sensitivity (€)")
        b.plotly_chart(fig, width="stretch")
        ver = S.verdict(cfg, projections(), *pv_profile(cfg.lat, cfg.lon, cfg.tilt, cfg.azimuth, cfg.site),
                        target_irr=target_irr, load_kwh=load_kwh)
        st.subheader("When does it make sense?")
        st.write(ver["text"])
        st.dataframe(ver["grid"].style.format({"npv": "{:,.0f}", "irr": "{:.1%}", "required_subsidy": "{:,.0f}"}))
    else:
        st.info("Distributions: price level lognormal (σ=0.25), CAPEX ±15%, O&M 0.5-1.5%, discount 4-8%, "
                "degradation 0.3-0.7%/y, yield from PVGIS inter-annual variability (all documented assumptions).")

with tabs[2]:
    locs = st.session_state.locations
    if not locs:
        st.info("Add up to 5 locations with the sidebar button to compare them with the same plant settings.")
    else:
        rows = []
        for loc in locs:
            c2 = copy.deepcopy(cfg)
            c2.lat, c2.lon = loc["lat"], loc["lon"]
            r2 = run(c2, scenario, load_kwh, discount_rate=disc)
            rows.append({"location": loc["label"], "lat": loc["lat"], "lon": loc["lon"], **r2.kpis()})
        comp = pd.DataFrame(rows)
        st.dataframe(comp.drop(columns=["lat", "lon"]).style.format(
            {"npv_eur": "{:,.0f}", "irr": "{:.1%}", "lcoe_eur_mwh": "{:,.0f}", "capex_eur": "{:,.0f}",
             "specific_yield_kwh_kwp": "{:,.0f}", "payback_years": "{:.1f}", "net_benefit_eur": "{:,.0f}",
             "capture_price_eur_mwh": "{:,.0f}", "curtailed_share": "{:.1%}", "self_consumption_share": "{:.1%}",
             "kWp": "{:.1f}", "battery_kWh": "{:.0f}"}))
        fig = px.scatter_map(comp, lat="lat", lon="lon", color="npv_eur", size=np.clip(comp["specific_yield_kwh_kwp"] - 1000, 50, None),
                             hover_name="location", color_continuous_scale="Blues", zoom=4.6, height=420,
                             map_style="carto-positron", title="Compared locations (colour = NPV)")
        st.plotly_chart(fig, width="stretch")

with tabs[3]:
    path = PROCESSED_DIR / "heatmap_provinces.csv"
    if path.exists():
        hm = pd.read_csv(path)
        metric = st.selectbox("Metric", ["npv_eur", "irr", "specific_yield_kwh_kwp", "lcoe_eur_mwh"])
        fig = px.choropleth_map(hm, geojson=geo.provinces_geojson(), locations="NUTS_ID",
                                featureidkey="properties.NUTS_ID", color=metric, hover_name="province",
                                color_continuous_scale="Blues" if metric != "lcoe_eur_mwh" else "Blues_r",
                                center={"lat": 40.0, "lon": -3.5}, zoom=4.4, height=560, map_style="carto-positron")
        st.plotly_chart(fig, width="stretch")
        st.caption("Reference plant: 2,000 m² ground-mounted, selling to the grid, no battery, base prices "
                   "(precomputed by `python -m solarnpv.pipeline heatmap`).")
    else:
        st.info("Run `python -m solarnpv.pipeline heatmap` to build the Spain map.")

with tabs[4]:
    p = PROCESSED_DIR / "xai_price_summary.csv"
    if p.exists():
        s = pd.read_csv(p)
        g = st.selectbox("Characteristic function", s["game"].unique())
        d = s[s["game"] == g].sort_values("shapley")
        fig = go.Figure()
        fig.add_bar(y=d["player"], x=d["shapley"], orientation="h", name="Shapley", marker_color=BLUE)
        fig.add_bar(y=d["player"], x=d["banzhaf"], orientation="h", name="Banzhaf", marker_color=ORANGE)
        fig.update_layout(barmode="group", height=460, title=f"Driver importance - {g}")
        st.plotly_chart(fig, width="stretch")
        st.dataframe(pd.read_csv(PROCESSED_DIR / "xai_price_shapley_vs_banzhaf.csv"))
        st.caption("Both indices are read from the same coalition cache (each coalition evaluated once, fixed seed).")
    else:
        st.info("Run `python -m solarnpv.pipeline explain`.")

with tabs[5]:
    if st.button("Attribute this plant's NPV (simulates 8 configurations x 2 price scenarios)"):
        from solarnpv.xai.npv_game import npv_games
        prof, resrc = pv_profile(cfg.lat, cfg.lon, cfg.tilt, cfg.azimuth, cfg.site)
        proj = projections()
        prices = {sc: S.scenario_prices(proj, sc) for sc in ("base", "low")}
        prof8760 = pd.Series(prof.to_numpy()[:8760], index=prices["base"].index)
        pidx = {sc: S.price_index(proj, sc, prof8760, cfg.mode) for sc in ("base", "low")}
        sub = subsidy if subsidy > 0 else 0.15 * f.capex["total"]
        game = npv_games(cfg, prof8760, prices, pidx, sub, load_kwh)
        st.dataframe(game["summary"].style.format({"shapley": "{:,.0f}", "banzhaf": "{:,.0f}", "banzhaf_normalized": "{:,.0f}"}))
        st.dataframe(game["comparison"])
        st.caption("Shapley splits synergies (e.g. PV needs grid export to earn in 'sell' mode) equally; "
                   "Banzhaf averages marginal effects over all coalitions and does not have to add up to the total.")
    else:
        st.info("Players: PV array, Battery, Grid export, Subsidy. Three characteristic functions: NPV (base), "
                "NPV (low prices) and undiscounted net benefit.")

with tabs[6]:
    st.markdown("Every number used by the model, with status, source and access date.")
    st.dataframe(A.table(), width="stretch")
