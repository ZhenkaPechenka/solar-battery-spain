# Solar + Battery Profitability in Spain
### A geo-referenced techno-economic simulation with explainable electricity-price projections

![Spain map](reports/figures/09_spain_map.png)

## Motivation
My family owns a plot of land and we are evaluating whether installing solar panels makes economic sense. This project models that decision for **any location in Spain**. Pick a point (map click, region → province → municipality, coordinates or a preset) and the tool simulates a PV plant with an optional battery hour by hour for 25 years. It then reports NPV, IRR, LCOE and payback, the risk around them, and the subsidy needed to reach a target return.

> The public case study below uses a regional preset (Toledo). It deliberately does **not** use the coordinates of my family's plot: private locations are only evaluated locally through the app.

## Methodological basis
The interpretability layer builds on my **Master's thesis (TFM, Master in Data Analytics, Universidad Miguel Hernández)**, *a comparative study of the Shapley and Banzhaf indices for machine-learning interpretability*. The idea carried over is a **single shared cache of the characteristic function**: every coalition is evaluated exactly once, both indices are computed from that same cache under a fixed seed, and their differences therefore come from the index rather than from re-evaluation noise. This repository is a new Python implementation applied to a new domain. It contains neither the thesis text nor its data.

## Key findings

1. **Solar's market value has halved.** The capture price is what a PV plant actually earns: the day-ahead price weighted by a typical PV profile. As a share of the average price it fell from **102% in 2019 to 50% in 2025** (`capture_prices.csv`). Midday prices collapse because thousands of plants sell in the same hours.

2. **A ground-mounted plant that only sells to the grid does not pay off today at base prices.** Take a 2,000 m² plot in Toledo (183 kWp, €117k CAPEX). The base case gives **NPV −€49k at 6%, IRR 0.5%, LCOE €42/MWh**. Even with a 46.6 €/MWh capture price, ~26% of output is curtailed in hours when the price is at or below zero. Monte Carlo gives **P(NPV > 0) = 7.5%**. Only the high-price scenario (expensive gas, solar build-out frozen) yields a positive NPV (IRR 10.8%). The same plant has a negative base-case NPV in **all 50 mainland and Balearic provinces**. The best is Cádiz at IRR 1.1%, the worst Cantabria at −6.9%.

3. **Batteries raise the value per MWh but not the NPV at today's retail prices.** With 2 h and 4 h of storage, the capture price rises from €47 to **€62 and €73/MWh** and curtailment falls from 26% to 19% and 13.5%. The extra CAPEX outweighs this: NPV −€65k and −€76k.

4. **Rooftop self-consumption is close to break-even, which is a very different picture.** A 4.8 kWp roof system (€5.0k incl. VAT) for a household using 4,000 kWh/yr cuts the energy part of the bill from **€746 to €252 per year**. That gives IRR 5.1% and 14.9-year payback in the base case, and IRR 11.3% at high prices. Avoided retail prices are worth far more than wholesale exports.

5. **The characteristic function matters more than the index.** On the same cache, Shapley and Banzhaf rank the price drivers almost identically (Kendall τ = 1.00 / 0.94 / 1.00 across the three games), because interactions between drivers are weak in this model. Changing the characteristic function changes the story, though. Under *interventional* effects the top drivers are gas, wind and calendar. Under the *baseline-point* game they are calendar and storage. Under the global *loss* game they are storage and gas. In solar hours, the calendar pushes prices down by ~€12.7/MWh on average (2025): cannibalisation, measured. The exact cache-based Shapley reproduces `shap.TreeExplainer` to **3.9·10⁻⁶ €/MWh** (4,096 coalitions).

| | |
|---|---|
| ![capture](reports/figures/02_capture_price.png) | ![case](reports/figures/07_case_study.png) |
| ![drivers](reports/figures/05_xai_price_drivers.png) | ![robustness](reports/figures/06_xai_robustness.png) |

## Data
| Source | Content | Access |
|---|---|---|
| [REE REData API](https://www.ree.es/en/apidatos) | hourly day-ahead price (indicator 600, 15-min → hourly), PVPC retail price; daily generation by technology, demand, storage (pumped hydro + batteries) | public, no key |
| [MIBGAS](https://www.mibgas.es) | daily Spanish gas day-ahead reference price (product `GDAES_D+1`) | public Excel files |
| [Open-Meteo archive](https://open-meteo.com) (ERA5) | daily mean temperature, 5 large cities (national proxy) | public, no key |
| [PVGIS v5.3](https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis_en) (JRC) | hourly PV output per kWp for the selected point, SARAH3 2014–2023 | public, no key |
| [Eurostat GISCO](https://ec.europa.eu/eurostat/web/gisco) | autonomous communities and provinces (NUTS 2021), 8,131 municipalities (LAU 2021) © EuroGeographics | public |
| Equipment & cost references | distributor prices (autosolar.es), Huawei datasheets, IRENA *Renewable Power Generation Costs in 2024*, SotySolar/UNEF InformeSolar 2025, tax sources | see [`data/reference/assumptions.csv`](data/reference/assumptions.csv) |

**Every number used by the model** is in [`data/reference/assumptions.csv`](data/reference/assumptions.csv), together with its status (*verified*, *derived*, *partly verified* or *assumption*), source URL and access date. Unconfirmed values are labelled `assumption` and are varied in the sensitivity analysis. Examples: battery round-trip efficiency, O&M, discount rate.

Optional: an ESIOS token (free, by e-mail to consultasios@ree.es) would let you use the official surplus-compensation price instead of the spot-price proxy. Copy `.env.example` to `.env`. Nothing else needs a key.

## Methods
**Plant model**: PVGIS hourly production for the chosen point, tilt and orientation, averaged into a P50 typical year. Sizing comes from the available area (ground cover ratio / usable roof share). CAPEX is built bottom-up from verified distributor prices for modules, inverter, LFP battery, BMS and racking. Installation and soft costs are derived from a turnkey benchmark, with economies of scale floored at IRENA's utility-scale cost. Degradation follows the datasheet (1% in year 1, then 0.4%/yr). The inverter is replaced in year 12 and the battery every 10 years (datasheet calendar life).

**Battery dispatch**: a linear programme solved with HiGHS (via scipy) for a whole year (8,760 h × 9 variables). Each day is optimised on its own prices with day-ahead knowledge only. Constraints cover PV and load balances, state of charge, power, round-trip efficiency, the export limit, optional grid charging and battery wear cost. Curtailment happens when exporting would cost money.

**Economics**: in sell-to-grid mode, revenue is the day-ahead price minus the representative fee and grid toll, with the IVPEE generation tax on its legislated phase-out. In self-consumption mode the RD 244/2019 simplified compensation applies: PVPC + excise tax + VAT avoided, surplus credited and capped at the monthly energy cost. The model reports 25-year cash flows, NPV, IRR, LCOE, simple and discounted payback, and the required subsidy for a target IRR (closed form, because the subsidy is paid at t = 0).

**Prices**: an hourly LightGBM model is driven by fundamentals: gas, demand, solar / wind / hydro / nuclear shares, storage charge/discharge, temperature and calendar. Monotone constraints encode economic priors. Validation is expanding-window by year (train on all earlier years, test on the next), against a seasonal-profile baseline and a linear driver model:

| Test year | LightGBM MAE | Linear (drivers) | Seasonal profile |
|---|---|---|---|
| 2022 (gas crisis, out of range) | 71.3 | 73.5 | 110.0 |
| 2023 | **22.8** | 26.2 | 81.4 |
| 2024 | **23.9** | 29.8 | 44.1 |
| 2025 | **20.8** | 29.9 | 34.2 |

The 2027–2031 projections are **scenarios, not forecasts**. The reference-year drivers are re-levelled for gas (×0.7 / 1.0 / 1.3 of the last-12-month level) and for the solar share (historical trend ×1.5 / 1.0 / frozen). Mean day-ahead price: low 43 → 38, base **63 → 57**, high 86 → 85 €/MWh.

**Explainability (from the TFM)**: `CoalitionCache` enumerates all 2ⁿ coalitions once and returns Shapley, Banzhaf and normalised Banzhaf as linear read-outs. It is tested for efficiency, symmetry, null players, the glove game and the permutation definition. Two games use it:
* **Price drivers**: 9 players and three characteristic functions. G1 is interventional (expectation over a background sample), G2 uses a single baseline reference point, and G3 is a global loss-reduction game (SAGE-like). A fourth view is G1 restricted to solar hours.
* **NPV attribution**: the players are PV array, Battery, Grid export and Subsidy. The characteristic functions are NPV (base prices), NPV (low prices) and undiscounted net benefit. Analytical sanity check: the subsidy only counts if something is built, so Shapley = ¾·s and Banzhaf = ⅞·s, exactly as the cache returns.

The cache is exported to CSV (`v_cache_*.csv`), and [`r/crosscheck_indices.R`](r/crosscheck_indices.R) recomputes both indices in R from the same values, where the thesis code can be dropped in.

**Risk**: Monte Carlo with 1,000 draws (price level, inter-annual yield from PVGIS, CAPEX, O&M, discount rate, degradation), a one-at-a-time tornado, and a price × CAPEX scenario grid with the required subsidy (verdict).

## Dashboard
`streamlit run app/streamlit_app.py`

The sidebar has the location picker (map click, region / province / municipality, lat/lon, 5 presets), plant parameters (roof/ground, area, tilt, orientation, sell vs self-consumption, optional 8,760-h consumption CSV, battery 0 / 2 / 4 h, grid limit, curtailment at negative prices) and economic parameters. The tabs are: result and verdict, risk (Monte Carlo, tornado, scenario grid), comparison of up to 5 locations, Spain map by province, price drivers (Shapley vs Banzhaf), NPV attribution, and sources and assumptions.

## Reproduce
```bash
git clone https://github.com/<your-user>/solar-battery-spain.git
cd solar-battery-spain
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .

make all        # = python -m solarnpv.pipeline all  (downloads data, ~1 h the first time, cached afterwards)
make test       # 22 tests: game axioms, TreeSHAP equality, dispatch feasibility, finance maths, parsers
make app        # Streamlit dashboard
```
Without `make` (Windows): `python -m solarnpv.pipeline all`, `python -m pytest -q`, `streamlit run app/streamlit_app.py`.
The steps can also be run one by one: `geo`, `data`, `forecast`, `explain`, `case`, `household`, `heatmap`, `figures`. One fixed seed (`SEED` in `config.py`) drives CV, LightGBM, background samples and Monte Carlo.

## Repository structure
```
src/solarnpv/
  data/        cached loaders: REE, MIBGAS, Open-Meteo, PVGIS (retries, validation, on-disk cache)
  geo.py       regions, provinces, municipalities, presets, reverse geocoding
  sim/         assumptions registry, sizing & CAPEX, LP dispatch, economics, simulation/risk/verdict
  forecast/    price model, time-series CV, baselines, scenario projections
  xai/         shared-cache Shapley/Banzhaf, price-driver games, NPV attribution game
  pipeline.py  reproducible steps · figures.py  README figures
app/           Streamlit dashboard
notebooks/     analysis.ipynb (executed, reads pipeline outputs)
data/reference assumptions.csv (sources) + geography (versioned, small)
data/processed small result tables used by README and app (raw/interim caches are git-ignored)
r/             R cross-check of both indices from the exported cache
tests/         pytest suite
```

## Limitations
* Prices are **scenarios**. The tree model cannot extrapolate beyond historical driver ranges, so solar shares above the historical maximum are treated conservatively.
* The storage driver is partly **endogenous**: pumped hydro pumps when power is cheap. Its importance is an association, not a causal effect.
* Day-ahead revenues only: no intraday, balancing or capacity revenues, and no PPA.
* Pre-tax (no income tax). Grid-connection costs are site-specific and are 0 unless the user enters a quote. The bill model covers the energy term only (no fixed power term).
* Equipment prices are single-distributor retail prices on one date (2026-11-17). Large buyers pay less, which is why the cost curve is floored at IRENA's utility cost.
* The synthetic household load profile is an assumption. Upload a real 8,760-h profile in the app.
* Canarias, Ceuta and Melilla are separate electricity systems, and mainland prices do not apply there (the app warns).

## Tech stack
Python · pandas · NumPy · SciPy (HiGHS LP) · LightGBM · shap · scikit-learn · GeoPandas · Plotly · Matplotlib · Streamlit · folium · pytest · R (cross-check)
