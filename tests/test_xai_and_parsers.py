"""Cross-check of the cache-based Shapley against shap.TreeExplainer, and parser tests (no network)."""

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from solarnpv.data.pvgis import parse_seriescalc, typical_year
from solarnpv.forecast.model import FEATURES
from solarnpv.xai.games import CoalitionCache
from solarnpv.xai.price_explain import games_from_cache, prediction_cache


@pytest.fixture(scope="module")
def tiny_model():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(600, len(FEATURES))), columns=FEATURES)
    y = 3 * X["gas"] - 2 * X["solar_share"] + X["gas"] * X["hour"] + rng.normal(scale=0.1, size=600)
    m = lgb.LGBMRegressor(n_estimators=40, num_leaves=8, random_state=0, verbose=-1, deterministic=True,
                          force_row_wise=True).fit(X, y)
    return m, X


def test_all_features_as_players_match_treeshap_exactly(tiny_model):
    shap = pytest.importorskip("shap")
    m, X = tiny_model
    Xe, Xb = X.iloc[:3], X.iloc[200:215]
    singles = {f: [f] for f in FEATURES}
    cache = prediction_cache(m, Xe, Xb, players=singles)
    ours = CoalitionCache.from_values(FEATURES, cache["interventional"]).shapley().T
    expl = shap.TreeExplainer(m, data=Xb[FEATURES], feature_perturbation="interventional")
    theirs = expl.shap_values(Xe[FEATURES], check_additivity=False)
    np.testing.assert_allclose(ours, theirs, atol=1e-6)


def test_loss_game_efficiency(tiny_model):
    m, X = tiny_model
    players = {"g": ["gas"], "s": ["solar_share"], "rest": [f for f in FEATURES if f not in ("gas", "solar_share")]}
    cache = prediction_cache(m, X.iloc[:20], X.iloc[300:320], players=players)
    games = games_from_cache(cache, np.zeros(20), players=players)
    for g in games.values():
        assert g.efficiency_gap() < 1e-8


def test_pvgis_parser_and_typical_year():
    times = pd.date_range("2022-01-01", "2023-12-31 23:00", freq="h", tz="UTC")
    payload = {"inputs": {}, "outputs": {"hourly": [
        {"time": t.strftime("%Y%m%d:%H10"), "P": 500.0 if 9 <= t.hour <= 15 else 0.0, "G(i)": 600.0,
         "T2m": 15.0, "WS10m": 2.0} for t in times]}}
    df = parse_seriescalc(payload)
    assert df["p_kw"].max() == pytest.approx(0.5)
    ty = typical_year(df, year=2027)
    assert len(ty) == 8760 and not ty["p_kw"].isna().any()
