"""Tests for dispatch feasibility and financial maths."""

import numpy as np
import pandas as pd
import pytest

from solarnpv.sim.dispatch import dispatch
from solarnpv.sim.economics import _payback, irr, npv_at, required_subsidy
from solarnpv.sim.system import SystemConfig, capex_breakdown, kwp_from_area

IDX = pd.date_range("2027-06-01", periods=48, freq="h")
PV = np.clip(np.sin((IDX.hour.to_numpy() - 6) / 12 * np.pi), 0, None) * 5.0   # 5 kW peak
PRICE = np.where((IDX.hour >= 10) & (IDX.hour <= 16), 0.02, 0.12)               # cheap midday, dear evening


def test_no_battery_energy_balance():
    res = dispatch(PV, np.zeros(48), PRICE, PRICE, IDX)
    f = res.flows
    np.testing.assert_allclose(f[["pv_load", "pv_batt", "pv_grid", "curtail"]].sum(axis=1), PV)


def test_battery_respects_limits_and_balances():
    res = dispatch(PV, np.zeros(48), PRICE + 0.01, PRICE, IDX, batt_kwh=10, batt_kw=5, rte=0.9, grid_limit_kw=4)
    f = res.flows
    np.testing.assert_allclose(f[["pv_load", "pv_batt", "pv_grid", "curtail"]].sum(axis=1), PV, atol=1e-6)
    assert f["soc"].max() <= 10 + 1e-6
    assert (f["pv_batt"] + f["grid_batt"]).max() <= 5 + 1e-6
    assert (f["pv_grid"] + f["batt_grid"]).max() <= 4 + 1e-6
    # battery shifts energy to the expensive evening hours
    assert f.loc[IDX.hour >= 18, "batt_grid"].sum() > 0


def test_battery_increases_revenue_with_price_spread():
    base = dispatch(PV, np.zeros(48), PRICE, PRICE, IDX)
    batt = dispatch(PV, np.zeros(48), PRICE, PRICE, IDX, batt_kwh=10, batt_kw=5, rte=0.9)
    assert batt.objective < base.objective  # objective = cost, lower is better


def test_negative_prices_are_curtailed():
    neg = np.full(48, -0.01)
    res = dispatch(PV, np.zeros(48), neg, neg, IDX, curtail_negative=True)
    assert res.flows["pv_grid"].sum() == pytest.approx(0)
    assert res.flows["curtail"].sum() == pytest.approx(PV.sum())


def test_self_consumption_covers_load_first():
    load = np.full(48, 1.0)
    res = dispatch(PV, load, np.full(48, 0.25), np.full(48, 0.05), IDX)
    f = res.flows
    np.testing.assert_allclose(f["pv_load"] + f["batt_load"] + f["grid_load"], load)
    assert (f["pv_load"] <= np.minimum(PV, load) + 1e-9).all()


def test_npv_irr_known_case():
    net = np.array([-100.0, 110.0])
    assert irr(net) == pytest.approx(0.10)
    assert npv_at(net, 0.10) == pytest.approx(0.0, abs=1e-9)
    assert np.isnan(irr(np.array([10.0, 10.0])))


def test_payback_interpolates():
    assert _payback(pd.Series([-100.0, -50.0, 0.0, 50.0])) == pytest.approx(2.0)
    assert _payback(pd.Series([-100.0, -60.0, -20.0])) == float("inf")


def test_required_subsidy_reaches_target_irr():
    class F:  # minimal stand-in for FinancialResult
        cashflows = pd.DataFrame({"net": [-1000.0] + [80.0] * 25, "subsidy": [0.0] * 26})
    s = required_subsidy(F, 0.08)
    net = F.cashflows["net"].to_numpy().copy()
    net[0] += s
    assert irr(net) == pytest.approx(0.08, abs=1e-6)


def test_capex_scales_and_floors():
    small = SystemConfig(lat=40, lon=-3, kwp=5, mode="sale")
    big = SystemConfig(lat=40, lon=-3, kwp=1000, mode="sale")
    per_kwp = lambda c: capex_breakdown(c)["total"] / c.kwp  # noqa: E731
    assert per_kwp(big) < per_kwp(small)
    assert kwp_from_area(1000, "ground") > 0
    hh = SystemConfig(lat=40, lon=-3, kwp=5, mode="selfconsumption")
    assert capex_breakdown(hh)["vat"] > 0 and capex_breakdown(small)["vat"] == 0
