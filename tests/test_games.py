"""Consistency tests for the shared-cache Shapley/Banzhaf implementation."""

import itertools
import math

import numpy as np
import pytest

from solarnpv.xai.games import CoalitionCache, compare_rankings, summarize


def brute_force_shapley(players, v):
    """Textbook permutation definition - independent of the cache implementation."""
    n = len(players)
    phi = np.zeros(n)
    for perm in itertools.permutations(range(n)):
        coalition = []
        for p in perm:
            before = v(tuple(sorted(coalition)))
            coalition.append(p)
            phi[p] += v(tuple(sorted(coalition))) - before
    return phi / math.factorial(n)


def test_each_coalition_evaluated_exactly_once():
    calls = []
    cache = CoalitionCache.build(list("abcd"), lambda S: calls.append(S) or len(S))
    assert cache.n_evaluations == 16 == len(calls) == len(set(calls))


def test_shapley_efficiency_sum_equals_grand_coalition():
    rng = np.random.default_rng(0)
    table = rng.normal(size=32)
    cache = CoalitionCache.build(list("abcde"), lambda S: table[sum(1 << i for i in S)])
    assert cache.efficiency_gap() < 1e-10
    assert cache.shapley().sum() == pytest.approx(table[31] - table[0])


def test_shapley_matches_permutation_definition():
    rng = np.random.default_rng(1)
    table = rng.normal(size=16)
    v = lambda S: table[sum(1 << i for i in S)]
    cache = CoalitionCache.build(list("abcd"), v)
    np.testing.assert_allclose(cache.shapley(), brute_force_shapley(list("abcd"), v), atol=1e-12)


def test_glove_game_known_values():
    # one left glove (L), two right gloves (R1, R2): Shapley = (2/3, 1/6, 1/6); Banzhaf = (3/4, 1/4, 1/4)
    v = lambda S: float(0 in S and (1 in S or 2 in S))
    cache = CoalitionCache.build(["L", "R1", "R2"], v)
    np.testing.assert_allclose(cache.shapley(), [2 / 3, 1 / 6, 1 / 6])
    np.testing.assert_allclose(cache.banzhaf(), [3 / 4, 1 / 4, 1 / 4])


def test_additive_game_both_indices_equal_weights():
    w = np.array([3.0, -1.0, 0.5])
    cache = CoalitionCache.build(["a", "b", "c"], lambda S: w[list(S)].sum())
    np.testing.assert_allclose(cache.shapley(), w)
    np.testing.assert_allclose(cache.banzhaf(), w)


def test_null_and_symmetric_players():
    v = lambda S: float(len(set(S) & {0, 1}) == 2)  # player 2 is null, 0 and 1 symmetric
    cache = CoalitionCache.build(["x", "y", "null"], v)
    phi, beta = cache.shapley(), cache.banzhaf()
    assert phi[2] == pytest.approx(0) and beta[2] == pytest.approx(0)
    assert phi[0] == pytest.approx(phi[1]) and beta[0] == pytest.approx(beta[1])


def test_vector_valued_game_is_columnwise():
    rng = np.random.default_rng(2)
    tables = rng.normal(size=(8, 5))
    cache = CoalitionCache.build(["a", "b", "c"], lambda S: tables[sum(1 << i for i in S)])
    for j in range(5):
        single = CoalitionCache.from_values(["a", "b", "c"], tables[:, j])
        np.testing.assert_allclose(cache.shapley()[:, j], single.shapley())
    assert cache.efficiency_gap() < 1e-10


def test_normalized_banzhaf_is_efficient():
    rng = np.random.default_rng(3)
    cache = CoalitionCache.from_values(list("abcd"), rng.normal(size=16) + np.arange(16))
    assert cache.banzhaf_normalized().sum() == pytest.approx(float(cache.grand_value()))


def test_export_round_trip_and_summary():
    cache = CoalitionCache.build(list("abc"), lambda S: float(len(S) ** 2))
    df = cache.to_frame()
    again = CoalitionCache.from_values(list("abc"), df["v0"].to_numpy())
    np.testing.assert_allclose(again.shapley(), cache.shapley())
    s = summarize(cache)
    assert set(s.columns) >= {"shapley", "banzhaf", "rank_shapley", "rank_banzhaf"}


def test_compare_rankings_identical():
    r = compare_rankings([3, 2, 1], [30, 20, 10], k=2)
    assert r["kendall_tau"] == pytest.approx(1) and r["top2_overlap"] == 1
