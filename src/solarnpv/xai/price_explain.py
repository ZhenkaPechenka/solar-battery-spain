"""Which drivers push the electricity price? Shapley vs Banzhaf on three characteristic functions.

Players = driver groups (forecast.model.PLAYERS). For a coalition S, features of players
in S take the explained instance's values; the others are "switched off" in one of two ways.
A single prediction cache M[S, i] is computed ONCE and every game is a read-out of it:

  G1 'interventional' : v_i(S) = E_bg[ f(x_i,S , X_bg,~S) ]     (marginal expectation over a background sample)
  G2 'baseline'       : v_i(S) = f(x_i,S , r_~S)                 (single reference point r = training median)
  G3 'loss'           : v(S)   = MSE(empty) - MSE(S), using G1's predictions   (global, SAGE-like)

G1 equals interventional TreeSHAP when every feature is its own player; we verify that
numerically (`crosscheck_treeshap`). Comparing G1/G2/G3 tests robustness to the choice of
characteristic function; comparing Shapley vs Banzhaf on the same cache isolates the index.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from solarnpv.config import PROCESSED_DIR, SEED
from solarnpv.forecast.model import FEATURES, PLAYERS
from solarnpv.xai.games import CoalitionCache, coalition_members, compare_rankings, summarize


def prediction_cache(model, X_explain: pd.DataFrame, X_background: pd.DataFrame,
                     players: dict[str, list[str]] = PLAYERS) -> dict[str, np.ndarray]:
    """M_int[mask, i] and M_ref[mask, i] for all 2^n coalitions (each evaluated once)."""
    names = list(players)
    n = len(names)
    Xe = X_explain[FEATURES].to_numpy(dtype=float)
    Xb = X_background[FEATURES].to_numpy(dtype=float)
    ref = np.median(Xb, axis=0)
    col = {f: j for j, f in enumerate(FEATURES)}
    ne, nb = len(Xe), len(Xb)
    M_int = np.empty((1 << n, ne))
    M_ref = np.empty((1 << n, ne))
    # Raw booster on numpy arrays (multi-threaded, no DataFrame overhead); several coalitions per call.
    predict = model.booster_.predict if hasattr(model, "booster_") else model.predict
    rows_per_mask = ne * nb + ne
    batch = max(1, 400_000 // rows_per_mask)
    masks = list(range(1 << n))
    for start in range(0, len(masks), batch):
        chunk = masks[start:start + batch]
        blocks = []
        for mask in chunk:
            cols = [col[f] for p in coalition_members(mask, n) for f in players[names[p]]]
            # interventional: tile background, overwrite coalition columns with the instance values
            big = np.tile(Xb, (ne, 1))
            r = np.tile(ref, (ne, 1))      # baseline: single reference point
            if cols:
                big[:, cols] = np.repeat(Xe[:, cols], nb, axis=0)
                r[:, cols] = Xe[:, cols]
            blocks += [big, r]
        pred = predict(np.vstack(blocks))
        pos = 0
        for mask in chunk:
            M_int[mask] = pred[pos:pos + ne * nb].reshape(ne, nb).mean(axis=1)
            pos += ne * nb
            M_ref[mask] = pred[pos:pos + ne]
            pos += ne
    return {"interventional": M_int, "baseline": M_ref}


def games_from_cache(cache: dict[str, np.ndarray], y: np.ndarray, players=PLAYERS) -> dict[str, CoalitionCache]:
    names = list(players)
    mse = ((cache["interventional"] - y[None, :]) ** 2).mean(axis=1)
    return {
        "G1 interventional": CoalitionCache.from_values(names, cache["interventional"], name="G1"),
        "G2 baseline": CoalitionCache.from_values(names, cache["baseline"], name="G2"),
        "G3 loss (global)": CoalitionCache.from_values(names, mse[0] - mse, name="G3"),
    }


def explain(model, df_explain: pd.DataFrame, df_background: pd.DataFrame, out_prefix: str = "price") -> dict:
    cache = prediction_cache(model, df_explain, df_background)
    games = games_from_cache(cache, df_explain["spot"].to_numpy())
    summaries, comparisons = {}, []
    for gname, g in games.items():
        s = summarize(g, aggregate="mean_abs")
        if g.values.ndim == 2:  # signed mean effect = direction of the push on prices
            s["shapley_mean_signed"] = pd.Series(g.shapley().mean(axis=1), index=g.players)
        summaries[gname] = s
        comparisons.append({"game": gname, "efficiency_gap": g.efficiency_gap(),
                            **compare_rankings(s["shapley"], s["banzhaf"])})
        g.to_frame().to_csv(PROCESSED_DIR / f"v_cache_{out_prefix}_{g.name}.csv", index=False)

    # midday subset of G1: what drives prices when solar plants actually sell (capture price)
    midday = df_explain["hour"].between(10, 17).to_numpy()
    g_mid = CoalitionCache.from_values(list(PLAYERS), cache["interventional"][:, midday], name="G1_midday")
    summaries["G1 interventional, 10-17 h"] = summarize(g_mid)
    summaries["G1 interventional, 10-17 h"]["shapley_mean_signed"] = pd.Series(g_mid.shapley().mean(axis=1),
                                                                                 index=g_mid.players)
    # robustness across characteristic functions (Shapley ranking)
    keys = list(summaries)
    robust = pd.DataFrame(index=keys, columns=keys, dtype=float)
    for a in keys:
        for b in keys:
            robust.loc[a, b] = compare_rankings(summaries[a].loc[list(PLAYERS), "shapley"],
                                                summaries[b].loc[list(PLAYERS), "shapley"])["kendall_tau"]
    long = pd.concat({k: v for k, v in summaries.items()}, names=["game", "player"]).reset_index()
    long.to_csv(PROCESSED_DIR / f"xai_{out_prefix}_summary.csv", index=False)
    pd.DataFrame(comparisons).to_csv(PROCESSED_DIR / f"xai_{out_prefix}_shapley_vs_banzhaf.csv", index=False)
    robust.to_csv(PROCESSED_DIR / f"xai_{out_prefix}_robustness_kendall.csv")
    return {"summaries": summaries, "comparisons": pd.DataFrame(comparisons), "robustness": robust}


def crosscheck_treeshap(model, X_explain: pd.DataFrame, X_background: pd.DataFrame) -> dict:
    """Exact interventional Shapley (our cache, one player per feature) vs shap.TreeExplainer."""
    import shap

    singles = {f: [f] for f in FEATURES}
    cache = prediction_cache(model, X_explain, X_background, players=singles)
    ours = CoalitionCache.from_values(FEATURES, cache["interventional"]).shapley().T     # (n_explain, n_features)
    expl = shap.TreeExplainer(model, data=X_background[FEATURES], feature_perturbation="interventional")
    theirs = expl.shap_values(X_explain[FEATURES], check_additivity=False)
    diff = float(np.max(np.abs(ours - theirs)))
    out = {"max_abs_difference_eur_mwh": diff, "n_explain": len(X_explain), "n_background": len(X_background),
           "n_players": len(FEATURES), "coalitions": 1 << len(FEATURES)}
    (PROCESSED_DIR / "treeshap_crosscheck.json").write_text(json.dumps(out, indent=2))
    return out


def sample(df: pd.DataFrame, n: int, seed: int = SEED) -> pd.DataFrame:
    return df.sample(n=min(n, len(df)), random_state=seed)
