"""Spanish administrative geography for location selection and maps.

Source: Eurostat GISCO (© EuroGeographics for the administrative boundaries).
  * NUTS 2021 level 2 (= autonomous communities) and level 3 (= provinces; islands in
    Canarias/Baleares), 1:20M, EPSG:4326.
  * LAU 2021 (= the 8,131 municipalities), 1:1M; we keep only a point per municipality.
`build_reference()` downloads once and writes small files to data/reference/ which are
versioned, so the app works without re-downloading.
"""

from __future__ import annotations

import io
import json

import geopandas as gpd
import pandas as pd

from solarnpv.config import REFERENCE_DIR
from solarnpv.data.http import cached_get

GISCO = "https://gisco-services.ec.europa.eu/distribution/v2"
NUTS_URL = GISCO + "/nuts/geojson/NUTS_RG_20M_2021_4326_LEVL_{lvl}.geojson"
LAU_URL = GISCO + "/lau/parquet/LAU_RG_01M_2021_4326.parquet"

CCAA_FILE = REFERENCE_DIR / "ccaa_es.geojson"
PROV_FILE = REFERENCE_DIR / "provinces_es.geojson"
MUNI_FILE = REFERENCE_DIR / "municipalities_es.csv"

# Systems outside the mainland day-ahead price zone (sale-to-grid prices do not apply as modelled).
NON_MAINLAND = {"Canarias", "Ciudad de Ceuta", "Ciudad de Melilla", "Ciudad Autónoma de Ceuta", "Ciudad Autónoma de Melilla"}

# Presets requested for the app: the regional capital municipality of each region.
PRESETS = {
    "Andalucía (Sevilla)": ("Andalucía", "Sevilla"),
    "Castilla-La Mancha (Toledo)": ("Castilla-La Mancha", "Toledo"),
    "Aragón (Zaragoza)": ("Aragón", "Zaragoza"),
    "Comunitat Valenciana (València)": ("Comunitat Valenciana", "València"),
    "Cataluña (Barcelona)": ("Cataluña", "Barcelona"),
}


def _nuts(level: int) -> gpd.GeoDataFrame:
    payload = cached_get(NUTS_URL.format(lvl=level), "gisco")
    g = gpd.GeoDataFrame.from_features(payload["features"], crs="EPSG:4326")
    return g[g["CNTR_CODE"] == "ES"].reset_index(drop=True)


def build_reference(simplify_deg: float = 0.005) -> None:
    ccaa = _nuts(2)[["NUTS_ID", "NAME_LATN", "geometry"]].rename(columns={"NAME_LATN": "ccaa"})
    prov = _nuts(3)[["NUTS_ID", "NAME_LATN", "geometry"]].rename(columns={"NAME_LATN": "province"})
    prov["ccaa_id"] = prov["NUTS_ID"].str[:4]
    prov = prov.merge(ccaa[["NUTS_ID", "ccaa"]].rename(columns={"NUTS_ID": "ccaa_id"}), on="ccaa_id")
    for g in (ccaa, prov):
        g["geometry"] = g.geometry.simplify(simplify_deg, preserve_topology=True)
    ccaa.to_file(CCAA_FILE, driver="GeoJSON")
    prov.to_file(PROV_FILE, driver="GeoJSON")

    lau = gpd.read_parquet(io.BytesIO(cached_get(LAU_URL, "gisco", as_json=False)))
    lau = lau[lau["CNTR_CODE"] == "ES"].copy()
    pts = lau.to_crs(3035).representative_point().to_crs(4326)  # always inside the polygon
    muni = gpd.GeoDataFrame({"lau_id": lau["LAU_ID"].astype(str), "municipality": lau["LAU_NAME"],
                             "population": lau.get("POP_2021")}, geometry=pts.values, crs="EPSG:4326")
    muni = gpd.sjoin(muni, prov[["province", "ccaa", "geometry"]], how="left", predicate="within")
    # points on the coastline may miss the generalised polygons -> nearest province
    miss = muni["province"].isna()
    if miss.any():
        near = gpd.sjoin_nearest(muni.loc[miss, ["lau_id", "municipality", "population", "geometry"]].to_crs(3035),
                                 prov[["province", "ccaa", "geometry"]].to_crs(3035), how="left")
        muni.loc[miss, ["province", "ccaa"]] = near[["province", "ccaa"]].to_numpy()
    muni["lat"], muni["lon"] = muni.geometry.y.round(5), muni.geometry.x.round(5)
    muni[["lau_id", "municipality", "province", "ccaa", "population", "lat", "lon"]] \
        .sort_values(["ccaa", "province", "municipality"]).to_csv(MUNI_FILE, index=False)


def municipalities() -> pd.DataFrame:
    if not MUNI_FILE.exists():
        build_reference()
    return pd.read_csv(MUNI_FILE, dtype={"lau_id": str})


def provinces() -> gpd.GeoDataFrame:
    if not PROV_FILE.exists():
        build_reference()
    return gpd.read_file(PROV_FILE)


def ccaa() -> gpd.GeoDataFrame:
    if not CCAA_FILE.exists():
        build_reference()
    return gpd.read_file(CCAA_FILE)


def preset_locations() -> dict[str, dict]:
    m = municipalities()
    out = {}
    for label, (region, town) in PRESETS.items():
        row = m[(m["ccaa"] == region) & (m["municipality"] == town)]
        if row.empty:  # tolerate naming differences between GISCO versions
            row = m[m["municipality"].str.contains(town, case=False, regex=False)].nlargest(1, "population")
        r = row.iloc[0]
        out[label] = {"lat": float(r.lat), "lon": float(r.lon), "municipality": r.municipality,
                      "province": r.province, "ccaa": r.ccaa}
    return out


def locate(lat: float, lon: float) -> dict:
    """Reverse-geocode a point to province / autonomous community (None if outside Spain)."""
    prov = provinces()
    pt = gpd.points_from_xy([lon], [lat])[0]
    hit = prov[prov.contains(pt)]
    if hit.empty:
        # generalised 1:20M coastlines can miss coastal points: accept the nearest province within 25 km
        p3035 = gpd.GeoSeries([pt], crs=4326).to_crs(3035).iloc[0]
        dist = prov.to_crs(3035).distance(p3035)
        if dist.min() > 25_000:
            return {"province": None, "ccaa": None, "mainland_market": False}
        hit = prov.loc[[dist.idxmin()]]
    r = hit.iloc[0]
    return {"province": r.province, "ccaa": r.ccaa, "mainland_market": r.ccaa not in NON_MAINLAND}


def province_points() -> pd.DataFrame:
    """One representative point per province (for the Spain heat map)."""
    prov = provinces()
    pts = prov.to_crs(3035).representative_point().to_crs(4326)
    return pd.DataFrame({"NUTS_ID": prov["NUTS_ID"], "province": prov["province"], "ccaa": prov["ccaa"],
                         "lat": pts.y.round(4), "lon": pts.x.round(4)})


def provinces_geojson() -> dict:
    return json.loads(PROV_FILE.read_text(encoding="utf-8")) if PROV_FILE.exists() else provinces().__geo_interface__
