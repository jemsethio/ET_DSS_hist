"""
spatial_location.py
===================
Cascading Country → Admin1 → Admin2 → Admin3 location selector backed by
local geoBoundaries GeoPackages (pre-processed from geoBoundaries.org data).

Data sources
------------
- Boundary shapefiles : geoBoundaries.org (open access, CC-BY 4.0)
  Stored as GeoPackages in  data/fews_shp/ETH_ADM{0-3}_proc.gpkg
- Elevation raster    : AWS Terrain Tiles via elevatr (zoom-7, ~600 m/px)
  Stored as GeoTIFF in      data/elevation/ethiopia_dem_z7.tif
  → Also used by weather_extractor.get_elevation()

Key public API
--------------
load_boundaries(country, level) -> GeoDataFrame   (lru_cache)
get_level1_options(country)     -> list[dict]
get_level2_options(country, admin1) -> list[dict]
get_level3_options(country, admin2) -> list[dict]
get_centroid(country, level, name)  -> (lat, lon)
get_best_centroid(...)              -> (lat, lon, name, level)
make_station_code(admin_name)       -> str  (4-char DSSAT code)
build_location_map(...)             -> plotly Figure
register_location_callbacks(app, country)
"""

import pathlib
import functools
import logging
import json

import geopandas as gpd
import pandas as pd
import plotly.graph_objects as go

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE  = pathlib.Path(__file__).parent.parent.resolve()
SHP_DIR = _HERE / "data" / "fews_shp"     # GeoPackage files
ELEV_TIF = _HERE / "data" / "elevation" / "ethiopia_dem_z7.tif"

# Woreda index — pre-computed by notebooks/ET_data_prep.ipynb (Cell 1)
# Contains: adm3_id, station_code, centroid_lat, centroid_lon, elevation_m …
_WOREDA_IDX_PATH = _HERE / "data" / "ET_woreda_index.parquet"
_woreda_index    = None   # lazy-loaded on first call

# Country → ISO3 + 2-char code
COUNTRY_CONFIG = {
    "ethiopia": {"iso3": "ETH", "iso2": "ET", "bbox": (33.0, 3.4, 48.0, 14.9)},
    "senegal":  {"iso3": "SEN", "iso2": "SN", "bbox": (-17.5, 12.3, -11.4, 15.0)},
    "colombia": {"iso3": "COL", "iso2": "CO", "bbox": (-79.0, -4.2, -66.9, 12.5)},
}

# Level → column names in the GeoPackage
LEVEL_NAME_COL = {0: "adm0_name", 1: "adm1_name", 2: "adm2_name", 3: "adm3_name"}
LEVEL_FILE     = {
    0: "ETH_ADM0_proc.gpkg",
    1: "ETH_ADM1_proc.gpkg",
    2: "ETH_ADM2_proc.gpkg",
    3: "ETH_ADM3_proc.gpkg",
}
# Parent column for filtering by parent name
LEVEL_PARENT_COL = {
    1: None,          # no parent filter for admin1
    2: "adm1_name",   # filter admin2 by admin1 name
    3: "adm2_name",   # filter admin3 by admin2 name
}


# ---------------------------------------------------------------------------
# Loading & caching (fast – GeoPackage binary format, lru_cache in memory)
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=8)
def load_boundaries(country: str, level: int) -> gpd.GeoDataFrame:
    """
    Load pre-processed admin boundary GeoPackage for *country* at *level*.

    Returns a GeoDataFrame with columns:
        admN_name, admN_id, adm(N-1)_name [parent], centroid_lat, centroid_lon, geometry
    All cached in memory after first call.
    """
    country_key = country.lower()
    cfg = COUNTRY_CONFIG.get(country_key)
    if cfg is None:
        raise ValueError(f"Unknown country '{country}'. Add to COUNTRY_CONFIG.")

    iso3 = cfg["iso3"]
    fname = LEVEL_FILE.get(level, f"{iso3}_ADM{level}_proc.gpkg")
    layer = f"adm{level}"
    fpath = SHP_DIR / fname

    if not fpath.exists():
        # Fallback: try to download and pre-process on the fly
        logger.warning(f"GeoPackage not found: {fpath}. Attempting to build from source...")
        _build_geopackages_for_country(country_key, iso3)
        if not fpath.exists():
            raise FileNotFoundError(
                f"Boundary file not found: {fpath}\n"
                f"Run 'python -m shared.spatial_location --setup {country}' to download."
            )

    gdf = gpd.read_file(str(fpath), layer=layer)
    gdf = gdf.to_crs("EPSG:4326")
    return gdf


def _build_geopackages_for_country(country: str, iso3: str):
    """
    Download geoBoundaries GeoJSONs and build the processed GeoPackages.
    Called automatically if GeoPackages are missing.
    """
    import numpy as np
    import requests

    SHP_DIR.mkdir(parents=True, exist_ok=True)
    BASE = "https://www.geoboundaries.org/api/current/gbOpen"

    def _download_geojson(level_str: str) -> gpd.GeoDataFrame:
        api_url = f"{BASE}/{iso3}/{level_str}/"
        resp = requests.get(api_url, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        gj_url = data.get("gjDownloadURL", "")
        if not gj_url:
            raise RuntimeError(f"No GeoJSON URL from geoBoundaries API for {iso3}/{level_str}")
        r2 = requests.get(gj_url, timeout=120)
        r2.raise_for_status()
        tmp = SHP_DIR / f"{iso3}_{level_str}.geojson"
        tmp.write_bytes(r2.content)
        return gpd.read_file(str(tmp))

    logger.info(f"Downloading geoBoundaries data for {iso3}...")
    gdfs = {}
    for lvl, tag in [(0,"ADM0"), (1,"ADM1"), (2,"ADM2"), (3,"ADM3")]:
        gdf = _download_geojson(tag)
        gdf = gdf[['shapeName','shapeID','geometry']].rename(
            columns={'shapeName': f'adm{lvl}_name', 'shapeID': f'adm{lvl}_id'}
        )
        gdfs[lvl] = gdf
        logger.info(f"  {tag}: {len(gdf)} features")

    def add_parent_and_centroid(child_gdf, parent_gdf, child_col, parent_col, parent_id_col):
        child_pts = child_gdf.copy()
        try:
            child_pts['geometry'] = child_gdf.to_crs('EPSG:32637').geometry.centroid.to_crs('EPSG:4326')
        except Exception:
            child_pts['geometry'] = child_gdf.geometry.centroid
        joined = gpd.sjoin(
            child_pts[[child_col, 'geometry']],
            parent_gdf[[parent_col, parent_id_col, 'geometry']],
            how='left', predicate='within'
        )
        missing = joined[parent_col].isna()
        if missing.any():
            for idx in joined[missing].index:
                pt = child_pts.loc[idx, 'geometry']
                dists = parent_gdf.geometry.distance(pt)
                nearest = parent_gdf.iloc[dists.argmin()]
                joined.loc[idx, parent_col] = nearest[parent_col]
                joined.loc[idx, parent_id_col] = nearest[parent_id_col]
        child_gdf = pd.concat([
            child_gdf.reset_index(drop=True),
            joined[[parent_col, parent_id_col]].reset_index(drop=True)
        ], axis=1)
        return gpd.GeoDataFrame(child_gdf, crs='EPSG:4326')

    def add_centroids(gdf):
        try:
            proj = gdf.to_crs('EPSG:32637')
            c = proj.geometry.centroid.to_crs('EPSG:4326')
        except Exception:
            c = gdf.geometry.centroid
        gdf = gdf.copy()
        gdf['centroid_lat'] = np.round(c.y.values, 4)
        gdf['centroid_lon'] = np.round(c.x.values, 4)
        return gdf

    # Build hierarchy
    adm0 = add_centroids(gdfs[0])
    adm1 = add_parent_and_centroid(gdfs[1], gdfs[0], 'adm1_name', 'adm0_name', 'adm0_id')
    adm1 = add_centroids(adm1)
    adm2 = add_parent_and_centroid(gdfs[2], adm1, 'adm2_name', 'adm1_name', 'adm1_id')
    adm2 = add_centroids(adm2)
    adm3 = add_parent_and_centroid(gdfs[3], adm2, 'adm3_name', 'adm2_name', 'adm2_id')
    adm3 = add_centroids(adm3)

    # Add adm1_name to adm3 via adm2 lookup
    lkup = adm2[['adm2_name','adm1_name']].drop_duplicates('adm2_name').set_index('adm2_name')['adm1_name']
    adm3['adm1_name'] = adm3['adm2_name'].map(lkup)

    # Save
    for lvl, gdf, layer_name in [(0,adm0,'adm0'),(1,adm1,'adm1'),(2,adm2,'adm2'),(3,adm3,'adm3')]:
        out = SHP_DIR / LEVEL_FILE[lvl]
        gdf.to_file(str(out), driver='GPKG', layer=layer_name)
        logger.info(f"Saved {out}")


# ---------------------------------------------------------------------------
# Dropdown option builders  (fast – filter cached GeoDataFrame)
# ---------------------------------------------------------------------------

def get_level1_options(country: str) -> list:
    """Return sorted Admin-1 dropdown options for the country."""
    try:
        gdf = load_boundaries(country, 1)
        names = sorted(gdf["adm1_name"].dropna().str.strip().unique().tolist())
        return [{"label": n, "value": n} for n in names]
    except Exception as e:
        logger.error(f"get_level1_options error: {e}")
        return []


def get_level2_options(country: str, admin1_name: str) -> list:
    """Return sorted Admin-2 options filtered by admin1."""
    try:
        gdf = load_boundaries(country, 2)
        sub = gdf[gdf["adm1_name"].str.strip() == admin1_name.strip()]
        names = sorted(sub["adm2_name"].dropna().str.strip().unique().tolist())
        return [{"label": n, "value": n} for n in names]
    except Exception as e:
        logger.error(f"get_level2_options error: {e}")
        return []


def get_level3_options(country: str, admin2_name: str) -> list:
    """Return sorted Admin-3 (woreda) options filtered by admin2 (zone)."""
    try:
        gdf = load_boundaries(country, 3)
        sub = gdf[gdf["adm2_name"].str.strip() == admin2_name.strip()]
        names = sorted(sub["adm3_name"].dropna().str.strip().unique().tolist())
        return [{"label": n, "value": n} for n in names]
    except Exception as e:
        logger.error(f"get_level3_options error: {e}")
        return []


# ---------------------------------------------------------------------------
# Centroid extraction  (uses pre-computed centroid_lat/lon columns)
# ---------------------------------------------------------------------------

def get_centroid(country: str, level: int, admin_name: str) -> tuple:
    """
    Return (lat, lon) of the centroid of *admin_name* at *level*.

    Uses pre-computed centroid columns from the GeoPackage for speed.
    Falls back to geometry centroid if columns are missing.

    Returns (None, None) on failure.
    """
    name_col = LEVEL_NAME_COL.get(level)
    if name_col is None:
        return None, None
    try:
        gdf = load_boundaries(country, level)
        row = gdf[gdf[name_col].str.strip() == admin_name.strip()]
        if row.empty:
            logger.warning(f"No geometry for '{admin_name}' at level {level}")
            return None, None
        # Use pre-computed centroid columns if available
        if "centroid_lat" in row.columns and "centroid_lon" in row.columns:
            lat = float(row["centroid_lat"].iloc[0])
            lon = float(row["centroid_lon"].iloc[0])
            return lat, lon
        # Fallback: compute from geometry
        c = row.geometry.iloc[0].centroid
        return round(c.y, 4), round(c.x, 4)
    except Exception as e:
        logger.error(f"get_centroid error: {e}")
        return None, None


def get_best_centroid(country: str,
                      admin1: str = None,
                      admin2: str = None,
                      admin3: str = None) -> tuple:
    """
    Return (lat, lon, admin_name, level) for the most-specific available unit.
    Falls back to coarser levels if the finer level is empty.
    """
    if admin3 and admin3.strip():
        lat, lon = get_centroid(country, 3, admin3)
        if lat is not None:
            return lat, lon, admin3.strip(), 3
    if admin2 and admin2.strip():
        lat, lon = get_centroid(country, 2, admin2)
        if lat is not None:
            return lat, lon, admin2.strip(), 2
    if admin1 and admin1.strip():
        lat, lon = get_centroid(country, 1, admin1)
        if lat is not None:
            return lat, lon, admin1.strip(), 1
    return None, None, None, None


def get_admin_hierarchy(country: str, lat: float, lon: float) -> dict:
    """
    Reverse-geocode (lat, lon) to admin hierarchy dict.
    Returns {'adm1': ..., 'adm2': ..., 'adm3': ...} using spatial point-in-polygon.
    """
    from shapely.geometry import Point
    result = {"adm1": None, "adm2": None, "adm3": None}
    try:
        pt = gpd.GeoSeries([Point(lon, lat)], crs="EPSG:4326")
        for lvl, key in [(1, "adm1"), (2, "adm2"), (3, "adm3")]:
            gdf = load_boundaries(country, lvl)
            name_col = LEVEL_NAME_COL[lvl]
            joined = gpd.sjoin(
                gpd.GeoDataFrame(geometry=pt, crs="EPSG:4326"),
                gdf[[name_col, "geometry"]],
                how="left", predicate="within"
            )
            if not joined.empty and pd.notna(joined[name_col].iloc[0]):
                result[key] = joined[name_col].iloc[0].strip()
    except Exception as e:
        logger.error(f"get_admin_hierarchy error: {e}")
    return result


# ---------------------------------------------------------------------------
# DSSAT station code
# ---------------------------------------------------------------------------

def make_station_code(admin_name: str) -> str:
    """
    Generate a 4-character DSSAT station code from the admin name.

    Strategy:
    - 1-word names  : first 4 chars  (ARSI)
    - 2-word names  : 2+2             (NOSH for North Shewa)
    - 3+ word names : 1+1+1+1 initials (HGWX for Horo Guduru Wollega)
    - Non-alnum chars stripped, padded with 'X' if short
    """
    words = admin_name.upper().strip().split()
    words = ["".join(c for c in w if c.isalnum()) for w in words if w]
    words = [w for w in words if w]   # remove empty after strip

    if not words:
        return "XXXX"
    if len(words) == 1:
        code = words[0][:4].ljust(4, "X")
    elif len(words) == 2:
        code = (words[0][:2] + words[1][:2]).ljust(4, "X")
    else:
        # Take first char from each word, up to 4
        code = "".join(w[0] for w in words)[:4].ljust(4, "X")

    return code[:4].upper()


def _load_woreda_index() -> pd.DataFrame:
    """
    Lazy-load the woreda index parquet (built by notebooks/ET_data_prep.ipynb).
    Returns empty DataFrame if file not found.
    Indexed by adm3_id for O(1) lookup.
    """
    global _woreda_index
    if _woreda_index is None:
        if _WOREDA_IDX_PATH.exists():
            try:
                _woreda_index = pd.read_parquet(str(_WOREDA_IDX_PATH)).set_index("adm3_id")
                logger.info(f"Woreda index loaded: {len(_woreda_index)} rows from {_WOREDA_IDX_PATH}")
            except Exception as e:
                logger.error(f"Failed to load woreda index: {e}")
                _woreda_index = pd.DataFrame()
        else:
            logger.debug(f"Woreda index not found at {_WOREDA_IDX_PATH} — using make_station_code fallback")
            _woreda_index = pd.DataFrame()
    return _woreda_index


def get_woreda_station_code(adm3_id: str) -> str:
    """
    Look up the DSSAT station code for a woreda by its adm3_id.

    Uses the pre-computed ET_woreda_index.parquet (built by Cell 1 of
    notebooks/ET_data_prep.ipynb) to return the exact code that was used
    when the weather files (WTD/WTH) were written.

    Falls back to make_station_code(adm3_id) if the index is not available.

    Parameters
    ----------
    adm3_id : str
        The adm3_id field from the GeoPackage / GeoDataFrame.

    Returns
    -------
    str : 4-character DSSAT station code (e.g. 'ARSI', 'ADA1', 'DET2')
    """
    idx = _load_woreda_index()
    if not idx.empty and adm3_id in idx.index:
        return str(idx.loc[adm3_id, "station_code"])
    # Fallback: derive from the adm3_id string itself (last resort)
    return make_station_code(adm3_id)


def get_woreda_info(adm3_id: str) -> dict:
    """
    Return a dict of pre-computed woreda attributes by adm3_id.

    Keys returned (when available):
        station_code, adm3_name, adm2_name, adm1_name,
        centroid_lat, centroid_lon, elevation_m,
        elev_used (API elevation from POWER), tav, amp, soil_id

    Returns empty dict if adm3_id not found in the index.
    """
    idx = _load_woreda_index()
    if not idx.empty and adm3_id in idx.index:
        return idx.loc[adm3_id].to_dict()
    return {}


# ---------------------------------------------------------------------------
# Plotly Mapbox figure
# ---------------------------------------------------------------------------

# Pre-load country boundary for map (cached at module level after first call)
_country_geojson_cache = {}


def _get_country_geojson(country: str) -> dict:
    """Return a GeoJSON dict of admin-1 boundaries for the map choropleth."""
    if country not in _country_geojson_cache:
        try:
            gdf = load_boundaries(country, 1)
            gj = json.loads(gdf[["adm1_name", "geometry"]].to_json())
            for feat in gj["features"]:
                feat["id"] = feat["properties"].get("adm1_name", "")
            _country_geojson_cache[country] = gj
        except Exception as e:
            logger.error(f"Could not build country GeoJSON: {e}")
            _country_geojson_cache[country] = {"type": "FeatureCollection", "features": []}
    return _country_geojson_cache[country]


def build_location_map(country: str,
                       lat: float,
                       lon: float,
                       admin_name: str,
                       admin1: str = None,
                       zoom: int = 6) -> go.Figure:
    """
    Build a Plotly Mapbox figure with:
    - Admin-1 choropleth overlay
    - Red marker at the selected centroid

    Parameters
    ----------
    country    : str   e.g. "ethiopia"
    lat, lon   : float selected centroid (or None for default country view)
    admin_name : str   display label
    admin1     : str   optional – highlight this admin1 region
    zoom       : int   Mapbox zoom level (default 6)
    """
    DEFAULT_CENTER = {"ethiopia": (9.0, 40.0), "senegal": (14.0, -14.0), "colombia": (4.0, -74.0)}
    center_lat, center_lon = DEFAULT_CENTER.get(country.lower(), (9.0, 40.0))
    if lat is not None and lon is not None:
        center_lat, center_lon = lat, lon

    fig = go.Figure()

    # --- Admin-1 choropleth ---
    try:
        gj = _get_country_geojson(country)
        gdf1 = load_boundaries(country, 1)
        names = gdf1["adm1_name"].str.strip().tolist()

        fig.add_trace(go.Choroplethmapbox(
            geojson=gj,
            locations=names,
            z=[1] * len(names),
            colorscale=[[0, "rgba(100,160,220,0.18)"], [1, "rgba(100,160,220,0.18)"]],
            showscale=False,
            marker_line_width=1.2,
            marker_line_color="#3a7abf",
            hovertemplate="<b>%{location}</b><extra></extra>",
            name="Admin-1",
        ))
    except Exception as e:
        logger.warning(f"Choropleth layer skipped: {e}")

    # --- Selected location marker ---
    if lat is not None and lon is not None:
        fig.add_trace(go.Scattermapbox(
            lat=[lat],
            lon=[lon],
            mode="markers+text",
            marker=dict(size=14, color="#e03030", symbol="circle"),
            text=[admin_name or ""],
            textposition="top right",
            textfont=dict(size=12, color="#222"),
            hovertemplate=(
                f"<b>{admin_name}</b><br>"
                f"Lat: {lat:.4f}°N<br>"
                f"Lon: {lon:.4f}°E"
                "<extra></extra>"
            ),
            name="Selected",
        ))

    fig.update_layout(
        mapbox=dict(
            style="carto-positron",
            center=dict(lat=center_lat, lon=center_lon),
            zoom=zoom,
        ),
        margin=dict(l=0, r=0, t=32, b=0),
        height=370,
        title=dict(
            text=f"📍 {admin_name}" if admin_name else "Select a location",
            font=dict(size=13, color="#333"),
            x=0.5,
            xanchor="center",
        ),
        showlegend=False,
        paper_bgcolor="white",
    )
    return fig


# ---------------------------------------------------------------------------
# Dash callbacks
# ---------------------------------------------------------------------------

def register_location_callbacks(app, country: str):
    """
    Register cascading Dash callbacks for the location selector UI.

    Expected layout component IDs:
        loc-admin1-dropdown, loc-admin2-dropdown, loc-admin3-dropdown
        loc-map             (dcc.Graph)
        loc-lat-store       (dcc.Store)
        loc-lon-store       (dcc.Store)
        loc-station-store   (dcc.Store)
        loc-info-text       (html element)
    """
    from dash.dependencies import Input, Output, State
    from dash.exceptions import PreventUpdate

    @app.callback(
        Output("loc-admin1-dropdown", "options"),
        Input("loc-admin1-dropdown", "id"),    # fires once on mount
    )
    def populate_admin1(_):
        return get_level1_options(country)

    @app.callback(
        Output("loc-admin2-dropdown", "options"),
        Output("loc-admin2-dropdown", "value"),
        Input("loc-admin1-dropdown", "value"),
    )
    def populate_admin2(admin1):
        if not admin1:
            raise PreventUpdate
        opts = get_level2_options(country, admin1)
        first = opts[0]["value"] if opts else None
        return opts, first

    @app.callback(
        Output("loc-admin3-dropdown", "options"),
        Output("loc-admin3-dropdown", "value"),
        Input("loc-admin2-dropdown", "value"),
        State("loc-admin1-dropdown", "value"),
    )
    def populate_admin3(admin2, admin1):
        if not admin2:
            raise PreventUpdate
        opts = get_level3_options(country, admin2)
        first = opts[0]["value"] if opts else None
        return opts, first

    @app.callback(
        Output("loc-map",          "figure"),
        Output("loc-lat-store",    "data"),
        Output("loc-lon-store",    "data"),
        Output("loc-station-store","data"),
        Output("loc-info-text",    "children"),
        Input("loc-admin3-dropdown", "value"),
        Input("loc-admin2-dropdown", "value"),
        Input("loc-admin1-dropdown", "value"),
    )
    def update_map_stores(admin3, admin2, admin1):
        lat, lon, admin_name, level = get_best_centroid(country, admin1, admin2, admin3)
        if lat is None:
            fig = build_location_map(country, None, None, "", zoom=5)
            return fig, None, None, None, "Select Country → Region → Zone → Woreda above."

        station = make_station_code(admin_name)
        lvl_label = {1: "Region", 2: "Zone", 3: "Woreda"}.get(level, f"Admin-{level}")
        info = (
            f"{lvl_label}: {admin_name}  |  "
            f"Lat {lat:.4f}°N  Lon {lon:.4f}°E  |  "
            f"Station: {station}"
        )
        fig = build_location_map(country, lat, lon, admin_name, admin1)
        return fig, lat, lon, station, info


# ---------------------------------------------------------------------------
# CLI helper: pre-process / setup
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)
    country_arg = sys.argv[2] if len(sys.argv) > 2 else "ethiopia"
    if "--setup" in sys.argv or "setup" in sys.argv:
        cfg = COUNTRY_CONFIG.get(country_arg.lower())
        if cfg:
            _build_geopackages_for_country(country_arg.lower(), cfg["iso3"])
        else:
            print(f"Unknown country: {country_arg}")
    else:
        print("Usage: python -m shared.spatial_location --setup <country>")
        print(f"  Available: {list(COUNTRY_CONFIG.keys())}")
