"""
spatial_location.py
===================
Provides cascading Country → Admin1 → Admin2 → Admin3 location selection
driven by GADM GeoJSON shapefiles.

Key public functions
--------------------
load_gadm(country_iso3, level)   -> GeoDataFrame
get_admin_options(gdf, parent_col, parent_val, name_col)  -> list[dict]
get_centroid(gdf, admin_col, admin_val) -> (lat, lon)
build_location_map(lat, lon, admin_name) -> plotly figure

The module is designed to be imported by Dash apps; all heavy GeoDataFrame
operations are cached with functools.lru_cache to avoid repeated file I/O.
"""

import os
import json
import pathlib
import functools
import logging
import math
import requests

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point
import plotly.graph_objects as go

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE = pathlib.Path(__file__).parent.parent.resolve()
GADM_DIR = _HERE / "data" / "gadm"          # where GeoJSON files are stored
GADM_DIR.mkdir(parents=True, exist_ok=True)

# GADM GeoJSON download template (level 0-3)
# Using GADM v4.1 GeoJSON tiles served from gadm.org
_GADM_URL = "https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_{iso3}_{level}.json"

# Map country names → ISO3 codes
COUNTRY_ISO3 = {
    "ethiopia": "ETH",
    "senegal":  "SEN",
    "colombia": "COL",
}

# Column names in GADM GeoJSON at each admin level
GADM_NAME_COLS = {
    0: "COUNTRY",
    1: "NAME_1",
    2: "NAME_2",
    3: "NAME_3",
}
GADM_CODE_COLS = {
    0: "GID_0",
    1: "GID_1",
    2: "GID_2",
    3: "GID_3",
}


# ---------------------------------------------------------------------------
# Loading & caching
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=16)
def load_gadm(country: str, level: int) -> gpd.GeoDataFrame:
    """
    Load GADM administrative boundary GeoJSON for *country* at admin *level*.
    Files are cached locally under data/gadm/.
    Downloads from GADM v4.1 if not present.

    Parameters
    ----------
    country : str
        Country name key, e.g. "ethiopia"
    level : int
        GADM level: 0=country, 1=region, 2=zone/department, 3=woreda/district

    Returns
    -------
    geopandas.GeoDataFrame
    """
    iso3 = COUNTRY_ISO3.get(country.lower())
    if iso3 is None:
        raise ValueError(f"Unknown country '{country}'. Add it to COUNTRY_ISO3.")

    local_path = GADM_DIR / f"gadm41_{iso3}_{level}.geojson"

    if not local_path.exists():
        url = _GADM_URL.format(iso3=iso3, level=level)
        logger.info(f"Downloading GADM data from {url} ...")
        try:
            r = requests.get(url, timeout=120, stream=True)
            r.raise_for_status()
            with open(local_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
            logger.info(f"Saved GADM data to {local_path}")
        except Exception as e:
            logger.error(f"Failed to download GADM data: {e}")
            raise RuntimeError(
                f"GADM boundary file not found locally and download failed: {e}\n"
                f"Please manually place {local_path.name} in {GADM_DIR}."
            )

    gdf = gpd.read_file(str(local_path))
    gdf = gdf.to_crs("EPSG:4326")  # ensure WGS84
    return gdf


# ---------------------------------------------------------------------------
# Dropdown option builders
# ---------------------------------------------------------------------------

def get_level1_options(country: str) -> list:
    """Return Admin-1 dropdown options for the given country."""
    try:
        gdf = load_gadm(country, 1)
        names = sorted(gdf["NAME_1"].dropna().unique().tolist())
        return [{"label": n, "value": n} for n in names]
    except Exception as e:
        logger.error(f"get_level1_options failed: {e}")
        return []


def get_level2_options(country: str, admin1_name: str) -> list:
    """Return Admin-2 dropdown options filtered by admin1."""
    try:
        gdf = load_gadm(country, 2)
        sub = gdf[gdf["NAME_1"] == admin1_name]
        names = sorted(sub["NAME_2"].dropna().unique().tolist())
        return [{"label": n, "value": n} for n in names]
    except Exception as e:
        logger.error(f"get_level2_options failed: {e}")
        return []


def get_level3_options(country: str, admin2_name: str) -> list:
    """Return Admin-3 dropdown options filtered by admin2."""
    try:
        gdf = load_gadm(country, 3)
        sub = gdf[gdf["NAME_2"] == admin2_name]
        names = sorted(sub["NAME_3"].dropna().unique().tolist())
        return [{"label": n, "value": n} for n in names]
    except Exception as e:
        logger.error(f"get_level3_options failed: {e}")
        return []


# ---------------------------------------------------------------------------
# Centroid extraction
# ---------------------------------------------------------------------------

def get_centroid(country: str, level: int, admin_name: str) -> tuple:
    """
    Return (lat, lon) of the centroid of the polygon whose name at *level*
    matches *admin_name*.

    Returns (None, None) on failure.
    """
    name_col = GADM_NAME_COLS.get(level, f"NAME_{level}")
    try:
        gdf = load_gadm(country, level)
        row = gdf[gdf[name_col] == admin_name]
        if row.empty:
            logger.warning(f"No geometry found for {admin_name} at level {level}")
            return None, None
        centroid = row.geometry.iloc[0].centroid
        return round(centroid.y, 5), round(centroid.x, 5)   # (lat, lon)
    except Exception as e:
        logger.error(f"get_centroid failed: {e}")
        return None, None


def get_best_centroid(country: str,
                      admin1: str = None,
                      admin2: str = None,
                      admin3: str = None) -> tuple:
    """
    Return the centroid of the most-specific admin unit available.
    Falls back to higher levels if lower level is not provided.

    Returns (lat, lon, admin_name, level_used)
    """
    if admin3:
        lat, lon = get_centroid(country, 3, admin3)
        if lat is not None:
            return lat, lon, admin3, 3
    if admin2:
        lat, lon = get_centroid(country, 2, admin2)
        if lat is not None:
            return lat, lon, admin2, 2
    if admin1:
        lat, lon = get_centroid(country, 1, admin1)
        if lat is not None:
            return lat, lon, admin1, 1
    return None, None, None, None


# ---------------------------------------------------------------------------
# Station code generator
# ---------------------------------------------------------------------------

def make_station_code(admin_name: str) -> str:
    """
    Generate a 4-character DSSAT station code from the admin name.
    DSSAT station codes must be exactly 4 uppercase alphanumeric chars.

    Examples
    --------
    "Arsi"          -> "ARSI"
    "North Shewa"   -> "NSHW"
    "Horo Guduru"   -> "HRGD"
    """
    words = admin_name.upper().split()
    if len(words) == 1:
        code = words[0][:4].ljust(4, "X")
    elif len(words) == 2:
        code = (words[0][:2] + words[1][:2]).ljust(4, "X")
    else:
        code = "".join(w[0] for w in words)[:4].ljust(4, "X")
    # Keep only alphanumeric
    code = "".join(c for c in code if c.isalnum())[:4].ljust(4, "X")
    return code


# ---------------------------------------------------------------------------
# Plotly map figure
# ---------------------------------------------------------------------------

def build_location_map(country: str,
                       lat: float,
                       lon: float,
                       admin_name: str,
                       admin1: str = None,
                       zoom: int = 6) -> go.Figure:
    """
    Build a Plotly map figure showing the selected location as a marker
    overlaid on a choropleth of admin boundaries.

    Parameters
    ----------
    country   : str   e.g. "ethiopia"
    lat, lon  : float centroid of selected admin unit
    admin_name: str   display name
    admin1    : str   optional admin1 to highlight
    zoom      : int   map zoom level

    Returns
    -------
    plotly.graph_objects.Figure
    """
    fig = go.Figure()

    # Try to add choropleth of admin-1 boundaries
    try:
        gdf1 = load_gadm(country, 1)
        geojson1 = json.loads(gdf1.to_json())
        # Give each feature an id
        for feat in geojson1["features"]:
            feat["id"] = feat["properties"].get("NAME_1", "")

        fig.add_trace(go.Choroplethmapbox(
            geojson=geojson1,
            locations=gdf1["NAME_1"].tolist(),
            z=[1] * len(gdf1),
            colorscale=[[0, "rgba(180,200,220,0.25)"], [1, "rgba(180,200,220,0.25)"]],
            showscale=False,
            marker_line_width=1,
            marker_line_color="steelblue",
            hovertemplate="%{location}<extra></extra>",
            name="Admin-1 boundaries",
        ))
    except Exception as e:
        logger.warning(f"Could not add choropleth layer: {e}")

    # Selected location marker
    if lat is not None and lon is not None:
        fig.add_trace(go.Scattermapbox(
            lat=[lat],
            lon=[lon],
            mode="markers+text",
            marker=dict(size=14, color="red", symbol="circle"),
            text=[admin_name],
            textposition="top right",
            hovertemplate=f"<b>{admin_name}</b><br>Lat: {lat:.4f}<br>Lon: {lon:.4f}<extra></extra>",
            name="Selected Location",
        ))

    fig.update_layout(
        mapbox=dict(
            style="carto-positron",
            center=dict(lat=lat if lat else 9.0, lon=lon if lon else 40.0),
            zoom=zoom,
        ),
        margin=dict(l=0, r=0, t=30, b=0),
        height=380,
        title=dict(
            text=f"Selected: {admin_name}" if admin_name else "Select a location",
            font=dict(size=13),
            x=0.5,
        ),
        showlegend=False,
    )
    return fig


# ---------------------------------------------------------------------------
# Dash callback helpers (register callbacks against app)
# ---------------------------------------------------------------------------

def register_location_callbacks(app, country: str):
    """
    Register cascading dropdown callbacks for the location selector.
    Called once at app startup.

    Requires IDs in the layout:
        "loc-admin1-dropdown"
        "loc-admin2-dropdown"
        "loc-admin3-dropdown"
        "loc-map"              (dcc.Graph)
        "loc-lat-store"        (dcc.Store)
        "loc-lon-store"        (dcc.Store)
        "loc-station-store"    (dcc.Store)
        "loc-info-text"        (html.Div)
    """
    from dash.dependencies import Input, Output, State
    from dash.exceptions import PreventUpdate

    @app.callback(
        Output("loc-admin1-dropdown", "options"),
        Input("loc-admin1-dropdown", "id"),   # fires once on load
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
        val = opts[0]["value"] if opts else None
        return opts, val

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
        val = opts[0]["value"] if opts else None
        return opts, val

    @app.callback(
        Output("loc-map", "figure"),
        Output("loc-lat-store", "data"),
        Output("loc-lon-store", "data"),
        Output("loc-station-store", "data"),
        Output("loc-info-text", "children"),
        Input("loc-admin3-dropdown", "value"),
        Input("loc-admin2-dropdown", "value"),
        Input("loc-admin1-dropdown", "value"),
    )
    def update_map_and_stores(admin3, admin2, admin1):
        lat, lon, admin_name, level = get_best_centroid(country, admin1, admin2, admin3)
        if lat is None:
            fig = build_location_map(country, None, None, "")
            return fig, None, None, None, "Please select a location above."

        station_code = make_station_code(admin_name)
        level_label = {1: "Admin-1", 2: "Admin-2", 3: "Admin-3"}.get(level, "")
        info = (
            f"{level_label}: {admin_name} | "
            f"Lat: {lat:.4f}° N, Lon: {lon:.4f}° E | "
            f"Station code: {station_code}"
        )
        fig = build_location_map(country, lat, lon, admin_name, admin1)
        return fig, lat, lon, station_code, info
