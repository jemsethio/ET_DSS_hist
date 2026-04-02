"""
spatial_patch.py  — Ethiopia
=================================
Provides the spatial location selector UI block and its Dash callbacks
as a DROP-IN REPLACEMENT for the static "ETstation" dropdown in historical.py.

HOW IT WORKS
-------------
1. Adds a new card section ABOVE the simulation form with:
      Country (fixed: Ethiopia) → Admin1 → Admin2 → Admin3 dropdowns
      + Interactive Plotly map showing the selected location
      + dcc.Store components for lat, lon, station_code, soil_id

2. Registers Dash callbacks that:
   a) Cascade Admin1 → Admin2 → Admin3 options from GADM shapefiles
   b) Compute centroid (lat, lon) for the selected admin unit
   c) Refresh the map
   d) On-demand: extract weather from netCDF & write .WTH / .WTD
   e) On-demand: fetch soil from SoilGrids & write .SOL entry

3. The existing make_sce_table() callback in historical.py is PATCHED
   to read station from "loc-station-store" instead of "ETstation",
   and soil_type from "loc-soil-store" instead of "ETsoil".

USAGE in historical.py
-----------------------
   At the top of historical.py add:
      from apps.ethiopia.spatial_patch import (
          spatial_location_card, register_spatial_callbacks,
          NCDF_DIR, COUNTRY
      )

   In the layout, replace the "ETstation" FormGroup with:
      spatial_location_card()

   At the bottom (after layout), add:
      register_spatial_callbacks(app)
"""

import os
import pathlib
import logging

import dash
import dash_html_components as html
import dash_core_components as dcc
import dash_bootstrap_components as dbc
from dash.dependencies import Input, Output, State
from dash.exceptions import PreventUpdate

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration — edit these paths to match your deployment
# ---------------------------------------------------------------------------

COUNTRY = "ethiopia"

# Root of all netCDF weather files (AgERA5 recommended)
# Structure: NCDF_DIR/<year>/AgERA5_<variable>_<year><mm><dd>.nc  OR
#            NCDF_DIR/AgERA5_Tmax_<year>.nc  (annual files, one per variable)
NCDF_DIR = os.environ.get(
    "SIMAGRI_NCDF_DIR",
    str(pathlib.Path(__file__).parent.parent.parent / "data" / "netcdf")
)

# DSSAT working directory — this must point to the directory where DSSAT actually
# runs (i.e., the directory that contains dscsm047, TEMP_ET*.SNX, ET.SOL, etc.).
# For the ET_DSS_hist_Linux branch this is TEST_ET/.
# Override at runtime by setting SIMAGRI_DSSAT_PATH env var in the Docker container.
DSSAT_PATH = os.environ.get(
    "SIMAGRI_DSSAT_PATH",
    str(pathlib.Path(__file__).parent.parent.parent / "TEST_ET")
)

# Name of the dynamic .SOL file that accumulates per-location soil profiles
DYNAMIC_SOL = "ET_dynamic.SOL"

# Year range for historical netCDF extraction
HIST_START_YEAR = 1981
HIST_END_YEAR   = 2018


# ---------------------------------------------------------------------------
# Spatial location card — replaces the "ETstation" dropdown in the layout
# ---------------------------------------------------------------------------

def spatial_location_card() -> html.Div:
    """
    Returns a Dash layout block containing:
    - Country label (fixed: Ethiopia)
    - Admin1 / Admin2 / Admin3 cascading dropdowns
    - Interactive Plotly map
    - Status text (lat/lon/station code)
    - Hidden dcc.Store components

    Admin-1 options are pre-loaded at layout-build time from the local
    GeoPackage (fast, cached) so the dropdown is immediately populated
    without needing a callback.  A default region ("Oromia") is pre-selected
    so the Admin-2 cascade fires automatically on page load.

    This entire block should be inserted in place of the static station
    FormGroup in the simulation input form.
    """
    # Pre-load Admin-1 options at layout-build time (fast – lru_cache)
    # This avoids the prevent_initial_call=True problem with the old
    # Input("...", "id") trigger pattern.
    try:
        from shared.spatial_location import get_level1_options
        _admin1_opts = get_level1_options(COUNTRY)
    except Exception:
        _admin1_opts = []

    # Default region: first option alphabetically (usually "Addis Ababa") or
    # "Oromia" if available — Oromia is the largest & most commonly used region
    _default_region = "Oromia"
    if _admin1_opts and _default_region not in [o["value"] for o in _admin1_opts]:
        _default_region = _admin1_opts[0]["value"]

    return html.Div([
        # ── Hidden stores ────────────────────────────────────────────────
        dcc.Store(id="loc-lat-store"),
        dcc.Store(id="loc-lon-store"),
        dcc.Store(id="loc-station-store"),
        dcc.Store(id="loc-soil-store"),
        dcc.Store(id="loc-wth-ready-store"),   # True once WTH files written

        # ── Location selector card ───────────────────────────────────────
        html.Div([
            html.Header(html.B("📍 Spatial Location Selector"), className="card-header"),
            html.Div([
                # Country (fixed)
                dbc.FormGroup([
                    dbc.Label("Country", sm=3, className="p-2", align="start"),
                    dbc.Col([
                        dbc.Input(value="Ethiopia", disabled=True,
                                  className="bg-light"),
                    ], className="py-2", xl=9),
                ], row=True),

                # Admin-1  — options pre-loaded, default value set so cascade fires
                dbc.FormGroup([
                    dbc.Label("Region (Admin-1)", html_for="loc-admin1-dropdown",
                              sm=3, className="p-2", align="start"),
                    dbc.Col([
                        dcc.Dropdown(
                            id="loc-admin1-dropdown",
                            options=_admin1_opts,          # <── pre-loaded here
                            value=_default_region,         # <── triggers cascade
                            placeholder="Select region…",
                            clearable=False,
                        ),
                    ], className="py-2", xl=9),
                ], row=True),

                # Admin-2  — options populated by cascade callback
                dbc.FormGroup([
                    dbc.Label("Zone (Admin-2)", html_for="loc-admin2-dropdown",
                              sm=3, className="p-2", align="start"),
                    dbc.Col([
                        dcc.Dropdown(
                            id="loc-admin2-dropdown",
                            options=[],
                            placeholder="Select zone…",
                            clearable=False,
                        ),
                    ], className="py-2", xl=9),
                ], row=True),

                # Admin-3  — options populated by cascade callback
                dbc.FormGroup([
                    dbc.Label("Woreda (Admin-3)", html_for="loc-admin3-dropdown",
                              sm=3, className="p-2", align="start"),
                    dbc.Col([
                        dcc.Dropdown(
                            id="loc-admin3-dropdown",
                            options=[],
                            placeholder="Select woreda…",
                            clearable=True,
                        ),
                    ], className="py-2", xl=9),
                ], row=True),

                # Map preview
                dcc.Graph(
                    id="loc-map",
                    config={"displayModeBar": False},
                    style={"height": "340px"},
                ),

                # Info text (lat/lon/station code)
                html.Div(
                    id="loc-info-text",
                    className="text-muted small p-2",
                    children="Select a location above to see coordinates.",
                ),

                # Prepare weather + soil button
                html.Div([
                    dbc.Button(
                        id="loc-prepare-btn",
                        children="⚙️ Prepare Weather & Soil for Selected Location",
                        color="info",
                        className="w-100 my-2",
                        n_clicks=0,
                    ),
                    dbc.Spinner(
                        html.Div(id="loc-prepare-status",
                                 className="text-center small py-1"),
                        size="sm",
                        color="info",
                    ),
                ], className="px-2 pb-2"),

            ], className="p-3"),
        ], className="block card mb-3"),
    ])


# ---------------------------------------------------------------------------
# Register Dash callbacks
# ---------------------------------------------------------------------------

def register_spatial_callbacks(app):
    """
    Register all spatial-location callbacks onto *app*.
    Call once after defining the Dash app and importing the layout.
    """
    from shared.spatial_location import (
        get_level1_options, get_level2_options, get_level3_options,
        get_best_centroid, make_station_code, build_location_map,
        get_woreda_station_code, load_boundaries,
    )

    # ── 1. Cascade Admin-1 → Admin-2 ─────────────────────────────────────
    # Note: Admin-1 options are pre-loaded in the layout (no callback needed).
    # Because the layout sets a default admin1 value ("Oromia"), Dash fires
    # this callback on page load automatically — no prevent_initial_call needed.
    @app.callback(
        Output("loc-admin2-dropdown", "options"),
        Output("loc-admin2-dropdown", "value"),
        Input("loc-admin1-dropdown", "value"),
    )
    def populate_admin2(admin1):
        if not admin1:
            return [], None
        opts = get_level2_options(COUNTRY, admin1)
        return opts, (opts[0]["value"] if opts else None)

    # ── 2. Cascade Admin-2 → Admin-3 ─────────────────────────────────────
    @app.callback(
        Output("loc-admin3-dropdown", "options"),
        Output("loc-admin3-dropdown", "value"),
        Input("loc-admin2-dropdown", "value"),
        State("loc-admin1-dropdown", "value"),
    )
    def populate_admin3(admin2, admin1):
        if not admin2:
            return [], None
        opts = get_level3_options(COUNTRY, admin2)
        return opts, (opts[0]["value"] if opts else None)

    # ── 4. Update map + stores whenever admin selection changes ──────────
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
    def update_map(admin3, admin2, admin1):
        lat, lon, admin_name, level = get_best_centroid(
            COUNTRY, admin1, admin2, admin3
        )
        if lat is None:
            fig = build_location_map(COUNTRY, None, None, "")
            return fig, None, None, None, "Select a location above."

        # ── Station code: use pre-computed code at ADM3 level (from notebook) ──
        # This ensures the station code matches the WTD/WTH files written by
        # notebooks/ET_data_prep.ipynb Cell 2, which used make_unique_station_codes()
        # with collision resolution.
        if level == 3 and admin3:
            try:
                adm3_gdf = load_boundaries(COUNTRY, 3)
                row = adm3_gdf[adm3_gdf["adm3_name"].str.strip() == admin3.strip()]
                if not row.empty:
                    adm3_id = row["adm3_id"].iloc[0]
                    station_code = get_woreda_station_code(adm3_id)
                else:
                    station_code = make_station_code(admin_name)
            except Exception:
                station_code = make_station_code(admin_name)
        else:
            station_code = make_station_code(admin_name)

        level_label = {1: "Region", 2: "Zone", 3: "Woreda"}.get(level, "")

        # ── Check if pre-computed WTD exists ──────────────────────────────────
        wtd_path = pathlib.Path(DSSAT_PATH) / f"{station_code}.WTD"
        wtd_status = " ✓ WTD ready" if wtd_path.exists() else ""

        info = html.Span([
            html.B(f"{level_label}: "), f"{admin_name} | ",
            html.B("Lat: "), f"{lat:.4f}°N | ",
            html.B("Lon: "), f"{lon:.4f}°E | ",
            html.B("Station code: "), station_code,
            html.Span(wtd_status, style={"color": "#28a745", "fontWeight": "bold"}),
        ])
        fig = build_location_map(COUNTRY, lat, lon, admin_name, admin1)
        return fig, lat, lon, station_code, info

    # ── 5. Prepare weather & soil on button click ─────────────────────────
    @app.callback(
        Output("loc-soil-store", "data"),
        Output("loc-wth-ready-store", "data"),
        Output("loc-prepare-status", "children"),
        Input("loc-prepare-btn", "n_clicks"),
        State("loc-lat-store", "data"),
        State("loc-lon-store", "data"),
        State("loc-station-store", "data"),
        State("loc-admin3-dropdown", "value"),
        State("loc-admin2-dropdown", "value"),
        State("loc-admin1-dropdown", "value"),
        prevent_initial_call=True,
    )
    def prepare_weather_and_soil(n_clicks, lat, lon, station_code,
                                  admin3, admin2, admin1):
        if not lat or not lon or not station_code:
            return None, False, dbc.Alert(
                "Please select a location first.", color="warning", duration=4000
            )

        admin_name = admin3 or admin2 or admin1 or "unknown"
        messages = []

        # ── A: Weather — check pre-computed WTD first (from notebook) ────────
        wtd_path = pathlib.Path(DSSAT_PATH) / f"{station_code}.WTD"
        wth_count = len(list(pathlib.Path(DSSAT_PATH).glob(f"{station_code}*.WTH")))

        if wtd_path.exists() and wtd_path.stat().st_size > 1_000:
            # Pre-computed by notebooks/ET_data_prep.ipynb — use directly
            n_yrs = wth_count
            messages.append(
                f"✅ Pre-computed weather ready: {station_code}.WTD "
                f"({n_yrs} WTH files, 1981–2023, NASA POWER)"
            )
            wth_ready = True
        else:
            # Fallback: try to extract from netCDF files
            ncdf_path = pathlib.Path(NCDF_DIR)
            if ncdf_path.exists() and any(ncdf_path.iterdir()):
                try:
                    from shared.weather_extractor import extract_and_write_WTH
                    n_years = extract_and_write_WTH(
                        ncdf_dir=str(ncdf_path),
                        dssat_path=DSSAT_PATH,
                        lat=float(lat),
                        lon=float(lon),
                        station=station_code,
                        start_year=HIST_START_YEAR,
                        end_year=HIST_END_YEAR,
                    )
                    messages.append(
                        f"✅ Weather extracted from netCDF: {n_years} years "
                        f"({HIST_START_YEAR}–{HIST_END_YEAR})"
                    )
                    wth_ready = True
                except Exception as e:
                    logger.error(f"Weather extraction failed: {e}")
                    messages.append(f"⚠️ Weather extraction failed: {str(e)[:120]}")
                    wth_ready = False
            else:
                messages.append(
                    f"ℹ️ No pre-computed weather for {station_code}. "
                    f"Run notebooks/ET_data_prep.ipynb (Cell 2) to generate weather files, "
                    f"or place AgERA5/CHIRPS netCDF files in {NCDF_DIR}."
                )
                wth_ready = False

        # ── B: Soil profile — check woreda index first (from notebook) ──
        soil_id = None
        try:
            # Try to get pre-computed soil_id from woreda index
            pre_soil_id = None
            if admin3:
                try:
                    from shared.spatial_location import load_boundaries, get_woreda_info
                    adm3_gdf = load_boundaries(COUNTRY, 3)
                    row = adm3_gdf[adm3_gdf["adm3_name"].str.strip() == admin3.strip()]
                    if not row.empty:
                        adm3_id = row["adm3_id"].iloc[0]
                        info = get_woreda_info(adm3_id)
                        pre_soil_id = info.get("soil_id")
                except Exception:
                    pass

            if pre_soil_id:
                # Verify the soil_id exists in the dynamic SOL file
                dynamic_sol = pathlib.Path(DSSAT_PATH) / DYNAMIC_SOL
                if dynamic_sol.exists():
                    with open(str(dynamic_sol)) as fh:
                        if f"*{pre_soil_id}" in fh.read():
                            soil_id = pre_soil_id
                            messages.append(
                                f"✅ Pre-computed soil profile: ID={soil_id} "
                                f"(from ET_data_prep notebook)"
                            )

            if soil_id is None:
                # Fallback: build soil profile on the fly from SoilGrids
                from shared.soil_builder import prepare_dssat_soil
                soil_id, profile = prepare_dssat_soil(
                    lat=float(lat),
                    lon=float(lon),
                    dssat_path=DSSAT_PATH,
                    country="ET",
                    admin_name=admin_name,
                    sol_filename=DYNAMIC_SOL,
                )
                n_lyrs = profile["n_layers"]
                messages.append(
                    f"✅ Soil profile built: ID={soil_id}, {n_lyrs} layers "
                    f"(texture: {profile['texture']})"
                )
        except Exception as e:
            logger.error(f"Soil preparation failed: {e}")
            messages.append(f"⚠️ Soil: {str(e)[:120]}")
            soil_id = None

        status_children = html.Div([
            html.P(m, className="mb-1") for m in messages
        ])
        return soil_id, wth_ready, status_children
