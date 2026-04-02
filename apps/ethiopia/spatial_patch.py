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

    This entire block should be inserted in place of the static station
    FormGroup in the simulation input form.
    """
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

                # Admin-1
                dbc.FormGroup([
                    dbc.Label("Region (Admin-1)", html_for="loc-admin1-dropdown",
                              sm=3, className="p-2", align="start"),
                    dbc.Col([
                        dcc.Dropdown(
                            id="loc-admin1-dropdown",
                            options=[],
                            placeholder="Select region…",
                            clearable=False,
                        ),
                    ], className="py-2", xl=9),
                ], row=True),

                # Admin-2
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

                # Admin-3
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
    )

    # ── 1. Populate Admin-1 on page load ─────────────────────────────────
    @app.callback(
        Output("loc-admin1-dropdown", "options"),
        Input("loc-admin1-dropdown", "id"),   # fires once on component mount
    )
    def populate_admin1(_):
        opts = get_level1_options(COUNTRY)
        return opts

    # ── 2. Cascade Admin-1 → Admin-2 ─────────────────────────────────────
    @app.callback(
        Output("loc-admin2-dropdown", "options"),
        Output("loc-admin2-dropdown", "value"),
        Input("loc-admin1-dropdown", "value"),
    )
    def populate_admin2(admin1):
        if not admin1:
            raise PreventUpdate
        opts = get_level2_options(COUNTRY, admin1)
        return opts, (opts[0]["value"] if opts else None)

    # ── 3. Cascade Admin-2 → Admin-3 ─────────────────────────────────────
    @app.callback(
        Output("loc-admin3-dropdown", "options"),
        Output("loc-admin3-dropdown", "value"),
        Input("loc-admin2-dropdown", "value"),
        State("loc-admin1-dropdown", "value"),
    )
    def populate_admin3(admin2, admin1):
        if not admin2:
            raise PreventUpdate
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

        station_code = make_station_code(admin_name)
        level_label = {1: "Region", 2: "Zone", 3: "Woreda"}.get(level, "")
        info = html.Span([
            html.B(f"{level_label}: "), f"{admin_name} | ",
            html.B("Lat: "), f"{lat:.4f}°N | ",
            html.B("Lon: "), f"{lon:.4f}°E | ",
            html.B("Station code: "), station_code,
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

        # ── A: Weather extraction ─────────────────────────────────────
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
                    f"✅ Weather files written: {n_years} years ({HIST_START_YEAR}–{HIST_END_YEAR})"
                )
                wth_ready = True
            except Exception as e:
                logger.error(f"Weather extraction failed: {e}")
                messages.append(f"⚠️ Weather: {str(e)[:120]}")
                wth_ready = False
        else:
            messages.append(
                f"ℹ️ No netCDF files found in {NCDF_DIR}. "
                f"Place AgERA5/CHIRPS files there for automatic weather extraction. "
                f"Using pre-existing WTH files if available."
            )
            wth_ready = True   # allow simulation to proceed with existing WTH

        # ── B: Soil profile ───────────────────────────────────────────
        try:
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
                f"✅ Soil profile ready: ID={soil_id}, {n_lyrs} layers "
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
