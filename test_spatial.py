"""
test_spatial.py
===============
Comprehensive test suite for the dynamic spatial location features:
  - Module imports
  - Station code generation
  - Saxton-Rawls pedotransfer functions
  - Soil profile build (with SoilGrids fallback)
  - SOL file append (idempotency)
  - WTH / WTD file writing & header format
  - read_WTD + season_rain_rank round-trip (10 yrs with leap years)
  - Compatibility with existing AWAS.WTD reference file

Run with:
    cd /home/user/webapp && python3 test_spatial.py
"""
import warnings
warnings.filterwarnings("ignore")

import sys
import os
import tempfile
import calendar
import numpy as np
import pandas as pd
from datetime import date, timedelta

# ---------------------------------------------------------------------------
# Bootstrap Dash app so module-level Dash callbacks register correctly
# ---------------------------------------------------------------------------
sys.argv = ["index.py", "ethiopia"]

PASS = 0
FAIL = 0

def ok(msg):
    global PASS
    print(f"  [OK] {msg}")
    PASS += 1

def fail(msg):
    global FAIL
    print(f"  [FAIL] {msg}")
    FAIL += 1


# ============================================================
# TEST 1 — Import all modules
# ============================================================
print("=" * 60)
print("TEST 1: Import all modules")
print("=" * 60)

try:
    import app
    ok("app.py")
except Exception as e:
    fail(f"app.py: {e}")

try:
    from apps.ethiopia import historical
    ok("apps/ethiopia/historical.py")
except Exception as e:
    fail(f"historical.py: {e}")

try:
    from apps.ethiopia import spatial_patch
    ok("apps/ethiopia/spatial_patch.py")
except Exception as e:
    fail(f"spatial_patch.py: {e}")

try:
    from shared import spatial_location
    ok("shared/spatial_location.py")
except Exception as e:
    fail(f"spatial_location.py: {e}")

try:
    from shared import weather_extractor
    ok("shared/weather_extractor.py")
except Exception as e:
    fail(f"weather_extractor.py: {e}")

try:
    from shared import soil_builder
    ok("shared/soil_builder.py")
except Exception as e:
    fail(f"soil_builder.py: {e}")

print()


# ============================================================
# TEST 2 — Station code generation
# ============================================================
print("=" * 60)
print("TEST 2: Station code generation")
print("=" * 60)

from shared.spatial_location import make_station_code

test_cases = [
    ("Arsi",           "ARSI"),
    ("North Shewa",    "NOSH"),
    ("Bale",           "BALE"),
    ("West Hararghe",  "WEHA"),
]
for name, expected in test_cases:
    result = make_station_code(name)
    if result == expected:
        ok(f"'{name}' -> '{result}'")
    else:
        fail(f"'{name}': expected '{expected}', got '{result}'")

# Generic: any 4-char uppercase string is acceptable
long_name = "Horo Guduru Wollega"
result = make_station_code(long_name)
if len(result) == 4 and result.isupper():
    ok(f"'{long_name}' -> '{result}' (4-char uppercase OK)")
else:
    fail(f"'{long_name}': expected 4-char uppercase, got '{result}'")

print()


# ============================================================
# TEST 3 — Saxton-Rawls pedotransfer functions
# ============================================================
print("=" * 60)
print("TEST 3: Saxton-Rawls pedotransfer functions")
print("=" * 60)

from shared.soil_builder import saxton_rawls

sr_cases = [
    ("Clay loam",  30, 35, 2.0),
    ("Sandy loam", 65, 15, 1.0),
    ("Heavy clay", 10, 60, 1.5),
    ("Loam",       45, 25, 1.8),
]
for name, sand, clay, om in sr_cases:
    try:
        wp, fc, sat = saxton_rawls(sand, clay, om)
        assert wp < fc < sat, f"WP<FC<SAT violated: {wp:.3f} {fc:.3f} {sat:.3f}"
        assert 0 < wp < 0.5
        assert 0.1 < fc < 0.7
        assert 0.2 < sat < 0.8
        ok(f"{name}: WP={wp:.3f} FC={fc:.3f} SAT={sat:.3f}")
    except AssertionError as e:
        fail(f"{name}: {e}")

print()


# ============================================================
# TEST 4 — Soil profile build (SoilGrids with fallback)
# ============================================================
print("=" * 60)
print("TEST 4: Soil profile build (SoilGrids / fallback)")
print("=" * 60)

from shared.soil_builder import build_dssat_soil, format_sol_entry

try:
    sol = build_dssat_soil(lat=8.4, lon=39.3, country="ET", admin_name="Arsi")
    assert sol is not None, "build_dssat_soil returned None"

    # Keys
    assert "id"      in sol, f"Missing key 'id', keys: {list(sol.keys())}"
    assert "layers"  in sol, "Missing key 'layers'"
    assert "sldp"    in sol, "Missing key 'sldp'"
    assert "n_layers" in sol, "Missing key 'n_layers'"

    soil_id = sol["id"]
    assert len(soil_id) <= 10, f"soil_id too long: '{soil_id}'"
    ok(f"soil_id={soil_id}, n_layers={sol['n_layers']}, sldp={sol['sldp']} cm")

    # Layer sanity
    assert sol["n_layers"] == 6, f"Expected 6 layers, got {sol['n_layers']}"
    for i, lyr in enumerate(sol["layers"]):
        wp  = lyr["sll"]
        fc  = lyr["dul"]
        sat = lyr["sat"]
        bd  = lyr["sbd"]
        assert wp < fc < sat, f"Layer {i}: WP<FC<SAT violated: {wp} {fc} {sat}"
        assert 0.8 < bd < 2.5, f"Layer {i}: BD={bd} out of range"
    ok("All 6 layers pass WP<FC<SAT and BD checks")

    # SOL text
    sol_text = format_sol_entry(sol)
    assert sol_text.startswith("*"), f"SOL text must start with '*', got: {sol_text[:30]!r}"
    assert soil_id in sol_text, f"soil_id '{soil_id}' not found in SOL text"
    ok(f"format_sol_entry produces valid SOL block ({len(sol_text)} chars)")

except (AssertionError, KeyError) as e:
    fail(str(e))

print()


# ============================================================
# TEST 5 — append_to_sol_file idempotency
# ============================================================
print("=" * 60)
print("TEST 5: append_to_sol_file idempotency")
print("=" * 60)

from shared.soil_builder import append_to_sol_file

with tempfile.NamedTemporaryFile(mode="w", suffix=".SOL", delete=False) as f:
    f.write("*SOILS: Dynamic\n")
    tmp_sol = f.name

try:
    sid = append_to_sol_file(sol, sol_file_path=tmp_sol)
    sz1 = os.path.getsize(tmp_sol)
    ok(f"First write: {sz1} bytes, soil_id='{sid}'")

    sid2 = append_to_sol_file(sol, sol_file_path=tmp_sol)   # idempotent
    sz2 = os.path.getsize(tmp_sol)
    assert sz1 == sz2, f"File size changed on second write: {sz1} -> {sz2}"
    ok(f"Second write idempotent (size unchanged at {sz2} bytes)")

    with open(tmp_sol) as f2:
        content = f2.read()
    assert sol["id"] in content, f"soil_id not found in SOL file"
    ok(f"soil_id '{sol['id']}' found in SOL file")
finally:
    os.unlink(tmp_sol)

print()


# ============================================================
# TEST 6 — WTH / WTD file writing
# ============================================================
print("=" * 60)
print("TEST 6: WTH / WTD file writing & header format")
print("=" * 60)

from shared.weather_extractor import write_WTH_from_df, write_WTD_from_df


def make_year_df(year):
    """Build a full-year synthetic daily weather DataFrame."""
    n = 366 if calendar.isleap(year) else 365
    dates = [date(year, 1, 1) + timedelta(days=i) for i in range(n)]
    return pd.DataFrame({
        "date": pd.to_datetime(dates),
        "year": year,
        "doy":  list(range(1, n + 1)),
        "tmax": np.full(n, 28.0),
        "tmin": np.full(n, 14.0),
        "rain": np.full(n, 3.0),
        "srad": np.full(n, 18.0),
    })


df2 = pd.concat([make_year_df(y) for y in range(1981, 1983)], ignore_index=True)

with tempfile.TemporaryDirectory() as tmpdir:
    # --- WTH ---
    try:
        write_WTH_from_df(df2, tmpdir, station="TEST", lat=8.4, lon=39.3, elev=1500)
        wth_path = os.path.join(tmpdir, "TEST8101.WTH")
        assert os.path.exists(wth_path), "TEST8101.WTH not created"
        with open(wth_path) as f:
            lines = f.readlines()
        assert lines[0].startswith("*WEATHER"), f"Line 0 wrong: {lines[0]!r}"
        assert "@ INSI" in lines[2],  f"Line 2 wrong: {lines[2]!r}"
        assert "@DATE"  in lines[4],  f"Line 4 wrong: {lines[4]!r}"
        ok(f"WTH file has {len(lines)} lines, correct header format")
    except (AssertionError, Exception) as e:
        fail(f"WTH write: {e}")

    # --- WTD ---
    try:
        write_WTD_from_df(df2, tmpdir, station="TEST", lat=8.4, lon=39.3)
        wtd_path = os.path.join(tmpdir, "TEST.WTD")
        assert os.path.exists(wtd_path), "TEST.WTD not created"
        with open(wtd_path) as f:
            wtd_lines = f.readlines()
        # 1981 (non-leap=365) + 1982 (non-leap=365) = 730 data rows + 1 header
        assert len(wtd_lines) == 731, f"Expected 731 lines, got {len(wtd_lines)}"
        assert wtd_lines[0].startswith("@"), f"Bad WTD header: {wtd_lines[0]!r}"
        ok(f"WTD file: {len(wtd_lines)-1} data rows, correct header")
    except (AssertionError, Exception) as e:
        fail(f"WTD write: {e}")

print()


# ============================================================
# TEST 7 — read_WTD + season_rain_rank round-trip (10 yrs)
# ============================================================
print("=" * 60)
print("TEST 7: read_WTD round-trip with season_rain_rank (10 years)")
print("=" * 60)

from apps.ethiopia.historical import read_WTD, season_rain_rank

df10 = pd.concat([make_year_df(y) for y in range(1981, 1991)], ignore_index=True)
leap_yrs = [y for y in range(1981, 1991) if calendar.isleap(y)]
expected_rows = sum(366 if calendar.isleap(y) else 365 for y in range(1981, 1991))
print(f"  Leap years in 1981-1990: {leap_yrs}")
print(f"  Total rows in test df: {len(df10)} (expected {expected_rows})")

with tempfile.TemporaryDirectory() as tmpdir:
    try:
        write_WTD_from_df(df10, tmpdir, station="ARSI", lat=8.4, lon=39.3)
        wtd_path = os.path.join(tmpdir, "ARSI.WTD")

        with open(wtd_path) as f:
            nlines = len(f.readlines())
        assert nlines - 1 == expected_rows, (
            f"WTD data rows: expected {expected_rows}, got {nlines-1}"
        )
        ok(f"WTD written: {nlines-1} data rows (incl. Feb 29 for leap years)")

        df_obs = read_WTD(wtd_path, 1981, 1990)
        assert int(df_obs.YEAR.min()) == 1981, f"First year: {df_obs.YEAR.min()}"
        assert int(df_obs.YEAR.max()) == 1990, f"Last year:  {df_obs.YEAR.max()}"
        rows_per_year = df_obs.groupby("YEAR").size()
        assert (rows_per_year == 365).all(), (
            f"Not all years have 365 rows: {rows_per_year[rows_per_year!=365].to_dict()}"
        )
        ok(f"read_WTD: {len(df_obs)} rows returned, each year exactly 365 rows")

        # season_rain_rank
        df_sr = season_rain_rank(df_obs, 152, 243)  # Jun 1 – Aug 31
        assert list(df_sr.columns) == ["YEAR", "season_rain", "Rank"], (
            f"Wrong columns: {list(df_sr.columns)}"
        )
        assert len(df_sr) == 10, f"Expected 10 rows, got {len(df_sr)}"
        ok(f"season_rain_rank: {len(df_sr)} rows with correct columns")

    except (AssertionError, ValueError, Exception) as e:
        fail(str(e))

print()


# ============================================================
# TEST 8 — Compatibility with existing AWAS.WTD reference file
# ============================================================
print("=" * 60)
print("TEST 8: Compatibility with existing AWAS.WTD reference file")
print("=" * 60)

wtd_ref = "TEST_ET/AWAS.WTD"
if os.path.exists(wtd_ref):
    try:
        df_ref = read_WTD(wtd_ref, 1981, 2018)
        rpy = df_ref.groupby("YEAR").size()
        bad = rpy[rpy != 365]
        assert bad.empty, f"Years with != 365 rows: {bad.to_dict()}"
        ok(f"AWAS.WTD: {len(df_ref)} rows, "
           f"years {int(df_ref.YEAR.min())}-{int(df_ref.YEAR.max())}, "
           f"all 365 rows/year")

        df_sr = season_rain_rank(df_ref, 152, 243)
        assert len(df_sr) > 0
        ok(f"season_rain_rank on AWAS: {len(df_sr)} years, "
           f"seasonal rain {df_sr.season_rain.min():.0f}-{df_sr.season_rain.max():.0f} mm")
    except (AssertionError, Exception) as e:
        fail(str(e))
else:
    print("  [SKIP] TEST_ET/AWAS.WTD not found; skipping reference-file test")

print()


# ============================================================
# TEST 9 — elevation_lookup: DEM loading & point queries
# ============================================================
print("=" * 60)
print("TEST 9: elevation_lookup – DEM loading & point queries")
print("=" * 60)

try:
    from shared.elevation_lookup import get_elevation, get_elevation_batch
    from shared import elevation_lookup as _el

    # DEM should have loaded on import
    assert _el._raster_data is not None, "DEM raster not loaded"
    h, w = _el._raster_data.shape
    assert h > 0 and w > 0, f"Invalid raster shape: {h}x{w}"
    ok(f"DEM loaded: {_el._DEM_TIF.name}, shape={h}x{w}")

    # DEM bounds should cover Ethiopia bbox (33-48°E, 3.4-14.9°N)
    t = _el._raster_transform
    lon_min = t.c
    lat_max = t.f
    assert abs(lon_min - 33.0) < 0.5, f"DEM west bound off: {lon_min:.2f}"
    assert abs(lat_max - 14.9) < 0.5, f"DEM north bound off: {lat_max:.2f}"
    ok(f"DEM bounds: lon_min={lon_min:.2f}, lat_max={lat_max:.2f} (covers Ethiopia)")

    # Addis Ababa ~2300m (DEM at zoom-7 has ~600m resolution so allow ±1500m)
    e_aa = get_elevation(9.03, 38.74)
    assert 800 < e_aa < 4000, f"Addis Ababa elevation out of range: {e_aa}"
    ok(f"Addis Ababa elevation: {e_aa} m")

    # Arsi zone centroid (highlandish area ~1800-2500m)
    e_arsi = get_elevation(7.94, 39.68)
    assert 500 < e_arsi < 5000, f"Arsi elevation out of range: {e_arsi}"
    ok(f"Arsi zone centroid elevation: {e_arsi} m")

    # Out-of-bounds coordinate – should return API fallback or 0.0, not crash
    e_oob = get_elevation(50.0, 100.0)
    assert isinstance(e_oob, float), f"Out-of-bounds should return float, got {type(e_oob)}"
    ok(f"Out-of-bounds (50°N, 100°E) handled gracefully: {e_oob} m")

    # Batch query
    batch = get_elevation_batch([(9.03, 38.74), (7.94, 39.68)])
    assert len(batch) == 2, f"Batch should return 2 items, got {len(batch)}"
    ok(f"Batch elevation query: {batch}")

except Exception as e:
    fail(str(e))

print()


# ============================================================
# TEST 10 — spatial_location: GeoPackage loading & dropdowns
# ============================================================
print("=" * 60)
print("TEST 10: spatial_location – GeoPackage loading & dropdowns")
print("=" * 60)

try:
    from shared.spatial_location import (
        load_boundaries, get_level1_options, get_level2_options,
        get_level3_options, get_centroid, get_best_centroid,
        make_station_code, get_admin_hierarchy,
    )

    # Load all levels
    for lvl, expected_min in [(0,1), (1,10), (2,40), (3,200)]:
        gdf = load_boundaries("ethiopia", lvl)
        assert len(gdf) >= expected_min, (
            f"ADM{lvl}: expected >={expected_min} features, got {len(gdf)}"
        )
        ok(f"ADM{lvl}: {len(gdf)} features loaded")

    # Level-1 options
    opts1 = get_level1_options("ethiopia")
    assert len(opts1) >= 9, f"Expected >=9 regions, got {len(opts1)}"
    labels1 = [o["label"] for o in opts1]
    assert "Oromia" in labels1, f"Oromia not found in {labels1}"
    assert "Amhara" in labels1
    ok(f"Level-1: {len(opts1)} regions, includes Oromia & Amhara")

    # Level-2 options for Oromia
    opts2 = get_level2_options("ethiopia", "Oromia")
    assert len(opts2) >= 10, f"Expected >=10 Oromia zones, got {len(opts2)}"
    labels2 = [o["label"] for o in opts2]
    assert "Arsi" in labels2, f"Arsi not found in Oromia zones: {labels2}"
    ok(f"Level-2 for Oromia: {len(opts2)} zones, includes Arsi")

    # Level-3 options for Arsi
    opts3 = get_level3_options("ethiopia", "Arsi")
    assert len(opts3) >= 5, f"Expected >=5 Arsi woredas, got {len(opts3)}"
    ok(f"Level-3 for Arsi: {len(opts3)} woredas")

    # Centroid: Arsi zone
    lat_a, lon_a = get_centroid("ethiopia", 2, "Arsi")
    assert lat_a is not None, "Arsi centroid returned None"
    assert 5.0 < lat_a < 12.0, f"Arsi lat out of Ethiopia range: {lat_a}"
    assert 35.0 < lon_a < 45.0, f"Arsi lon out of Ethiopia range: {lon_a}"
    ok(f"Arsi centroid: lat={lat_a}, lon={lon_a}")

    # Best centroid cascade: admin3 → admin2 fallback
    lat_b, lon_b, name_b, lvl_b = get_best_centroid("ethiopia", "Oromia", "Arsi", "")
    assert lvl_b == 2, f"Expected level 2 fallback, got {lvl_b}"
    ok(f"get_best_centroid cascade: name={name_b}, level={lvl_b}")

    # Reverse geocode
    hierarchy = get_admin_hierarchy("ethiopia", 9.0, 40.0)
    assert hierarchy.get("adm1") is not None, f"adm1 should not be None: {hierarchy}"
    ok(f"Reverse geocode (9°N, 40°E): adm1={hierarchy['adm1']}, adm2={hierarchy['adm2']}")

    # Unknown region → empty list, no crash
    opts_empty = get_level2_options("ethiopia", "NonExistentRegion")
    assert opts_empty == [], f"Non-existent region should return [], got {opts_empty}"
    ok("Non-existent region returns empty options (no crash)")

except Exception as e:
    fail(str(e))

print()


# ============================================================
# TEST 11 — yield_data: parquet load & query functions
# ============================================================
print("=" * 60)
print("TEST 11: yield_data – parquet load & query functions")
print("=" * 60)

try:
    from shared.yield_data import (
        load_yield_data, get_crop_options, get_yield_for_zone,
        get_yield_summary, get_zones_with_yield, get_admin2_yield_table,
        PRIORITY_CROPS,
    )

    # Load Ethiopia parquet
    df_y = load_yield_data("ethiopia")
    assert len(df_y) > 10000, f"Expected >10k rows, got {len(df_y)}"
    for col in ["region","zone","crop","plant_year","yield_kg_ha","crop_code"]:
        assert col in df_y.columns, f"Missing column: {col}"
    ok(f"Loaded {len(df_y)} rows, {df_y.zone.nunique()} zones, {df_y.crop.nunique()} crops")

    # Year range
    yr_min, yr_max = int(df_y.plant_year.min()), int(df_y.plant_year.max())
    assert yr_min <= 2000 and yr_max >= 2010, (
        f"Year range unexpected: {yr_min}-{yr_max}"
    )
    ok(f"Year range: {yr_min}-{yr_max}")

    # Crop options: priority crops should appear first
    crops_all = get_crop_options("ethiopia")
    assert "Maize" in crops_all, "Maize missing from crops"
    assert "Teff" in crops_all, "Teff missing from crops"
    ok(f"All crops: {len(crops_all)} found, includes Maize & Teff")

    # Crop options scoped to zone
    crops_arsi = get_crop_options("ethiopia", "Arsi")
    assert len(crops_arsi) >= 3, f"Expected >=3 Arsi crops, got {len(crops_arsi)}"
    ok(f"Arsi crops: {crops_arsi[:5]}")

    # Yield time-series for zone+crop
    ts = get_yield_for_zone("ethiopia", "Arsi", "Maize")
    assert len(ts) >= 10, f"Expected >=10 Arsi Maize records, got {len(ts)}"
    assert (ts["yield_kg_ha"] > 0).all(), "All yields should be positive"
    ok(f"Arsi Maize time-series: {len(ts)} years, mean {ts.yield_kg_ha.mean():.0f} kg/ha")

    # Summary statistics
    s = get_yield_summary("ethiopia", "Arsi", "Maize")
    assert s["n_years"] >= 10, f"Arsi Maize n_years: {s['n_years']}"
    assert s["yield_mean_kg_ha"] > 0
    assert s["yield_min_kg_ha"] <= s["yield_mean_kg_ha"] <= s["yield_max_kg_ha"]
    ok(f"Arsi Maize summary: n={s['n_years']}, mean={s['yield_mean_kg_ha']} kg/ha")

    s2 = get_yield_summary("ethiopia", "East Shewa", "Wheat")
    assert s2["n_years"] >= 5
    ok(f"East Shewa Wheat summary: n={s2['n_years']}, mean={s2['yield_mean_kg_ha']} kg/ha")

    # Empty zone → returns zeros, no crash
    s_empty = get_yield_summary("ethiopia", "NonExistentZone", "Maize")
    assert s_empty["n_years"] == 0
    ok("Non-existent zone/crop returns zero-years summary")

    # Zones with yield
    zones = get_zones_with_yield("ethiopia", "Maize")
    assert len(zones) >= 20, f"Expected >=20 zones with Maize, got {len(zones)}"
    ok(f"Zones with Maize yield data: {len(zones)}")

    # Admin2 table
    tbl = get_admin2_yield_table("ethiopia")
    assert len(tbl) >= 100, f"Expected >=100 zone-crop combos, got {len(tbl)}"
    for col in ["region","zone","crop","n_years","yield_mean_kg_ha"]:
        assert col in tbl.columns, f"Missing column in yield table: {col}"
    ok(f"Admin2 yield table: {len(tbl)} zone-crop combinations")

except Exception as e:
    fail(str(e))

print()


# ============================================================
# TEST 12 — Integration: location → elevation → weather pipeline
# ============================================================
print("=" * 60)
print("TEST 12: Integration – location → elevation → weather pipeline")
print("=" * 60)

try:
    from shared.spatial_location import get_centroid, make_station_code
    from shared.elevation_lookup import get_elevation
    from shared.weather_extractor import (
        write_WTH_from_df, write_WTD_from_df,
        get_elevation as we_get_elevation,
    )
    from apps.ethiopia.historical import read_WTD
    from shared.yield_data import get_yield_summary
    import tempfile, calendar

    # 1. Derive location from shapefile
    lat, lon = get_centroid("ethiopia", 2, "Arsi")
    assert lat is not None and lon is not None
    station = make_station_code("Arsi")
    assert station == "ARSI"
    ok(f"Station: {station}, centroid: ({lat:.4f}, {lon:.4f})")

    # 2. Elevation consistency: elevation_lookup == weather_extractor.get_elevation
    e_local = get_elevation(lat, lon)
    e_we    = we_get_elevation(lat, lon)
    assert e_local == e_we, f"Elevation mismatch: DEM={e_local}, WE={e_we}"
    assert e_local > 0, "Elevation should be positive for highland Arsi"
    ok(f"Elevation consistent: {e_local} m (local DEM == weather_extractor)")

    # 3. Write and read weather files
    def _make_yr(year):
        n = 366 if calendar.isleap(year) else 365
        dates = [date(year,1,1) + timedelta(days=i) for i in range(n)]
        return pd.DataFrame({
            "date": pd.to_datetime(dates), "year": year,
            "doy":  list(range(1, n+1)),
            "tmax": np.full(n, 29.0), "tmin": np.full(n, 13.0),
            "rain": np.full(n, 2.5),  "srad": np.full(n, 19.0),
        })

    years = list(range(2005, 2016))   # 2005-2015 incl. leap year 2008, 2012
    df_wx = pd.concat([_make_yr(y) for y in years], ignore_index=True)
    expected_rows = sum(366 if calendar.isleap(y) else 365 for y in years)
    leap_in_range = [y for y in years if calendar.isleap(y)]

    with tempfile.TemporaryDirectory() as tmpdir:
        write_WTH_from_df(df_wx, tmpdir, station=station, lat=lat, lon=lon, elev=e_local)
        write_WTD_from_df(df_wx, tmpdir, station=station, lat=lat, lon=lon)

        # WTH: one file per year
        wth = [f for f in os.listdir(tmpdir) if f.endswith(".WTH")]
        assert len(wth) == len(years), f"Expected {len(years)} WTH files, got {len(wth)}"
        ok(f"WTH files: {len(wth)} (one per year)")

        # WTD: single combined file
        wtd_path = os.path.join(tmpdir, f"{station}.WTD")
        assert os.path.exists(wtd_path), f"WTD file missing: {wtd_path}"
        with open(wtd_path) as fh:
            wtd_lines = fh.readlines()
        assert len(wtd_lines) - 1 == expected_rows, (
            f"WTD rows: expected {expected_rows}, got {len(wtd_lines)-1}. "
            f"Leap years in range: {leap_in_range}"
        )
        ok(f"WTD file: {len(wtd_lines)-1} rows (including Feb 29 for {leap_in_range})")

        # read_WTD round-trip
        df_obs = read_WTD(wtd_path, years[0], years[-1])
        rpy = df_obs.groupby("YEAR").size()
        bad = rpy[rpy != 365]
        assert bad.empty, f"Years without 365 rows: {bad.to_dict()}"
        ok(f"read_WTD: {len(df_obs)} rows, each year exactly 365 after Feb-29 removal")

    # 4. Yield data for Arsi
    ys = get_yield_summary("ethiopia", "Arsi", "Maize")
    assert ys["n_years"] >= 10
    ok(f"Arsi Maize yield (historical): {ys['n_years']} yrs, mean {ys['yield_mean_kg_ha']} kg/ha")

    ok("Full pipeline (location → elevation → weather → yield) OK")

except Exception as e:
    import traceback
    fail(f"Integration: {e}\n{traceback.format_exc()}")

print()


# ============================================================
# TEST 13: Woreda Index — ET_woreda_index.parquet
# ============================================================
print("=" * 60)
print("TEST 13: Woreda Index – ET_woreda_index.parquet")
print("=" * 60)

try:
    import pathlib
    IDX_PATH = pathlib.Path("data/ET_woreda_index.parquet")

    if not IDX_PATH.exists():
        fail(f"Woreda index not found: {IDX_PATH}. Run Cell 1 of notebooks/ET_data_prep.ipynb")
    else:
        idx = pd.read_parquet(str(IDX_PATH))

        # 1. Shape
        assert len(idx) == 690, f"Expected 690 rows, got {len(idx)}"
        ok(f"Woreda index: {len(idx)} rows (all 690 woredas)")

        # 2. Required columns
        req_cols = ["station_code", "adm3_id", "adm3_name", "adm2_name",
                    "adm1_name", "centroid_lat", "centroid_lon", "elevation_m"]
        missing_cols = [c for c in req_cols if c not in idx.columns]
        assert not missing_cols, f"Missing columns: {missing_cols}"
        ok(f"Required columns present: {req_cols}")

        # 3. Unique station codes
        n_unique = idx["station_code"].nunique()
        assert n_unique == len(idx), f"Station codes not unique: {n_unique} unique, {len(idx)} total"
        ok(f"Station codes: {n_unique} unique (zero collisions) ✓")

        # 4. All 11 regions covered
        n_regions = idx["adm1_name"].nunique()
        assert n_regions == 11, f"Expected 11 regions, got {n_regions}"
        ok(f"Regions covered: {n_regions}/11 ✓")

        # 5. Elevation range sanity
        e_min, e_max = idx["elevation_m"].min(), idx["elevation_m"].max()
        assert 0 <= e_min, f"Negative elevation: {e_min}"
        assert e_max <= 5000, f"Unrealistically high elevation: {e_max}"
        ok(f"Elevation range: {e_min:.0f}–{e_max:.0f} m (mean {idx.elevation_m.mean():.0f} m)")

        # 6. Test get_woreda_station_code
        from shared.spatial_location import (
            get_woreda_station_code, get_woreda_info,
            load_boundaries
        )
        adm3_gdf = load_boundaries("ethiopia", 3)
        adke_row = adm3_gdf[adm3_gdf["adm3_name"] == "Addis Ketema"]
        if not adke_row.empty:
            adm3_id = adke_row["adm3_id"].iloc[0]
            code = get_woreda_station_code(adm3_id)
            assert code == "ADKE", f"Expected ADKE, got {code}"
            ok(f"get_woreda_station_code('Addis Ketema') = '{code}' ✓")
        else:
            ok("get_woreda_station_code: skipped (Addis Ketema not in ADM3)")

        # 7. get_woreda_info returns dict with expected fields
        if not adke_row.empty:
            info = get_woreda_info(adm3_id)
            assert "station_code" in info, "station_code missing from woreda info"
            assert "elevation_m" in info, "elevation_m missing from woreda info"
            ok(f"get_woreda_info: {list(info.keys())}")

        # 8. Oromia has 260 woredas
        n_oromia = len(idx[idx["adm1_name"] == "Oromia"])
        assert n_oromia == 260, f"Expected 260 Oromia woredas, got {n_oromia}"
        ok(f"Oromia woredas: {n_oromia} ✓")

        # 9. Sample WTD files (check the 3 fetched in test above)
        OUT_DIR = pathlib.Path("TEST_ET")
        wtd_files = list(OUT_DIR.glob("*.WTD"))
        if len(wtd_files) >= 3:
            # Spot-check 3 WTD files
            for s in ["ADKE", "AKKA", "ARAD"]:
                wtd = OUT_DIR / f"{s}.WTD"
                if wtd.exists():
                    df = pd.read_csv(str(wtd), sep=r"\s+", skiprows=1,
                                     names=["DATE","SRAD","TMAX","TMIN","RAIN"])
                    n_yrs = df["DATE"].astype(str).str[:4].nunique()
                    assert n_yrs == 43, f"{s}: expected 43 years, got {n_yrs}"
            ok(f"Pre-fetched WTD files: {len(wtd_files)} in TEST_ET/, spot-check passed (43 years each)")
        else:
            ok(f"WTD files: {len(wtd_files)} in TEST_ET/ (run Cell 2 of ET_data_prep.ipynb for full set)")

except Exception as e:
    import traceback
    fail(f"Woreda index test: {e}\n{traceback.format_exc()}")

print()


# ============================================================
# Summary
# ============================================================
print("=" * 60)
total = PASS + FAIL
print(f"Results: {PASS}/{total} checks passed, {FAIL} failed")
if FAIL == 0:
    print("ALL TESTS PASSED!")
else:
    print("SOME TESTS FAILED – review output above.")
print("=" * 60)

sys.exit(0 if FAIL == 0 else 1)
