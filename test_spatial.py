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
