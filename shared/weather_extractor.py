"""
weather_extractor.py
====================
Extract daily weather time-series from local netCDF files at a given
(lat, lon) point and write DSSAT-compatible .WTH files.

Supported netCDF conventions
-----------------------------
AgERA5   : variables named  Tmax_2m, Tmin_2m, Precipitation_Flux, Solar_Radiation_Flux
CHIRPS   : variable named   precip   (precipitation only, daily)
Generic  : user-supplied variable mapping dict

The module writes one DSSAT .WTH file per year  (<STATION><YY>01.WTH)
plus a combined multi-year .WTD file used by write_SNX.py.

Usage
-----
    from shared.weather_extractor import extract_and_write_WTH

    n_years = extract_and_write_WTH(
        ncdf_dir   = "/data/agera5/ethiopia",
        dssat_path = "/home/SIMAGRI/DSSAT/dssat-base-files",
        lat        = 8.4,
        lon        = 39.3,
        station    = "ARSI",
        start_year = 1981,
        end_year   = 2018,
        elev       = 1540.0,        # metres (None = auto from open-elevation)
        variables  = None,          # None = auto-detect from file
    )
"""

import os
import math
import logging
import calendar
import pathlib
from datetime import date, timedelta

import numpy as np
import pandas as pd
import xarray as xr
import requests

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Variable name maps for known products
# ---------------------------------------------------------------------------

AGERA5_VARS = {
    "tmax": "Tmax_2m",            # °C (AgERA5 stores in K → convert)
    "tmin": "Tmin_2m",            # °C
    "rain": "Precipitation_Flux", # mm/day
    "srad": "Solar_Radiation_Flux",  # J/m²/day → convert to MJ/m²/day
}

GENERIC_VARS = {
    "tmax": None,
    "tmin": None,
    "rain": None,
    "srad": None,
}


# ---------------------------------------------------------------------------
# Elevation helper  (local DEM first, open-elevation API as fallback)
# ---------------------------------------------------------------------------

def get_elevation(lat: float, lon: float) -> float:
    """
    Return elevation in metres at (lat, lon).

    Uses the local AWS Terrain Tiles DEM GeoTIFF (data/elevation/ethiopia_dem_z7.tif)
    via shared.elevation_lookup.  Falls back to open-elevation.com API if the
    local file is unavailable or the coordinates are out of bounds.

    Returns 0.0 on complete failure.
    """
    try:
        from shared.elevation_lookup import get_elevation as _local_elev
        return _local_elev(lat, lon)
    except ImportError:
        pass
    # Legacy fallback: open-elevation API
    try:
        url = f"https://api.open-elevation.com/api/v1/lookup?locations={lat},{lon}"
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            return float(r.json()["results"][0]["elevation"])
    except Exception as e:
        logger.warning(f"Elevation lookup failed: {e}. Using 0 m.")
    return 0.0


# ---------------------------------------------------------------------------
# Climate statistics helpers (for WTH header)
# ---------------------------------------------------------------------------

def compute_tav_amp(df: pd.DataFrame) -> tuple:
    """
    Compute TAV (mean annual temperature) and AMP (mean annual amplitude)
    from a DataFrame with 'tmax' and 'tmin' columns.

    DSSAT definitions:
        TAV = mean of monthly average temperatures across all years
        AMP = mean of (monthly max - monthly min) across months
    """
    df = df.copy()
    df["tmean"] = (df["tmax"] + df["tmin"]) / 2.0
    df["month"] = pd.to_datetime(df["date"]).dt.month
    monthly = df.groupby("month")["tmean"].mean()
    tav = round(float(monthly.mean()), 1)
    amp = round(float(monthly.max() - monthly.min()), 1)
    return tav, amp


# ---------------------------------------------------------------------------
# Unit conversion
# ---------------------------------------------------------------------------

def _kelvin_to_celsius(x):
    return x - 273.15 if x > 100 else x   # guard: already Celsius if <100

def _jm2_to_mjm2(x):
    return x / 1e6 if x > 1000 else x     # guard: already MJ/m²/day if <1000


# ---------------------------------------------------------------------------
# netCDF extraction core
# ---------------------------------------------------------------------------

def _find_ncdf_files(ncdf_dir: str, year: int) -> list:
    """
    Find all netCDF files in ncdf_dir that are associated with *year*.
    Looks for files containing the year string in the filename, or a single
    multi-year file.
    """
    ncdf_dir = pathlib.Path(ncdf_dir)
    all_nc = list(ncdf_dir.glob("*.nc")) + list(ncdf_dir.glob("*.nc4"))
    # prefer year-specific files
    year_files = [f for f in all_nc if str(year) in f.name]
    if year_files:
        return year_files
    return all_nc   # fall back to all files (multi-year dataset)


def _detect_coord_names(ds: xr.Dataset) -> tuple:
    """Return (lat_name, lon_name, time_name) from dataset coordinate names."""
    lat_candidates = ["lat", "latitude", "y", "LAT", "LATITUDE"]
    lon_candidates = ["lon", "longitude", "x", "LON", "LONGITUDE"]
    time_candidates = ["time", "Time", "date", "DATE"]

    lat_name = next((c for c in lat_candidates if c in ds.coords), None)
    lon_name = next((c for c in lon_candidates if c in ds.coords), None)
    time_name = next((c for c in time_candidates if c in ds.coords), None)

    if lat_name is None or lon_name is None:
        raise ValueError(
            f"Cannot detect lat/lon coordinate names. Found: {list(ds.coords)}"
        )
    return lat_name, lon_name, time_name


def _auto_detect_vars(ds: xr.Dataset, product: str = "agera5") -> dict:
    """
    Auto-detect variable names by matching against known product conventions.
    Returns a dict mapping canonical names (tmax, tmin, rain, srad) to
    actual variable names in *ds*.
    """
    if product.lower() == "agera5":
        candidates = AGERA5_VARS
    else:
        candidates = {}

    result = {}
    ds_vars = list(ds.data_vars)
    for canon, known_name in candidates.items():
        if known_name and known_name in ds_vars:
            result[canon] = known_name
        else:
            # fuzzy match
            for v in ds_vars:
                vl = v.lower()
                if canon == "tmax" and any(k in vl for k in ["tmax", "t2max", "tasmax", "temperature_max"]):
                    result[canon] = v; break
                if canon == "tmin" and any(k in vl for k in ["tmin", "t2min", "tasmin", "temperature_min"]):
                    result[canon] = v; break
                if canon == "rain" and any(k in vl for k in ["precip", "rain", "pr", "rrr", "pluie"]):
                    result[canon] = v; break
                if canon == "srad" and any(k in vl for k in ["srad", "solar", "rsds", "radiation"]):
                    result[canon] = v; break
    return result


def extract_point_series(ncdf_dir: str,
                         lat: float,
                         lon: float,
                         start_year: int,
                         end_year: int,
                         var_map: dict = None,
                         product: str = "agera5") -> pd.DataFrame:
    """
    Extract daily time-series at nearest grid cell to (lat, lon) from
    netCDF files in ncdf_dir.

    Parameters
    ----------
    ncdf_dir   : path to directory containing .nc files
    lat, lon   : target point coordinates (WGS84)
    start_year : first year to extract
    end_year   : last year to extract
    var_map    : dict mapping canonical -> actual var name, or None for auto-detect
    product    : "agera5" | "generic" for auto-detection hints

    Returns
    -------
    pd.DataFrame with columns: date, year, doy, tmax, tmin, rain, srad
    All in DSSAT units: tmax/tmin °C, rain mm, srad MJ/m²/day
    """
    ncdf_dir = pathlib.Path(ncdf_dir)
    dfs = []

    for year in range(start_year, end_year + 1):
        nc_files = _find_ncdf_files(ncdf_dir, year)
        if not nc_files:
            logger.warning(f"No netCDF files found for year {year} in {ncdf_dir}")
            continue

        try:
            # Open all files for this year (may be split by variable)
            ds = xr.open_mfdataset(
                [str(f) for f in nc_files],
                combine="by_coords",
                engine="netcdf4",
            )

            # Detect coordinate names
            lat_name, lon_name, time_name = _detect_coord_names(ds)

            # Auto-detect variable mapping
            if var_map is None:
                vmap = _auto_detect_vars(ds, product)
            else:
                vmap = var_map

            # Select nearest point
            ds_pt = ds.sel(
                {lat_name: lat, lon_name: lon},
                method="nearest"
            )

            # Filter to year
            if time_name:
                ds_pt = ds_pt.sel(
                    {time_name: slice(f"{year}-01-01", f"{year}-12-31")}
                )

            # Build DataFrame row by row
            time_arr = pd.to_datetime(ds_pt[time_name].values) if time_name else None

            def _get_vals(canon):
                v = vmap.get(canon)
                if v is None or v not in ds_pt:
                    return None
                arr = ds_pt[v].values.ravel().astype(float)
                return arr

            tmax_arr = _get_vals("tmax")
            tmin_arr = _get_vals("tmin")
            rain_arr = _get_vals("rain")
            srad_arr = _get_vals("srad")

            if tmax_arr is None and tmin_arr is None and rain_arr is None:
                logger.warning(f"No usable variables found for year {year}")
                ds.close()
                continue

            n = len(time_arr) if time_arr is not None else max(
                len(a) for a in [tmax_arr, tmin_arr, rain_arr, srad_arr] if a is not None
            )

            if time_arr is None:
                base = date(year, 1, 1)
                time_arr = pd.to_datetime([base + timedelta(days=i) for i in range(n)])

            df_year = pd.DataFrame({"date": time_arr})
            df_year["year"] = df_year["date"].dt.year
            df_year["doy"]  = df_year["date"].dt.dayofyear

            # Assign variables with unit conversions
            if tmax_arr is not None:
                df_year["tmax"] = [round(_kelvin_to_celsius(v), 1) for v in tmax_arr[:n]]
            else:
                df_year["tmax"] = np.nan

            if tmin_arr is not None:
                df_year["tmin"] = [round(_kelvin_to_celsius(v), 1) for v in tmin_arr[:n]]
            else:
                df_year["tmin"] = np.nan

            if rain_arr is not None:
                df_year["rain"] = [max(0.0, round(float(v), 1)) for v in rain_arr[:n]]
            else:
                df_year["rain"] = 0.0

            if srad_arr is not None:
                df_year["srad"] = [round(_jm2_to_mjm2(max(0.0, float(v))), 1) for v in srad_arr[:n]]
            else:
                df_year["srad"] = np.nan

            dfs.append(df_year)
            ds.close()

        except Exception as e:
            logger.error(f"Error extracting year {year}: {e}")
            continue

    if not dfs:
        raise RuntimeError(
            f"No data extracted from {ncdf_dir} for years {start_year}-{end_year}."
        )

    return pd.concat(dfs, ignore_index=True)


# ---------------------------------------------------------------------------
# DSSAT .WTH writer
# ---------------------------------------------------------------------------

def write_WTH_from_df(df: pd.DataFrame,
                      dssat_path: str,
                      station: str,
                      lat: float,
                      lon: float,
                      elev: float = 0.0,
                      tav: float = None,
                      amp: float = None):
    """
    Write individual annual DSSAT .WTH files from a DataFrame of daily weather.

    File naming convention: <STATION><YY>01.WTH
    e.g. ARSI8101.WTH, ARSI8201.WTH, ..., ARSI1801.WTH

    Parameters
    ----------
    df          : DataFrame with columns date, year, doy, tmax, tmin, rain, srad
    dssat_path  : directory where .WTH files will be written
    station     : 4-char station code
    lat, lon    : coordinates
    elev        : elevation in metres
    tav, amp    : pre-computed TAV and AMP (computed from df if None)
    """
    dssat_path = pathlib.Path(dssat_path)
    dssat_path.mkdir(parents=True, exist_ok=True)

    station = station.upper()[:4]

    if tav is None or amp is None:
        tav, amp = compute_tav_amp(df)

    REFHT = -99.0
    WNDHT = -99.0

    for year, df_yr in df.groupby("year"):
        yy = str(year)[2:]   # e.g. "81", "18"
        fname = dssat_path / f"{station}{yy}01.WTH"

        with open(fname, "w") as fw:
            fw.write(f"*WEATHER DATA : {station}\n")
            fw.write(" \n")
            fw.write("@ INSI      LAT     LONG  ELEV   TAV   AMP REFHT WNDHT\n")
            fw.write(
                f"  {station:<4s} {lat:8.3f} {lon:8.3f} {elev:5.1f} "
                f"{tav:5.1f} {amp:5.1f} {REFHT:5.1f} {WNDHT:5.1f}\n"
            )
            fw.write("@DATE  SRAD  TMAX  TMIN  RAIN  DEWP  WIND   PAR  EVAP  RHUM\n")

            for _, row in df_yr.iterrows():
                yy2 = str(int(row["year"]))[2:]
                doy = f"{int(row['doy']):03d}"
                date_str = yy2 + doy
                srad = row["srad"] if not math.isnan(row["srad"]) else -99.0
                tmax = row["tmax"] if not math.isnan(row["tmax"]) else -99.0
                tmin = row["tmin"] if not math.isnan(row["tmin"]) else -99.0
                rain = row["rain"] if not math.isnan(row["rain"]) else 0.0

                fw.write(
                    f"{date_str:>5s} {srad:5.1f} {tmax:5.1f} {tmin:5.1f} "
                    f"{rain:5.1f} {-99.0:5.1f} {-99.0:5.1f} {-99.0:5.1f} "
                    f"{-99.0:5.1f} {-99.0:5.1f}\n"
                )

    logger.info(
        f"Wrote WTH files for {station}: "
        f"{df['year'].min()}-{df['year'].max()} "
        f"({df['year'].nunique()} years) → {dssat_path}"
    )


def write_WTD_from_df(df: pd.DataFrame,
                      dssat_path: str,
                      station: str,
                      lat: float,
                      lon: float,
                      elev: float = 0.0):
    """
    Write a single multi-year DSSAT .WTD file (used by read_WTD / write_SNX.py).

    FORMAT MATCHES existing SIMAGRI WTD files (AWAS.WTD, MELK.WTD, etc.):
    - 365 rows for non-leap years (DOY 1-365)
    - 366 rows for leap years (DOY 1-366, Feb 29 = DOY 60 IS included)

    The historical.py read_WTD() function internally removes exactly one row per
    leap year (it removes DOY 29 of each leap year) and then reshapes to
    (obs_yrs, 365).  Since that is what the existing files contain, we write
    all rows without any DOY manipulation so the file format is identical.

    Header format matches existing files:
        @  DATE  SRAD  TMAX  TMIN  RAIN
    """
    dssat_path = pathlib.Path(dssat_path)
    fname = dssat_path / f"{station.upper()[:4]}.WTD"

    with open(fname, "w") as fw:
        fw.write("@  DATE  SRAD  TMAX  TMIN  RAIN\n")
        for _, row in df.iterrows():
            yr  = int(row["year"])
            doy = int(row["doy"])
            yr_doy = yr * 1000 + doy
            srad = row["srad"] if not math.isnan(row["srad"]) else -99.0
            tmax = row["tmax"] if not math.isnan(row["tmax"]) else -99.0
            tmin = row["tmin"] if not math.isnan(row["tmin"]) else -99.0
            rain = row["rain"] if not math.isnan(row["rain"]) else 0.0
            fw.write(f"{yr_doy:7d} {srad:5.1f} {tmax:5.1f} {tmin:5.1f} {rain:5.1f} \n")

    logger.info(f"Wrote WTD file: {fname}")


# ---------------------------------------------------------------------------
# High-level entry point
# ---------------------------------------------------------------------------

def extract_and_write_WTH(ncdf_dir: str,
                           dssat_path: str,
                           lat: float,
                           lon: float,
                           station: str,
                           start_year: int = 1981,
                           end_year: int = 2018,
                           elev: float = None,
                           var_map: dict = None,
                           product: str = "agera5") -> int:
    """
    Complete pipeline: extract netCDF → write DSSAT .WTH + .WTD files.

    Parameters
    ----------
    ncdf_dir   : directory containing source netCDF files
    dssat_path : target directory for DSSAT weather files
    lat, lon   : location coordinates
    station    : 4-char DSSAT station code
    start_year, end_year : year range to process
    elev       : elevation in metres (None = fetch from open-elevation API)
    var_map    : dict for variable name override (None = auto-detect)
    product    : "agera5" | "generic"

    Returns
    -------
    int : number of years successfully written
    """
    if elev is None:
        elev = get_elevation(lat, lon)
        logger.info(f"Elevation at ({lat}, {lon}) = {elev} m")

    logger.info(
        f"Extracting weather for {station} ({lat:.4f}N, {lon:.4f}E) "
        f"{start_year}-{end_year} from {ncdf_dir}"
    )

    df = extract_point_series(
        ncdf_dir=ncdf_dir,
        lat=lat,
        lon=lon,
        start_year=start_year,
        end_year=end_year,
        var_map=var_map,
        product=product,
    )

    # Write annual .WTH files
    write_WTH_from_df(df, dssat_path, station, lat, lon, elev)

    # Write combined .WTD file for write_SNX.py
    write_WTD_from_df(df, dssat_path, station, lat, lon, elev)

    return df["year"].nunique()
