"""
soil_builder.py
===============
Fetch soil property profiles for a given (lat, lon) from the ISRIC
SoilGrids v2.0 REST API, convert to DSSAT-compatible units using the
Saxton & Rawls (2006) pedotransfer functions, and write a DSSAT .SOL entry.

Pedotransfer Functions
----------------------
Saxton, K.E. and Rawls, W.J. (2006) Soil Water Characteristic Estimates
by Texture and Organic Matter for Hydrologic Solutions. SSSA J. 70:1569-1578.

SoilGrids API
-------------
Endpoint: https://rest.isric.org/soilgrids/v2.0/properties/query
Docs:     https://www.isric.org/explore/soilgrids

Usage
-----
    from shared.soil_builder import build_dssat_soil, append_to_sol_file

    sol_entry = build_dssat_soil(lat=8.4, lon=39.3, soil_id="DYNA000001")
    if sol_entry:
        append_to_sol_file(sol_entry, sol_file_path="DSSAT/dssat-base-files/ET_dynamic.SOL")
"""

import math
import logging
import pathlib
import time
import hashlib
import json

import requests
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# SoilGrids API configuration
# ---------------------------------------------------------------------------

SOILGRIDS_URL = "https://rest.isric.org/soilgrids/v2.0/properties/query"

# Properties to fetch
SG_PROPERTIES = ["bdod", "clay", "sand", "silt", "soc", "phh2o", "cfvo", "nitrogen", "ocd"]

# Standard ISRIC depth intervals (top_cm, bottom_cm)
SG_DEPTHS = [
    ("0-5cm",    0,   5),
    ("5-15cm",   5,  15),
    ("15-30cm", 15,  30),
    ("30-60cm", 30,  60),
    ("60-100cm",60, 100),
    ("100-200cm",100,200),
]

# SoilGrids conversion factors to SI units
# bdod: cg/cm³  → g/cm³  (÷100)
# clay: g/kg    → %       (÷10)
# sand: g/kg    → %       (÷10)
# silt: g/kg    → %       (÷10)
# soc:  dg/kg   → %       (÷100)
# phh2o: pH×10  → pH      (÷10)
# cfvo: cm³/dm³ → %       (÷10)
# nitrogen: cg/kg → g/kg  (÷100)

SG_CONVERSIONS = {
    "bdod":     1.0 / 100.0,
    "clay":     1.0 / 10.0,
    "sand":     1.0 / 10.0,
    "silt":     1.0 / 10.0,
    "soc":      1.0 / 100.0,
    "phh2o":    1.0 / 10.0,
    "cfvo":     1.0 / 10.0,
    "nitrogen": 1.0 / 100.0,
    "ocd":      1.0 / 10.0,
}

# Fallback values when API is unavailable
FALLBACK_PROFILE = {
    "bdod":  [1.30, 1.35, 1.40, 1.45, 1.50, 1.55],
    "clay":  [35.0, 37.0, 40.0, 42.0, 42.0, 40.0],
    "sand":  [30.0, 28.0, 25.0, 23.0, 22.0, 22.0],
    "silt":  [35.0, 35.0, 35.0, 35.0, 36.0, 38.0],
    "soc":   [ 1.5,  0.8,  0.5,  0.3,  0.2,  0.1],
    "phh2o": [ 6.5,  6.6,  6.7,  6.8,  6.9,  7.0],
    "cfvo":  [ 5.0,  5.0,  5.0,  5.0,  5.0,  5.0],
}


# ---------------------------------------------------------------------------
# SoilGrids fetcher
# ---------------------------------------------------------------------------

def fetch_soilgrids(lat: float, lon: float, max_retries: int = 3) -> dict:
    """
    Fetch SoilGrids v2.0 properties at (lat, lon).

    Returns a dict keyed by property name, each value is a list of 6 depth-mean
    values in converted SI units.
    Falls back to FALLBACK_PROFILE if the API is unreachable after retries.
    """
    params = {
        "lon": lon,
        "lat": lat,
        "property": SG_PROPERTIES,
        "depth": [d[0] for d in SG_DEPTHS],
        "value": ["mean"],
    }

    for attempt in range(1, max_retries + 1):
        try:
            r = requests.get(SOILGRIDS_URL, params=params, timeout=30)
            if r.status_code == 200:
                data = r.json()
                return _parse_soilgrids_response(data)
            elif r.status_code == 503:
                logger.warning(
                    f"SoilGrids API returned 503 (attempt {attempt}/{max_retries}). "
                    f"Retrying in {attempt * 5}s ..."
                )
                time.sleep(attempt * 5)
            else:
                logger.error(f"SoilGrids API error {r.status_code}: {r.text[:200]}")
                break
        except requests.exceptions.ConnectionError as e:
            logger.warning(f"SoilGrids connection failed (attempt {attempt}): {e}")
            time.sleep(attempt * 5)
        except Exception as e:
            logger.error(f"Unexpected SoilGrids error: {e}")
            break

    logger.warning(
        "SoilGrids API unavailable — using built-in fallback soil profile. "
        "For production use, ensure rest.isric.org is reachable."
    )
    return {k: v.copy() for k, v in FALLBACK_PROFILE.items()}


def _parse_soilgrids_response(data: dict) -> dict:
    """Parse the raw SoilGrids API response into a clean dict."""
    result = {}
    for layer in data.get("properties", {}).get("layers", []):
        prop = layer["name"]
        conv = SG_CONVERSIONS.get(prop, 1.0)
        depth_vals = []
        for depth_info in layer["depths"]:
            val = depth_info["values"].get("mean")
            if val is None or val < 0:
                val = None
            else:
                val = round(float(val) * conv, 4)
            depth_vals.append(val)
        result[prop] = depth_vals
    return result


# ---------------------------------------------------------------------------
# Pedotransfer Functions  —  Saxton & Rawls (2006)
# ---------------------------------------------------------------------------

def saxton_rawls(sand_pct: float, clay_pct: float, om_pct: float) -> tuple:
    """
    Estimate volumetric water content at wilting point (θ_wp / LL),
    field capacity (θ_fc / DUL), and saturation (θ_sat / SAT) using
    Saxton & Rawls (2006) equations.

    Parameters
    ----------
    sand_pct : sand content [%]
    clay_pct : clay content [%]
    om_pct   : organic matter content [%] (≈ SOC × 1.724)

    Returns
    -------
    (wp, fc, sat) all as volumetric fractions (0–1)
    """
    S = sand_pct / 100.0
    C = clay_pct / 100.0
    OM = om_pct

    # Eq. 1: θ_1500t (approx wp)
    t1500t = (-0.024 * S) + (0.487 * C) + (0.006 * OM) + \
             (0.005 * S * OM) - (0.013 * C * OM) + \
             (0.068 * S * C) + 0.031
    t1500 = t1500t + (0.14 * t1500t - 0.02)
    wp = max(0.01, round(t1500, 3))

    # Eq. 2: θ_33t (approx fc)
    t33t = (-0.251 * S) + (0.195 * C) + (0.011 * OM) + \
           (0.006 * S * OM) - (0.027 * C * OM) + \
           (0.452 * S * C) + 0.299
    t33 = t33t + (1.283 * t33t ** 2 - 0.374 * t33t - 0.015)
    fc = max(wp + 0.01, round(t33, 3))

    # Eq. 3: Saturation
    # Density factor
    p_normal = 1 - (0.278 * S + 0.034 * C + 0.022 * OM -
                    0.018 * S * OM - 0.027 * C * OM -
                    0.584 * S * C + 0.078)
    sat = max(fc + 0.01, round(p_normal, 3))
    sat = min(sat, 0.60)   # physical upper bound

    return wp, fc, sat


# ---------------------------------------------------------------------------
# DSSAT .SOL entry builder
# ---------------------------------------------------------------------------

def build_dssat_soil(lat: float, lon: float,
                     soil_id: str = None,
                     soil_name: str = None,
                     country: str = "ET",
                     admin_name: str = "") -> dict:
    """
    Build a complete DSSAT soil profile dictionary from SoilGrids data.

    Parameters
    ----------
    lat, lon     : location coordinates
    soil_id      : 10-char DSSAT soil ID (generated from lat/lon if None)
    soil_name    : descriptive name (generated if None)
    country      : 2-char country prefix for soil ID
    admin_name   : admin unit name for description

    Returns
    -------
    dict with keys:
        id        : 10-char soil ID
        name      : descriptive name
        texture   : DSSAT texture class string
        lat, lon  : location
        layers    : list of dicts, one per depth layer
        srgf_base : surface layer info for general use
    Returns None on complete failure.
    """
    # Generate soil ID from lat/lon hash if not provided
    if soil_id is None:
        h = hashlib.md5(f"{lat:.4f}_{lon:.4f}".encode()).hexdigest()[:6].upper()
        soil_id = f"{country.upper()[:2]}DY{h}"[:10]   # 10 chars max

    if soil_name is None:
        soil_name = f"Dynamic soil {admin_name} ({lat:.2f},{lon:.2f})"

    # Fetch SoilGrids data
    sg = fetch_soilgrids(lat, lon)

    # Map depth intervals to DSSAT layer bottom depths [cm]
    depth_bottoms = [d[2] for d in SG_DEPTHS]

    layers = []
    for i, (_, top, bot) in enumerate(SG_DEPTHS):
        sand = sg.get("sand", FALLBACK_PROFILE["sand"])[i] or FALLBACK_PROFILE["sand"][i]
        clay = sg.get("clay", FALLBACK_PROFILE["clay"])[i] or FALLBACK_PROFILE["clay"][i]
        silt_val = sg.get("silt", FALLBACK_PROFILE["silt"])[i] or (100 - sand - clay)
        soc  = sg.get("soc",  FALLBACK_PROFILE["soc"])[i]  or FALLBACK_PROFILE["soc"][i]
        phh2o= sg.get("phh2o",FALLBACK_PROFILE["phh2o"])[i]or FALLBACK_PROFILE["phh2o"][i]
        cfvo = sg.get("cfvo", FALLBACK_PROFILE["cfvo"])[i] or FALLBACK_PROFILE["cfvo"][i]
        bdod = sg.get("bdod", FALLBACK_PROFILE["bdod"])[i] or FALLBACK_PROFILE["bdod"][i]

        # Constrain percentages
        total = sand + clay + silt_val
        if total > 0:
            sand  = sand  / total * 100
            clay  = clay  / total * 100
            silt_val = 100 - sand - clay

        # Organic matter = SOC × 1.724 (van Bemmelen factor)
        om_pct = soc * 1.724

        # Pedotransfer functions
        wp, fc, sat = saxton_rawls(sand, clay, om_pct)

        # DSSAT texture class (simplified)
        sltx = _texture_class(sand, clay, silt_val)

        # Ksat estimate (m/day) — simplified empirical
        ksat = round(math.exp(12.012 - 0.0755 * clay + (-3.895 + 0.03671 * sand -
                0.1103 * clay + 0.00087546 * clay ** 2) * sat), 2)
        ksat = max(0.1, min(ksat, 200.0))

        # Root growth factor (DSSAT SRGF: 1.0 at surface, decreasing with depth)
        srgf = round(max(0.0, 1.0 - 0.005 * bot), 2)

        layer = {
            "depth":  bot,        # SLLL boundary depth [cm]
            "sll":    wp,         # Lower limit of plant extractable water (vol frac)
            "dul":    fc,         # Drained upper limit (vol frac)
            "sat":    sat,        # Saturation (vol frac)
            "sbd":    bdod,       # Bulk density [g/cm³]
            "sloc":   soc,        # Organic carbon [%]
            "slcl":   round(clay, 1),   # Clay [%]
            "slsi":   round(silt_val,1),# Silt [%]
            "slsnd":  round(sand, 1),   # Sand [%]
            "slhw":   phh2o,      # Soil pH (water)
            "slcf":   cfvo,       # Coarse fragments [%]
            "sksat":  ksat,       # Sat. hydraulic conductivity [cm/h]
            "srgf":   srgf,       # Root growth factor
            "sltx":   sltx,       # Texture class string
        }
        layers.append(layer)

    if not layers:
        return None

    # Overall texture from surface layer
    surface_sltx = layers[0]["sltx"]

    return {
        "id":        soil_id,
        "name":      soil_name,
        "texture":   surface_sltx,
        "lat":       lat,
        "lon":       lon,
        "country":   country,
        "layers":    layers,
        "n_layers":  len(layers),
        "sldp":      layers[-1]["depth"],   # total profile depth [cm]
    }


# ---------------------------------------------------------------------------
# Texture classifier (USDA triangle)
# ---------------------------------------------------------------------------

def _texture_class(sand: float, clay: float, silt: float) -> str:
    """Return a DSSAT-style soil texture class abbreviation."""
    if clay >= 40:
        if silt >= 40:
            return "SIC"
        elif sand <= 45:
            return "C"
        else:
            return "SC"
    elif clay >= 27:
        if sand <= 20:
            if silt >= 60:
                return "SIC"
            return "SIC"
        elif sand <= 45:
            return "CL"
        else:
            return "SCL"
    elif clay >= 20:
        if sand >= 45:
            return "SCL"
        return "L"
    elif silt >= 80:
        return "SI"
    elif silt >= 50:
        if clay >= 15:
            return "SIL"
        return "SIL"
    elif sand >= 70:
        if clay >= 15:
            return "SL"
        return "S"
    elif sand >= 52:
        return "SL"
    else:
        return "L"


# ---------------------------------------------------------------------------
# DSSAT .SOL file writer
# ---------------------------------------------------------------------------

def format_sol_entry(profile: dict) -> str:
    """
    Format a soil profile dict into a DSSAT .SOL file block.

    DSSAT .SOL format reference:
    https://dssat.net/data/soil-input-file
    """
    if profile is None:
        return ""

    lines = []
    soil_id   = profile["id"][:10]
    soil_name = profile["name"][:50]
    sltx      = profile["texture"][:4]
    sldp      = profile["sldp"]
    n_layers  = profile["n_layers"]

    # Header line
    lines.append(
        f"*{soil_id:<10s}  ISRIC  {sltx:<4s}  {sldp:3d}  {soil_name}"
    )
    # @-header for layer variables
    lines.append(
        "@SITE        COUNTRY          LAT     LONG  SCS FAMILY"
    )
    lines.append(
        f" {profile.get('country','ET'):<12s} "
        f"{'Spatial-dynamic':<16s} "
        f"{profile['lat']:7.3f} {profile['lon']:7.3f}  "
        f"{'SoilGrids-derived':s}"
    )
    # Layer header
    lines.append(
        "@  SLPF  SFLV  SLTX  SLDP  SLMH  SLLL  SDUL  SSAT  SRGF  SSKS  SBDM  SLOC  SLCL  SLSI  SLSND SLPX  SLPT  SLPO  CACO3 SLAL  SLFE  SLMN  SLBS  SLPA  SLPB  SLKE  SLMG  SLNA  SLSU  SLEC  SLCA"
    )
    # SLPF = soil productivity factor (default 0.92)
    slpf = 0.92

    for lyr in profile["layers"]:
        depth = lyr["depth"]
        ll    = lyr["sll"]
        dul   = lyr["dul"]
        sat   = lyr["sat"]
        srgf  = lyr["srgf"]
        ssks  = lyr["sksat"]
        sbdm  = lyr["sbd"]
        sloc  = lyr["sloc"]
        slcl  = lyr["slcl"]
        slsi  = lyr["slsi"]
        slsnd = lyr["slsnd"]
        slhw  = lyr["slhw"]
        sltx_l= lyr["sltx"][:4]

        line = (
            f"  {slpf:4.2f}   -99 {sltx_l:<4s} {depth:4d}   -99 "
            f"{ll:5.3f} {dul:5.3f} {sat:5.3f} {srgf:5.3f} "
            f"{ssks:5.2f} {sbdm:5.2f} {sloc:5.2f} "
            f"{slcl:5.1f} {slsi:5.1f} {slsnd:5.1f} "
            f"  -99   -99   -99   -99 {slhw:5.1f}   -99   -99   -99   -99   -99   -99   -99   -99   -99   -99   -99"
        )
        lines.append(line)

    lines.append(" ")   # blank line to end the entry
    return "\n".join(lines)


def append_to_sol_file(profile: dict, sol_file_path: str) -> str:
    """
    Append a soil profile entry to a DSSAT .SOL file.
    If the soil_id already exists in the file, the existing entry is returned
    without re-writing (idempotent).

    Parameters
    ----------
    profile       : dict from build_dssat_soil()
    sol_file_path : path to target .SOL file

    Returns
    -------
    str : soil_id that was written (or found existing)
    """
    sol_path = pathlib.Path(sol_file_path)
    soil_id  = profile["id"]

    # Check if soil_id already in file
    if sol_path.exists():
        with open(sol_path, "r") as f:
            content = f.read()
        if f"*{soil_id}" in content:
            logger.info(f"Soil profile {soil_id} already exists in {sol_path}")
            return soil_id

    entry_str = format_sol_entry(profile)
    sol_path.parent.mkdir(parents=True, exist_ok=True)

    with open(sol_path, "a") as f:
        f.write("\n")
        f.write(entry_str)
        f.write("\n")

    logger.info(f"Appended soil profile {soil_id} to {sol_path}")
    return soil_id


# ---------------------------------------------------------------------------
# High-level entry point
# ---------------------------------------------------------------------------

def prepare_dssat_soil(lat: float,
                       lon: float,
                       dssat_path: str,
                       country: str = "ET",
                       admin_name: str = "",
                       sol_filename: str = "ET_dynamic.SOL") -> tuple:
    """
    Complete pipeline: fetch SoilGrids → build profile → write to .SOL file.

    Parameters
    ----------
    lat, lon     : location
    dssat_path   : DSSAT working directory (where .SOL file lives)
    country      : 2-char country prefix
    admin_name   : used in naming
    sol_filename : name of the .SOL file to append to

    Returns
    -------
    (soil_id, soil_profile_dict)
    """
    sol_path = pathlib.Path(dssat_path) / sol_filename

    profile = build_dssat_soil(
        lat=lat,
        lon=lon,
        country=country,
        admin_name=admin_name,
    )

    if profile is None:
        raise RuntimeError(f"Failed to build soil profile for ({lat}, {lon})")

    soil_id = append_to_sol_file(profile, str(sol_path))
    return soil_id, profile


# ---------------------------------------------------------------------------
# Utility: read existing .SOL to extract profile for DSSAT IC setup
# ---------------------------------------------------------------------------

def read_sol_profile(sol_file: str, soil_id: str) -> dict:
    """
    Parse an existing DSSAT .SOL file and extract the profile for *soil_id*.
    Returns a dict with keys: depth_layer, ll_layer, ul_layer, nlayer, sltx
    (compatible with the existing get_soil_IC() function in write_SNX.py).
    """
    depth_layer = []
    ll_layer    = []
    ul_layer    = []
    n_layer     = 0
    sltx        = "L"
    soil_depth  = 200
    in_block    = False
    count       = 0

    with open(sol_file, "r") as f:
        for line in f:
            if f"*{soil_id}" in line:
                # Try to parse soil depth from header
                try:
                    soil_depth = int(line[33:38].strip())
                except Exception:
                    pass
                try:
                    sltx = line[25:29].strip()
                except Exception:
                    pass
                in_block = True
                count = 0
                continue

            if in_block:
                count += 1
                if count < 4:
                    continue  # skip header lines inside block
                stripped = line.strip()
                if stripped.startswith("*") or stripped == "":
                    break   # next soil entry or end
                try:
                    parts = stripped.split()
                    # Layer format: SLPF SFLV SLTX SLDP ... SLLL SDUL SSAT ...
                    depth  = int(parts[3])
                    slll   = float(parts[5])
                    sdul   = float(parts[6])
                    depth_layer.append(depth)
                    ll_layer.append(slll)
                    ul_layer.append(sdul)
                    n_layer += 1
                    if depth >= soil_depth:
                        break
                except Exception:
                    continue

    return {
        "depth_layer": depth_layer,
        "ll_layer":    ll_layer,
        "ul_layer":    ul_layer,
        "n_layer":     n_layer,
        "sltx":        sltx,
        "soil_depth":  soil_depth,
    }
