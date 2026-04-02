"""
yield_data.py
=============
Provides historical crop yield data at Admin-2 (zone) level for Ethiopia
from the HARVEST (hvstat) Africa dataset v1.0.

Data source
-----------
  Rojas O., Vrieling A., Rembold F., Meroni M. (2021).
  Harvest statistics for sub-Saharan Africa (hvstat) v1.0.
  Dryad. https://doi.org/10.5061/dryad.0rxwdbry3

  Local file: data/yield_hist/hvstat_africa_v1.0.csv
  Filtered to Ethiopia and saved as: data/yield_hist/ET_yield_hist.parquet

Key public API
--------------
  load_yield_data(country)         -> pd.DataFrame (lru_cache)
  get_crop_options(country)        -> list[str]
  get_yield_for_admin2(country, admin2, crop) -> pd.DataFrame
  get_yield_summary(country, admin2, crop)    -> dict
  get_admin2_yield_table(country)  -> pd.DataFrame  (all zones, all crops)

Yield units
-----------
  yield column is in  tonnes/hectare  (t/ha)
  Multiply by 1000 to get kg/ha (DSSAT units).
"""

import pathlib
import functools
import logging
from typing import Optional

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

_HERE      = pathlib.Path(__file__).parent.parent.resolve()
_CSV_PATH  = _HERE / "data" / "yield_hist" / "hvstat_africa_v1.0.csv"
_PARQ_PATH = _HERE / "data" / "yield_hist" / "ET_yield_hist.parquet"

# Country-code map
COUNTRY_CODE = {
    "ethiopia": "ET",
    "senegal":  "SN",
    "colombia": "CO",
}

# Crop name normalisation (dataset names → short DSSAT codes)
CROP_CODE_MAP = {
    "Maize":     "MZ",
    "Wheat":     "WH",
    "Sorghum":   "SG",
    "Barley":    "BA",
    "Teff":      "TF",    # teff is Ethiopian staple
    "Field Peas":"FP",
    "Fava Bean": "FB",
    "Lentils":   "LE",
    "Chick Peas":"CP",
    "Potato":    "PT",
    "Sweet Potatoes": "SP",
    "Sesame Seed":    "SS",
    "Soybean":   "SB",
    "Linseed":   "LN",
    "Rice":      "RI",
    "Millet":    "ML",
}

# Default crop ordering (most important first)
PRIORITY_CROPS = ["Maize", "Wheat", "Sorghum", "Teff", "Barley",
                  "Field Peas", "Fava Bean", "Chick Peas", "Lentils"]


# ---------------------------------------------------------------------------
# Pre-processing: filter CSV → Parquet (run once)
# ---------------------------------------------------------------------------

def _prepare_ethiopia_parquet() -> None:
    """Read the full Africa CSV, filter Ethiopia, save as Parquet for fast loading."""
    if not _CSV_PATH.exists():
        logger.error(f"Source CSV not found: {_CSV_PATH}")
        return
    logger.info("Reading hvstat Africa CSV and filtering Ethiopia...")
    df = pd.read_csv(_CSV_PATH, low_memory=False)

    # Filter Ethiopia
    et = df[df["country_code"] == "ET"].copy()
    et = et.reset_index(drop=True)

    # Rename for clarity
    et = et.rename(columns={
        "admin_1":      "region",      # Admin1 = Region
        "admin_2":      "zone",        # Admin2 = Zone
        "product":      "crop",
        "planting_year":"plant_year",
        "harvest_year": "harv_year",
        "planting_month":"plant_month",
        "harvest_month":"harv_month",
        "season_name":  "season",
        "area":         "area_ha",
        "production":   "prod_t",
        "yield":        "yield_t_ha",  # tonnes/ha
    })

    # Keep useful columns
    keep = ["fnid","region","zone","crop","season","plant_year",
            "plant_month","harv_year","harv_month",
            "crop_production_system","qc_flag",
            "area_ha","prod_t","yield_t_ha"]
    et = et[[c for c in keep if c in et.columns]]

    # Convert yield to kg/ha (DSSAT-compatible)
    et["yield_kg_ha"] = np.round(et["yield_t_ha"] * 1000.0, 1)

    # Add crop code
    et["crop_code"] = et["crop"].map(CROP_CODE_MAP).fillna("XX")

    # Clean zone names
    et["zone"] = et["zone"].str.strip()
    et["region"] = et["region"].str.strip()

    # Sort
    et = et.sort_values(["zone","crop","plant_year"]).reset_index(drop=True)

    _PARQ_PATH.parent.mkdir(parents=True, exist_ok=True)
    et.to_parquet(str(_PARQ_PATH), index=False)
    logger.info(f"Saved {len(et)} Ethiopia rows → {_PARQ_PATH}")


# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=4)
def load_yield_data(country: str = "ethiopia") -> pd.DataFrame:
    """
    Load historical yield data for the given country.
    Returns a DataFrame with columns:
        region, zone, crop, crop_code, season, plant_year, harv_year,
        area_ha, prod_t, yield_t_ha, yield_kg_ha, qc_flag
    """
    country_key = country.lower()
    code = COUNTRY_CODE.get(country_key, "ET")

    if country_key == "ethiopia":
        # Use pre-processed Parquet
        if not _PARQ_PATH.exists():
            _prepare_ethiopia_parquet()
        if _PARQ_PATH.exists():
            df = pd.read_parquet(str(_PARQ_PATH))
            logger.info(f"Loaded {len(df)} yield records for {country}")
            return df

    # Generic fallback: filter from full CSV
    if not _CSV_PATH.exists():
        logger.error(f"Yield CSV not found: {_CSV_PATH}")
        return pd.DataFrame()

    df = pd.read_csv(_CSV_PATH, low_memory=False)
    df = df[df["country_code"] == code].copy()
    df = df.rename(columns={
        "admin_1": "region", "admin_2": "zone",
        "product": "crop", "planting_year": "plant_year",
        "harvest_year": "harv_year", "yield": "yield_t_ha"
    })
    df["yield_kg_ha"] = np.round(df["yield_t_ha"].fillna(0) * 1000.0, 1)
    df["crop_code"]   = df["crop"].map(CROP_CODE_MAP).fillna("XX")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Query functions
# ---------------------------------------------------------------------------

def get_crop_options(country: str = "ethiopia",
                     zone: Optional[str] = None) -> list:
    """
    Return list of crop names available, optionally filtered by zone.
    Priority crops come first.
    """
    try:
        df = load_yield_data(country)
        if zone:
            df = df[df["zone"].str.strip() == zone.strip()]
        available = df["crop"].dropna().unique().tolist()
        # Sort: priority crops first, then alphabetical
        ordered = [c for c in PRIORITY_CROPS if c in available]
        rest    = sorted([c for c in available if c not in ordered])
        return ordered + rest
    except Exception as e:
        logger.error(f"get_crop_options error: {e}")
        return []


def get_yield_for_zone(country: str,
                       zone: str,
                       crop: Optional[str] = None,
                       min_year: Optional[int] = None,
                       max_year: Optional[int] = None,
                       good_qc_only: bool = True) -> pd.DataFrame:
    """
    Return a time-series DataFrame of yield records for a zone.

    Parameters
    ----------
    country      : str   e.g. "ethiopia"
    zone         : str   Admin-2 zone name
    crop         : str   optional crop name filter
    min_year     : int   optional start year (plant_year)
    max_year     : int   optional end year   (plant_year)
    good_qc_only : bool  if True, keep only qc_flag == 0 records

    Returns
    -------
    pd.DataFrame with columns:
        region, zone, crop, plant_year, harv_year, area_ha,
        prod_t, yield_t_ha, yield_kg_ha, crop_code
    """
    try:
        df = load_yield_data(country)
        mask = df["zone"].str.strip().str.lower() == zone.strip().lower()
        df = df[mask].copy()
        if crop:
            df = df[df["crop"].str.strip().str.lower() == crop.strip().lower()]
        if min_year:
            df = df[df["plant_year"] >= min_year]
        if max_year:
            df = df[df["plant_year"] <= max_year]
        if good_qc_only and "qc_flag" in df.columns:
            df = df[df["qc_flag"] == 0]
        return df.sort_values("plant_year").reset_index(drop=True)
    except Exception as e:
        logger.error(f"get_yield_for_zone error: {e}")
        return pd.DataFrame()


def get_yield_summary(country: str,
                      zone: str,
                      crop: str,
                      good_qc_only: bool = True) -> dict:
    """
    Return summary statistics of yield for a zone/crop combination.

    Returns dict with keys:
        zone, crop, n_years, year_min, year_max,
        yield_mean_kg_ha, yield_median_kg_ha, yield_std_kg_ha,
        yield_min_kg_ha, yield_max_kg_ha
    """
    df = get_yield_for_zone(country, zone, crop,
                             good_qc_only=good_qc_only)
    df = df.dropna(subset=["yield_kg_ha"])
    df = df[df["yield_kg_ha"] > 0]

    if df.empty:
        return {"zone": zone, "crop": crop, "n_years": 0,
                "year_min": None, "year_max": None,
                "yield_mean_kg_ha": None, "yield_median_kg_ha": None,
                "yield_std_kg_ha": None, "yield_min_kg_ha": None,
                "yield_max_kg_ha": None}

    return {
        "zone":               zone,
        "crop":               crop,
        "n_years":            len(df),
        "year_min":           int(df["plant_year"].min()),
        "year_max":           int(df["plant_year"].max()),
        "yield_mean_kg_ha":   round(float(df["yield_kg_ha"].mean()),  1),
        "yield_median_kg_ha": round(float(df["yield_kg_ha"].median()), 1),
        "yield_std_kg_ha":    round(float(df["yield_kg_ha"].std()),   1),
        "yield_min_kg_ha":    round(float(df["yield_kg_ha"].min()),   1),
        "yield_max_kg_ha":    round(float(df["yield_kg_ha"].max()),   1),
    }


def get_zones_with_yield(country: str = "ethiopia",
                         crop: Optional[str] = None) -> list:
    """Return sorted list of zone names that have yield data."""
    try:
        df = load_yield_data(country)
        if crop:
            df = df[df["crop"].str.strip().str.lower() == crop.strip().lower()]
        zones = sorted(df["zone"].dropna().str.strip().unique().tolist())
        return zones
    except Exception as e:
        logger.error(f"get_zones_with_yield error: {e}")
        return []


def get_admin2_yield_table(country: str = "ethiopia") -> pd.DataFrame:
    """
    Return a summary table with mean yield per zone and crop combination.
    Useful for displaying observed yield benchmarks alongside DSSAT outputs.

    Returns
    -------
    pd.DataFrame with columns: region, zone, crop, crop_code,
                                n_years, yield_mean_kg_ha, year_min, year_max
    """
    try:
        df = load_yield_data(country)
        df = df.dropna(subset=["yield_kg_ha"])
        df = df[df["yield_kg_ha"] > 0]

        grp = df.groupby(["region","zone","crop","crop_code"]).agg(
            n_years        = ("plant_year", "count"),
            yield_mean_kg_ha = ("yield_kg_ha", "mean"),
            yield_std_kg_ha  = ("yield_kg_ha", "std"),
            year_min       = ("plant_year", "min"),
            year_max       = ("plant_year", "max"),
        ).reset_index()

        grp["yield_mean_kg_ha"] = grp["yield_mean_kg_ha"].round(1)
        grp["yield_std_kg_ha"]  = grp["yield_std_kg_ha"].round(1)
        return grp.sort_values(["zone","crop"]).reset_index(drop=True)
    except Exception as e:
        logger.error(f"get_admin2_yield_table error: {e}")
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# CLI helper
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)
    if "--prepare" in sys.argv:
        _prepare_ethiopia_parquet()
    else:
        # Quick test
        print("Loading data...")
        df = load_yield_data("ethiopia")
        print(f"Rows: {len(df)}")
        print(f"Zones: {df['zone'].nunique()}")
        print(f"Crops: {sorted(df['crop'].unique())}")
        print("\nMaize summary for Arsi:")
        print(get_yield_summary("ethiopia", "Arsi", "Maize"))
        print("\nYield table sample:")
        print(get_admin2_yield_table("ethiopia").head(10).to_string())
