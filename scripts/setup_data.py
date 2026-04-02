#!/usr/bin/env python3
"""
scripts/setup_data.py
=====================
One-shot data setup script.  Downloads and pre-processes all static data
files required by the SIMAGRI dynamic location feature.

Files created
-------------
data/fews_shp/ETH_ADM{0-3}.geojson       raw geoBoundaries GeoJSONs
data/fews_shp/ETH_ADM{0-3}_proc.gpkg     processed GeoPackages with parent cols
data/elevation/ethiopia_dem_z7.tif        AWS Terrain Tiles DEM (~11 MB)
data/yield_hist/hvstat_africa_v1.0.csv   HARVEST Africa yield CSV (~22 MB)
data/yield_hist/ET_yield_hist.parquet    Ethiopia-only filtered yield data

Usage
-----
    cd /home/user/webapp
    python3 scripts/setup_data.py [--skip-elevation] [--skip-yield]

Requirements
------------
    pip install geopandas elevatr rasterio rioxarray pyarrow requests
"""
import argparse
import logging
import pathlib
import sys
import os

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

_ROOT = pathlib.Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(_ROOT))


def setup_admin_boundaries(country: str = "ethiopia"):
    """Download geoBoundaries GeoJSONs and build processed GeoPackages."""
    import numpy as np
    import geopandas as gpd
    import pandas as pd
    import requests

    SHP_DIR = _ROOT / "data" / "fews_shp"
    SHP_DIR.mkdir(parents=True, exist_ok=True)

    COUNTRY_MAP = {"ethiopia": "ETH", "senegal": "SEN", "colombia": "COL"}
    iso3 = COUNTRY_MAP.get(country.lower(), "ETH")

    BASE = "https://www.geoboundaries.org/api/current/gbOpen"
    LEVEL_TAGS = ["ADM0", "ADM1", "ADM2", "ADM3"]

    logger.info(f"Downloading geoBoundaries for {iso3}...")
    gdfs = {}
    for lvl, tag in enumerate(LEVEL_TAGS):
        raw_path = SHP_DIR / f"{iso3}_{tag}.geojson"
        if raw_path.exists():
            logger.info(f"  {tag}: using cached {raw_path.name}")
        else:
            api_url = f"{BASE}/{iso3}/{tag}/"
            resp = requests.get(api_url, timeout=30)
            resp.raise_for_status()
            gj_url = resp.json().get("gjDownloadURL", "")
            r2 = requests.get(gj_url, timeout=120)
            r2.raise_for_status()
            raw_path.write_bytes(r2.content)
            logger.info(f"  {tag}: downloaded {raw_path.stat().st_size//1024} KB")

        gdf = gpd.read_file(str(raw_path))
        gdf = gdf[["shapeName", "shapeID", "geometry"]].rename(
            columns={"shapeName": f"adm{lvl}_name", "shapeID": f"adm{lvl}_id"}
        )
        gdfs[lvl] = gdf
        logger.info(f"    {tag}: {len(gdf)} features")

    def add_parent(child_gdf, parent_gdf, child_col, parent_col, parent_id_col):
        child_pts = child_gdf.copy()
        try:
            child_pts["geometry"] = (
                child_gdf.to_crs("EPSG:32637").geometry.centroid.to_crs("EPSG:4326")
            )
        except Exception:
            child_pts["geometry"] = child_gdf.geometry.centroid
        joined = gpd.sjoin(
            child_pts[[child_col, "geometry"]],
            parent_gdf[[parent_col, parent_id_col, "geometry"]],
            how="left", predicate="within"
        )
        missing = joined[parent_col].isna()
        if missing.any():
            for idx in joined[missing].index:
                pt = child_pts.loc[idx, "geometry"]
                dists = parent_gdf.geometry.distance(pt)
                nearest = parent_gdf.iloc[dists.argmin()]
                joined.loc[idx, parent_col] = nearest[parent_col]
                joined.loc[idx, parent_id_col] = nearest[parent_id_col]
        return joined[[parent_col, parent_id_col]]

    def add_centroids(gdf):
        try:
            proj = gdf.to_crs("EPSG:32637")
            c = proj.geometry.centroid.to_crs("EPSG:4326")
        except Exception:
            c = gdf.geometry.centroid
        g = gdf.copy()
        g["centroid_lat"] = np.round(c.y.values, 4)
        g["centroid_lon"] = np.round(c.x.values, 4)
        return g

    logger.info("Building parent-child hierarchy...")
    adm0 = add_centroids(gdfs[0])
    adm1 = pd.concat([gdfs[1].reset_index(drop=True),
                      add_parent(gdfs[1], gdfs[0], "adm1_name", "adm0_name", "adm0_id").reset_index(drop=True)], axis=1)
    adm1 = add_centroids(gpd.GeoDataFrame(adm1, crs="EPSG:4326"))

    adm2 = pd.concat([gdfs[2].reset_index(drop=True),
                      add_parent(gdfs[2], adm1, "adm2_name", "adm1_name", "adm1_id").reset_index(drop=True)], axis=1)
    adm2 = add_centroids(gpd.GeoDataFrame(adm2, crs="EPSG:4326"))

    adm3 = pd.concat([gdfs[3].reset_index(drop=True),
                      add_parent(gdfs[3], adm2, "adm3_name", "adm2_name", "adm2_id").reset_index(drop=True)], axis=1)
    adm3 = add_centroids(gpd.GeoDataFrame(adm3, crs="EPSG:4326"))

    # Add adm1_name to adm3
    lkup = adm2[["adm2_name", "adm1_name"]].drop_duplicates("adm2_name").set_index("adm2_name")["adm1_name"]
    adm3["adm1_name"] = adm3["adm2_name"].map(lkup)

    # Fix known naming issues
    for gdf in [adm2, adm3]:
        if "adm2_name" in gdf.columns:
            gdf["adm2_name"] = gdf["adm2_name"].str.strip().replace("Region 14", "Addis Ababa")
        for col in gdf.columns:
            if "name" in col.lower():
                gdf[col] = gdf[col].str.strip() if gdf[col].dtype == object else gdf[col]

    # Save GeoPackages
    LAYER_FILES = {0: f"{iso3}_ADM0_proc.gpkg", 1: f"{iso3}_ADM1_proc.gpkg",
                   2: f"{iso3}_ADM2_proc.gpkg", 3: f"{iso3}_ADM3_proc.gpkg"}
    for lvl, gdf in [(0, adm0), (1, adm1), (2, adm2), (3, adm3)]:
        out = SHP_DIR / LAYER_FILES[lvl]
        gdf.to_file(str(out), driver="GPKG", layer=f"adm{lvl}")
        logger.info(f"Saved {out.name} ({out.stat().st_size // 1024} KB)")

    logger.info("Admin boundary setup complete.")


def setup_elevation(country: str = "ethiopia"):
    """Download elevation DEM via elevatr."""
    ELEV_DIR = _ROOT / "data" / "elevation"
    ELEV_DIR.mkdir(parents=True, exist_ok=True)

    BBOX_MAP = {
        "ethiopia": (33.0, 3.4, 48.0, 14.9),
        "senegal":  (-17.5, 12.3, -11.4, 15.0),
        "colombia": (-79.0, -4.2, -66.9, 12.5),
    }
    ISO_MAP = {"ethiopia": "ETH", "senegal": "SEN", "colombia": "COL"}
    iso3 = ISO_MAP.get(country.lower(), "ETH")
    bbox = BBOX_MAP.get(country.lower())
    if bbox is None:
        logger.error(f"No bounding box defined for {country}")
        return

    out_tif = ELEV_DIR / f"{country.lower()}_dem_z7.tif"
    if out_tif.exists():
        logger.info(f"DEM already exists: {out_tif.name}")
        return

    try:
        import elevatr
        logger.info(f"Downloading elevation for {country} bbox={bbox} zoom=7...")
        raster = elevatr.get_elev_raster(
            locations=bbox, zoom=7, crs="EPSG:4326",
            clip="bbox", verbose=True
        )
        raster.to_tif(str(out_tif))
        logger.info(f"Saved DEM: {out_tif.name} ({out_tif.stat().st_size // 1024 // 1024} MB)")
    except ImportError:
        logger.error("elevatr not installed. Run: pip install elevatr")
    except Exception as e:
        logger.error(f"Elevation download failed: {e}")


def setup_yield_data():
    """Download and filter hvstat Africa yield CSV."""
    YIELD_DIR = _ROOT / "data" / "yield_hist"
    YIELD_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = YIELD_DIR / "hvstat_africa_v1.0.csv"

    # Note: the Dryad URL has a time-limited signature; user may need to refresh it
    DRYAD_URL = (
        "https://datadryad.org/stash/downloads/file_stream/2094009"
    )
    ALT_URL = (
        "https://dryad-assetstore-merritt-west.s3.us-west-2.amazonaws.com/"
        "v3/355034/data/hvstat_africa_data_v1.0.csv"
    )

    if not csv_path.exists():
        logger.info("Downloading hvstat Africa yield CSV...")
        import requests
        for url in [ALT_URL, DRYAD_URL]:
            try:
                r = requests.get(url, timeout=180, stream=True)
                r.raise_for_status()
                with open(csv_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=65536):
                        f.write(chunk)
                logger.info(f"Downloaded {csv_path.stat().st_size // 1024 // 1024} MB")
                break
            except Exception as e:
                logger.warning(f"Failed URL {url}: {e}")
        else:
            logger.error("All yield download URLs failed. Place the CSV manually.")
            return
    else:
        logger.info(f"Yield CSV already exists: {csv_path.name}")

    # Filter Ethiopia
    parq = YIELD_DIR / "ET_yield_hist.parquet"
    if not parq.exists():
        logger.info("Filtering Ethiopia rows and saving Parquet...")
        try:
            sys.path.insert(0, str(_ROOT))
            from shared.yield_data import _prepare_ethiopia_parquet
            _prepare_ethiopia_parquet()
            logger.info(f"Saved {parq.name}")
        except Exception as e:
            logger.error(f"Parquet preparation failed: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SIMAGRI data setup")
    parser.add_argument("--country",   default="ethiopia",  help="Country name")
    parser.add_argument("--skip-shp",  action="store_true", help="Skip shapefile download")
    parser.add_argument("--skip-elev", action="store_true", help="Skip elevation DEM download")
    parser.add_argument("--skip-yield",action="store_true", help="Skip yield CSV download")
    args = parser.parse_args()

    if not args.skip_shp:
        logger.info(f"\n{'='*50}\nSetup: Admin boundaries for {args.country}\n{'='*50}")
        setup_admin_boundaries(args.country)

    if not args.skip_elev:
        logger.info(f"\n{'='*50}\nSetup: Elevation DEM for {args.country}\n{'='*50}")
        setup_elevation(args.country)

    if not args.skip_yield:
        logger.info(f"\n{'='*50}\nSetup: Historical yield data\n{'='*50}")
        setup_yield_data()

    logger.info("\nData setup complete.")
