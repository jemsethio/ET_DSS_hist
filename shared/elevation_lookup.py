"""
elevation_lookup.py
===================
Fast local elevation lookup from a pre-downloaded DEM GeoTIFF
(AWS Terrain Tiles, zoom-7, ~600 m/px for Ethiopia).

The DEM was downloaded once using the elevatr Python package:
    from elevatr import get_elev_raster
    raster = get_elev_raster((33.0, 3.4, 48.0, 14.9), zoom=7, crs='EPSG:4326')
    raster.to_tif('data/elevation/ethiopia_dem_z7.tif')

Usage
-----
    from shared.elevation_lookup import get_elevation
    elev_m = get_elevation(lat=8.4, lon=39.3)   # returns float (metres)
"""

import pathlib
import logging
import math

logger = logging.getLogger(__name__)

_HERE    = pathlib.Path(__file__).parent.parent.resolve()
_DEM_TIF = _HERE / "data" / "elevation" / "ethiopia_dem_z7.tif"

# ── In-memory rasterio dataset (lazy, loaded once) ───────────────────────────
_raster_dataset = None
_raster_data    = None   # numpy array shape (height, width)
_raster_transform = None
_raster_crs       = None
_raster_nodata    = None


def _load_raster():
    """Load the DEM GeoTIFF into memory (called once)."""
    global _raster_dataset, _raster_data, _raster_transform, _raster_crs, _raster_nodata
    if _raster_data is not None:
        return True
    if not _DEM_TIF.exists():
        logger.warning(
            f"DEM GeoTIFF not found at {_DEM_TIF}. "
            "Elevation will fall back to open-elevation API."
        )
        return False
    try:
        import rasterio
        ds = rasterio.open(str(_DEM_TIF))
        _raster_data      = ds.read(1)          # int16 array
        _raster_transform = ds.transform
        _raster_crs       = ds.crs
        _raster_nodata    = ds.nodata
        ds.close()
        logger.info(
            f"Loaded DEM: {_DEM_TIF.name}  "
            f"shape={_raster_data.shape}  "
            f"res=({_raster_transform.a:.5f}°)"
        )
        return True
    except Exception as e:
        logger.error(f"Failed to load DEM: {e}")
        return False


def _rowcol(lon: float, lat: float):
    """Convert (lon, lat) to (row, col) pixel indices using affine transform."""
    if _raster_transform is None:
        return None, None
    # Affine transform: x = transform.c + col * transform.a
    #                   y = transform.f + row * transform.e  (e is negative)
    col = (lon - _raster_transform.c) / _raster_transform.a
    row = (lat - _raster_transform.f) / _raster_transform.e
    return int(row), int(col)


def get_elevation(lat: float, lon: float) -> float:
    """
    Return elevation in metres for the given (lat, lon).

    Lookup order:
    1. Local DEM GeoTIFF (fast, offline)
    2. open-elevation.com API (slow, online, fallback)
    3. Returns 0.0 if both fail

    Parameters
    ----------
    lat, lon : float   WGS84 decimal degrees

    Returns
    -------
    float   elevation in metres (rounded to nearest metre)
    """
    # ── 1. Local DEM ─────────────────────────────────────────────────────────
    if _load_raster():
        try:
            h, w = _raster_data.shape
            row, col = _rowcol(lon, lat)
            if 0 <= row < h and 0 <= col < w:
                val = float(_raster_data[row, col])
                # Handle nodata and negative ocean values
                if _raster_nodata is not None and math.isclose(val, _raster_nodata):
                    val = 0.0
                elev = max(0.0, round(val, 0))
                logger.debug(f"DEM elevation ({lat:.4f}, {lon:.4f}) = {elev} m")
                return elev
            else:
                logger.warning(
                    f"Coordinates ({lat}, {lon}) outside DEM bounds; "
                    f"pixel ({row},{col}) not in ({h},{w})"
                )
        except Exception as e:
            logger.error(f"DEM lookup error: {e}")

    # ── 2. Open-elevation API fallback ───────────────────────────────────────
    logger.info("Falling back to open-elevation API...")
    try:
        import requests
        url = "https://api.open-elevation.com/api/v1/lookup"
        resp = requests.post(
            url,
            json={"locations": [{"latitude": lat, "longitude": lon}]},
            timeout=10
        )
        resp.raise_for_status()
        elev = resp.json()["results"][0]["elevation"]
        return float(elev)
    except Exception as e:
        logger.error(f"open-elevation API failed: {e}")

    # ── 3. Hard fallback ─────────────────────────────────────────────────────
    logger.warning(f"Elevation lookup failed for ({lat}, {lon}); returning 0.0")
    return 0.0


def get_elevation_batch(coords: list) -> list:
    """
    Return elevations for a list of (lat, lon) tuples.
    Uses the local DEM for all points that fall within bounds.

    Parameters
    ----------
    coords : list of (lat, lon)

    Returns
    -------
    list of float  (same order as input)
    """
    return [get_elevation(lat, lon) for lat, lon in coords]


# Pre-load on import for zero first-call latency
_load_raster()
