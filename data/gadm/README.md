# GADM Administrative Boundary Files

This directory stores GADM v4.1 GeoJSON files used by the spatial location selector.

## File Naming Convention

```
gadm41_<ISO3>_<level>.geojson
```

**Examples:**
- `gadm41_ETH_1.geojson`  — Ethiopia Admin-1 (Regions)
- `gadm41_ETH_2.geojson`  — Ethiopia Admin-2 (Zones)
- `gadm41_ETH_3.geojson`  — Ethiopia Admin-3 (Woredas)
- `gadm41_SEN_1.geojson`  — Senegal Admin-1
- `gadm41_COL_1.geojson`  — Colombia Admin-1

## Automatic Download

Files are downloaded automatically from:
```
https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_{ISO3}_{level}.json
```

The first time a country/level is requested by the app, the file is downloaded
and cached here. Subsequent requests use the cached file.

## Manual Download

If the server cannot reach the internet, download files manually:
1. Visit https://gadm.org/download_country.html
2. Select country and download GeoJSON format
3. Rename to match the convention above and place in this directory

## Supported Countries

| Country   | ISO3 | Levels Used |
|-----------|------|-------------|
| Ethiopia  | ETH  | 1, 2, 3     |
| Senegal   | SEN  | 1, 2, 3     |
| Colombia  | COL  | 1, 2, 3     |

## License

GADM data is freely available for academic and non-commercial use.
See https://gadm.org/license.html for details.
