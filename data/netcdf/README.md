# netCDF Weather Data Directory

This directory stores historical daily weather netCDF files used to generate
DSSAT `.WTH` / `.WTD` files on-the-fly for any user-selected location.

## Recommended Data Source: AgERA5

AgERA5 provides daily agro-meteorological indicators at 0.1° resolution for
1979–present, derived from ERA5.

**Download:** https://cds.climate.copernicus.eu/datasets/sis-agrometeorological-indicators

### Required Variables

| Variable                 | AgERA5 variable name           | DSSAT unit     |
|--------------------------|-------------------------------|----------------|
| Max temperature (2 m)    | `2m_temperature-24_hour_maximum` | °C           |
| Min temperature (2 m)    | `2m_temperature-24_hour_minimum` | °C           |
| Precipitation            | `precipitation_flux`           | mm/day         |
| Solar radiation          | `solar_radiation_flux`         | MJ/m²/day      |

### Suggested File Organisation

```
data/netcdf/
├── ethiopia/
│   ├── AgERA5_Tmax_1981.nc
│   ├── AgERA5_Tmin_1981.nc
│   ├── AgERA5_Precip_1981.nc
│   ├── AgERA5_SRad_1981.nc
│   ├── AgERA5_Tmax_1982.nc
│   ...
│   └── AgERA5_SRad_2018.nc
```

Or multi-variable files per year:
```
data/netcdf/
├── ethiopia/
│   ├── AgERA5_ET_1981.nc     ← all variables for Ethiopia, 1981
│   ├── AgERA5_ET_1982.nc
│   ...
```

## Alternative: CHIRPS (precipitation only)

CHIRPS v2.0 provides daily precipitation at 0.05° resolution from 1981.
**Download:** https://www.chc.ucsb.edu/data/chirps

## Environment Variable

Set the path at runtime:
```bash
export SIMAGRI_NCDF_DIR=/path/to/data/netcdf/ethiopia
```

The default path (used if the env var is not set) is:
```
<project_root>/data/netcdf
```

## Variable Auto-Detection

`shared/weather_extractor.py` auto-detects variable names matching common
conventions (AgERA5, ERA5, CMIP6). If your files use non-standard names, pass
a `var_map` dict:
```python
var_map = {
    "tmax": "tasmax",    # your variable name for daily max temperature
    "tmin": "tasmin",
    "rain": "pr",
    "srad": "rsds",
}
```
