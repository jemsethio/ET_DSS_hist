AgERA5 / CHIRPS netCDF files for Ethiopia historical weather extraction
=======================================================================

Place daily netCDF files here for dynamic weather generation.

Supported formats
-----------------
AgERA5 (recommended):
  Variables: Tmax_2m, Tmin_2m, Precipitation_Flux, Solar_Radiation_Flux
  One file per year per variable (or multi-variable files):
    e.g.  AgERA5_Tmax_2m_1981.nc
          AgERA5_Tmin_2m_1981.nc
          AgERA5_Precipitation_1981.nc
          AgERA5_Solar_1981.nc

CHIRPS (precipitation only):
  Variable: precip
    e.g.  chirps-v2.0.1981.days_p05.nc

Source
------
  AgERA5: https://cds.climate.copernicus.eu/cdsapp#!/dataset/sis-agrometeorological-indicators
  CHIRPS: https://www.chc.ucsb.edu/data/chirps

Coverage required: Ethiopia, years 1981-2018

When no netCDF files are found here, the system falls back to
pre-existing .WTH files in DSSAT/dssat-base-files/.
