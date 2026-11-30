import numpy as np
import xarray as xr
import netCDF4 as nc

with xr.open_dataset("GC_Output/Population_2015_c48.nc") as data:
    print(data.info())

    print(data['pop_per_m2'][0].values)