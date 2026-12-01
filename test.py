import numpy as np
import xarray as xr
import netCDF4 as nc

with xr.open_dataset("GC_Output/Population_2015_c48.nc") as data:
    print(np.sum(data["pop"][0]))