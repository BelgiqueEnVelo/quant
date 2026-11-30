import numpy as np
import pandas as pd
import xarray as xr
import scipy
import netCDF4 as nc
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import pycontrails
from plot_sfc_cs import plot_sfc_cs

with np.load("GC_Output/.npz") as data:
    f, ax, im_vec, cb = plot_sfc_cs(xr.open_dataset('GC_Output/c48_grid.nc4'), data['mean_sfc_O3'])
    f.savefig('test_plot.png',dpi=300,bbox_inches='tight')