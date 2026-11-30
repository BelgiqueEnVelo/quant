# Atmospheric response to aircraft emissions

# Housekeeping
import numpy as np
import pandas as pd
import xarray as xr
import scipy
import netCDF4 as nc
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import pycontrails


# Return vector of N latitude, longitude pairs of evenly-spaced waypoints
def calc_waypoints(start, end, N):
    # Equispace points
    points = np.linspace(start, end, N)

    return points


# Total ozone
def total_o3(file):
    # Load GC_Output file
    data = np.load(file)
    o3_grid = data['mean_global_O3.npy']

    # Sum (kg)
    total_o3 = np.sum(o3_grid,dtype=np.float64)

    return total_o3