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


# Surface ozone
def sfc_o3(file):
    # Load data
    data = np.load(file)
    sfc_o3_grid = data['mean_sfc_O3.npy']

    return sfc_o3_grid


# Surface PM2.5
def sfc_pm(file):
    # Load data
    data = np.load(file)
    sfc_pm_grid = data['mean_sfc_PM.npy']

    return sfc_pm_grid


# Exposure
def calc_exposure(concentration, population_file):
    # Population weighted average
    with xr.open_dataset(population_file) as data:
        population = data['pop'][0]
        pop_weight_avg = np.average(concentration, weights=population)

    return pop_weight_avg