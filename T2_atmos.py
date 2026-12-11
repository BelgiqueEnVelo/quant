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
    # Convert to radians
    lat1, lon1 = np.deg2rad(start)
    lat2, lon2 = np.deg2rad(end)

    # Sphere --> Cartesian
    p1 = np.array([np.cos(lat1) * np.cos(lon1), np.cos(lat1) * np.sin(lon1), np.sin(lat1)])
    p2 = np.array([np.cos(lat2) * np.cos(lon2), np.cos(lat2) * np.sin(lon2), np.sin(lat2)])

    # Central angle
    omega = np.arccos(np.clip(np.dot(p1, p2), -1.0, 1.0))

    # Linear interpolation along sphere surface
    t = np.linspace(0, 1, N)[:, np.newaxis]
    sin_omega = np.sin(omega)

    # Interpolate between our start and finish
    pts_3d = (np.sin((1 - t) * omega) / sin_omega) * p1 + (np.sin(t * omega) / sin_omega) * p2

    # Convert back to degrees
    lats = np.rad2deg(np.arcsin(np.clip(pts_3d[:, 2], -1.0, 1.0)))
    lons = np.rad2deg(np.arctan2(pts_3d[:, 1], pts_3d[:, 0]))

    return np.column_stack((lats, lons))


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