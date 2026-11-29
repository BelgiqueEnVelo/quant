# Returns full LTO cycle fuel burn (kg) and emissions for the given species (assume TO/CO/App/Taxi)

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


def calc_LTO(ei_vec, fuel_flow_vec):
    # Time vector
    duration = np.array([0.7,2.2,4,26]) * 60 # sec

    # Outputs
    fuel_burn = np.sum(duration * fuel_flow_vec) # kg
    emission = np.sum(duration * fuel_flow_vec * ei_vec) # kg

    return fuel_burn, emission