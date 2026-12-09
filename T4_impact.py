# Impact quantification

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


# Population
POP = 8.2e9
PCT_OVER_30 = 0.65


# Calculates and returns mortalities (scalar value)
def pm25_to_morts(delta_pm):
    # delta_pm in micro gram / m^3

    # Params
    pop_over_30 = POP * PCT_OVER_30
    all_cause_mort_rate = 0.007
    beta = np.log(1.01)

    # Baseline mortality rate
    base_mort = pop_over_30 * all_cause_mort_rate

    # Change in mortality
    delta_mort = base_mort * (np.exp(beta * delta_pm) - 1)

    return delta_mort


# Calculates and returns mortalities (scalar value)
def o3_to_morts(delta_o3):
    # delta_o3 in mol/mol
    # Convert to ppbv
    delta_o3 = delta_o3 * 1e9

    # Params
    pop_over_30 = POP * PCT_OVER_30
    resp_mort_rate = 490/1e6
    beta = np.log(1.14) / 10

    # Baseline respiratory mortality rate
    base_mort = pop_over_30 * resp_mort_rate

    # Change in mortality
    delta_mort = base_mort * (np.exp(beta * delta_o3) - 1)

    return delta_mort


# Calculates US VSL for a specific year
def calc_us_vsl(G_US_y, D_y):
    # Params
    VSL_US_2006 = 7.4e6
    eps1 = 0.7 # US EPA
    G_US_2006 = 54993.50 # Average of 2006 Q1-4
    D_2006 = 84.069 # Average of 2006 Q1-4

    VSL_US_y = VSL_US_2006 * (G_US_y / G_US_2006)**eps1 * D_y / D_2006

    return VSL_US_y