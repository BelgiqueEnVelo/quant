# Key information about aircraft and route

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

# # # AIRCRAFT (Airbus A321neo) # # #
MTOW = 97.0 * 1000 # kg
MAX_FUEL = 26.3 * 1000 # kg
M_CRUISE = 0.78
RANGE = 7400 * 1000 # m
CEIL = 40000 # ft
MAX_PAX = 206 # 16J + 190Y
CRUISE_LD = 20
WINGSPAN = 35.80 # m
LOAD_FACTOR = 0.80 # Pax load factor

# # # ENGINE (PRATT & WHITNEY PW1100G) # # #
# Fuel flow (kg/s)
FUEL_FLOW = np.array([1.023,0.839,0.279,0.099])

# NOx (kg/kg)
EI_NOX = np.array([28.88,22.01,10.79,5.74]) / 1000

# nvPM (kg/kg) with system loss corrected (EEDB)
EI_NVPM_MASS = np.array([37.7,31.4,0.4,2.7]) / 1e6
EI_NVPM_MASS_SL = np.array([44.9,38.7,0.9,6.0]) / 1e6
EI_NVPM_MASS_MAX = 37.7 / 1e6

# nvPM (#/kg) with system loss corrected (EEDB)
EI_NVPM_NUM = np.array([3.12e14,4.01e14,4.07e13,3.25e14])
EI_NVPM_NUM_SL = np.array([8.72e14,1.38e15,4.30e14,4.51e15])
EI_NVPM_NUM_MAX = 4.25e14

# B/P Ratio (EEDB)
BPR = 11.6

# # # ROUTE # # #
# London Heathrow --> Boston Logan
ORIGIN = (51.4775, -0.4613888889)
DESTINATION = (42.3630555556, -71.0063888889)


# Plot to show SL correction and influence of max placement
# plt.figure()
# plt.plot(FUEL_FLOW,EI_NVPM_NUM,"r.-")
# plt.plot(FUEL_FLOW,EI_NVPM_NUM_SL,"g.-")
# plt.show()
