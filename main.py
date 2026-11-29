# COURSEWORK CHOICE
# Airline: Legacy
# Aircraft: Airbus A321neo
# Engines: Pratt & Whitney PW1100G (x2)
# Route: Heathrow - Boston
# Load factor: 0.80
# DATA NAME: ATLANTIC
# ONE ROUND TRIP PER DAY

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

import calculate_impact as info
import T1_mission as t1


# Assume flight conditions
T = 216.66 # K
p = 22644 # Pa


print("NOTE: THE VALUES PRESENTED FOR THE FIRST TASK IS PER FLIGHT, NOT PER YEAR (JUST SANITY CHECKING RN)")

# Total fuel burn
dist, flight_time = t1.cruise_mission(info.ORIGIN, info.DESTINATION, info.M_CRUISE)
print(f"Flight distance = {dist/1000} km")
print(F"Flight time = {flight_time/60/60} hr")
OEW = info.MTOW - info.MAX_PAX*100 - info.MAX_FUEL
print(f"OEW/MTOW = {OEW/info.MTOW*100}%") # Check if OEW/MTOW around 50% for valid assumption (Raymer, Aircraft Design: A Conceptual Approach (nod to Year 3 AVD!))
cruise_fuel_burn = t1.cruise_fuel(info.CRUISE_LD, dist, OEW + 0.85*info.MAX_PAX) # Load factor approx 85% from lectures (https://www.icao.int/about-icao/AnnualReport2024/world-air-transport-2024)
lto_fuel_burn, _ = t1.calc_LTO(info.EI_NOX, info.FUEL_FLOW)
total_fuel_burn = cruise_fuel_burn + lto_fuel_burn
print(f"Total fuel burn = {total_fuel_burn} kg")

# Cruise emissions
cruise_NOx = cruise_fuel_burn * t1.NOx_EI(info.EI_NOX, info.FUEL_FLOW, info.M_CRUISE, T, p, cruise_fuel_burn / flight_time)
print(f"Cruise NOx = {cruise_NOx} kg")
cruise_EI_nvPM_mass, cruise_EI_nvPM_num = t1.nvPM_EI(info.EI_NVPM_MASS, info.EI_NVPM_NUM, info.FUEL_FLOW, info.M_CRUISE, T, p, cruise_fuel_burn / flight_time)
cruise_nvPM_mass = cruise_fuel_burn * cruise_EI_nvPM_mass
cruise_nvPM_num = cruise_fuel_burn * cruise_EI_nvPM_num
print(f"Cruise nvPM = {cruise_nvPM_mass} kg")
print(f"Cruise nvPM = {cruise_nvPM_num} particles")
