# COURSEWORK CHOICE
# Airline: Legacy
# Aircraft: Airbus A321neo
# Engines: Pratt & Whitney PW1100G (x2)
# Route: Heathrow - Boston
# Load factor: 0.80
# DATA NAME: ATLANTIC
# ONE ROUND TRIP PER DAY
# 1 yr = 2 * 365 flights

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
import matplotlib.colors as mcolors

import calculate_impact as info
import T1_mission as t1
import T2_mission as t2


# Assume flight conditions
T = 216.66 # K
p = 22644 # Pa


# Annual fuel burn
dist, flight_time = t1.cruise_mission(info.ORIGIN, info.DESTINATION, info.M_CRUISE)
print(f"Flight distance = {dist/1000} km")
print(F"Flight time = {flight_time/60/60} hr")
OEW = info.MTOW - info.MAX_PAX*100 - info.MAX_FUEL
print(f"OEW/MTOW = {OEW/info.MTOW*100}%") # Check if OEW/MTOW around 50% for valid assumption (Raymer, Aircraft Design: A Conceptual Approach (nod to Year 3 AVD!))
cruise_fuel_burn = t1.cruise_fuel(info.CRUISE_LD, dist, OEW + info.LOAD_FACTOR*info.MAX_PAX) # Load factor approx 85% from lectures (https://www.icao.int/about-icao/AnnualReport2024/world-air-transport-2024)
lto_fuel_burn, _ = t1.calc_LTO(info.EI_NOX, info.FUEL_FLOW)
total_fuel_burn = cruise_fuel_burn + lto_fuel_burn
print(f"Total fuel burn = {total_fuel_burn} kg")
annual_fuel_burn = total_fuel_burn * 2 * 365
print(f"Annual fuel burn = {annual_fuel_burn} kg <-----")

# Cruise emissions
cruise_NOx = cruise_fuel_burn * t1.NOx_EI(info.EI_NOX, info.FUEL_FLOW, info.M_CRUISE, T, p, cruise_fuel_burn / flight_time)
print(f"Cruise NOx = {cruise_NOx} kg")
annual_cruise_NOx = cruise_NOx * 2 * 365
print(f"Annual cruise NOx = {annual_cruise_NOx} kg <-----")
cruise_EI_nvPM_mass, cruise_EI_nvPM_num = t1.nvPM_EI(info.EI_NVPM_MASS, info.EI_NVPM_NUM, info.FUEL_FLOW, info.M_CRUISE, T, p, cruise_fuel_burn / flight_time)
cruise_nvPM_mass = cruise_fuel_burn * cruise_EI_nvPM_mass
cruise_nvPM_num = cruise_fuel_burn * cruise_EI_nvPM_num
print(f"Cruise nvPM = {cruise_nvPM_mass} kg")
print(f"Cruise nvPM = {cruise_nvPM_num} particles")
annual_cruise_nvPM_mass = cruise_nvPM_mass * 2 * 365
annual_cruise_nvPM_num = cruise_nvPM_num * 2 * 365
print(f"Annual cruise nvPM = {annual_cruise_nvPM_mass} kg <-----")
print(f"Annual cruise nvPM = {annual_cruise_nvPM_num} particles <-----")

# Total annual global ozone change
scale = annual_cruise_NOx / 28.1e6  # Use to scale impact (kg / kg)
o3_change = scale * (t2.total_o3("GC_Output/atlantic_data_v2.npz") - t2.total_o3("GC_Output/base_data_v2.npz"))
print(f"Change in total annual O3 = {o3_change/1e9} Tg <-----")


# continue


# # # Plot fuel burn # # #
# Discretise points
points = t2.calc_waypoints(info.ORIGIN, info.DESTINATION, 500)
fuel_distr = np.full(len(points), annual_fuel_burn / len(points))

# Set resolution
lon_edges = np.arange(-180,181,1)
lat_edges = np.arange(-90,91,1)

# Where do discretisation points fall into?
fuel_grid, _, _ = np.histogram2d(points[:, 0], points[:, 1], bins=[lat_edges, lon_edges], weights=fuel_distr)

# Calculate grid cell areas
r_E = 6371 # Radius of Earth (km)
dlon = np.deg2rad(1.0)
lat_rad_south = np.deg2rad(lat_edges[:-1])
lat_rad_north = np.deg2rad(lat_edges[1:])
band_areas_km2 = (r_E**2) * dlon * (np.sin(lat_rad_north) - np.sin(lat_rad_south))

# Put areas onto 2D grid
area_grid_km2 = np.broadcast_to(band_areas_km2[:,np.newaxis], fuel_grid.shape)

# Fuel burn per area
fuel_per_area = fuel_grid / area_grid_km2

# Hide zero-fuel cells
fuel_per_area_masked = np.ma.masked_where(fuel_per_area == 0, fuel_per_area)

# Plot!
fig = plt.figure(figsize=(12, 6))
ax = plt.axes(projection=ccrs.PlateCarree())
ax.set_global()
ax.add_feature(cfeature.LAND, facecolor="#f0f0f0", edgecolor="none")
ax.add_feature(cfeature.OCEAN, facecolor="#ffffff", edgecolor="none")
ax.add_feature(cfeature.COASTLINE, linewidth=0.6, edgecolor="#555555")
ax.add_feature(cfeature.BORDERS, linewidth=0.4, linestyle=":", edgecolor="#888888")
ax.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")
mesh = ax.pcolormesh(lon_edges,lat_edges,fuel_per_area_masked,transform=ccrs.PlateCarree(),cmap="YlOrRd")  # For log color bar: norm=mcolors.LogNorm()
cbar = plt.colorbar(mesh, ax=ax, orientation="vertical", pad=0.03, shrink=0.8)
cbar.set_label("Annual Fuel Burn per Area (kg / km²)", fontsize=10)
plt.title("Route Annual Fuel Burn Density (1° × 1° Grid)", fontsize=12, pad=12)
plt.tight_layout()
plt.show()

# # Check if you get the same fuel back
# print(f"Fuel plot sanity check: total fuel = {np.sum(fuel_per_area * area_grid_km2)}")
# print(f"Fuel plot sanity check: area of earth = {np.sum(area_grid_km2)} km^2")