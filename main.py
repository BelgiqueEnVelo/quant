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
from pycontrails.physics import units

import calculate_impact as info
from plot_sfc_cs import plot_sfc_cs
import T1_mission as t1
import T2_atmos as t2
import T3_contrails as t3
import T4_impact as t4
import T1_advanced as adv


# Assume flight conditions
alt = 35000 # ft

T = units.m_to_T_isa(units.ft_to_m(alt)) # K
p = 100 * units.ft_to_pl(alt) # Pa

print(T)


# Annual fuel burn
dist, flight_time = t1.cruise_mission(info.ORIGIN, info.DESTINATION, info.M_CRUISE)
print(f"Flight distance = {dist/1000} km")
print(F"Flight time = {flight_time/60/60} hr")
OEW = info.MTOW - info.MAX_PAX*100 - info.MAX_FUEL
print(f"OEW/MTOW = {OEW/info.MTOW*100}%") # Check if OEW/MTOW around 50% for valid assumption (Raymer, Aircraft Design: A Conceptual Approach. Most modern aircraft cannot take both max pax + max fuel)
ZFW = OEW + info.LOAD_FACTOR * info.MAX_PAX * 100 # Zero fuel weight
lto_fuel_burn, _ = t1.calc_LTO(info.EI_NOX, info.FUEL_FLOW) # Find LTO cycle fuel to help analytical calculation of reserve fuel
cruise_fuel_burn = t1.cruise_fuel(info.CRUISE_LD, dist, ZFW, lto_fuel_burn)
total_fuel_burn = cruise_fuel_burn + lto_fuel_burn
print(f"Total fuel burn = {total_fuel_burn} kg")
annual_fuel_burn = total_fuel_burn * 2 * 365.25
print(f"Annual fuel burn = {annual_fuel_burn} kg <-----")

# Cruise emissions
EI_CO2 = 3.16 # Jet A-1 (kg/kg)
cruise_CO2 = cruise_fuel_burn * EI_CO2
print(f"Cruise CO2 = {cruise_CO2} kg")
annual_cruise_CO2 = cruise_CO2 * 2 * 365.25
print(f"Annual cruise CO2 = {annual_cruise_CO2} kg <-----")
cruise_NOx = cruise_fuel_burn * t1.NOx_EI(info.EI_NOX, info.FUEL_FLOW, info.M_CRUISE, T, p, cruise_fuel_burn / flight_time)
print(f"Cruise NOx = {cruise_NOx} kg")
annual_cruise_NOx = cruise_NOx * 2 * 365.25
print(f"Annual cruise NOx = {annual_cruise_NOx} kg <-----")
cruise_EI_nvPM_mass, cruise_EI_nvPM_num = t1.nvPM_EI(info.EI_NVPM_MASS_SL, info.EI_NVPM_NUM_SL, info.FUEL_FLOW, info.M_CRUISE, T, p, cruise_fuel_burn / flight_time)
cruise_nvPM_mass = cruise_fuel_burn * cruise_EI_nvPM_mass
cruise_nvPM_num = cruise_fuel_burn * cruise_EI_nvPM_num
print(f"Cruise nvPM = {cruise_nvPM_mass} kg")
print(f"Cruise nvPM = {cruise_nvPM_num} particles")
annual_cruise_nvPM_mass = cruise_nvPM_mass * 2 * 365.25
annual_cruise_nvPM_num = cruise_nvPM_num * 2 * 365.25
print(f"Annual cruise nvPM = {annual_cruise_nvPM_mass} kg <-----")
print(f"Annual cruise nvPM = {annual_cruise_nvPM_num} particles <-----")

# Total annual global ozone change
scale = annual_cruise_NOx / 28.1e6  # Use to scale impact (kg / kg)
o3_change = scale * (t2.total_o3("GC_Output/atlantic_data_v2.npz") - t2.total_o3("GC_Output/base_data_v2.npz"))
print(f"Change in total annual O3 = {o3_change/1e9} Tg <-----")

# Climate impact due to NOx (Table 5, Lee et al. 2020 https://www.sciencedirect.com/science/article/pii/S1352231020305689)
annual_NOx_eq = annual_cruise_NOx * 14/46 * 114 # Convert from our NO2 basis to paper's N basis
print(f"NOx in CO2 mass equivalent = {annual_NOx_eq/1000} tCO2 eq <-----")



# # # Plot fuel burn (kg/m^2) # # #
# Discretise points
points = t2.calc_waypoints(info.ORIGIN, info.DESTINATION, 1000)
fuel_distr = np.full(len(points), cruise_fuel_burn*2*365.25 / len(points))

# Set resolution
lon_edges = np.arange(-180,181,1)
lat_edges = np.arange(-90,91,1)

# Bin discretisation points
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
fig.savefig("Results_Basic/Fuelburn.png", dpi=300, bbox_inches="tight")

# # Check if you get the same fuel back
# print(f"Fuel plot sanity check: total fuel = {np.sum(fuel_per_area * area_grid_km2)}")
# print(f"Fuel plot sanity check: area of earth = {np.sum(area_grid_km2)} km^2")



# # # Plot change in surface O3 mixing ratio (pptv) # # #
sfc_o3_change = scale * (t2.sfc_o3("GC_Output/atlantic_data_v2.npz") - t2.sfc_o3("GC_Output/base_data_v2.npz"))
f, _, _, _ = plot_sfc_cs(xr.open_dataset('GC_Output/c48_grid.nc4'), sfc_o3_change * 1e12, "Change in surface O3 mixing ratio [pptv]")  # Convert mol/mol to pptv
f.savefig('Results_Basic/Ozone.png',dpi=300,bbox_inches='tight')



# # # Plot change in surface PM2.5 concentrations (ng/m^3) # # #
sfc_pm_change = scale * (t2.sfc_pm("GC_Output/atlantic_data_v2.npz") - t2.sfc_pm("GC_Output/base_data_v2.npz"))
f, _, _, _ = plot_sfc_cs(xr.open_dataset('GC_Output/c48_grid.nc4'), sfc_pm_change * 1e3, "Change in surface PM2.5 concentrations [ng/m^3]")  # Convert microgram to nanogram
f.savefig('Results_Basic/PM.png',dpi=300,bbox_inches='tight')



# Population-weighted exposure to O3 and PM2.5
pop_o3_change = t2.calc_exposure(sfc_o3_change, "GC_Output/Population_2015_c48.nc")
print(f"Change in pop-weight O3 exposure = {pop_o3_change} mol/mol")
pop_pm_change = t2.calc_exposure(sfc_pm_change, "GC_Output/Population_2015_c48.nc")
print(f"Change in pop-weight PM2.5 exposure = {pop_pm_change} µg/m^3")

# Contrail warming and cooling
ef = t3.contrail("ATLANTIC")
cooling = np.sum(ef < 0)
warming = np.sum(ef > 0)
neutral = np.sum(ef == 0)
print(f"Percentage flights with net COOLING contrail = {cooling/(cooling+warming+neutral)*100}% <-----")
print(f"Percentage flights with net WARMING contrail = {warming/(cooling+warming+neutral)*100}% <-----")

# Contrail climate impact
eef_total = np.sum(ef) * 2 * 0.42 # Lee et al. (2021) (ref-ed in Teoh et al. (2024))
annual_contrail_eq = eef_total / (8.8e-14 * 4 * np.pi * (r_E*1000)**2 * 365*24*60*60) # Teoh et al. (2024)
print(f"Contrails CO2 mass equivalent = {annual_contrail_eq/1000} tCO2 eq <-----")

# Mortality changes
pm25_morts = t4.pm25_to_morts(pop_pm_change)
o3_morts = t4.o3_to_morts(pop_o3_change)
print(f"Change in mortalities due to PM2.5 change = {pm25_morts} <-----")
print(f"Change in mortalities due to O3 change = {o3_morts} <-----")

# Valuation
VSL_US_2026 = t4.calc_us_vsl(71909,134.020) # Current
val_air_quality = VSL_US_2026 * (pm25_morts + o3_morts)
print(f"Cost of air quality change = {val_air_quality} USD <-----")
scc = 240 # US EPA 2023 for USD2024, adjusted to USD2026, USD per tonne CO2
val_climate = scc * (annual_cruise_CO2 + annual_NOx_eq + annual_contrail_eq) / 1000
print(f"Cost of climate change = {val_climate} USD <-----")

# SAVE BASIC RESULTS
data = [
    ["Annual total fuel burn, cruise+LTO (kg)", f"{annual_fuel_burn:,.2f}"],
    ["Annual total fuel burn, cruise (kg)", f"{cruise_fuel_burn*2*365.25:,.2f}"],
    ["Annual CO2 emissions (kg)", f"{annual_cruise_CO2:,.2f}"],
    ["Annual NOx emissions (kg)", f"{annual_cruise_NOx:,.2f}"],
    ["Annual nvPM emissions (num)", f"{annual_cruise_nvPM_num:,.2f}"],
    ["Annual change in global ozone (Tg)", f"{o3_change/1e9:,.4f}"],
    ["Annual mortality due to ozone change", f"{o3_morts:,.2f}"],
    ["Annual mortality due to PM2.5 change", f"{pm25_morts:,.2f}"],
    ["Annual climate impact of NOx emissions (tCO2 eq)", f"{annual_NOx_eq/1000:,.2f}"],
    ["Annual climate impact due to contrails (tCO2 eq)", f"{annual_contrail_eq/1000:,.2f}"],
    ["Fraction of flights producing net cooling contrail (%)", f"{cooling/(cooling+warming+neutral)*100:,.2f}"],
    ["Fraction of flights producing net warming contrail (%)", f"{warming/(cooling+warming+neutral)*100:,.2f}"],
    ["Annual value of climate impact (USD)", f"{val_climate:,.2f}"],
    ["Annual value of air quality impact (USD)", f"{val_air_quality:,.2f}"]
]
np.savetxt("Results_Basic/numerical.dat", data, fmt='%s', delimiter=": ")



# # # # # # # # # # # #
# # ADVANCED METHOD # #
# # # # # # # # # # # #
print("\n# # # # # # # # ADVANCED METHOD STARTS HERE # # # # # # # #\n")

# # # ADVANCED METHOD FUEL BURN with Poll-Schumann (copy required code from above) # # #
mid_lats, mid_lons, fuel_distr = adv.ps(points=points, aircraft="A21N", cruise_alt=35000.0, M=info.M_CRUISE, payload=info.MAX_PAX * info.LOAD_FACTOR * 100)
fuel_grid, _, _ = np.histogram2d(mid_lats, mid_lons, bins=[lat_edges, lon_edges], weights=fuel_distr)
area_grid_km2 = np.broadcast_to(band_areas_km2[:, np.newaxis], fuel_grid.shape)
fuel_per_area = fuel_grid / area_grid_km2
fuel_per_area_masked = np.ma.masked_where(fuel_per_area == 0, fuel_per_area)
fig = plt.figure(figsize=(12, 6))
ax = plt.axes(projection=ccrs.PlateCarree())
ax.set_global()
ax.add_feature(cfeature.LAND, facecolor="#f0f0f0", edgecolor="none")
ax.add_feature(cfeature.OCEAN, facecolor="#ffffff", edgecolor="none")
ax.add_feature(cfeature.COASTLINE, linewidth=0.6, edgecolor="#555555")
ax.add_feature(cfeature.BORDERS, linewidth=0.4, linestyle=":", edgecolor="#888888")
ax.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")
mesh = ax.pcolormesh(lon_edges, lat_edges, fuel_per_area_masked, transform=ccrs.PlateCarree(), cmap="YlOrRd", )
cbar = plt.colorbar(mesh, ax=ax, orientation="vertical", pad=0.03, shrink=0.8)
cbar.set_label("Annual Fuel Burn per Area (kg / km²)", fontsize=10)
plt.title("Route Annual Fuel Burn Density (1° × 1° Grid)", fontsize=12, pad=12)
plt.tight_layout()
fig.savefig("Results_Advanced/Fuelburn.png", dpi=300, bbox_inches="tight")

print("# Poll-Schumann")
cruise_fuel_burn = np.sum(fuel_distr) / 2 / 365.25
annual_fuel_burn = (cruise_fuel_burn + lto_fuel_burn) * 2 * 365.25
print(f"Annual fuel burn = {annual_fuel_burn} kg <-----")
cruise_CO2 = cruise_fuel_burn * EI_CO2
annual_cruise_CO2 = cruise_CO2 * 2 * 365.25
print(f"Annual cruise CO2 = {annual_cruise_CO2} kg <-----")


# MEEM
print("\n# MEEM")
cruise_EI_nvPM_mass = adv.meem(info.EI_NVPM_MASS,info.EI_NVPM_MASS_SL,info.EI_NVPM_MASS_MAX,info.M_CRUISE,T,p)
cruise_EI_nvPM_num = adv.meem(info.EI_NVPM_NUM,info.EI_NVPM_NUM_SL,info.EI_NVPM_NUM_MAX,info.M_CRUISE,T,p)
cruise_nvPM_mass = cruise_fuel_burn * cruise_EI_nvPM_mass
cruise_nvPM_num = cruise_fuel_burn * cruise_EI_nvPM_num
print(f"Cruise nvPM = {cruise_nvPM_mass} kg")
print(f"Cruise nvPM = {cruise_nvPM_num} particles")
annual_cruise_nvPM_mass = cruise_nvPM_mass * 2 * 365.25
annual_cruise_nvPM_num = cruise_nvPM_num * 2 * 365.25
print(f"Annual cruise nvPM = {annual_cruise_nvPM_mass} kg <-----")
print(f"Annual cruise nvPM = {annual_cruise_nvPM_num} particles <-----")

# pyCycle
print("\n# pyCycle")
prob, sls_table = adv.setup_hbtf_problem(
    ei_vec=info.EI_NOX,
    fuel_flow_vec=info.FUEL_FLOW,
    bpr=11.6,         # Bypass ratio
    opr=38.1,        # Overall pressure ratio
    sls_thrust_kN=147.3,   # EEDB
    inst_vec=np.array([1.010,1.013,1.020,1.100]), # Installation factors (same as in BFFM2 reference)
    T4_max=3150.0,
    cache_file="sls_cache.npz"
)
cruise_EI_NOx = adv.NOx_EI_from_ff(prob, sls_table, 0.78, 35000, cruise_fuel_burn/flight_time)
cruise_NOx = cruise_EI_NOx * cruise_fuel_burn
annual_cruise_NOx = cruise_NOx * 2 * 365.25
print(f"Annual cruise NOx = {annual_cruise_NOx} kg <-----")

# # MEEM2
print("\n# MEEM2")
cruise_EI_nvPM_mass = adv.meem2(info.EI_NVPM_MASS,info.EI_NVPM_MASS_SL,info.EI_NVPM_MASS_MAX,info.FUEL_FLOW,info.M_CRUISE,T,p,cruise_fuel_burn/flight_time)
cruise_EI_nvPM_num = adv.meem2(info.EI_NVPM_NUM,info.EI_NVPM_NUM_SL,info.EI_NVPM_NUM_MAX,info.FUEL_FLOW,info.M_CRUISE,T,p,cruise_fuel_burn/flight_time)
cruise_nvPM_mass = cruise_fuel_burn * cruise_EI_nvPM_mass
cruise_nvPM_num = cruise_fuel_burn * cruise_EI_nvPM_num
annual_cruise_nvPM_mass = cruise_nvPM_mass * 2 * 365.25
annual_cruise_nvPM_num = cruise_nvPM_num * 2 * 365.25
print(f"Annual cruise nvPM = {annual_cruise_nvPM_mass} kg <-----")
print(f"Annual cruise nvPM = {annual_cruise_nvPM_num} particles <-----")

# Total annual global ozone change
scale = annual_cruise_NOx / 28.1e6  # Use to scale impact (kg / kg)
o3_change = scale * (t2.total_o3("GC_Output/atlantic_data_v2.npz") - t2.total_o3("GC_Output/base_data_v2.npz"))
print(f"Change in total annual O3 = {o3_change/1e9} Tg <-----")

# Climate impact due to NOx (Table 5, Lee et al. 2020 https://www.sciencedirect.com/science/article/pii/S1352231020305689)
annual_NOx_eq = annual_cruise_NOx * 14/46 * 114 # Convert from our NO2 basis to paper's N basis
print(f"NOx in CO2 mass equivalent = {annual_NOx_eq/1000} tCO2 eq <-----")

# Contrails
# Advanced method does not change this calculation



# # # Plot change in surface O3 mixing ratio (pptv) # # #
sfc_o3_change = scale * (t2.sfc_o3("GC_Output/atlantic_data_v2.npz") - t2.sfc_o3("GC_Output/base_data_v2.npz"))
f, _, _, _ = plot_sfc_cs(xr.open_dataset('GC_Output/c48_grid.nc4'), sfc_o3_change * 1e12, "Change in surface O3 mixing ratio [pptv]")  # Convert mol/mol to pptv
f.savefig('Results_Advanced/Ozone.png',dpi=300,bbox_inches='tight')



# # # Plot change in surface PM2.5 concentrations (ng/m^3) # # #
sfc_pm_change = scale * (t2.sfc_pm("GC_Output/atlantic_data_v2.npz") - t2.sfc_pm("GC_Output/base_data_v2.npz"))
f, _, _, _ = plot_sfc_cs(xr.open_dataset('GC_Output/c48_grid.nc4'), sfc_pm_change * 1e3, "Change in surface PM2.5 concentrations [ng/m^3]")  # Convert microgram to nanogram
f.savefig('Results_Advanced/PM.png',dpi=300,bbox_inches='tight')



# Population-weighted exposure to O3 and PM2.5
pop_o3_change = t2.calc_exposure(sfc_o3_change, "GC_Output/Population_2015_c48.nc")
pop_pm_change = t2.calc_exposure(sfc_pm_change, "GC_Output/Population_2015_c48.nc")

print(pop_o3_change)
print(pop_pm_change)

# Mortality changes
pm25_morts = t4.pm25_to_morts(pop_pm_change)
o3_morts = t4.o3_to_morts(pop_o3_change)
print(f"Change in mortalities due to PM2.5 change = {pm25_morts} <-----")
print(f"Change in mortalities due to O3 change = {o3_morts} <-----")

# Valuation
val_air_quality = VSL_US_2026 * (pm25_morts + o3_morts)
print(f"Cost of air quality change = {val_air_quality} USD <-----")
val_climate = scc * (annual_cruise_CO2 + annual_NOx_eq + annual_contrail_eq) / 1000
print(f"Cost of climate change = {val_climate} USD <-----")

# SAVE ADVANCED RESULTS
data = [
    ["Annual total fuel burn, cruise+LTO (kg)", f"{annual_fuel_burn:,.2f}"],
    ["Annual total fuel burn, cruise (kg)", f"{cruise_fuel_burn*2*365.25:,.2f}"],
    ["Annual CO2 emissions (kg)", f"{annual_cruise_CO2:,.2f}"],
    ["Annual NOx emissions (kg)", f"{annual_cruise_NOx:,.2f}"],
    ["Annual nvPM emissions (num)", f"{annual_cruise_nvPM_num:,.2f}"],
    ["Annual change in global ozone (Tg)", f"{o3_change/1e9:,.4f}"],
    ["Annual mortality due to ozone change", f"{o3_morts:,.2f}"],
    ["Annual mortality due to PM2.5 change", f"{pm25_morts:,.2f}"],
    ["Annual climate impact of NOx emissions (tCO2 eq)", f"{annual_NOx_eq/1000:,.2f}"],
    ["Annual climate impact due to contrails (tCO2 eq)", f"{annual_contrail_eq/1000:,.2f}"],
    ["Fraction of flights producing net cooling contrail (%)", f"{cooling/(cooling+warming+neutral)*100:,.2f}"],
    ["Fraction of flights producing net warming contrail (%)", f"{warming/(cooling+warming+neutral)*100:,.2f}"],
    ["Annual value of climate impact (USD)", f"{val_climate:,.2f}"],
    ["Annual value of air quality impact (USD)", f"{val_air_quality:,.2f}"]
]
np.savetxt("Results_Advanced/numerical.dat", data, fmt='%s', delimiter=": ")