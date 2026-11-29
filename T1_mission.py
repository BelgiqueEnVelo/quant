# Mission and emissions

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


# Installation correction factors (https://www.fzt.haw-hamburg.de/pers/Scholz/arbeiten/HAW-TextCaers.pdf)
INST = np.array([1.010,1.020,1.013,1.010])


# Returns full LTO cycle fuel burn (kg) and emissions for the given species (assume TO/CO/App/Taxi)
def calc_LTO(ei_vec, fuel_flow_vec):
    # Time vector
    duration = np.array([0.7,2.2,4,26]) * 60 # sec

    # Outputs
    fuel_burn = np.sum(duration * 2 * fuel_flow_vec * INST) # kg
    emission = np.sum(duration * 2 * fuel_flow_vec * ei_vec * INST) # kg

    return fuel_burn, emission


# Returns total distance and flight time to travel between two latitude/longitude tuples
def cruise_mission(origin, destination, mach):
    # Constants
    cs = 295.4 # Speed of sound (mps)
    r_E = 6371*1000 # Radius of Earth (m)

    # Lat and lon
    lat1, lon1 = np.radians(origin)
    lat2, lon2 = np.radians(destination)

    # Great circle distance
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2)
    c = 2 * np.arcsin(np.sqrt(a))
    dist = r_E * c

    # Flight time
    flight_time = dist / cs / mach

    return dist, flight_time


# Returns total fuel burn (kg) required to cruise between locations.
def cruise_fuel(L_over_D, distance, mass_final):
    # Constants
    g = 9.81 # Graviational field strength (m/s^2)
    lhv = 43.2e6 # Lower heating value (Jet A-1) (J/kg)
    eff = 0.3 # Engine efficiency (estimate)

    # Breguet range equation
    C = g / L_over_D / lhv / eff
    fuel_burn = mass_final * (np.exp(C * distance) - 1)

    return fuel_burn


# Returns NOx emissions index at cruise conditions
def NOx_EI(ei_vec, fuel_flow_vec, M, T, p, ff):
    # Constants
    T_std = 288.15 # K
    p_std = 101325 # Pa
    RH = 0.60 # BFFM2 relative humidity assumption (https://saemobilus.sae.org/papers/fuel-flow-method2-estimating-aircraft-emissions-2006-01-1987)

    # Sea level fuel flow (TWO ENGINES)
    ff_sl = ff * (T/T_std)**3.8 / (p/p_std) * np.exp(0.2 * M**2)

    # Interpolation
    ei_sl = 10 ** np.interp(np.log10(ff_sl / 2), np.log10(fuel_flow_vec[::-1] * INST[::-1]), np.log10(ei_vec[::-1]))

    # Convert back to cruise conditions (https://www.cambridge.org/core/services/aop-cambridge-core/content/view/8B658B882507C95E28F571826CCC1C9A/S000192402610253Xa.pdf/div-class-title-modelling-the-impact-of-speed-variations-on-aircraft-fuel-flow-rates-and-emissions-div.pdf)
    p_sat = 610.78 * np.exp(17.27 * (T-273.15) / (T-273.15+237.3)) # Magnus-Tetens BFFM2
    vap = RH * p_sat
    q = (0.62198 * vap) / (p - vap)
    ei = ei_sl * np.sqrt((p/p_std)**1.02 / (T/T_std)**3.3) * np.exp(-19 * (q - 0.0063))

    return ei


# Returns nvPM emissions indices (mass, number) at cruise conditions using BFFM2
def nvPM_EI(ei_mass_vec, ei_num_vec, fuel_flow_vec, M, T, p, ff):
    # Reuse BFFM2 NOx_EI code
    nvPM_mass = NOx_EI(ei_mass_vec, fuel_flow_vec, M, T, p, ff)
    nvPM_num = NOx_EI(ei_num_vec, fuel_flow_vec, M, T, p, ff)

    return nvPM_mass, nvPM_num