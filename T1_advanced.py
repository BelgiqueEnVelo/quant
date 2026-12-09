# ADVANCED missions and emissions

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


# Poll-Schumann


# pyCycle


# MEEM, Ahrens et al. (2022)
def meem(ei_vec, ei_vec_sl, ei_max, M, T, p, type):
    # Constants and EEDB data for A321neo P&W
    gamma = 1.4 # Heat capacity ratio
    T_std = 288.15 # K
    p_std = 101325 # Pa
    pi_00 = 38.1 # Operating pressure ratio
    eta_comp = 0.88 # Cruise compressor efficiency
    pi_alt = 0.95 # Pressure coefficient
    ef = 1.1 # Fixed enrichment factor

    # Step 1: In Flight Thermodynamic Conditions
    p_tot_alt = p * (1 + (gamma-1)/2 * M**2)**(gamma/(gamma-1))
    T_tot_alt = T * (1 + (gamma-1)/2 * M**2)
    pr_alt = 1 + pi_alt * (pi_00 - 1)
    p3_alt = pr_alt * p_tot_alt # Combustor inlet pressure
    Tr_alt = 1 + 1/eta_comp * ((pr_alt)**((gamma-1)/gamma) - 1)
    T3_alt = Tr_alt * T_tot_alt # Combustor inlet temperature

    # Step 2: Estimation of Ground Reference Conditions
    T3_GR = T3_alt # Assume ground reference temp same as in cruise
    pr_GR = (1 + eta_comp*(T3_GR/T_std - 1))**(gamma/(gamma-1))
    p3_GR = pr_GR * p_std
    Fr_GR = (pr_GR - 1) / (pi_00 - 1) # Ground reference thrust ratio (F_GR / F_00)

    # Step 3: Interpolation (five point method using max EI (p 7-8)
    Fr_vec_LTO = np.array([7, 30, 85, 100]) / 100
    if type == "mass":
        # Use 57.5% thrust for max EI
        Fr_vec = np.array([7,30,57.5,85,100])/100
        ei_vec_sl = np.insert(ei_vec_sl, 2, ei_max*np.interp(0.575,Fr_vec_LTO,ei_vec_sl[::-1]/ei_vec[::-1]))
    elif type == "num":
        # Use 92.5% thrust for max EI
        Fr_vec = np.array([7,30,85,92.5,100])/100
        ei_vec_sl = np.insert(ei_vec_sl, 1, ei_max*np.interp(0.925,Fr_vec_LTO,ei_vec_sl[::-1]/ei_vec[::-1]))
    ei_GR = np.interp(Fr_GR, Fr_vec, ei_vec_sl[::-1])

    # Step 4: Ground to Flight Transposition
    ei_alt = ei_GR * (p3_alt/p3_GR)**1.35 * ef**2.5

    return ei_alt


# MEEM2, Ahrens et al. (2025)
def meem2(ei_vec, ei_vec_sl, ei_max, fuel_flow_vec, M, T, p, ff, type):
    # Constants
    inst = np.array([1.010,1.013,1.020,1.100])
    T_GR = 288.15 # K
    p_GR = 101325 # Pa
    ef = 1.1 # Fixed enrichment factor

    # Apply installation factors
    ff_vec = fuel_flow_vec * inst
    sl_factor_arr = ei_vec_sl / ei_vec

    # Ambient temperature and pressure ratios
    theta = T/T_GR
    delta = p/p_GR

    # Convert fuel flow to ground ref
    ff_gr = ff / delta * theta**3.8 * np.exp(0.2 * M**2)

    # Interpolation
    if type == "mass":
        ff_for_max = (ff_vec[1] + ff_vec[2]) / 2 # MEEM2 suggests average for fuel flow for maximum nvPM emission
        sl_factor = (sl_factor_arr[1] + sl_factor_arr[2]) / 2 # Same averaging suggestion for system loss correction factor\
        ei_gr = np.interp(ff_gr, np.insert(ff_vec, 2, ff_for_max)[::-1], np.insert(ei_vec_sl, 2, sl_factor * ei_max)[::-1])
    elif type == "num":
        ff_for_max = (ff_vec[1] + ff_vec[0]) / 2
        sl_factor = (sl_factor_arr[1] + sl_factor_arr[0]) / 2
        ei_gr = np.interp(ff_gr, np.insert(ff_vec, 1, ff_for_max)[::-1], np.insert(ei_vec_sl, 1, sl_factor * ei_max)[::-1])

    # Separate SAF correction is posed. But SAF content given in coursework

    # Convert from ground reference to altitude
    ei_alt = ei_gr * (delta**1.02 / theta**3.3)**1.35 * ef**2.5

    return ei_alt