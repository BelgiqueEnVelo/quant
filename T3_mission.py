# Contrail modelling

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


# Outputs the energy forcings of contrails (ONE FLIGHT PER DAY)
def contrail(route):
    # Containers
    ef = []

    # Loop for each month
    for month in ['01','02','03','04','05','06','07','08','09','10','11','12']:
        # Load data
        data = np.load(f"QAEI_Contrails/{route}_{month}.npz")

        # Gather EF's
        ef.append(data['ef'])

    return np.concatenate(ef)


# # Returns saturation pressure (Pa) as fn. of temperature (K)
# def p_sat_ice(T):
#     return 611.2 * np.exp((22.46*T - 6134.9) / (T - 0.53))
# def p_sat_liquid(T):
#     return 611.2 * np.exp((17.62*T - 4812.9) / (T - 30.03))
#
#
# # Calculates and returns the mixing line gradient
# def mixing_line(p, eta):
#     # Constants for Jet A-1
#     EI_H2O = 1.25 # kg/kg
#     c_p = 1004 # J/kg/K
#     M_H2O = 18.015 # g/mol
#     M_air = 28.97 # g/mol
#     Q = 43.2e6 # J/kg
#
#     # Gradient
#     G = EI_H2O * c_p * p / (M_H2O / M_air) / Q / (1 - eta)
#
#     return G
#
#
# # Estimate T_LC (K) for mixing line gradient G (Pa/K) and the ambient partial pressure of water (Pa)
# def estimate_critical_temperature(G,p_h2o):
#     if G > 2:
#         raise ValueError(f"Gierens 2021 approximation requires G <= 2, got {G}")
#     else:
#         # Maximum temperature (Gierens 2021)
#         T_LM = 226.69 + 9.43*np.log(G-0.053) + 0.720*(np.log(G-0.053))**2
#
#         # Critical temperature
#         T_LC = T_LM - (p_sat_liquid(T_LM) - p_h2o) / G
#
#         return T_LC
#
#
# # Returns the ratio of post-vortex ice particles to initial soot particles. Use LU2025's SI for vortex losses, and Bräuer et al (2021) for activation
# def survival_fraction(dTSAC, z_Delta):
#     # Check if contrail will even form
#     if dTSAC < 0:
#         # Lottermoser and Unterstrasser (2025) survival fraction fitting coeffs
#         beta_0 = 0.42
#         beta_1 = 1.31
#         alpha_0 = -1.00
#         alpha_atm = 1.27
#         alpha_emit = 0.42
#         alpha_desc = 0.49
#         gamma = 0.16
#
#         # Survival fraction
#         f_Ns = beta_0 + beta_1 / np.pi * np.atan(alpha_0 + (z_Delta/100))
#
#         # Activation fraction
#         # NOTE: this paper enforces a lower bound of 10e13 /kg for initial ice nucleation
#     else:
#         raise ValueError(f"Contrail must form first! dTSAC = {dTSAC}")