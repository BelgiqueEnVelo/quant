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

# pyCycle!
from scipy.optimize import brentq
import openmdao.api as om
from high_bypass_turbofan import MPhbtf # From OpenMDAO pyCycle GitHub
import time
import os


# Poll-Schumann
def ps(points, aircraft, cruise_alt, M, payload):
    # Extract latitude and longitude
    lats = points[:, 0]
    lons = points[:, 1]

    # Poll-Schumann (ASSUME NO WIND)
    ps_mod = __import__("pycontrails.models.ps_model", fromlist=["PSFlight"])
    ps_model = ps_mod.PSFlight(
        fill_low_altitude_with_isa_temperature=True,
        fill_low_altitude_with_zero_wind=True,
    )

    # Create flight with placeholder timestamps
    placeholder_times = pd.date_range("2026-01-01 00:00:00", periods=len(points), freq="1min")
    flight = pycontrails.Flight(
        data=pd.DataFrame({
            "time": placeholder_times,
            "latitude": lats,
            "longitude": lons,
            "altitude_ft": np.full(len(points), cruise_alt), # Cruise alt in FT!
        }),
        attrs={
            "flight_id": 0, # Tell warning to shut up
            "aircraft_type": aircraft,
            "payload": payload,
        },
    )

    # Change temperature for sensitivity analysis
    flight["air_temperature"] = flight.T_isa()

    # Translate Great Circle to timestamps
    segment_dists = flight.segment_length()[:-1]
    cs = np.sqrt(1.4 * 287.05 * flight["air_temperature"])
    speed = M * cs[:-1]
    dt = np.concatenate([[0.0], segment_dists / speed])
    real_times = pd.to_datetime("2026-01-01 00:00:00") + pd.to_timedelta(np.cumsum(dt), unit="s")
    flight.update(time=real_times)

    # Segment fuel burn (kg) and midpoints (TWO FLIGHTS PER DAY FOR A YEAR)
    out_df = ps_model.eval(flight).dataframe
    single_flight_fuel = out_df["fuel_burn"].to_numpy()[:-1]
    fuel_distr = single_flight_fuel * 2 * 365.25

    mid_lats = 0.5 * (lats[:-1] + lats[1:])
    mid_lons = 0.5 * (lons[:-1] + lons[1:])

    # FOR SELF: INSPECT MASSES USED
    # start_mass = out_df["aircraft_mass"].iloc[0]
    # end_mass = out_df["aircraft_mass"].iloc[-1]
    # total_trip_fuel = start_mass - end_mass
    # print(f"POLL-SCHUMANN: Initial cruise mass (single trip): {start_mass:.1f} kg")
    # print(f"POLL-SCHUMANN: Final cruise mass (single trip):   {end_mass:.1f} kg")
    # print(f"POLL-SCHUMANN: Cruise fuel burned (single trip):  {total_trip_fuel:.1f} kg")

    return mid_lats, mid_lons, fuel_distr


# Helper to initialise a clean MPhbtf problem at 35,000 ft, MN 0.80. Use after SLS build
def _build_base_prob(bpr, opr, Fn_DES, T4_max=2857.0):
    cycle_bpr = min(bpr, 8.5)
    if bpr > 8.0: # CHANGE: For modern high BPR engines, decrease fan and low-p compressor values a bit to help convergence
        fan_pr = 1.45
        lpc_pr = 1.85
    else:
        fan_pr = 1.685
        lpc_pr = 1.935

    hpc_pr = opr / (fan_pr * lpc_pr)

    prob = om.Problem()
    prob.model = MPhbtf()
    prob.setup()
    prob.set_solver_print(level=-1)

    prob.set_val('DESIGN.splitter.BPR', cycle_bpr)
    prob.set_val('DESIGN.Fn_DES', Fn_DES, units='lbf')

    prob.set_val('DESIGN.fan.PR', fan_pr)
    prob.set_val('DESIGN.fan.eff', 0.8948)
    prob.set_val('DESIGN.lpc.PR', lpc_pr)
    prob.set_val('DESIGN.lpc.eff', 0.9243)
    prob.set_val('DESIGN.hpc.PR', hpc_pr)
    prob.set_val('DESIGN.hpc.eff', 0.8707)
    prob.set_val('DESIGN.hpt.eff', 0.8888)
    prob.set_val('DESIGN.lpt.eff', 0.8996)

    prob.set_val('DESIGN.fc.alt', 35000., units='ft')
    prob.set_val('DESIGN.fc.MN', 0.8)
    prob.set_val('DESIGN.T4_MAX', T4_max, units='degR')
    prob.set_val('OD_full_pwr.T4_MAX', T4_max, units='degR')

    prob['DESIGN.balance.FAR'] = 0.023
    prob['DESIGN.balance.W'] = Fn_DES / 15.0
    prob['DESIGN.balance.lpt_PR'] = 5.5 if bpr > 8.0 else 4.0
    prob['DESIGN.balance.hpt_PR'] = 4.0 if bpr > 8.0 else 3.0
    prob['DESIGN.fc.balance.Pt'] = 5.2
    prob['DESIGN.fc.balance.Tt'] = 440.0

    for pt in ['OD_full_pwr', 'OD_part_pwr']:
        prob[pt + '.balance.FAR'] = 0.023
        prob[pt + '.balance.W'] = Fn_DES / 12.0
        prob[pt + '.balance.BPR'] = cycle_bpr
        prob[pt + '.balance.lp_Nmech'] = 5000
        prob[pt + '.balance.hp_Nmech'] = 15000
        prob[pt + '.hpt.PR'] = 4.0 if bpr > 8.0 else 3.0
        prob[pt + '.lpt.PR'] = 5.5 if bpr > 8.0 else 4.0
        prob[pt + '.fan.map.RlineMap'] = 2.0
        prob[pt + '.lpc.map.RlineMap'] = 2.0
        prob[pt + '.hpc.map.RlineMap'] = 2.0

    return prob


# pyCycle problem setup (using high_bypass_turbofan.py from the pyCycle GitHub)
def setup_hbtf_problem(ei_vec, fuel_flow_vec, bpr, opr, sls_thrust_kN, inst_vec=None, T4_max=2857.0, cache_file="sls_cache.npz"):
    t0 = time.time()
    if inst_vec is None:
        inst_vec = np.ones_like(fuel_flow_vec)

    target_sls_lbf = sls_thrust_kN * 224.808943

    if os.path.exists(cache_file):
        print(f"[{time.time()-t0:4.1f}s] Loading cached SLS calibration from {cache_file}...", flush=True)
        data = np.load(cache_file)
        sls_table = {'tt3': data['tt3'], 'pt3': data['pt3'], 'ei': data['ei']}
        exact_Fn_DES = float(data['exact_Fn_DES'])
    else:
        print(f"[{time.time()-t0:4.1f}s] Building SLS calibration (will cache to {cache_file})...", flush=True)
        initial_Fn_DES = 0.22 * target_sls_lbf
        cal_prob = _build_base_prob(bpr, opr, initial_Fn_DES, T4_max)

        # Step down smoothly to MN=0.05, Alt=0 (avoids MN=0.001 singularity)
        step_down_env = [
            (0.80, 35000.0),
            (0.50, 20000.0),
            (0.25, 5000.0),
            (0.05, 0.0),
        ] # CHANGE: Removed (0.001, 0) step
        cal_prob['OD_part_pwr.PC'] = 0.85
        for mn_step, alt_step in step_down_env:
            cal_prob['OD_full_pwr.fc.MN'] = mn_step
            cal_prob['OD_full_pwr.fc.alt'] = alt_step
            cal_prob['OD_part_pwr.fc.MN'] = mn_step
            cal_prob['OD_part_pwr.fc.alt'] = alt_step
            cal_prob.run_model()
            print(f"[{time.time()-t0:4.1f}s] Step-down MN={mn_step}, Alt={alt_step:.0f} converged", flush=True)

        # Compute exact cruise Fn_DES needed to hit sls_thrust_kN at sea level
        sim_sls_lbf = cal_prob['OD_full_pwr.perf.Fn'][0]
        scale_factor = target_sls_lbf / sim_sls_lbf
        exact_Fn_DES = initial_Fn_DES * scale_factor
        print(f"[{time.time()-t0:4.1f}s] Auto-sized cruise Fn_DES = {exact_Fn_DES:.1f} lbf (SLS thrust ratio = {scale_factor:.3f})", flush=True)

        tt3_sls, pt3_sls, wfuel_sls = [], [], []
        for pc in [1.0, 0.80, 0.60, 0.40, 0.25]:
            cal_prob['OD_part_pwr.PC'] = pc
            cal_prob.run_model()
            tt3_sls.append(cal_prob['OD_part_pwr.bld3.Fl_O:tot:T'][0])
            pt3_sls.append(cal_prob['OD_part_pwr.bld3.Fl_O:tot:P'][0])
            wfuel_sls.append(cal_prob['OD_part_pwr.burner.Wfuel'][0] * 0.45359237 * scale_factor)
            print(f"[{time.time()-t0:4.1f}s] SLS PC={pc:.2f} -> Wfuel={wfuel_sls[-1]:.3f} kg/s", flush=True)

        idx = np.argsort(tt3_sls)
        tt3_sls = np.array(tt3_sls)[idx]
        pt3_sls = np.array(pt3_sls)[idx]
        wfuel_sls = np.array(wfuel_sls)[idx]

        icao_ff = np.array(fuel_flow_vec) * np.array(inst_vec)
        icao_idx = np.argsort(icao_ff)
        ei_sls = 10 ** np.interp(
            np.log10(wfuel_sls),
            np.log10(icao_ff[icao_idx]),
            np.log10(np.array(ei_vec)[icao_idx])
        )

        sls_table = {'tt3': tt3_sls, 'pt3': pt3_sls, 'ei': ei_sls}
        np.savez(cache_file, exact_Fn_DES=exact_Fn_DES, **sls_table)
        print(f"[{time.time()-t0:4.1f}s] Saved SLS calibration to {cache_file}!", flush=True)

    # Return a fresh problem already initialized at 35,000 ft, MN 0.80 (no climb-back-up needed!)
    print(f"[{time.time()-t0:4.1f}s] Initializing clean cruise problem...", flush=True)
    prob = _build_base_prob(bpr, opr, exact_Fn_DES, T4_max)
    print(f"[{time.time()-t0:4.1f}s] Setup complete!", flush=True)
    return prob, sls_table


# After setup, run P3T3 solver
def NOx_EI_from_ff(prob, sls_table, M, alt_ft, ff_total_kg_s):
    t0 = time.time()
    RH = 0.60

    target_wfuel_lbm_s = (ff_total_kg_s / 2.0) / 0.45359237

    prob['OD_full_pwr.fc.MN'] = M
    prob['OD_full_pwr.fc.alt'] = alt_ft
    prob['OD_part_pwr.fc.MN'] = M
    prob['OD_part_pwr.fc.alt'] = alt_ft

    # Gentle step down so Newton solver stays in converged region (a bit of trial and error)
    for pc_warm in [0.50, 0.35, 0.29]:
        prob['OD_part_pwr.PC'] = pc_warm
        prob.run_model()

    def fuel_residual(pc):
        prob['OD_part_pwr.PC'] = pc
        prob.run_model()
        sim_ff = prob['OD_part_pwr.burner.Wfuel'][0] * 0.45359237
        print(f"[{time.time()-t0:4.1f}s] PC={pc:.3f} -> sim={sim_ff:.4f} kg/s (target={ff_total_kg_s/2.0:.4f})", flush=True)
        return prob['OD_part_pwr.burner.Wfuel'][0] - target_wfuel_lbm_s

    matched_pc = brentq(fuel_residual, 0.24, 0.30, xtol=1e-3) # Also a bit of trial and error
    prob['OD_part_pwr.PC'] = matched_pc
    prob.run_model()

    pt3_cruise = prob['OD_part_pwr.bld3.Fl_O:tot:P'][0]
    tt3_cruise = prob['OD_part_pwr.bld3.Fl_O:tot:T'][0]
    T_K = prob['OD_part_pwr.fc.Fl_O:stat:T'][0] * (5.0 / 9.0)
    p_Pa = prob['OD_part_pwr.fc.Fl_O:stat:P'][0] * 6894.75729

    ei_sl = np.interp(tt3_cruise, sls_table['tt3'], sls_table['ei'])
    pt3_sl = np.interp(tt3_cruise, sls_table['tt3'], sls_table['pt3'])

    p_sat = 610.78 * np.exp(17.27 * (T_K - 273.15) / (T_K - 273.15 + 237.3))
    vap = RH * p_sat
    q = (0.62198 * vap) / (p_Pa - vap)

    # Empirical exponent choice: https://saemobilus.sae.org/papers/fuel-flow-method2-estimating-aircraft-emissions-2006-01-1987 (theory would suggest 0.5)
    n = 0.4

    return ei_sl * ((pt3_cruise / pt3_sl) ** n) * np.exp(-19 * (q - 0.0063))



# MEEM, Ahrens et al. (2023)
def meem(ei_vec, ei_vec_sl, ei_max, M, T, p):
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
    Fr_vec = np.array([7, 30, 57.5, 85, 100]) / 100
    ei_vec_sl = np.insert(ei_vec_sl, 2, ei_max*np.interp(0.575,Fr_vec_LTO,ei_vec_sl[::-1]/ei_vec[::-1]))
    ei_GR = np.interp(Fr_GR, Fr_vec, ei_vec_sl[::-1])

    # Step 4: Ground to Flight Transposition
    ei_alt = ei_GR * (p3_alt/p3_GR)**1.35 * ef**2.5

    return ei_alt


# MEEM2, Ahrens et al. (2025)
def meem2(ei_vec, ei_vec_sl, ei_max, fuel_flow_vec, M, T, p, ff):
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
    ff_for_max = (ff_vec[1] + ff_vec[2]) / 2 # MEEM2 suggests average for fuel flow for maximum nvPM emission
    sl_factor = (sl_factor_arr[1] + sl_factor_arr[2]) / 2 # Same averaging suggestion for system loss correction factor
    ei_gr = np.interp(ff_gr, np.insert(ff_vec, 2, ff_for_max)[::-1], np.insert(ei_vec_sl, 2, sl_factor * ei_max)[::-1])

    # Separate SAF correction is posed. But SAF content given in coursework

    # Convert from ground reference to altitude
    ei_alt = ei_gr * (delta**1.02 / theta**3.3)**1.35 * ef**2.5

    return ei_alt
