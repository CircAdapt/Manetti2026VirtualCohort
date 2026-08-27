# -*- coding: utf-8 -*-

"""
f_CA_model.py

- cardiovascular_model(CA, input_dict) -- called once per current-state
  and once per proposed-state evaluation at every MCMC iteration (see
  f_MCMC_multiconsole.py).
- cardiovascular_model_crt(CA, final_df, it) -- called once per unique
  virtual patient by apply_CRT.py; runs baseline then applies the CRT
  intervention (Methods 2.5).
  
The remaining functions (calculate_Valves_area, calculate_EAratio,
calculate_volumes, calculate_RF_MRsev, compute_strain, computeSSI_GLS,
work_calculation_v1) are not called directly: they're used internally by
the two functions above to extract clinical-equivalent measurements (EF,
EDV, SRS, GLS, E/A ratio, mLAP, myocardial work, etc.) from CircAdapt's raw
pressure/volume/flow output.

Not runnable standalone: requires CircAdapt (framework.circadapt.org).



@author: Claudia Alessandra Manetti
"""

import numpy as np
import pandas as pd
from scipy.signal import find_peaks


#%% SECTION: VALVE EVENTS AND E/A RATIO

def calculate_Valves_area(aortic_area, mitral_area, mitral_flow, Ccurve_LA):
    """Returns the (aortic valve open, aortic valve close, mitral valve
    close) sample indices, from the aortic/mitral valve areas and mitral
    flow."""
    threshold_area = max(aortic_area) * 0.1
    above_threshold = np.where(aortic_area > threshold_area)[0]
    if above_threshold.size > 0:
        i_open_AV = above_threshold[0]

    below_threshold = np.where(aortic_area[i_open_AV:] < threshold_area)[0]
    first_elem = 1
    if below_threshold.size > 0:
        first_elem = below_threshold[0]
    i_close_AV = i_open_AV + first_elem

    i_maxLAcurve = np.argmax(Ccurve_LA)
    i_close_MV = next((i for i, x in enumerate(mitral_flow[i_maxLAcurve + 1:]) if x < 0), None)
    i_close_MV = i_close_MV + i_maxLAcurve

    return i_open_AV, i_close_AV, i_close_MV


def calculate_EAratio(mitral_vel, nAVC, nMVC):
    """Returns the E-wave and A-wave peak mitral inflow velocities,
    identified from the peaks in mitral_vel between aortic valve closure
    (nAVC) and mitral valve closure of the following cycle (nMVC).
    Negative peaks are excluded (not considered as E or A)."""
    size_select_MVvel = np.size(mitral_vel)
    MVvel_2cycle = np.hstack((mitral_vel, mitral_vel))
    nMVC2 = size_select_MVvel + nMVC

    peaks_index = find_peaks(MVvel_2cycle[nAVC:nMVC2], width=1)[0] + nAVC
    peak_values = MVvel_2cycle[peaks_index]

    threshold_peak = 0
    filtered_peaks_values = [value for value in peak_values if value >= threshold_peak]
    len_peaks = len(filtered_peaks_values)

    if len_peaks == 1:
        E = filtered_peaks_values[0]
        A = 0.0001
    elif len_peaks > 1:
        E = filtered_peaks_values[0]
        A = filtered_peaks_values[1]
        if E < 0.10:
            E = filtered_peaks_values[1]
            A = 0.0001
    else:  # len_peaks == 0
        E = max(mitral_vel)
        A = 0.0001

    return E, A




#%% SECTION: VOLUMES AND REGURGITATION 

def calculate_volumes(AVflow, Vlv, Vla, time):
    AVEjectionIdxs = np.where(AVflow > 0)
    AVForwardFlow = np.zeros(len(AVflow))
    AVForwardFlow[AVEjectionIdxs] = AVflow[AVEjectionIdxs]
    SV = np.trapz(AVForwardFlow, time)
    SVbas = SV * 1e6
    EDV = max(Vlv)
    ESV = min(Vlv)
    LAVmax = max(Vla)
    EF = (SVbas / EDV) * 100
    return EF, EDV, ESV, LAVmax, SVbas


def calculate_RF_MRsev(mitralflow, time):
    mitralRegIdxs = np.where(mitralflow < 0)[0]
    mitralRegurgitantFlow = np.zeros_like(mitralflow)
    mitralRegurgitantFlow[mitralRegIdxs] = mitralflow[mitralRegIdxs]
    MReg = np.trapz(mitralRegurgitantFlow, time)

    mitralEjectionIdxs = np.where(mitralflow > 0)[0]
    mitralForwardFlow = np.zeros_like(mitralflow)
    mitralForwardFlow[mitralEjectionIdxs] = mitralflow[mitralEjectionIdxs]
    MFlow_tot = np.trapz(mitralForwardFlow, time)

    RF = (abs(MReg) / MFlow_tot) * 100
    if RF <= 10:
        MR_sev = 0
    elif RF < 30:
        MR_sev = 1
    elif RF < 50:
        MR_sev = 2
    else:
        MR_sev = 3

    return RF, MR_sev


#%% SECTION: STRAIN INDICES

def compute_strain(nMVC, CA, ind_patch):
    """Strain relative to sarcomere length at nMVC (mitral valve closure),
    for the given CircAdapt patch index."""
    L = CA['Patch']['l_s'][:, ind_patch]
    L0 = L[nMVC]
    return ((L - L0) / L0) * 100


def computeSSI_GLS(lv1, sv1, nAVC, nMVC):
    """
    Computes systolic stretch index (SSI), peak systolic strain (SPS),
    septal rebound stretch (SRSsept), and global longitudinal strain (GLS)
    from LV free wall (lv1) and septal (sv1) strain traces.
    """
    sysLv1 = lv1[nMVC:nAVC]
    SPS = np.max(sysLv1) if sysLv1.size > 0 else 0

    StrainSystolic = sv1[nMVC:nAVC]
    ESvalue = sv1[nAVC]

    locs, _ = find_peaks(StrainSystolic)
    pks = StrainSystolic[locs]
    locsneg, _ = find_peaks(-StrainSystolic)
    pksneg = StrainSystolic[locsneg]

    AVCvalue = np.array([ESvalue, nAVC])
    maxvalues = np.column_stack((pks, locs))
    minvalues = np.column_stack((pksneg, locsneg))
    allvalues = np.vstack((maxvalues, minvalues, AVCvalue))
    allvalues_sort = allvalues[allvalues[:, 1].argsort()]

    SRS = []
    for i in range(1, allvalues_sort.shape[0]):
        if allvalues_sort[i, 0] > allvalues_sort[i - 1, 0]:
            SRS.append(abs(allvalues_sort[i - 1, 0] - allvalues_sort[i, 0]))
    SRSsept = sum(SRS) if len(SRS) > 0 else 0
    SSI = SPS + SRSsept

    lv1_sys = lv1[:nAVC]
    sv1_sys = sv1[:nAVC]
    GLS = (min(lv1_sys) + min(sv1_sys)) / 2

    return SSI, SPS, SRSsept, GLS


#%% SECTION: CARDIOVASCULAR MODEL 

def cardiovascular_model(CA, input_dict):
    # General properties
    CA['General']['t_cycle'] = input_dict['tcycle']['value']
    CA['PFC']['q0'][0] = input_dict['q0']['value'] / (1000 * 60)
    CA['Timings']['dtau_av'] = input_dict['dtauAV']['value']

    # Tissue properties of the LV (free wall [2] and septum [3] together)
    CA['Patch']['Sf_act'][2] = input_dict['sfact_lv']['value']
    CA['Patch']['Sf_act'][3] = input_dict['sfact_lv']['value']
    CA['Patch']['k1'][2] = input_dict['k1_lv']['value']
    CA['Patch']['k1'][3] = input_dict['k1_lv']['value']
    CA['Patch']['td'][2] = input_dict['TD']['value']
    CA['Patch']['td'][3] = input_dict['TD']['value']

    amrefLv1_ref = CA['Patch']['Am_ref'][2]
    amrefSv1_ref = CA['Patch']['Am_ref'][3]
    CA['Patch']['Am_ref'][2] = amrefLv1_ref * input_dict['facAmref_lv']['value']
    CA['Patch']['Am_ref'][3] = amrefSv1_ref * input_dict['facAmref_lv']['value']
    # Scale V_wall together with Am_ref so facAmref_lv represents genuine
    # eccentric remodeling rather than area alone.
    VwallLv1_ref = CA['Patch']['V_wall'][2]
    VwallSv1_ref = CA['Patch']['V_wall'][3]
    CA['Patch']['V_wall'][2] = VwallLv1_ref * input_dict['facAmref_lv']['value']
    CA['Patch']['V_wall'][3] = VwallSv1_ref * input_dict['facAmref_lv']['value']

    CA['Patch']['l_s0'][2] = input_dict['Ls0']['value']
    CA['Patch']['l_s0'][3] = input_dict['Ls0']['value']

    # Tissue properties of the LA (patch 0)
    CA['Patch']['Sf_act'][0] = input_dict['sfact_la']['value']

    # Dyssynchrony properties: septal (tau1) and interventricular (tau2)
    # activation delay, relative to the RV free wall (Methods 2.5)
    CA['Patch']['dt'][3] = input_dict['tau1']['value']
    CA['Patch']['dt'][2] = input_dict['tau1']['value'] + input_dict['tau2']['value']

    CA.run(stable=True)

    ########## CALCULATE OUTPUTS ##########
    time = CA['Solver']['t']
    C_LA = CA['Patch']['C'][:, 0]

    MVflow = CA['Valve']['q'][:, 4]
    MVarea_open = CA['Valve']['A_open'][4]
    MV_area = CA['Valve']['A'][:, 4]
    AV_area = CA['Valve']['A'][:, 5]
    MVvel = MVflow / MVarea_open
    nAVO, nAVC, nMVC = calculate_Valves_area(AV_area, MV_area, MVflow, C_LA)
    # nMVC is kept at its no-regurgitation timing rather than re-derived,
    # since regurgitation would otherwise shift the zero-strain reference.
    endAwave = nMVC
    Ewave, Awave = calculate_EAratio(MVvel, nAVC, nMVC)
    EAratio = Ewave / Awave

    AVflow = CA['Valve']['q'][:, 5]
    AVarea_open = CA['Valve']['A_open'][5]
    AVvel = AVflow / AVarea_open
    Vlv = CA['Cavity']['V'][:, 'cLv'] * 1e6
    Vla = CA['Cavity']['V'][:, 'La'] * 1e6

    EF, EDV, ESV, LAVmax, SV = calculate_volumes(AVflow, Vlv, Vla, time)

    strain_LA = compute_strain(endAwave, CA, 0)
    LAres = max(strain_LA)
    strain_LVfw = compute_strain(endAwave, CA, 2)
    strain_Sept = compute_strain(endAwave, CA, 3)
    SSI, SPS, SRSsept, GLS = computeSSI_GLS(strain_LVfw, strain_Sept, nAVC, endAwave)

    RF, MRsev = calculate_RF_MRsev(MVflow, time)

    Plv = CA['Cavity']['p'][:, 'cLv'] * 7.5e-3
    minLVP = min(Plv)
    Pla = CA['Cavity']['p'][:, 'La'] * 7.5e-3
    minLAP = min(Pla)
    mLAP = Pla.mean()

    output_data_timeseries = {
        'AVvel': AVvel,
        'MVvel': MVvel,
        'Strain_LVfw': strain_LVfw,
        'Strain_Sept': strain_Sept,
        'Vlv': Vlv,
        'Vla': Vla,
        'Plv': Plv,
        'Pla': Pla
    }

    output_data_discrete = {
        'EF': EF,
        'EDV': EDV,
        'ESV': ESV,
        'Ewave': Ewave,
        'Awave': Awave,
        'EAratio': EAratio,
        'LAres': LAres,
        'LAVmax': LAVmax,
        'mLAP': mLAP,
        'MR_sev': MRsev,
        'RF': RF,
        'SRS': SRSsept,
        'GLS': GLS,
        'nMVC': endAwave,
        'nAVC': nAVC,
        'SV': SV,
        'minLVP': minLVP,
        'minLAP': minLAP,
    }

    return output_data_discrete, output_data_timeseries


#%% SECTION: MYOCARDIAL WORK

def work_calculation_v1(longstrain, stress):
    """Myocardial work as the (signed) area enclosed by the stress-strain
    loop."""
    sz2 = len(longstrain) - 1
    area2 = []
    for h in range(sz2):
        area = (stress[h] + stress[h + 1]) / 2 * (longstrain[h + 1] - longstrain[h])
        area2.append(area)
    areatot = np.sum(area2)

    return -areatot


#%% SECTION: CARDIOVASCULAR MODEL WITH CRT INTERVENTION 

def cardiovascular_model_crt(CA, final_df, it):
    """
    Runs one virtual patient's CircAdapt model at baseline, then applies
    the CRT intervention (Methods 2.5: septal and interventricular
    activation delay set to 0 ms, atrioventricular delay fixed to 120 ms)
    and runs it again. Called once per unique virtual patient by
    apply_CRT.py. 
    """
    # General properties
    CA['General']['t_cycle'] = final_df['tcycle']
    CA['PFC']['q0'][0] = final_df['q0'] / (1000 * 60)
    CA['Timings']['dtau_av'] = final_df['dtauAV']

    # Tissue properties of the LV
    CA['Patch']['Sf_act'][2] = final_df['sfact_lv']
    CA['Patch']['Sf_act'][3] = final_df['sfact_lv']
    CA['Patch']['k1'][2] = final_df['k1_lv']
    CA['Patch']['k1'][3] = final_df['k1_lv']
    CA['Patch']['td'][2] = final_df['TD']
    CA['Patch']['td'][3] = final_df['TD']
    amrefLv1_ref = CA['Patch']['Am_ref'][2]
    amrefSv1_ref = CA['Patch']['Am_ref'][3]
    CA['Patch']['Am_ref'][2] = amrefLv1_ref * final_df['facAmref_lv']
    CA['Patch']['Am_ref'][3] = amrefSv1_ref * final_df['facAmref_lv']
    VwallLv1_ref = CA['Patch']['V_wall'][2]
    VwallSv1_ref = CA['Patch']['V_wall'][3]
    CA['Patch']['V_wall'][2] = VwallLv1_ref * final_df['facAmref_lv']
    CA['Patch']['V_wall'][3] = VwallSv1_ref * final_df['facAmref_lv']
    CA['Patch']['l_s0'][2] = final_df['Ls0']
    CA['Patch']['l_s0'][3] = final_df['Ls0']

    # Tissue properties of the LA
    CA['Patch']['Sf_act'][0] = final_df['sfact_la']

    # Dyssynchrony properties (pre-CRT)
    CA['Patch']['dt'][3] = final_df['tau1']
    CA['Patch']['dt'][2] = final_df['tau1'] + final_df['tau2']

    ########## RUN THE MODEL: BASELINE ##########
    CA.run(stable=True)

    time = CA['Solver']['t']
    C_LA = CA['Patch']['C'][:, 0]
    MVflow = CA['Valve']['q'][:, 4]
    MVarea_open = CA['Valve']['A_open'][4]
    MV_area = CA['Valve']['A'][:, 4]
    AV_area = CA['Valve']['A'][:, 5]
    MVvel = MVflow / MVarea_open
    nAVO, nAVC, nMVC = calculate_Valves_area(AV_area, MV_area, MVflow, C_LA)
    endAwave = nMVC
    Ewave, Awave = calculate_EAratio(MVvel, nAVC, nMVC)
    AEratio = Awave / Ewave
    AVflow = CA['Valve']['q'][:, 5]
    AVarea_open = CA['Valve']['A_open'][5]
    AVvel = AVflow / AVarea_open
    Vlv = CA['Cavity']['V'][:, 'cLv'] * 1e6
    Vla = CA['Cavity']['V'][:, 'La'] * 1e6
    EF, EDV, ESV, LAVmax, SV = calculate_volumes(AVflow, Vlv, Vla, time)

    strain_LA = compute_strain(endAwave, CA, 0)
    LAres = max(strain_LA)
    strain_LVfw = compute_strain(endAwave, CA, 2)
    stress_LVfw = CA['Patch']['Sf'][:, 2]
    strain_Sept = compute_strain(endAwave, CA, 3)
    stress_Sept = CA['Patch']['Sf'][:, 3]
    SSI, SPS, SRSsept, GLS = computeSSI_GLS(strain_LVfw, strain_Sept, nAVC, endAwave)
    RF, MRsev = calculate_RF_MRsev(MVflow, time)

    Plv = CA['Cavity']['p'][:, 'cLv'] * 7.5e-3
    work_LVfw = work_calculation_v1(strain_LVfw, Plv)
    work_Sept = work_calculation_v1(strain_Sept, Plv)
    work_diff = work_LVfw - work_Sept
    minLVP = min(Plv)
    Pla = CA['Cavity']['p'][:, 'La'] * 7.5e-3
    minLAP = min(Pla)
    mLAP = Pla.mean()

    plv_1 = CA['Cavity']['p'][:, 6] * 7.5e-3
    dpdtmax_1 = max(np.diff(plv_1) / 0.0005)

    output_data_timeseries_baseline = {
        'AVvel': AVvel, 'MVvel': MVvel,
        'Strain_LVfw': strain_LVfw, 'Strain_Sept': strain_Sept,
        'Stress_LVfw': stress_LVfw, 'Stress_Sept': stress_Sept,
        'Vlv': Vlv, 'Vla': Vla, 'Plv': Plv, 'Pla': Pla
    }
    output_data_discrete_baseline = {
        'it': it, 'EF': EF, 'EDV': EDV, 'ESV': ESV, 'Ewave': Ewave, 'Awave': Awave,
        'AEratio': AEratio, 'LAres': LAres, 'LAVmax': LAVmax, 'mLAP': mLAP,
        'MR_sev': MRsev, 'RF': RF, 'SRS': SRSsept, 'GLS': GLS, 'nMVC': endAwave,
        'nAVC': nAVC, 'SV': SV, 'minLVP': minLVP, 'minLAP': minLAP,
        'work_LVfw': work_LVfw, 'work_Sept': work_Sept, 'work_diff': work_diff,
        'dPdtmax': dpdtmax_1
    }
    df_output_baseline = pd.DataFrame(output_data_discrete_baseline, index=[it])

    ########## APPLY CRT (Methods 2.5) ##########
    CA['Patch']['dt'][3] = 0
    CA['Patch']['dt'][2] = 0
    default_Av = CA['Timings']['tau_av']
    crt_av = 0.120
    CA['Timings']['dtau_av'] = default_Av - crt_av

    ########## RUN THE MODEL: CRT ##########
    CA.run(stable=True)

    time = CA['Solver']['t']
    C_LA = CA['Patch']['C'][:, 0]
    MVflow = CA['Valve']['q'][:, 4]
    MVarea_open = CA['Valve']['A_open'][4]
    MV_area = CA['Valve']['A'][:, 4]
    AV_area = CA['Valve']['A'][:, 5]
    MVvel = MVflow / MVarea_open
    nAVO, nAVC, nMVC = calculate_Valves_area(AV_area, MV_area, MVflow, C_LA)
    endAwave = nMVC
    Ewave, Awave = calculate_EAratio(MVvel, nAVC, nMVC)
    AEratio = Awave / Ewave
    AVflow = CA['Valve']['q'][:, 5]
    AVarea_open = CA['Valve']['A_open'][5]
    AVvel = AVflow / AVarea_open
    Vlv = CA['Cavity']['V'][:, 'cLv'] * 1e6
    Vla = CA['Cavity']['V'][:, 'La'] * 1e6
    EF, EDV, ESV, LAVmax, SV = calculate_volumes(AVflow, Vlv, Vla, time)

    strain_LA = compute_strain(endAwave, CA, 0)
    LAres = max(strain_LA)
    strain_LVfw = compute_strain(endAwave, CA, 2)
    stress_LVfw = CA['Patch']['Sf'][:, 2]
    strain_Sept = compute_strain(endAwave, CA, 3)
    stress_Sept = CA['Patch']['Sf'][:, 3]
    SSI, SPS, SRSsept, GLS = computeSSI_GLS(strain_LVfw, strain_Sept, nAVC, endAwave)
    RF, MRsev = calculate_RF_MRsev(MVflow, time)

    Plv = CA['Cavity']['p'][:, 'cLv'] * 7.5e-3
    work_LVfw = work_calculation_v1(strain_LVfw, Plv)
    work_Sept = work_calculation_v1(strain_Sept, Plv)
    work_diff = work_LVfw - work_Sept
    minLVP = min(Plv)
    Pla = CA['Cavity']['p'][:, 'La'] * 7.5e-3
    minLAP = min(Pla)
    mLAP = Pla.mean()

    output_data_timeseries_crt = {
        'AVvel': AVvel, 'MVvel': MVvel,
        'Strain_LVfw': strain_LVfw, 'Strain_Sept': strain_Sept,
        'Stress_LVfw': stress_LVfw, 'Stress_Sept': stress_Sept,
        'Strain_LA': strain_LA,
        'Vlv': Vlv, 'Vla': Vla, 'Plv': Plv, 'Pla': Pla
    }
    output_data_discrete_crt = {
        'it': it, 'EF': EF, 'EDV': EDV, 'ESV': ESV, 'Ewave': Ewave, 'Awave': Awave,
        'AEratio': AEratio, 'LAres': LAres, 'LAVmax': LAVmax, 'mLAP': mLAP,
        'MR_sev': MRsev, 'RF': RF, 'SRS': SRSsept, 'GLS': GLS, 'nMVC': endAwave,
        'nAVC': nAVC, 'SV': SV, 'minLVP': minLVP, 'minLAP': minLAP,
        'work_LVfw': work_LVfw, 'work_Sept': work_Sept, 'work_diff': work_diff
    }
    df_output_crt = pd.DataFrame(output_data_discrete_crt, index=[it])

    return df_output_baseline, df_output_crt, output_data_timeseries_baseline, output_data_timeseries_crt