# -*- coding: utf-8 -*-
"""
run_MCMC_multiconsole.py

Main entry point for the MCMC-MH virtual cohort generation (Methods 2.3-2.4).
Builds the likelihood target from the clinical dataset, defines the priors
(Table 2), and runs one MCMC chain via
f_MCMC_multiconsole.metropolis_hastings_multichain_v2().

MULTI-CONSOLE WORKFLOW
-----------------------
The 11 chains reported in the manuscript were run in parallel as 11 separate
Spyder console instances (i.e. separate OS-level processes), each running
this same script simultaneously with a different CHAIN_ID (see SECTION:
CHAIN / OUTPUT SETTINGS below) and its own random seed. The parallelism is
achieved by opening multiple consoles by hand, not by any in-script
multiprocessing/threading -- a single execution of this script runs one
chain in one console.

INPUT
-----
Expects a CSV (INPUT_FILE, see SECTION: LOAD DATA) with outliers already
removed (Methods 2.1: IQR method, applied independently per variable) and at
minimum the following columns: HR, EF, EDV, ESV, SV, CO, LAVmax, LAres
(LAS(r)), EAratio, Ewave, Awave, SRS, GLS.

@author: Claudia Alessandra Manetti
"""

import pickle
import os
import json
import time
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from circadapt import VanOsta2023
import f_MCMC_multiconsole

plt.close('all')


#%% SECTION: FUNCTIONS

def uniform_param(value, lob, upb, std_key='std'):
    """Builds a uniform-prior parameter entry (Table 2).
    Proposal SD = jump * bound width, where jump is the marginal variance
    of the proposal distribution (Table S1: 5% -> 28% acceptance)."""
    return {'value': value, 'lob': lob, 'upb': upb, std_key: (upb - lob) * jump}


def _path(filename):
    """Joins a filename with OUTPUT_DIR (set in SECTION: CHAIN / OUTPUT
    SETTINGS below)."""
    return os.path.join(OUTPUT_DIR, filename)


#%% SECTION: LOAD DATA
# Output of the outlier-removal step (Methods 2.1); not included in this
# repository since it operates on the (unshared) clinical dataset.
INPUT_FILE = 'Dataset_clean.csv'
df = pd.read_csv(INPUT_FILE)

observation_EF = df['EF']
observation_EDV = df['EDV']
observation_ESV = df['ESV']
observation_SV = df['SV']
observation_CO = df['CO']
observation_LAVmax = df['LAVmax']
observation_LAres = df['LAres']
observation_EAratio = df['EAratio']
observation_SRS = df['SRS']
observation_GLS = abs(df['GLS'])
observation_HR = df['HR']
observation_tcycle = (1 / df['HR']) * 60

#%% SECTION: BUILD LIKELIHOOD TARGET (real_data_dict)
# 'dis' selects the likelihood distribution family in gen_Likelihood():
#   1 = normal, 2 = gamma. All variables here use normal (Methods 2.3, Eq. 2).
#
# The likelihood used to compute the acceptance ratio in
# metropolis_hastings() is the product over EDV, EF, SRS, SV, LAVmax,
# EAratio and LAres (7 variables). ESV and GLS are carried in this dict for
# reference/plotting only and are NOT part of the likelihood.
real_data_dict = {
    'EF':      {'mean': observation_EF.mean(),      'std': observation_EF.std(),      'dis': 1},
    'EDV':     {'mean': observation_EDV.mean(),      'std': observation_EDV.std(),     'dis': 1},
    'ESV':     {'mean': observation_ESV.mean(),      'std': observation_ESV.std(),     'dis': 1},
    'EAratio': {'mean': observation_EAratio.mean(),  'std': observation_EAratio.std(), 'dis': 1},
    'LAVmax':  {'mean': observation_LAVmax.mean(),   'std': observation_LAVmax.std(),  'dis': 1},
    'SRS':     {'mean': observation_SRS.mean(),      'std': observation_SRS.std(),     'dis': 1},
    'GLS':     {'mean': observation_GLS.mean(),      'std': observation_GLS.std(),     'dis': 1},
    'SV':      {'mean': observation_SV.mean(),       'std': observation_SV.std(),      'dis': 1},
    'LAres':   {'mean': observation_LAres.mean(),    'std': observation_LAres.std(),   'dis': 1},
}

#%% SECTION: DEFINE PRIORS (Table 2)
CA = VanOsta2023()
CA.run(stable=True)

jump = 0.05  # marginal variance of the proposal distribution (Table S1: 5% -> 28% acceptance)

sfact_ref = CA['Patch']['Sf_act'][2]
k1_ref = CA['Patch']['k1'][2]
td_ref = CA['Patch']['td'][2]
ls0_ref = CA['Patch']['l_s0'][2]
sfact_la_ref = CA['Patch']['Sf_act'][0]

input_param_dict = {
    'sfact_lv':    uniform_param(sfact_ref, sfact_ref * 0.2, sfact_ref * 1.8),
    'k1_lv':       uniform_param(k1_ref, k1_ref * 0.2, k1_ref * 1.8),
    'facAmref_lv': uniform_param(1, 0.5, 1.5),
    'tau1':        uniform_param(0, 0.001, 0.025),
    'tau2':        uniform_param(0.0, 0.00, 0.075),
    'TD':          uniform_param(td_ref, td_ref * 0.5, td_ref * 1.5),
    # Coded as an offset around the CircAdapt default AV delay (150 ms), not
    # an absolute value. lob/upb give the absolute range 100-250 ms in
    # Table 2: 150 - 50 = 100; 150 + 100 = 250.
    'dtauAV':      uniform_param(0, -0.050, 0.100),
    'sfact_la':    uniform_param(0, 0, sfact_la_ref * 1.5),
    'q0':          uniform_param(5.2, min(observation_CO), max(observation_CO), std_key='std_prop'),
    'Ls0':         uniform_param(ls0_ref, ls0_ref * 0.8, ls0_ref * 1.2),
    'tcycle': {
        'value': CA['General']['t_cycle'],
        'mean': observation_tcycle.mean(),
        'std': observation_tcycle.std(),
        'std_prop': (max(observation_tcycle) - min(observation_tcycle)) * jump,
        'min': min(observation_tcycle),
        'max': max(observation_tcycle)
    }
}

#%% SECTION: RUN MCMC (single chain per console)
random_number = random.randint(1, 10000)
np.random.seed(random_number)
print(f"random_number = {random_number}")

iterations = 50000
num_chains = 1

start_time = time.time()
# Only acc_rate, param samples, accepted outputs and the final cohort table
# are used to produce the reported results 
# Random seeds, initial values, proposed-value traces, the total-likelihood
# trace and full timeseries were diagnostic aids during proposal-variance
# tuning (Table S1) -- none are needed to reproduce the reported results, so
# none are saved here.
(all_acc_rate, all_param_samples, _, _,
 all_accepted_outputs, _, _, _,
 _, _, _, _,
 all_cohort_output) = f_MCMC_multiconsole.metropolis_hastings_multichain(
    num_chains, iterations, CA, input_param_dict, real_data_dict, random_number)
elapsed_hours = (time.time() - start_time) / 3600
print(f"Elapsed time: {elapsed_hours:.2f} hours")

#%% SECTION: CHAIN / OUTPUT SETTINGS
# Edit CHAIN_ID before launching each console (e.g. '1_', '2_', ... '11_').
OUTPUT_DIR = r"XXX\Results_multiconsole"
CHAIN_ID = '1_'

os.makedirs(OUTPUT_DIR, exist_ok=True)

#%% SECTION: SAVE - common files
# These are identical across all 11 chains/consoles, so only need saving
# once (not prefixed with CHAIN_ID).
with open(_path("Input_parameters.txt"), "w") as fp:
    # The prior definitions (Table 2): value/lob/upb/std per parameter.
    json.dump(input_param_dict, fp)

with open(_path("Real_data_dict.txt"), "w") as fp:
    # The likelihood target: mean/std/distribution-family per variable
    # (Methods 2.3, Eq. 2).
    json.dump(real_data_dict, fp)

df.to_csv(_path("Real_data_df.csv"), index=False)
# The clinical dataset actually used to build real_data_dict, i.e. the
# output of the (unshared) outlier-removal step -- saved here so the
# likelihood target is traceable even without the original raw data.

#%% SECTION: SAVE - chain-specific files
# One set of these per console, distinguished by the CHAIN_ID prefix.
with open(_path(CHAIN_ID + "elapsed_time.txt"), "w") as fp:
    # Wall-clock runtime for this chain, in hours (Results 3.1.1: "35 +/- 2
    # hours" is the mean/SD of this value across the 11 chains).
    json.dump(elapsed_hours, fp)

with open(_path(CHAIN_ID + "chain_acc_rate.pkl"), 'wb') as f:
    # Scalar acceptance rate for this chain (Table S1; Results 3.1.1:
    # "28 +/- 2%").
    pickle.dump(all_acc_rate, f)

with open(_path(CHAIN_ID + "chain_samples.pkl"), 'wb') as f:
    # Accepted parameter values (the posterior) at every iteration -- one
    # row per iteration, one column per model parameter. Feeds Figure 2
    # (posteriors), Figure 3 (ACF), Figure S4 (parameter correlation
    # matrix).
    pickle.dump(all_param_samples, f)

with open(_path(CHAIN_ID + "chain_discrete.pkl"), 'wb') as f:
    # Accepted scalar output measurements (EF, EDV, SRS, etc.) at every
    # iteration. Feeds Figures 4-6 and Table 3 (virtual vs. clinical
    # distribution comparison).
    pickle.dump(all_accepted_outputs, f)

with open(_path(CHAIN_ID + "chain_output_final.pkl"), 'wb') as f:
    # The accepted parameter values AND output measurements combined, one
    # row per iteration (11 parameters + 13 outputs). This is the virtual
    # cohort itself: after burn-in removal and de-duplication, 
    #it becomes output_data_mcmc.pkl, which apply_CRT.py loads 
    #to run the in silico CRT trial.
    pickle.dump(all_cohort_output, f)
