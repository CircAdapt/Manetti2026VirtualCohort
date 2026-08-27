# -*- coding: utf-8 -*-
"""
load_multiconsole.py

Expects N sets of chain-specific files and the common files saved by
run_MCMC_multiconsole.py (chain_samples.pkl, chain_acc_rate.pkl,
chain_discrete.pkl, chain_output_final.pkl per chain; Input_parameters.txt,
Real_data_dict.txt, Real_data_df.csv common to all chains) to be present
in FOLDER_PATH under filenames "{1..11}_chain_*".

Reloads the N saved MCMC chains, removes burn-in and saves the accepted
virtual cohort as output_data_mcmc.pkl
(the file apply_CRT.py expects as input). Also reproduces two of the
reported convergence/representativeness diagnostics: ACF (Figure 3) and
Wasserstein distance vs. clinical data (Table 4).


@author: Claudia Alessandra Manetti
"""

import os
import json
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wasserstein_distance
from statsmodels.graphics.tsaplots import plot_acf

FOLDER_PATH = r"XXX\Results_multiconsole"
N_CONSOLES = 11
N_BURNIN = 10000  # first 20% of 50,000 iterations (Methods 2.4)
REPRESENTATIVE_CHAIN = 1  # arbitrary; "a single chain was selected at
                          # random for the representativeness assessment"

# Column order matches the tuple order in samples.append()/
# output_final.append() in f_MCMC_multiconsole.py.
PARAM_COLUMNS = ['it', 'sfact_lv', 'k1_lv', 'facAmref_lv', 'tau1', 'tau2',
                 'TD', 'tcycle', 'q0', 'dtauAV', 'sfact_la', 'Ls0']
OUTPUT_COLUMNS = PARAM_COLUMNS + ['EF', 'EDV', 'ESV', 'SV', 'LAVmax', 'LAres',
                                   'mLAP', 'Ewave', 'Awave', 'EAratio', 'SRS', 'GLS']
PARAM_KEYS = ['sfact_lv', 'k1_lv', 'facAmref_lv', 'tau1', 'tau2', 'TD',
              'dtauAV', 'sfact_la', 'q0', 'Ls0', 'tcycle']
LIKELIHOOD_COLS = ["EDV", "EF", "SV", "EAratio", "LAres", "LAVmax", "SRS", "GLS"]


#%% SECTION: FUNCTIONS

def _path(filename):
    return os.path.join(FOLDER_PATH, filename)


def unpack_samples(samples_array, columns):
    """Converts the ndarray returned by metropolis_hastings() (via
    the multichain wrapper) into a DataFrame with named columns, matching
    PARAM_COLUMNS/OUTPUT_COLUMNS order."""
    return pd.DataFrame(samples_array[0], columns=columns)


def clean_chain(df):
    """Drops rows with a duplicated `it` (an iteration recorded more than
    once -- see the note on samples_proposed in f_MCMC_multiconsole.py)
    and removes the first N_BURNIN rows."""
    duplicated = df[df.duplicated(subset='it', keep=False)].index
    df = df.drop(index=duplicated)
    df = df.iloc[N_BURNIN:]
    df.reset_index(drop=True, inplace=True)
    return df


#%% SECTION: LOAD COMMON FILES
with open(_path("Input_parameters.txt"), "r") as fp:
    input_param_dict = json.load(fp)

with open(_path("Real_data_dict.txt"), "r") as fp:
    real_data_dict = json.load(fp)

df_real = pd.read_csv(_path("Real_data_df.csv"))

#%% SECTION: LOAD AND CLEAN EACH CHAIN
console_samples = {}    # accepted parameter values (posterior), per chain
console_output = {}     # accepted parameters + outputs combined, per chain
console_acc_rate = {}   # scalar acceptance rate, per chain

for i in range(1, N_CONSOLES + 1):
    with open(_path(f"{i}_chain_samples.pkl"), 'rb') as f:
        df = unpack_samples(pickle.load(f), PARAM_COLUMNS)
        console_samples[i] = clean_chain(df)

    with open(_path(f"{i}_chain_output_final.pkl"), 'rb') as f:
        df = unpack_samples(pickle.load(f), OUTPUT_COLUMNS)
        console_output[i] = clean_chain(df)

    with open(_path(f"{i}_chain_acc_rate.pkl"), 'rb') as f:
        console_acc_rate[i] = pickle.load(f)

print("Acceptance rate per chain:", {i: round(float(r), 3) for i, r in console_acc_rate.items()})
print(f"Mean acceptance rate: {np.mean(list(console_acc_rate.values())):.3f} "
      f"+/- {np.std(list(console_acc_rate.values())):.3f}  (Results 3.1.1: 28 +/- 2%)")

#%% SECTION: SAVE ACCEPTED COHORT (output_data_mcmc.pkl)
df_virtual = console_output[REPRESENTATIVE_CHAIN]
with open(_path("output_data_mcmc.pkl"), 'wb') as f:
    pickle.dump(df_virtual, f)

#%% SECTION: FIGURE 3 -- ACF (all 11 chains, one figure per chain)
# All 11 chains were examined individually as part of the multi-start
# convergence assessment (Methods 2.4); the manuscript's Figure 3 shows
# one representative chain (REPRESENTATIVE_CHAIN), but every chain's ACF
# was generated during analysis.
os.makedirs(_path("figures_ACF"), exist_ok=True)
COLORS_11 = ['blue', 'dodgerblue', 'red', 'mediumturquoise', 'magenta', 'gold',
             'black', 'salmon', 'brown', 'darkorange', 'hotpink']

for chain_id, color in zip(console_samples, COLORS_11):
    fig, axes = plt.subplots(3, 4, figsize=(15, 9))
    axes = axes.flatten()
    for i, param in enumerate(PARAM_KEYS):
        plot_acf(console_samples[chain_id][param], lags=1000, alpha=0.05, ax=axes[i], color=color)
        axes[i].set_title(param)
        axes[i].set_xlabel('Lag')
        axes[i].set_ylabel('Autocorrelation')
    for j in range(len(PARAM_KEYS), len(axes)):
        fig.delaxes(axes[j])
    fig.suptitle(f'Chain {chain_id}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(_path("figures_ACF"), f'chain_{chain_id}_ACF.svg'), format='svg')

#%% SECTION: TABLE 4 -- DISTRIBUTION SIMILARITY (Wasserstein distance)
# Wasserstein distance (in each variable's own units) between the clinical
# and virtual cohorts; works directly on the samples, so isn't thrown off
# by n=181 (clinical) vs n~9910 (virtual) the way a KS-test p-value would
# be.
dist_results = []
for c in LIKELIHOOD_COLS:
    x = df_real[c].dropna().values
    y = df_virtual[c].dropna().values

    w = wasserstein_distance(x, y)
    pooled_sd = np.sqrt(((len(x) - 1) * np.var(x, ddof=1) + (len(y) - 1) * np.var(y, ddof=1))
                         / (len(x) + len(y) - 2))
    w_norm = w / pooled_sd

    dist_results.append({"Variable": c, "Wasserstein": w, "Wasserstein_norm_SD": w_norm})

df_dist = pd.DataFrame(dist_results)
print("\n=== Table 4: distribution similarity (clinical vs virtual) ===")
print(df_dist.to_string(index=False))
df_dist.to_csv(_path("table4_distribution_similarity.csv"), index=False)