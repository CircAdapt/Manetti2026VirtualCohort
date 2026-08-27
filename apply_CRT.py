# -*- coding: utf-8 -*-
# -*- coding: utf-8 -*-
"""
apply_CRT.py

Applies the virtual CRT intervention (Methods 2.5) to every unique virtual
patient in the accepted MCMC cohort: sets septal and interventricular
activation delay to 0 ms and fixes the atrioventricular delay to 120 ms,
via f_CA_model.cardiovascular_model_crt() (requires CircAdapt -- see
f_CA_model.py header for the dependency note).

Input: output_data_mcmc.pkl (the accepted virtual cohort, produced from
the saved MCMC chains -- see run_MCMC_multiconsole.py).
Output: input_space_pcon.pkl, output_space_baseline_pcon.pkl,
output_space_crt_pcon.pkl, the Q1-vs-Q4 boxplots (Figures 8-9), and the
Q1-vs-Q4 Mann-Whitney U / rank-biserial effect size tables (Tables 4-5).

Patients are split into quartiles by acute % LVESV decrease following CRT;
Q1 (lowest decrease) vs Q4 (highest decrease) are compared.


@author: Claudia Alessandra Manetti
"""
import os
import time
import pickle
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from circadapt import VanOsta2023, ModelCrashed
import f_CA_model
import matplotlib.pyplot as plt
import seaborn as sns


FOLDER_PATH = r"XXX\Results_multiconsole"

#%% SECTION: LOAD ACCEPTED COHORT
with open(os.path.join(FOLDER_PATH, "output_data_mcmc.pkl"), 'rb') as f:
    df_output_final = pickle.load(f)

# Drop the `it` column before de-duplicating, since it differs for every
# row and would otherwise prevent duplicate parameter sets from being
# recognised as duplicates.
df_output_unique = df_output_final.iloc[:, 1:].drop_duplicates()
df_output_unique.reset_index(drop=True, inplace=True)

#%% SECTION: APPLY CRT TO EACH UNIQUE VIRTUAL PATIENT
sz = len(df_output_unique)

final_df_baseline = pd.DataFrame()
final_df_crt = pd.DataFrame()
crash_indices = []

start_time = time.time()
for i in range(sz):
    df_patient = df_output_unique.iloc[i]
    print(f"Processing patient {i}")

    CA = VanOsta2023()
    CA.run(stable=True)

    try:
        (df_output_baseline, df_output_crt,
         output_data_timeseries_baseline, output_data_timeseries_crt) = f_CA_model.cardiovascular_model_crt(CA, df_patient, i)
        final_df_baseline = pd.concat([final_df_baseline, df_output_baseline])
        final_df_crt = pd.concat([final_df_crt, df_output_crt])
    except ModelCrashed:
        print(f"Model crashed for patient {i}. Filling with NaN.")
        nan_baseline = pd.DataFrame([[float('nan')] * len(df_output_baseline.columns)], columns=df_output_baseline.columns)
        nan_crt = pd.DataFrame([[float('nan')] * len(df_output_crt.columns)], columns=df_output_crt.columns)
        final_df_baseline = pd.concat([final_df_baseline, nan_baseline])
        final_df_crt = pd.concat([final_df_crt, nan_crt])
        crash_indices.append(i)

elapsed_hours = (time.time() - start_time) / 3600
print(f"Elapsed time: {elapsed_hours:.2f} hours")

#%% SECTION: FILTER CRASHED / NON-PHYSIOLOGICAL PATIENTS
# In case CRT simulation crashes for a given patient, this step removes
# that patient (and any with mLAP > 50 mmHg) from the final cohort, so a
# crash anywhere in the loop doesn't invalidate patients that ran fine.
df_input = df_output_unique.drop(crash_indices)

# Remove crashed patients (NaN LVEF), then physiologically implausible
# ones (mLAP > 50 mmHg), keeping all three tables aligned by index.
indices_with_nan = final_df_baseline[final_df_baseline['EF'].isna()].index
final_df_baseline_nonan = final_df_baseline.drop(indices_with_nan)
final_df_crt_nonan = final_df_crt.drop(indices_with_nan)
df_input_nonan = df_input.drop(indices_with_nan)

indices_to_remove = final_df_baseline_nonan[final_df_baseline_nonan['mLAP'] > 50].index
df_input_final = df_input_nonan.drop(indices_to_remove)
df_baseline_final = final_df_baseline_nonan.drop(indices_to_remove)
df_crt_final = final_df_crt_nonan.drop(indices_to_remove)

#%% SECTION: SAVE
with open(os.path.join(FOLDER_PATH, 'input_space_pcon.pkl'), 'wb') as f:
    pickle.dump(df_input_final, f)

with open(os.path.join(FOLDER_PATH, 'output_space_baseline_pcon.pkl'), 'wb') as f:
    pickle.dump(df_baseline_final, f)

with open(os.path.join(FOLDER_PATH, 'output_space_crt_pcon.pkl'), 'wb') as f:
    pickle.dump(df_crt_final, f)

#%% SECTION: QUARTILE ANALYSIS (Figures 8-9)
# Patients are split into quartiles by acute % LVESV decrease following
# CRT (Methods 2.5). Q1 (lowest decrease, non-responders) is compared
# against Q4 (highest decrease, responders).
df_analysis = df_baseline_final.copy()
df_analysis['Percentage_Decrease'] = ((df_baseline_final['ESV'] - df_crt_final['ESV'])
                                       / df_baseline_final['ESV']) * 100
df_analysis['Quartile'] = pd.qcut(df_analysis['Percentage_Decrease'], q=4,
                                   labels=['Q1', 'Q2', 'Q3', 'Q4'])

q1_indices = df_analysis[df_analysis['Quartile'] == 'Q1'].index
q4_indices = df_analysis[df_analysis['Quartile'] == 'Q4'].index
QUARTILE_COLORS = {'Q1': 'gold', 'Q4': 'limegreen'}

# Figure 7: baseline functional measurements, Q1 vs Q4 (Table 4)
functional_features = {
    'mLAP': 'mLAP [mmHg]', 'SRS': 'SRS [%]', 'EF': 'EF [%]', 'EDV': 'EDV [ml]',
    'GLS': 'GLS [%]', 'LAVmax': 'LAVmax [ml]', 'LAres': 'LAS(r) [%]'
}
combined_functional = pd.concat([
    df_analysis.loc[q1_indices].assign(category='Q1'),
    df_analysis.loc[q4_indices].assign(category='Q4'),
])
fig, axes = plt.subplots(2, 4, figsize=(15, 10))
axes = axes.flatten()
for i, (feature, xlabel) in enumerate(functional_features.items()):
    sns.boxplot(x='category', y=feature, data=combined_functional, palette=QUARTILE_COLORS, ax=axes[i])
    axes[i].set_title(xlabel, fontsize=14, fontweight='bold')
for j in range(len(functional_features), len(axes)):
    fig.delaxes(axes[j])
plt.tight_layout()
plt.savefig(os.path.join(FOLDER_PATH, 'figure8_functional_Q1_vs_Q4.png'), dpi=300)

# Figure 8: underlying tissue parameters, Q1 vs Q4 (Table 5)
tissue_features = {
    'sfact_lv': 'SfAct LV [kPa]', 'k1_lv': 'k1 LV [-]', 'facAmref_lv': 'fac AmRef LV [-]',
    'tau1': 'tau1 [s]', 'tau2': 'tau2 [s]', 'dtauAV': 'dTauAV [s]', 'TD': 'TD [s]',
    'Ls0': 'Ls0 [um]', 'sfact_la': 'SfAct LA [kPa]', 'q0': 'CO [L/min]', 'tcycle': 'tcycle [s]'
}
combined_tissue = pd.concat([
    df_input_final.loc[q1_indices].assign(category='Q1'),
    df_input_final.loc[q4_indices].assign(category='Q4'),
])
fig, axes = plt.subplots(3, 4, figsize=(15, 10))
axes = axes.flatten()
for i, (feature, xlabel) in enumerate(tissue_features.items()):
    sns.boxplot(x='category', y=feature, data=combined_tissue, palette=QUARTILE_COLORS, ax=axes[i])
    axes[i].set_title(xlabel, fontsize=14, fontweight='bold')
for j in range(len(tissue_features), len(axes)):
    fig.delaxes(axes[j])
plt.tight_layout()
plt.savefig(os.path.join(FOLDER_PATH, 'figure9_tissue_Q1_vs_Q4.png'), dpi=300)
    
    
    
#%% SECTION: TABLES 4-5 -- Q1 vs Q4 EFFECT SIZES (Mann-Whitney U + rank-biserial r)

def rank_biserial_r(u_stat, n1, n2):
    """Rank-biserial correlation as effect size for Mann-Whitney U test.
    r = 1 - (2U / n1*n2); |r| <0.10 negligible, 0.10-0.30 small,
    0.30-0.50 medium, >0.50 large."""
    return 1 - (2 * u_stat) / (n1 * n2)


def effect_magnitude(r):
    ar = abs(r)
    return ('large' if ar > 0.5 else 'medium' if ar > 0.3
            else 'small' if ar > 0.1 else 'negligible')


def q1_q4_table(df_q1, df_q4, features, labels):
    rows = []
    for f in features:
        v1 = df_q1[f].dropna().values
        v4 = df_q4[f].dropna().values
        u_stat, p_val = mannwhitneyu(v1, v4, alternative='two-sided')
        r = rank_biserial_r(u_stat, len(v1), len(v4))
        rows.append({
            'Parameter': labels[f],
            'Q1 Median [IQR]': f"{np.median(v1):.2f} [{np.percentile(v1,75)-np.percentile(v1,25):.2f}]",
            'Q4 Median [IQR]': f"{np.median(v4):.2f} [{np.percentile(v4,75)-np.percentile(v4,25):.2f}]",
            'U statistic': f'{u_stat:.0f}',
            'p-value': f'{p_val:.4f}' if p_val >= 0.0001 else '<0.0001',
            '|r|': f'{abs(r):.3f}',
            'Magnitude': effect_magnitude(r),
        })
    return pd.DataFrame(rows)


# Unit fix: sfact_lv and sfact_la are stored in Pa -- convert to kPa so
# values match Table 2/5. Only converts if values are clearly in Pa.
df_input_kpa = df_input_final.copy()
for col in ['sfact_lv', 'sfact_la']:
    if df_input_kpa[col].max() > 1000:
        df_input_kpa[col] = df_input_kpa[col] / 1000

table4 = q1_q4_table(df_analysis.loc[q1_indices], df_analysis.loc[q4_indices],
                      list(functional_features), functional_features)
table5 = q1_q4_table(df_input_kpa.loc[q1_indices], df_input_kpa.loc[q4_indices],
                      list(tissue_features), tissue_features)

print("\n=== Table 4: Q1 vs Q4 output measurements ===")
print(table4.to_string(index=False))
print("\n=== Table 5: Q1 vs Q4 tissue parameters ===")
print(table5.to_string(index=False))

table4.to_csv(os.path.join(FOLDER_PATH, 'table4_Q1_Q4_output.csv'), index=False)
table5.to_csv(os.path.join(FOLDER_PATH, 'table5_Q1_Q4_tissue.csv'), index=False)