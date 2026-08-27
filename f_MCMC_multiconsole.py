# -*- coding: utf-8 -*-
"""
f_MCMC_multiconsole.py

Core MCMC-Metropolis-Hastings sampler used by run_MCMC_multiconsole.py to
generate the virtual cohort (Methods 2.3-2.4).

WHAT THIS FILE DOES
--------------------
Two functions implement the algorithm described in Methods 2.3-2.4 and
Supplementary Fig. S2:

- metropolis_hastings() --> runs one MCMC-MH chain of `num_samples`
  iterations. At each iteration it:
    1. Evaluates the CircAdapt model at the current state. 
    2. Otherwise, proposes a candidate move via reflective-boundary
       proposal distributions (Fig. S2), evaluates it, and computes the
       Metropolis-Hastings acceptance ratio from the prior and likelihood
       (Eq. 2).
    3. Accepts or rejects the proposal against a Uniform(0,1) draw, and
       records the resulting state's parameters and output measurements,
       this per-iteration record becomes the virtual cohort.
 
- metropolis_hastings_multichain() --> runs `num_chains` independent
  instances of metropolis_hastings() (num_chains=1 per script
  execution in the actual workflow -- see MULTI-CONSOLE WORKFLOW in
  run_MCMC_multiconsole.py), each initialized from a different starting
  point drawn via a scrambled Sobol sequence over the prior bounds
  (Methods 2.4: "different starting points and random seeds").

Six small helper functions support these two:
- gen_prior / gen_prior_normal: uniform and normal prior densities.
- gen_Likelihood: measurement likelihood density (normal or gamma family;
  only the normal family is used by the current real_data_dict).
- gen_proposal_truncnorm_reflective / gen_proposal_norm_reflective:
  reflective-boundary proposal distributions (Fig. S2). The truncated-
  normal variant enforces strictly positive values, so it's used for every
  parameter except dtauAV; dtauAV uses the plain-normal variant because its
  bounds (-0.050 to 0.100) are the only ones that cross zero.
- get_param_values / set_param_values / get_output_values: read/write the
  11 model parameters and unpack the 12 relevant output measurements in a
  single call, replacing what was originally ~90 lines of repeated
  per-parameter assignment scattered across the sampler.


Not runnable standalone -- requires CircAdapt (framework.circadapt.org), f_CA_model.py

@author: Claudia Alessandra Manetti
"""

import numpy as np
import scipy.stats
from scipy.stats import truncnorm, qmc
from circadapt import ModelCrashed
import f_CA_model


#%% SECTION: PRIORS

def gen_prior(x, lb_fact, upb_fact):
    """Uniform prior density: 1/(upb-lob) inside bounds, 0 outside."""
    if lb_fact <= x <= upb_fact:
        if upb_fact - lb_fact != 0:
            prior = 1.0 / (upb_fact - lb_fact)
        else:
            prior = 1.0
    else:
        prior = 0.0
    return prior


def gen_prior_normal(x, mu, sigma):
    """Normal prior density (used only for tcycle, Table 2)."""
    return scipy.stats.norm(mu, sigma).pdf(x)


#%% SECTION: LIKELIHOOD

def gen_Likelihood(x, mean, std_dev, num):
    """Likelihood density for a single measurement (Methods 2.3, Eq. 2).
    num=1: normal distribution. num=2: gamma distribution (unused in the
    current real_data_dict, kept for compatibility)."""
    if num == 1:
        exponent = -0.5 * ((x - mean) / std_dev) ** 2
        prefactor = 1.0 / (np.sqrt(2 * np.pi) * std_dev)
        likelihood = prefactor * np.exp(exponent)

    elif num == 2:
        x = abs(x)
        mean = abs(mean)
        shape = abs((mean / std_dev) ** 2)
        scale = (std_dev ** 2) / mean

        if shape <= 0 or scale <= 0:
            return 0

        prefactor = 1.0 / (scale ** shape * np.math.gamma(shape))
        exponent = (-x / scale) * (1.0 / shape)
        likelihood = prefactor * (x ** (shape - 1)) * np.exp(exponent)

    return likelihood


#%% SECTION: PROPOSAL WITH REFLECTIVE BOUNDARIES
# Reflective boundaries as described in Supplementary Fig. S2: if a proposed
# value falls outside [lo, hi], it is reflected back across the boundary
# rather than resampled, keeping the proposal distribution's variance
# structure intact.

def gen_proposal_truncnorm_reflective(theta_prev, sigma_theta, theta_lo, theta_hi):
    lower_bound = 0  # Ensure only positive values
    upper_bound = np.inf
    a = (lower_bound - theta_prev) / sigma_theta
    b = (upper_bound - theta_prev) / sigma_theta
    theta_prop = truncnorm.rvs(a, b, loc=theta_prev, scale=sigma_theta)

    if np.isscalar(theta_prop):
        if theta_prop > theta_hi:
            theta_prop = 2 * theta_hi - theta_prop
        elif theta_prop < theta_lo:
            theta_prop = 2 * theta_lo - theta_prop
    else:
        too_hi = theta_prop > theta_hi
        too_lo = theta_prop < theta_lo
        theta_prop[too_hi] = 2 * theta_hi[too_hi] - theta_prop[too_hi]
        theta_prop[too_lo] = 2 * theta_lo[too_lo] - theta_prop[too_lo]

    return theta_prop


def gen_proposal_norm_reflective(theta_prev, sigma_theta, theta_lo, theta_hi):
    """
    Proposes a new value of theta given the previous value theta_prev, by
    adding a Gaussian perturbation with standard deviation sigma_theta, then
    reflecting the result back into [theta_lo, theta_hi] if needed.
    """
    theta_prop = np.random.normal(theta_prev, sigma_theta)

    if np.isscalar(theta_prop):
        if theta_prop > theta_hi:
            theta_prop = 2 * theta_hi - theta_prop
        elif theta_prop < theta_lo:
            theta_prop = 2 * theta_lo - theta_prop
    else:
        too_hi = theta_prop > theta_hi
        too_lo = theta_prop < theta_lo
        theta_prop[too_hi] = 2 * theta_hi[too_hi] - theta_prop[too_hi]
        theta_prop[too_lo] = 2 * theta_lo[too_lo] - theta_prop[too_lo]

    return theta_prop


#%% SECTION: SINGLE-CHAIN SAMPLER

# Fixed key order used by get_param_values()/set_param_values() below. Order
# is arbitrary (dict lookups don't depend on it) but must stay consistent
# between the two functions and every call site.
PARAM_KEYS = ('sfact_lv', 'k1_lv', 'facAmref_lv', 'tau1', 'tau2', 'TD',
              'dtauAV', 'sfact_la', 'q0', 'Ls0', 'tcycle')

OUTPUT_KEYS = ('EF', 'EDV', 'ESV', 'SV', 'LAVmax', 'LAres', 'mLAP',
               'Ewave', 'Awave', 'EAratio', 'SRS', 'GLS')


def get_param_values(param_dict, keys=PARAM_KEYS):
    """Reads param_dict[key]['value'] for each key, in PARAM_KEYS order."""
    return tuple(param_dict[k]['value'] for k in keys)


def set_param_values(param_dict, values, keys=PARAM_KEYS):
    """Writes values into param_dict[key]['value'] for each key, in
    PARAM_KEYS order."""
    for k, v in zip(keys, values):
        param_dict[k]['value'] = v


def get_output_values(output_dict, keys=OUTPUT_KEYS):
    """Reads output_dict[key] for each key, in OUTPUT_KEYS order."""
    return tuple(output_dict[k] for k in keys)


def metropolis_hastings(num_samples, real_data, CA, param_dict, init_sfact, init_k1, init_facAmref, init_TD , init_tau1, init_tau2, init_tau, init_sfact_la, init_q0, init_tcycle, init_Ls0):
    """
    Runs a single MCMC-MH chain of length num_samples (Methods 2.3-2.4).

    Returns
    -------
    acc_rate : float -- fraction of proposals accepted
    samples : ndarray -- accepted parameter values per iteration
    samples_crashed : ndarray -- unused, always empty (retained for
        return-signature compatibility with earlier sampler versions)
    tot_likelihood : ndarray -- total likelihood of the accepted state per
        iteration
    acc_discrete : dict -- accepted scalar output measurements per iteration
    acc_timeseries : dict -- accepted waveform data per iteration
    samples_proposed : ndarray -- proposed (not necessarily accepted)
        parameter values per iteration -- diagnostic only, not used
        downstream
    output_prop : ndarray -- proposed output measurements (partial: SV,
        EDV, LAVmax, GLS, SRS, EAratio, LAres) -- diagnostic only, not used
        downstream
    index_it : ndarray -- iteration indices
    output : ndarray -- (it, EF, sfact) tuples, a lightweight trace -- not
        used downstream
    output_final : ndarray -- accepted parameters + full output measurements
        per iteration; this is the virtual cohort table
    """
    acc_proposals = 0
    loc_min = 0

    index_it = []

    # NOTE: using a generator expression here (not `a = b = c = []`), since
    # the latter would make every name point to the SAME list object -- any
    # .append() to one would silently affect all of them.
    samples, output, samples_crashed, samples_proposed = ([] for _ in range(4))

    # Accepted output measurements and timeseries data, one list per variable
    (EF_list, EDV_list, ESV_list, SV_list, Ewave_list, Awave_list, EAratio_list,
     LAres_list, LAVmax_list, mLAP_list, MRsev_list, RF_list, SRS_list, GLS_list,
     nMVC_list, nAVC_list, MVvel_list, AVvel_list, Strain_LVfw_list, Strain_Sept_list,
     Vlv_list, Vla_list, Plv_list, Pla_list) = ([] for _ in range(24))

    tot_likelihood = []


    set_param_values(param_dict, (init_sfact, init_k1, init_facAmref, init_tau1, init_tau2,
                                   init_TD, init_tau, init_sfact_la, init_q0, init_Ls0, init_tcycle))
    acc_ratio =[]
    crash = []
    crash_2 = []
    output_prop = []
    output_final = []
    for it in range(1,num_samples):
        # Step 5.1: Propose new parameter
        print(f"_ITERATION = {it}")
        #try:
        #1) Calculate the model outputs (EF, EDV, etc.) at the current input parameter values
        from circadapt import VanOsta2023
        CA = VanOsta2023()
        CA.run(stable=True)

        try:
            output_current, _= f_CA_model.cardiovascular_model(CA,param_dict)
            crash = 0
            #print('PASSED the current value')
            L_current_SV = gen_Likelihood(output_current['SV'], real_data['SV']['mean'], real_data['SV']['std'],real_data['SV']['dis'])
            L_current_EDV = gen_Likelihood(output_current['EDV'], real_data['EDV']['mean'], real_data['EDV']['std'],real_data['EDV']['dis'])
            L_current_LAVmax = gen_Likelihood(output_current['LAVmax'], real_data['LAVmax']['mean'], real_data['LAVmax']['std'],real_data['LAVmax']['dis'])
           # L_current_GLS = gen_Likelihood(abs(output_current['GLS']), real_data['GLS']['mean'], real_data['GLS']['std'],real_data['GLS']['dis'])
            L_current_SRS = gen_Likelihood(output_current['SRS'], real_data['SRS']['mean'], real_data['SRS']['std'],real_data['SRS']['dis'])
            L_current_EAratio = gen_Likelihood(output_current['EAratio'], real_data['EAratio']['mean'], real_data['EAratio']['std'],real_data['EAratio']['dis'])
            L_current_LAres = gen_Likelihood(output_current['LAres'], real_data['LAres']['mean'], real_data['LAres']['std'],real_data['LAres']['dis'])
            L_current_EF = gen_Likelihood(output_current['EF'], real_data['EF']['mean'], real_data['EF']['std'],real_data['EF']['dis'])
            tot_likelihood_current =  L_current_EDV * L_current_EF * L_current_SRS * L_current_SV * L_current_LAVmax * L_current_EAratio *L_current_LAres

            EF = output_current['EF']
            print(f'EF_current = {EF}')
            EDV = output_current['EDV']
            ESV = output_current['ESV']
            SV = output_current['SV']
            LAVmax = output_current['LAVmax']
            LAres = output_current['LAres']
            mLAP = output_current['mLAP']
            minLAP = output_current['minLAP']
            minLVP = output_current['minLVP']
            LAres = output_current['LAres']
            Ewave = output_current['Ewave']
            Awave = output_current['Awave']
            EAratio = output_current['EAratio']
            SRS = output_current['SRS']
            GLS = output_current['GLS']

        except ModelCrashed:
            crash = 1
            print('crashed the current value')

        if crash == 1 or tot_likelihood_current==0 or EF > 100 or ESV <=0 or minLAP <=0 or minLVP <=0 or GLS > 0:
            print('need to propose a new one')
            acc_rate = 0
            (current_sfact, current_k1, current_facAmref, current_tau1, current_tau2, current_TD,
             current_tau, current_sfact_la, current_q0, current_Ls0, current_tcycle) = get_param_values(param_dict)

            prop_sfact = gen_proposal_truncnorm_reflective(current_sfact, param_dict['sfact_lv']['std'], param_dict['sfact_lv']['lob'], param_dict['sfact_lv']['upb'])
            prop_k1 = gen_proposal_truncnorm_reflective(current_k1, param_dict['k1_lv']['std'], param_dict['k1_lv']['lob'], param_dict['k1_lv']['upb'])
            prop_facAmref = gen_proposal_truncnorm_reflective(current_facAmref, param_dict['facAmref_lv']['std'], param_dict['facAmref_lv']['lob'], param_dict['facAmref_lv']['upb'])
            prop_tau1 = gen_proposal_truncnorm_reflective(current_tau1, param_dict['tau1']['std'], param_dict['tau1']['lob'], param_dict['tau1']['upb'])
            prop_tau2 = gen_proposal_truncnorm_reflective(current_tau2, param_dict['tau2']['std'], param_dict['tau2']['lob'], param_dict['tau2']['upb'])
            prop_TD = gen_proposal_truncnorm_reflective(current_TD, param_dict['TD']['std'], param_dict['TD']['lob'], param_dict['TD']['upb'])
            prop_tcycle = gen_proposal_truncnorm_reflective(current_tcycle, param_dict['tcycle']['std_prop'], param_dict['tcycle']['min'], param_dict['tcycle']['max'])
            prop_q0 = gen_proposal_truncnorm_reflective(current_q0 , param_dict['q0']['std_prop'], param_dict['q0']['lob'], param_dict['q0']['upb'])
            prop_tau = gen_proposal_norm_reflective(current_tau, param_dict['dtauAV']['std'], param_dict['dtauAV']['lob'], param_dict['dtauAV']['upb'])
            prop_sfact_la = gen_proposal_truncnorm_reflective(current_sfact_la, param_dict['sfact_la']['std'], param_dict['sfact_la']['lob'], param_dict['sfact_la']['upb'])
            prop_Ls0 = gen_proposal_truncnorm_reflective(current_Ls0, param_dict['Ls0']['std'], param_dict['Ls0']['lob'], param_dict['Ls0']['upb'])


            set_param_values(param_dict, (prop_sfact, prop_k1, prop_facAmref, prop_tau1, prop_tau2,
                                           prop_TD, prop_tau, prop_sfact_la, prop_q0, prop_Ls0, prop_tcycle))

            # Diagnostic trace of the proposed (not necessarily accepted)
            # parameter values at this iteration; not read by anything
            # downstream (see run_MCMC_multiconsole.py). Note: `it` can
            # repeat across appends within a single chain -- downstream
            # loading scripts drop all rows with a duplicated `it`.
            samples_proposed.append((it, prop_sfact, prop_k1, prop_facAmref, prop_tau1, prop_tau2, prop_TD, prop_tcycle, prop_q0, prop_tau, prop_sfact_la, prop_Ls0)) #current_Aleak

        elif crash == 0:
            print('no crash')
            (current_sfact, current_k1, current_facAmref, current_tau1, current_tau2, current_TD,
             current_tau, current_sfact_la, current_q0, current_Ls0, current_tcycle) = get_param_values(param_dict)

            #2) Calculate the prior and the likelihood of the current parameter

            prior_current_sfact = gen_prior(current_sfact, param_dict['sfact_lv']['lob'], param_dict['sfact_lv']['upb'])
            prior_current_k1 = gen_prior(current_k1, param_dict['k1_lv']['lob'], param_dict['k1_lv']['upb'])
            prior_current_facAmref = gen_prior(current_facAmref, param_dict['facAmref_lv']['lob'], param_dict['facAmref_lv']['upb'])

            prior_current_tau1 = gen_prior(current_tau1, param_dict['tau1']['lob'], param_dict['tau1']['upb'])
            prior_current_tau2 = gen_prior(current_tau2, param_dict['tau2']['lob'], param_dict['tau2']['upb'])
            prior_current_TD = gen_prior(current_TD, param_dict['TD']['lob'], param_dict['TD']['upb'])
            prior_current_q0 = gen_prior(current_q0, param_dict['q0']['lob'], param_dict['q0']['upb'])
            prior_current_tcycle = gen_prior_normal(current_tcycle, param_dict['tcycle']['mean'], param_dict['tcycle']['std'])
            prior_current_tau = gen_prior(current_tau, param_dict['dtauAV']['lob'], param_dict['dtauAV']['upb'])
            prior_current_sfact_la = gen_prior(current_sfact_la, param_dict['sfact_la']['lob'], param_dict['sfact_la']['upb'])
            prior_current_Ls0 = gen_prior(current_Ls0, param_dict['Ls0']['lob'], param_dict['Ls0']['upb'])


            tot_priors_current = prior_current_sfact * prior_current_k1 * prior_current_facAmref * prior_current_tau1 * prior_current_tau2 * prior_current_TD * prior_current_q0 * prior_current_tcycle * prior_current_tau * prior_current_sfact_la * prior_current_Ls0

            #likelihood gamma distribution
            L_current_EF = gen_Likelihood(output_current['EF'], real_data['EF']['mean'], real_data['EF']['std'],real_data['EF']['dis'])
            L_current_SV = gen_Likelihood(output_current['SV'], real_data['SV']['mean'], real_data['SV']['std'],real_data['SV']['dis'])
            L_current_EDV = gen_Likelihood(output_current['EDV'], real_data['EDV']['mean'], real_data['EDV']['std'],real_data['EDV']['dis'])
            L_current_LAVmax = gen_Likelihood(output_current['LAVmax'], real_data['LAVmax']['mean'], real_data['LAVmax']['std'],real_data['LAVmax']['dis'])
            L_current_LAres = gen_Likelihood(output_current['LAres'], real_data['LAres']['mean'], real_data['LAres']['std'],real_data['LAres']['dis'])
            L_current_EAratio = gen_Likelihood(output_current['EAratio'], real_data['EAratio']['mean'], real_data['EAratio']['std'],real_data['EAratio']['dis'])
            L_current_SRS = gen_Likelihood(output_current['SRS'], real_data['SRS']['mean'], real_data['SRS']['std'],real_data['SRS']['dis'])

            tot_likelihood_current =  L_current_EDV * L_current_EF * L_current_SRS * L_current_SV * L_current_LAVmax  * L_current_EAratio  * L_current_LAres #* L_current_DFT* L_current_EF* L_current_LAres* L_current_AEratio * L_current_ESV * L_current_LAVmax


            #3) Propose new input parameter values via the reflective-boundary proposal distributions, centered on the current values
            prop_sfact = gen_proposal_truncnorm_reflective(current_sfact, param_dict['sfact_lv']['std'], param_dict['sfact_lv']['lob'], param_dict['sfact_lv']['upb'])
            prop_k1 = gen_proposal_truncnorm_reflective(current_k1, param_dict['k1_lv']['std'], param_dict['k1_lv']['lob'], param_dict['k1_lv']['upb'])
            prop_facAmref = gen_proposal_truncnorm_reflective(current_facAmref, param_dict['facAmref_lv']['std'], param_dict['facAmref_lv']['lob'], param_dict['facAmref_lv']['upb'])
            prop_tau1 = gen_proposal_truncnorm_reflective(current_tau1, param_dict['tau1']['std'], param_dict['tau1']['lob'], param_dict['tau1']['upb'])
            prop_tau2 = gen_proposal_truncnorm_reflective(current_tau2, param_dict['tau2']['std'], param_dict['tau2']['lob'], param_dict['tau2']['upb'])
            prop_TD = gen_proposal_truncnorm_reflective(current_TD, param_dict['TD']['std'], param_dict['TD']['lob'], param_dict['TD']['upb'])
            prop_tcycle = gen_proposal_truncnorm_reflective(current_tcycle, param_dict['tcycle']['std_prop'], param_dict['tcycle']['min'], param_dict['tcycle']['max'])
            prop_q0 = gen_proposal_truncnorm_reflective(current_q0 , param_dict['q0']['std_prop'], param_dict['q0']['lob'], param_dict['q0']['upb'])
            prop_tau = gen_proposal_norm_reflective(current_tau, param_dict['dtauAV']['std'], param_dict['dtauAV']['lob'], param_dict['dtauAV']['upb'])
            prop_sfact_la = gen_proposal_truncnorm_reflective(current_sfact_la, param_dict['sfact_la']['std'], param_dict['sfact_la']['lob'], param_dict['sfact_la']['upb'])
            prop_Ls0 = gen_proposal_truncnorm_reflective(current_Ls0, param_dict['Ls0']['std'], param_dict['Ls0']['lob'], param_dict['Ls0']['upb'])


            #now I have to update the dictionary keys 'VALUE'with the proposed value
            set_param_values(param_dict, (prop_sfact, prop_k1, prop_facAmref, prop_tau1, prop_tau2,
                                           prop_TD, prop_tau, prop_sfact_la, prop_q0, prop_Ls0, prop_tcycle))

            # Diagnostic trace only (see note on samples_proposed above); not
            # read by anything downstream.
            samples_proposed.append((it, prop_sfact, prop_k1, prop_facAmref, prop_tau1, prop_tau2, prop_TD, prop_tcycle, prop_q0, prop_tau, prop_sfact_la, prop_Ls0))


            try:
                #4) Calculate the hemodynamic parameters with proposed parameters
                from circadapt import VanOsta2023
                CA = VanOsta2023()
                CA.run(stable=True)
                output_proposed, _= f_CA_model.cardiovascular_model(CA, param_dict)
                EF_prop = output_proposed['EF']
                print(f'EF_prop = {EF_prop}')

                SV_prop = output_proposed['SV']
                EDV_prop = output_proposed['EDV']
                ESV_prop = output_proposed['ESV']
                LAVmax_prop = output_proposed['LAVmax']
                GLS_prop = output_proposed['GLS']
                SRS_prop = output_proposed['SRS']
                minLAP_prop = output_proposed['minLAP']
                minLVP_prop = output_proposed['minLVP']
                LAres_prop = output_proposed['LAres']
                EAratio_prop = output_proposed['EAratio']

                output_prop.append((it,SV_prop, EDV_prop, LAVmax_prop, GLS_prop, SRS_prop, EAratio_prop,LAres_prop))
                crash_2 = 0
                #print('PASSED the proposed value_2')
               # if ESV_prop<0:
            except ModelCrashed:
                print('crashed the proposed value')
                crash_2 = 1

            if crash_2 == 1 or EF_prop>100 or ESV_prop <=0 or minLAP_prop <=0 or minLVP_prop <=0 or GLS_prop > 0:
                print('FAIL --> STAY')
                set_param_values(param_dict, (current_sfact, current_k1, current_facAmref, current_tau1,
                                               current_tau2, current_TD, current_tau, current_sfact_la,
                                               current_q0, current_Ls0, current_tcycle))

                from circadapt import VanOsta2023
                CA = VanOsta2023()
                CA.run(stable=True)
                acc_output_list, acc_timeseries_list= f_CA_model.cardiovascular_model(CA,param_dict)

                # Append to lists
                # NOTE: this same 16+8-line bookkeeping block appears again
                # further down (in the crash_2==0 branch's step 10). Both
                # copies are needed: this immediate-reject path and the
                # normal accept/reject path both have to record this
                # iteration's state into the same running lists, which
                # acc_discrete/acc_timeseries (built once, later) wrap by
                # reference -- so every append here is required for those
                # dicts to reflect the complete chain when returned.
                EF  = acc_output_list['EF']
                print(f'EF_stay = {EF}')
                EF_list.append(acc_output_list['EF'])
                EDV_list.append(acc_output_list['EDV'])
                ESV_list.append(acc_output_list['ESV'])
                SV_list.append(acc_output_list['SV'])
                LAVmax_list.append(acc_output_list['LAVmax'])
                LAres_list.append(acc_output_list['LAres'])
                mLAP_list.append(acc_output_list['mLAP'])
                Ewave_list.append(acc_output_list['Ewave'])
                Awave_list.append(acc_output_list['Awave'])
                EAratio_list.append(acc_output_list['EAratio'])
                MRsev_list.append(acc_output_list['MR_sev'])
                RF_list.append(acc_output_list['RF'])
                SRS_list.append(acc_output_list['SRS'])
                GLS_list.append(acc_output_list['GLS'])
                nMVC_list.append(acc_output_list['nMVC'])
                nAVC_list.append(acc_output_list['nAVC'])
                MVvel_list.append(acc_timeseries_list['MVvel'])
                AVvel_list.append(acc_timeseries_list['AVvel'])
                Strain_LVfw_list.append(acc_timeseries_list['Strain_LVfw'])
                Strain_Sept_list.append(acc_timeseries_list['Strain_Sept'])
                Vlv_list.append(acc_timeseries_list['Vlv'])
                Vla_list.append(acc_timeseries_list['Vla'])
                Plv_list.append(acc_timeseries_list['Plv'])
                Pla_list.append(acc_timeseries_list['Pla'])

                EF, EDV, ESV, SV, LAVmax, LAres, mLAP, Ewave, Awave, EAratio, SRS, GLS = get_output_values(acc_output_list)

                # This row (11 parameters + 13 output measurements) is the
                # actual virtual cohort record for this iteration -- after
                # burn-in removal and de-duplication downstream, it becomes
                # a row of output_data_mcmc.pkl, which apply_CRT.py loads.
                output_final.append((it, current_sfact, current_k1, current_facAmref, current_tau1, current_tau2, current_TD, current_tcycle, current_q0, current_tau, current_sfact_la, current_Ls0, EF, EDV, ESV, SV, LAVmax, LAres, mLAP, Ewave, Awave, EAratio, SRS, GLS))

                sfact_yo = param_dict['sfact_lv']['value']
                output.append((it, EF, sfact_yo))

                tot_lihelihood = 0
                samples.append((it, current_sfact, current_k1, current_facAmref, current_tau1, current_tau2, current_TD, current_tcycle, current_q0, current_tau, current_sfact_la, current_Ls0))
            elif crash_2 == 0:
                print('calculate prop')
                #5) Calculate prior and posterior distribution of the proposed parameter

                prior_proposed_sfact = gen_prior(prop_sfact, param_dict['sfact_lv']['lob'], param_dict['sfact_lv']['upb'])
                prior_proposed_k1 = gen_prior(prop_k1, param_dict['k1_lv']['lob'], param_dict['k1_lv']['upb'])
                prior_proposed_facAmref = gen_prior(prop_facAmref, param_dict['facAmref_lv']['lob'], param_dict['facAmref_lv']['upb'])
                prior_proposed_q0 = gen_prior(prop_q0, param_dict['q0']['lob'], param_dict['q0']['upb'])
                prior_proposed_tau1 = gen_prior(prop_tau1, param_dict['tau1']['lob'], param_dict['tau1']['upb'])
                prior_proposed_tau2 = gen_prior(prop_tau2, param_dict['tau2']['lob'], param_dict['tau2']['upb'])
                prior_proposed_TD = gen_prior(prop_TD, param_dict['TD']['lob'], param_dict['TD']['upb'])
                prior_proposed_tcycle = gen_prior_normal(prop_tcycle, param_dict['tcycle']['mean'], param_dict['tcycle']['std'])
                prior_proposed_tau = gen_prior(prop_tau, param_dict['dtauAV']['lob'], param_dict['dtauAV']['upb'])
                prior_proposed_sfact_la = gen_prior(prop_sfact_la, param_dict['sfact_la']['lob'], param_dict['sfact_la']['upb'])
                prior_proposed_Ls0 = gen_prior(prop_Ls0, param_dict['Ls0']['lob'], param_dict['Ls0']['upb'])


                tot_priors_proposal = prior_proposed_sfact * prior_proposed_k1 * prior_proposed_facAmref * prior_proposed_tau1 * prior_proposed_tau2 * prior_proposed_TD * prior_proposed_q0 * prior_proposed_tcycle * prior_proposed_tau * prior_proposed_sfact_la * prior_proposed_Ls0

                #likelihood gamma distribution
                L_proposal_EF = gen_Likelihood(output_proposed['EF'], real_data['EF']['mean'], real_data['EF']['std'],real_data['EF']['dis'])
                L_proposal_SV = gen_Likelihood(output_proposed['SV'], real_data['SV']['mean'], real_data['SV']['std'],real_data['SV']['dis'])
                L_proposal_EDV = gen_Likelihood(output_proposed['EDV'], real_data['EDV']['mean'], real_data['EDV']['std'],real_data['EDV']['dis'])
                L_proposal_LAVmax = gen_Likelihood(output_proposed['LAVmax'], real_data['LAVmax']['mean'], real_data['LAVmax']['std'],real_data['LAVmax']['dis'])
                L_proposal_LAres = gen_Likelihood(output_proposed['LAres'], real_data['LAres']['mean'], real_data['LAres']['std'],real_data['LAres']['dis'])
                L_proposal_EAratio = gen_Likelihood(output_proposed['EAratio'], real_data['EAratio']['mean'], real_data['EAratio']['std'],real_data['EAratio']['dis'])
                L_proposal_SRS = gen_Likelihood(output_proposed['SRS'], real_data['SRS']['mean'], real_data['SRS']['std'],real_data['SRS']['dis'])

                tot_likelihood_proposed =  L_proposal_EDV  * L_proposal_EF * L_proposal_SRS * L_proposal_SV * L_proposal_LAVmax * L_proposal_EAratio * L_proposal_LAres#* L_proposal_DFT *L_proposal_EF  * L_proposal_ESV

                #6) Posterior = prior x likelihood for both the current and proposed parameter set (measurements assumed independent, so likelihoods are multiplied)

                #7) Calculate the acceptance ratio, equal to the ratio of the posteriors
                #ratio = (posterior_proposed / posterior_current)
                # Check for Division by Zero


                unif_sample = np.random.rand()
                posterior_proposed = tot_likelihood_proposed * tot_priors_proposal

                posterior_current = tot_likelihood_current * tot_priors_current
                #print(f"Priors_current = {tot_priors_current}")
                if posterior_current != 0 and not np.isnan(posterior_proposed) and not np.isinf(posterior_proposed):
                    ratio = posterior_proposed / posterior_current
                else:
                    ratio = 0  # Or any other appropriate value to handle division by zero
                    loc_min +=1

                ratio_multiplied = ratio #*tuning_factor
                acceptance_ratio = min(1,ratio_multiplied)
                acc_ratio.append(acceptance_ratio)


                #8) The acceptance ratio is compared to a sample drawn from a uniform(0,1) distribution -- this is where the randomness in Metropolis-Hastings happens


                if unif_sample < acceptance_ratio:

                    set_param_values(param_dict, (prop_sfact, prop_k1, prop_facAmref, prop_tau1, prop_tau2,
                                                   prop_TD, prop_tau, prop_sfact_la, prop_q0, prop_Ls0, prop_tcycle))


                    tot_lihelihood = tot_likelihood_proposed

                    acc_proposals += 1
                    a_r = acc_proposals / num_samples #acc_rate
                    print(f"acc_rate = {a_r}")
                    print("---->ACCEPTED!")
                    print(f"tot_lihelihood = {tot_lihelihood}")
                    from circadapt import VanOsta2023
                    CA = VanOsta2023()
                    CA.run(stable=True)
                    acc_output_list, acc_timeseries_list= f_CA_model.cardiovascular_model(CA,param_dict)
                    index_it.append(it)
                    EF, EDV, ESV, SV, LAVmax, LAres, mLAP, Ewave, Awave, EAratio, SRS, GLS = get_output_values(acc_output_list)
                    print(f'EF_acc_curr = {EF}')

                    sfact_yo = param_dict['sfact_lv']['value']
                    output.append((it, EF, sfact_yo))
                else:

                    #if the proposed sample are rejected, the chain does 'not move' meaning that the current value stay the same
                    set_param_values(param_dict, (current_sfact, current_k1, current_facAmref, current_tau1,
                                                   current_tau2, current_TD, current_tau, current_sfact_la,
                                                   current_q0, current_Ls0, current_tcycle))


                    tot_lihelihood = tot_likelihood_current
                    print("----------------->FAIL!")
                    from circadapt import VanOsta2023
                    CA = VanOsta2023()
                    CA.run(stable=True)
                    acc_output_list, acc_timeseries_list= f_CA_model.cardiovascular_model(CA,param_dict)
                    index_it.append(it)
                    EF, EDV, ESV, SV, LAVmax, LAres, mLAP, Ewave, Awave, EAratio, SRS, GLS = get_output_values(acc_output_list)
                    print(f'EF_acc_curr = {EF}')

                    sfact_yo = param_dict['sfact_lv']['value']
                    output.append((it, EF, sfact_yo))


                #9) To evaluate the efficiency of the algorithm, the acceptance rate is computed: how many samples are accepted in respect to all the samples that were drawn along the chain
                acc_rate = acc_proposals / num_samples

                #10) Calculate the simulated measurement relative to the accepted samples --> this step is required since we are not aiming to do parameter estimation but generating virtual cohort
                # Append to lists
                # NOTE: duplicate of the immediate-reject branch's append
                # block above (see note there) -- both are needed so
                # acc_discrete/acc_timeseries reflect every iteration
                # regardless of which branch it took.
                EF_list.append(acc_output_list['EF'])
                EDV_list.append(acc_output_list['EDV'])
                ESV_list.append(acc_output_list['ESV'])
                SV_list.append(acc_output_list['SV'])
                LAVmax_list.append(acc_output_list['LAVmax'])
                LAres_list.append(acc_output_list['LAres'])
                mLAP_list.append(acc_output_list['mLAP'])
                Ewave_list.append(acc_output_list['Ewave'])
                Awave_list.append(acc_output_list['Awave'])
                EAratio_list.append(acc_output_list['EAratio'])
                MRsev_list.append(acc_output_list['MR_sev'])
                RF_list.append(acc_output_list['RF'])
                SRS_list.append(acc_output_list['SRS'])
                GLS_list.append(acc_output_list['GLS'])
                nMVC_list.append(acc_output_list['nMVC'])
                nAVC_list.append(acc_output_list['nAVC'])
                MVvel_list.append(acc_timeseries_list['MVvel'])
                AVvel_list.append(acc_timeseries_list['AVvel'])
                Strain_LVfw_list.append(acc_timeseries_list['Strain_LVfw'])
                Strain_Sept_list.append(acc_timeseries_list['Strain_Sept'])
                Vlv_list.append(acc_timeseries_list['Vlv'])
                Vla_list.append(acc_timeseries_list['Vla'])
                Plv_list.append(acc_timeseries_list['Plv'])
                Pla_list.append(acc_timeseries_list['Pla'])


                # Assign lists to the output_data dictionary
                acc_timeseries = {
                    'AVvel': AVvel_list,
                    'MVvel': MVvel_list,
                    'Strain_LVfw': Strain_LVfw_list,
                    'Strain_Sept': Strain_Sept_list,
                    'Vlv': Vlv_list,
                    'Vla': Vla_list,
                    'Plv': Plv_list,
                    'Pla': Pla_list,

                }

                acc_discrete = {
                    'index_it': index_it,
                    'EF': EF_list,
                    'EDV': EDV_list,
                    'ESV': ESV_list,
                    'Ewave': Ewave_list,
                    'Awave': Awave_list,
                    'EAratio': EAratio_list,
                    'LAres':LAres_list,
                    'LAVmax': LAVmax_list,
                    'mLAP': mLAP_list,
                    'MR_sev': MRsev_list,
                    'RF': RF_list,
                    'SRS': SRS_list,
                    'GLS': GLS_list,
                    'nMVC': nMVC_list,
                    'nAVC': nAVC_list,
                    'SV': SV_list,

                }

            index_it.append(it)
            # 12) Save the samples of both parameters for parameter estimation
            samples.append((it, current_sfact, current_k1, current_facAmref, current_tau1, current_tau2, current_TD, current_tcycle, current_q0, current_tau, current_sfact_la, current_Ls0)) #current_Aleak

            tot_likelihood.append(tot_lihelihood)


    return acc_rate, np.array(samples), np.array(samples_crashed), np.array(tot_likelihood), acc_discrete, acc_timeseries, np.array(samples_proposed),np.array(output_prop), np.array(index_it), np.array(output), np.array(output_final)


#%% SECTION: MULTI-CHAIN WRAPPER

def metropolis_hastings_multichain(num_chains, num_samples, CA, input_param_dict, real_data, random_number):
    """
    Runs num_chains independent MCMC-MH chains (Methods 2.4), each starting
    from a different point drawn via a scrambled Sobol sequence over the
    prior bounds (num_chains=1 per script execution in the actual
    multi-console workflow; see run_MCMC_multiconsole.py).
    """
    all_acc_rate = []
    all_samples = []
    all_samples_crashed = []
    all_timeseries = []
    all_discrete = []
    all_randomseed = []
    all_tot_likelihood = []
    all_samples_proposed = []
    all_init_values = []
    all_output_proposed = []
    all_index_it = []
    all_out = []
    all_out_final = []

    for chain_idx in range(num_chains):
        seed = random_number
        np.random.seed(seed)
        num_points = 1024
        print(f"random seed = {random_number}")
        print(f"chain_ids = {chain_idx}")

        # Generate Sobol sequence points (scrambled) over each parameter's
        # prior bounds, and draw one starting value per parameter from it.
        D = len(input_param_dict)
        sobol_engine = qmc.Sobol(d=D, scramble=True, seed=seed)
        sobol_sample = sobol_engine.random(num_points)
        init_values = []
        init_values_1 = []

        for i, (param_name, param_info) in enumerate(input_param_dict.items()):
            if param_name == 'tcycle':
                init_value = np.random.normal(input_param_dict['tcycle']['mean'], input_param_dict['tcycle']['std'])
            else:
                lob = param_info['lob']
                upb = param_info['upb']
                column = sobol_sample[:, i]
                scaled_column = lob + (upb - lob) * column
                init_value = scaled_column[np.random.randint(0, num_points)]
            init_values_1.append(init_value)

        # Order must match the key order in input_param_dict
        init_sfact = init_values_1[0]
        init_k1 = init_values_1[1]
        init_facAmref = init_values_1[2]
        init_tau1 = init_values_1[3]
        init_tau2 = init_values_1[4]
        init_TD = init_values_1[5]
        init_tau = init_values_1[6]
        init_sfact_la = init_values_1[7]
        init_q0 = init_values_1[8]
        init_Ls0 = init_values_1[9]
        init_tcycle = init_values_1[10]

        init_values.append((init_sfact, init_k1, init_facAmref, init_tau1, init_tau2, init_TD,
                             init_tcycle, init_q0, init_tau, init_sfact_la, init_Ls0))

        (acc_rate, samples, samples_crashed, tot_likelihood, acc_dis, acc_ts_values,
         sample_proposed, out_proposed, index_it, out, out_final) = metropolis_hastings(
            num_samples, real_data, CA, input_param_dict, init_sfact, init_k1, init_facAmref,
            init_TD, init_tau1, init_tau2, init_tau, init_sfact_la, init_q0, init_tcycle, init_Ls0)

        all_samples.append(samples)
        all_samples_array = np.array(all_samples)
        all_samples_crashed.append(samples_crashed)
        all_samples_crashed_array = np.array(all_samples_crashed)
        all_discrete.append(acc_dis)
        all_timeseries.append(acc_ts_values)
        all_tot_likelihood.append(tot_likelihood)
        all_acc_rate.append(acc_rate)
        all_randomseed.append(random_number)
        all_samples_proposed.append(sample_proposed)
        all_samples_prop_array = np.array(all_samples_proposed)
        all_init_values.append(init_values)
        all_output_proposed.append(out_proposed)
        all_index_it.append(index_it)
        all_out.append(out)
        all_out_final.append(out_final)

    return (np.array(all_acc_rate), all_samples_array, all_samples_crashed_array, all_timeseries,
            all_discrete, np.array(all_randomseed), np.array(all_tot_likelihood), all_samples_prop_array,
            np.array(all_init_values), np.array(all_output_proposed), np.array(all_index_it),
            np.array(all_out), np.array(all_out_final))
