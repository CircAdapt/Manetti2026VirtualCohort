# CircAdapt/Manetti2026InSilicoTrialPacingTherapy

Code accompanying Manetti et al., *"In silico trial of pacing therapy in a
virtual heart failure cohort: a proof-of-concept study"*.

A Bayesian MCMC virtual cohort is generated from clinical echocardiographic
summary statistics using the CircAdapt cardiovascular model, then used to
run an *in silico* CRT trial.

## Abstract

**Background and Objective:** Virtual cohorts enable simulation of diverse
cardiovascular patients while accounting for individual variability. These
*in silico* cohorts support efficient, safe trials, provide mechanistic
insights, and can guide therapies such as cardiac resynchronization therapy
(CRT). This study aims to generate a virtual CRT candidate cohort from
sparse clinical data and demonstrate its use in an *in silico* CRT trial to
explore heterogeneity in patient responses and identify key determinants
of CRT outcomes.

**Methods:** Pre-CRT echocardiographic data from 181 patients were used to
generate a virtual cohort via the MCMC Metropolis-Hastings algorithm
combined with the CircAdapt hemodynamic model. Cohort representativeness
was assessed by comparing distribution shapes and ranges with the clinical
data and by examining parameter relationships through scatterplot
matrices. Virtual CRT was simulated by pacing interventions, and acute
percentage changes in LV end-systolic volume (LVESV) were evaluated.
Patients were stratified into quartiles based on LVESV reduction to
investigate functional determinants of CRT response.

**Results:** A total of 50,000 simulations were performed across 11
independent Markov chains (acceptance rate 28 +/- 2%). All chains
converged to consistent posterior distributions. Autocorrelation function
values approached zero within approximately 600 lags for most parameters,
with slower mixing observed for a subset of parameters indicating limited
identifiability. Global longitudinal strain, septal rebound stretch (SRS),
and maximal left atrial volume (LAVmax) distributions were well
reproduced. Extreme clinical values were underrepresented for end-diastolic
volume >270 ml, ejection fraction <15%, stroke volume >90 ml, and
transmitral E/A ratio >2.5. Left atrial reservoir strain >40% was more
prevalent in the virtual cohort. Distribution shapes largely matched
clinical data, with the exception of LAVmax, which showed a bimodal
pattern. Correlations between clinical measurements were preserved. After
CRT simulation, non-responders (Q1) exhibited a median LVESV change of
-1.40%, whereas responders (Q4) showed 4.27%. The median mean left atrial
pressure was higher in Q1 than in Q4 (10 vs 4.5 mmHg). The median SRS was
lower in Q1 compared with Q4 (0.18% vs 3.85%).

**Conclusion:** This proof-of-concept study shows that Bayesian inference
combined with the CircAdapt cardiovascular modeling framework enables
generation of virtual CRT candidate cohorts that capture real-world
interpatient variability of phenotype. In the *in silico* trial, response
patterns were consistent with clinical observations, with greater SRS and
lower mLAP associated with better response. This outcome highlights the
potential of virtual cohorts for therapy response prediction and
optimization of clinical trials.

To generate the virtual cohort, you need:
- `run_MCMC_multiconsole.py` -- entry point; defines the priors and
  likelihood target and runs one MCMC chain. Run N times in parallel
  (separate consoles, different `CHAIN_ID` and seed each time) to
  reproduce N chains.
- `f_MCMC_multiconsole.py` -- the MCMC-Metropolis-Hastings sampler.
- `f_CA_model.py` -- sets CircAdapt's input parameters and derives the
  clinical-equivalent output measurements from the simulation.
- `load_multiconsole_diagnostics.py` -- reloads the N chains, removes
  burn-in, saves the accepted cohort, and
  reproduces the ACF and distribution-similarity (Wasserstein distance)
  diagnostics.

To run the *in silico* CRT trial on the resulting cohort, you additionally
need:
- `apply_CRT.py` -- applies the CRT intervention to each unique virtual
  patient and reproduces the Q1-vs-Q4 quartile analysis, including the
  boxplots (Figures 8-9) and the Mann-Whitney U / rank-biserial effect
  size tables (Tables 4-5).

This repository requires [CircAdapt](https://framework.circadapt.org/)
(framework version 2311 / release `1.0.0b2311`), and the clinical dataset
is not included (ethics approval does not permit sharing patient-level
data). `run_MCMC_multiconsole.py` expects a CSV with the columns listed in
its header, with outliers already removed per the manuscript's Methods.

Please check [CircAdapt Framework](https://framework.circadapt.org/) for
updates on the CircAdapt model and additional information.

Further instructions are provided in the respective files.
