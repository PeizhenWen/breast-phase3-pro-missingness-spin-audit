# Patient-Reported Outcomes in Phase III Breast Cancer Trials: Attrition, Informative Missingness, Spin, and Regulatory–ESMO-MCBS v2.0 Discordance

Reproducible registry-harvesting scripts, four-engine statistical analyses (publication lag, longitudinal completion attrition and MNAR tipping-point reversals, verbatim PRO spin audit, and four-way FDA/EMA/ESMO-MCBS v2.0 concordance) in Python and R, figure-generation code, and frozen summary tables accompanying the study above. All inputs derive exclusively from open-access ClinicalTrials.gov, PubMed, FDA, EMA, and ESMO-MCBS public records.

## Contents

### `code/`
- `code/01_download_full_data.py`
- `code/02_analyze_b18.py`
- `code/02b_r_cross_verify.R`
- `code/04_make_figures.py`
- `code/tnr_nogrid_mpl.py`

### `results/`
- `results/cox_pro_pub_lag_dataset.csv`
- `results/ctgov_429_p3_pro_census.csv`
- `results/ctgov_completed_elig_dataset.csv`
- `results/ctgov_longitudinal_attrition_trajectories.csv`
- `results/ctgov_mnar_arm_audit.csv`
- `results/ctgov_mnar_tipping_point_trials.csv`
- `results/esmo_fda_ema_concordance_63.csv`
- `results/master_results.json`
- `results/multiverse_18_mnar_specs.csv`
- `results/pro_spin_verbatim_ledger.csv`
- `results/r_cross_verification.json`

### `environment/`
- `environment/manifest_sha256.json`
- `environment/python_environment.txt`
- `environment/r_session_info.txt`

## Reproduction

1. Install the Python and R dependencies recorded in `environment/python_environment.txt` and `environment/r_session_info.txt`.
2. Verify file integrity against `environment/manifest_sha256.json`.
3. Execute the data-acquisition, statistical analysis, cross-verification, and figure-generation scripts in order:

```bash
python3 code/01_download_full_data.py
python3 code/02_analyze_b18.py && Rscript code/02b_r_cross_verify.R
python3 code/04_make_figures.py
```

## License

Released under the MIT License. See `LICENSE` for details.
