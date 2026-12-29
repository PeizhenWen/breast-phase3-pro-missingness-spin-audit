# Patient-Reported Outcomes in Phase III Breast Cancer Trials: Attrition, Informative Missingness, Spin, and Regulatory–ESMO-MCBS v2.0 Discordance

Reproducible public-registry harvesting scripts, four-engine statistical analyses in Python 3.10 and R 4.5.3, vector figure-generation code, and frozen summary datasets accompanying the study above. All inputs derive exclusively from open-access ClinicalTrials.gov (API v2), NCBI PubMed, EU EMA EPAR/SmPC Section 5.1, US FDA openFDA/Drugs@FDA USPI Section 14, and official ESMO-MCBS v2.0 scorecard records.

## Key Analytical Modules

1. **Engine 1 — 17-Year Phase III Breast Cancer PRO Census & Dissemination Lag**: Complete ClinicalTrials.gov v2 audit (`406/981` PRO trials, `292,659` participants, 2010–2026) separating Frame A (pre-2025 actual primary completion date, `n = 146`: `62.3%` primary efficacy, `21.2%` dedicated PRO companions; mature `≥36`-month `n = 123`: `23.6%`) from Frame B (all efficacy-published trials across the 406 census, `n = 123`: `27.6% [34/123]` dedicated PRO companions, conditional median lag `18.1` months; `25.8% [23/89]` of non-companion efficacy abstracts mentioning PRO/QoL).
2. **Engine 2 — Longitudinal Randomized-Denominator Coverage & Hypothetical MNAR Stress Testing**: Visit-specific attrition across `24` validated randomized trials (`19,918` participants; late median coverage `40.7%` experimental vs `43.0%` control; late `|ΔCoverage| ≥ 10 pp` in `15.0% [3/20]` longitudinal and `16.7% [4/24]` overall), 18-specification pattern-mixture MNAR harm-threshold stress testing (`0/24` symmetric, `1/24 [4.2%]` moderate asymmetric `−1.0/−0.5 MID`, `6/24 [25.0%]` severe, `11/24 [45.8%]` experimental-only `−1.0/0 MID` with `2/24 [8.3%]` sign flips and conditional `δ* = 1.89 MID`), plus cause-specific sensitivity bounds on `22` flow-aligned trials: while-alive upper-bound coverage (`58.5%/58.0%`) and adverse-event discontinuation-only MNAR (`0/22` across moderate/severe/experimental-only shifts).
3. **Engine 3 — Independent Dual-Engine Operational Framing/Discordance Screening (`n = 52` PRO Abstracts / `48` Unique NCTs)**: Independently decoupled rule engines calibrated against all 52 archived PubMed XMLs (composite operational flag `57.7% [30/52]`, `κ = 0.920`; S1 null-equivalence `44.2% [23/52]`, `κ = 0.923`; S2 global–symptom discordance `26.9% [14/52]`, `κ = 0.952`; S3 completion-rate omission `69.2% [36/52]`, `κ = 1.000`; S4 effect-size/MID omission `11.5% [6/52]`, `κ = 0.598`; S5 MNAR omission `98.1% [51/52]`, `κ = 1.000`).
4. **Engine 4 — Threshold-Explicit Stakeholder Conversion Funnel (`63` ESMO-MCBS v2.0 Scorecards; `50` Non-Curative)**: `56.0% (28/50)` favorable/maintained journal claims → `17.1% (7/41; 26 labels)` EU EMA SmPC Section 5.1 descriptive inclusion → `8.0% (4/50; broad 10.0% [5/50] including OlympiAD toxicity +1)` explicit ESMO-MCBS v2.0 `+1` QoL upgrade → `0.0% (0/44; 26 agents / 28 archived USPI records)` US FDA Section 14 claims, with all six exact pairwise McNemar tests (including non-significant ESMO vs FDA `P = 0.125`) and strict Phase III single-trial sensitivity (`n = 46`, `33` dual-authorized, exploratory `κ = −0.030`).
5. **Independent Dual-Language Verification**: `28/28` exact numerical cross-checks between Python 3.10 and R 4.5.3 (`max_abs_delta = 2.06 × 10⁻⁴`) plus R-primary Cox Schoenfeld global proportional-hazards diagnostic (`P = 0.2324`).

## Contents

### `code/`
- `code/01_download_full_data.py`
- `code/02_analyze_pro_audit.py`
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
3. Execute the data-acquisition, statistical analysis, independent R cross-verification, and vector figure-generation scripts in order:

```bash
python3 code/01_download_full_data.py
python3 code/02_analyze_pro_audit.py && Rscript code/02b_r_cross_verify.R
python3 code/04_make_figures.py
```

## License

Released under the MIT License. See `LICENSE` for details.
