#!/usr/bin/env Rscript
# Phase III Breast Cancer PRO Audit — Independent R 4.5.3 Cross-Verification of Python Stage 1 Four-Engine Pipeline
# Verifies:
#   1. Cox PH (with exact Schoenfeld PH global & covariate tests!) on time-to-PRO-publication
#   2. Zou (2004) Modified Poisson Regression with exact HC0 Huber-White sandwich SEs (PRO Spin & Non-Publication)
#   3. Closed-Form Delta-Adjusted Pattern-Mixture MNAR Harm-Threshold Tipping-Point counts & shifted differences
#   4. Inter-Engine Cohen's kappa, 4-Way Fleiss' kappa, Mann-Whitney U (open-label vs blinded attrition), and Exact McNemar tests
# Uses ONLY pre-installed packages in the configured R_LIBS_USER library path (NEVER modifies shared env!)

suppressPackageStartupMessages({
  library(jsonlite)
  library(survival)
  library(sandwich)
  library(lmtest)
})

args_all <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args_all, value = TRUE)
script_dir <- if (length(file_arg) > 0) dirname(normalizePath(gsub("~\\+~", " ", sub("^--file=", "", file_arg[1])))) else getwd()
base_dir <- normalizePath(file.path(script_dir, ".."), mustWork = FALSE)
res_dir  <- file.path(base_dir, "results")
ver_dir  <- file.path(base_dir, "environment")

py      <- fromJSON(file.path(res_dir, "master_results.json"))
df_cox  <- read.csv(file.path(res_dir, "cox_pro_pub_lag_dataset.csv"), stringsAsFactors = FALSE)
df_elig <- read.csv(file.path(res_dir, "ctgov_completed_elig_dataset.csv"), stringsAsFactors = FALSE)
df_mnar <- read.csv(file.path(res_dir, "ctgov_mnar_tipping_point_trials.csv"), stringsAsFactors = FALSE)
df_spin <- read.csv(file.path(res_dir, "pro_spin_verbatim_ledger.csv"), stringsAsFactors = FALSE)
df_ct   <- read.csv(file.path(res_dir, "ctgov_429_p3_pro_census.csv"), stringsAsFactors = FALSE)
df_sc   <- read.csv(file.path(res_dir, "esmo_fda_ema_concordance_63.csv"), stringsAsFactors = FALSE, na.strings = c("NA", ""))

# 1. Cox PH + Schoenfeld PH test
cph <- coxph(Surv(t_pro_pcd_mo, e_pro_pcd) ~ is_industry + is_open_label + is_metastatic + is_large,
             data = df_cox, ties = "efron")
zph <- cox.zph(cph)
cox_ind_hr <- unname(exp(coef(cph)["is_industry"]))
cox_met_hr <- unname(exp(coef(cph)["is_metastatic"]))
schoenfeld_global_p <- unname(zph$table["GLOBAL", "p"])

# 2. Zou (2004) Modified Poisson (HC0)
m_nopro <- glm(no_pro_pub ~ is_industry + is_open_label + is_metastatic + is_large,
               data = df_elig, family = poisson(link = "log"))
ct_nopro <- coeftest(m_nopro, vcov = vcovHC(m_nopro, type = "HC0"))

m_spin <- glm(C_major_spin ~ is_industry + is_open_label + is_metastatic + post_sisaqol,
              data = df_spin, family = poisson(link = "log"))
ct_spin <- coeftest(m_spin, vcov = vcovHC(m_spin, type = "HC0"))

# 3. Exact Delta-Adjusted Pattern-Mixture MNAR Harm-Threshold Crossing in R
pm_test_r <- function(N1, n1, m1, sd1, N0, n0, m0, sd0, d1, d0) {
  p1 <- min(max(n1 / N1, 1e-6), 1.0)
  p0 <- min(max(n0 / N0, 1e-6), 1.0)
  miss1 <- 1.0 - p1; miss0 <- 1.0 - p0
  diff <- (m1 + miss1 * d1) - (m0 + miss0 * d0)
  v1 <- (sd1^2) / n1 + (miss1 * (1 - miss1) * d1^2) / N1
  v0 <- (sd0^2) / n0 + (miss0 * (1 - miss0) * d0^2) / N0
  se <- sqrt(max(v1 + v0, 1e-12))
  list(diff = diff, se = se, ci_hi = diff + 1.96 * se)
}
elig_m <- df_mnar[df_mnar$obs_maint_or_fav == 1, ]
flips_asym50 <- 0L
flips_asym0  <- 0L
max_mnar_diff <- 0.0
for (i in seq_len(nrow(elig_m))) {
  r <- elig_m[i, ]
  r50 <- pm_test_r(r$N_exp, r$n_exp_late, r$m1_late_h, r$sd1_late,
                   r$N_ctrl, r$n_ctrl_late, r$m0_late_h, r$sd0_late,
                   -1.0 * r$mid_prim, -0.5 * r$mid_prim)
  r0  <- pm_test_r(r$N_exp, r$n_exp_late, r$m1_late_h, r$sd1_late,
                   r$N_ctrl, r$n_ctrl_late, r$m0_late_h, r$sd0_late,
                   -1.0 * r$mid_prim, 0.0)
  if (r50$ci_hi < 0) flips_asym50 <- flips_asym50 + 1L
  if (r0$ci_hi  < 0) flips_asym0  <- flips_asym0  + 1L
  max_mnar_diff <- max(max_mnar_diff, abs((r50$diff / r$mid_prim) - r$asym50_1mid_diff_mid))
}

# 4. Exact Signed Primary-to-PRO Lag, Mann-Whitney U, Cohen's kappa, Mutually Evaluable Fleiss' kappa & McNemar tests
eff_pairs <- df_ct[df_ct$has_eff_pub == 1 & df_ct$e_pro_after_eff == 1, ]
med_lag_r <- median(eff_pairs$t_pro_after_eff_mo)
n_neg_lag_r <- sum(eff_pairs$t_pro_after_eff_mo < 0)

ol_d <- df_mnar$abs_diff_comp_pp_raw[df_mnar$is_open_label == 1]
bl_d <- df_mnar$abs_diff_comp_pp_raw[df_mnar$is_open_label == 0]
mw_ol_p_r <- wilcox.test(ol_d, bl_d, exact = FALSE, correct = TRUE)$p.value

cohen_k_r <- function(a, b) {
  po <- mean(a == b)
  pe <- mean(a == 1) * mean(b == 1) + mean(a == 0) * mean(b == 0)
  (po - pe) / (1 - pe)
}
k_major_r <- cohen_k_r(df_spin$A_major_spin, df_spin$B_major_spin)
k_s3_r    <- cohen_k_r(df_spin$A_S3, df_spin$B_S3)

# While-alive & AE-discontinuation cause-specific MNAR verification (22 flow-aligned trials)
wa_sub <- elig_m[!is.na(elig_m$dw_death_exp) & !is.na(elig_m$dw_death_ctrl), ]
wa_s01_r <- 0L
wa_s05_r <- 0L
ae_s05_r <- 0L
for (i in seq_len(nrow(wa_sub))) {
  r <- wa_sub[i, ]
  Na1 <- max(r$N_exp - r$dw_death_exp, r$n_exp_late)
  Na0 <- max(r$N_ctrl - r$dw_death_ctrl, r$n_ctrl_late)
  rwa1 <- pm_test_r(Na1, r$n_exp_late, r$m1_late_h, r$sd1_late,
                    Na0, r$n_ctrl_late, r$m0_late_h, r$sd0_late,
                    -1.0 * r$mid_prim, -0.5 * r$mid_prim)
  rwa5 <- pm_test_r(Na1, r$n_exp_late, r$m1_late_h, r$sd1_late,
                    Na0, r$n_ctrl_late, r$m0_late_h, r$sd0_late,
                    -1.0 * r$mid_prim, 0.0)
  if (rwa1$ci_hi < 0) wa_s01_r <- wa_s01_r + 1L
  if (rwa5$ci_hi < 0) wa_s05_r <- wa_s05_r + 1L
  p1_ae <- min(r$dw_ae_exp / r$N_exp, max(0.0, 1.0 - r$n_exp_late / r$N_exp))
  p0_ae <- min(r$dw_ae_ctrl / r$N_ctrl, max(0.0, 1.0 - r$n_ctrl_late / r$N_ctrl))
  d1 <- -1.0 * r$mid_prim
  df_ae <- (r$m1_late_h + p1_ae * d1) - r$m0_late_h
  se_ae <- sqrt(max((r$sd1_late^2) / r$n_exp_late + (p1_ae * (1 - p1_ae) * d1^2) / r$N_exp + (r$sd0_late^2) / r$n_ctrl_late, 1e-12))
  if (df_ae + 1.96 * se_ae < 0) ae_s05_r <- ae_s05_r + 1L
}

nc <- df_sc[df_sc$is_noncur_rct == 1, ]
nc_dual <- nc[nc$is_dual_authorized == 1, ]
nc_ema  <- nc[nc$is_ema_evaluable == 1, ]
nc_fda  <- nc[nc$is_fda_evaluable == 1, ]

mat4 <- as.matrix(nc_dual[, c("journal_claims_fav_or_maint", "esmo_qol_credit", "ema_smpc51_substantive", "fda_uspi14_pro")])
N <- nrow(mat4); M <- ncol(mat4)
n1 <- rowSums(mat4); n0 <- M - n1
Pbar <- mean((n1 * (n1 - 1) + n0 * (n0 - 1)) / (M * (M - 1)))
p1 <- sum(n1) / (N * M); Pe <- p1^2 + (1 - p1)^2
fleiss_dual_r <- (Pbar - Pe) / (1 - Pe)

mat4_broad <- as.matrix(nc_dual[, c("journal_claims_fav_or_maint", "esmo_qol_credit_broad", "ema_smpc51_substantive", "fda_uspi14_pro")])
n1b <- rowSums(mat4_broad); n0b <- M - n1b
Pbar_b <- mean((n1b * (n1b - 1) + n0b * (n0b - 1)) / (M * (M - 1)))
p1b <- sum(n1b) / (N * M); Peb <- p1b^2 + (1 - p1b)^2
fleiss_dual_broad_r <- (Pbar_b - Peb) / (1 - Peb)

# Strict Phase III single-trial sensitivity (n=46, 33 dual, incl. INAVO120 ID 475)
nc_p3 <- nc[(nc$phase_raw == "Phase III" | as.character(nc$scorecard_id) == "475") & !grepl("pooled", nc$trial_name, ignore.case = TRUE), ]
nc_p3_dual <- nc_p3[nc_p3$is_dual_authorized == 1, ]
mat4_p3 <- as.matrix(nc_p3_dual[, c("journal_claims_fav_or_maint", "esmo_qol_credit", "ema_smpc51_substantive", "fda_uspi14_pro")])
n1p <- rowSums(mat4_p3); n0p <- M - n1p
Pbar_p <- mean((n1p * (n1p - 1) + n0p * (n0p - 1)) / (M * (M - 1)))
p1p <- sum(n1p) / (nrow(mat4_p3) * M); Pep <- p1p^2 + (1 - p1p)^2
fleiss_p3_dual_r <- (Pbar_p - Pep) / (1 - Pep)

k_j_ema_r <- cohen_k_r(nc_ema$journal_claims_fav_or_maint, nc_ema$ema_smpc51_substantive)

mcnemar_exact_r <- function(a, b) {
  n10 <- sum(a == 1 & b == 0)
  n01 <- sum(a == 0 & b == 1)
  if ((n10 + n01) > 0) binom.test(min(n10, n01), n10 + n01, 0.5)$p.value else 1.0
}
mc_je_p    <- mcnemar_exact_r(nc$journal_claims_fav_or_maint, nc$esmo_qol_credit)
mc_jeb_p   <- mcnemar_exact_r(nc$journal_claims_fav_or_maint, nc$esmo_qol_credit_broad)
mc_jema_p  <- mcnemar_exact_r(nc_ema$journal_claims_fav_or_maint, nc_ema$ema_smpc51_substantive)
mc_jf_p    <- mcnemar_exact_r(nc_fda$journal_claims_fav_or_maint, nc_fda$fda_uspi14_pro)
mc_eema_p  <- mcnemar_exact_r(nc_ema$esmo_qol_credit, nc_ema$ema_smpc51_substantive)
mc_efda_p  <- mcnemar_exact_r(nc_fda$esmo_qol_credit, nc_fda$fda_uspi14_pro)
mc_ef_p    <- mcnemar_exact_r(nc_dual$ema_smpc51_substantive, nc_dual$fda_uspi14_pro)

deltas <- list(
  eff_to_pro_med_lag_diff   = abs(round(med_lag_r, 1) - py$engine1_census_and_lag$publication_lag$median_observed_eff_to_pro_lag_mo),
  eff_to_pro_neg_lag_diff   = abs(n_neg_lag_r - py$engine1_census_and_lag$publication_lag$n_negative_eff_to_pro_lags),
  cox_industry_hr_diff      = abs(cox_ind_hr - py$engine1_census_and_lag$publication_lag$cox_pcd_to_pro_pub$is_industry$HR),
  cox_metastatic_hr_diff    = abs(cox_met_hr - py$engine1_census_and_lag$publication_lag$cox_pcd_to_pro_pub$is_metastatic$HR),
  pois_nopro_ind_aRR_diff   = abs(exp(ct_nopro["is_industry", 1]) - py$engine1_census_and_lag$publication_lag$poisson_no_pro_pub$terms$is_industry$aRR),
  pois_nopro_ind_se_diff    = abs(ct_nopro["is_industry", 2] - py$engine1_census_and_lag$publication_lag$poisson_no_pro_pub$terms$is_industry$se_hc0),
  pois_nopro_large_aRR_diff = abs(exp(ct_nopro["is_large", 1]) - py$engine1_census_and_lag$publication_lag$poisson_no_pro_pub$terms$is_large$aRR),
  pois_spin_ind_aRR_diff    = abs(exp(ct_spin["is_industry", 1]) - py$engine3_spin_and_paradox$poisson_major_spin$terms$is_industry$aRR),
  pois_spin_ind_se_diff     = abs(ct_spin["is_industry", 2] - py$engine3_spin_and_paradox$poisson_major_spin$terms$is_industry$se_hc0),
  mnar_asym50_flips_diff    = abs(flips_asym50 - py$engine2_attrition_and_mnar$mnar_reversals$asym50_1mid_n),
  mnar_asym0_flips_diff     = abs(flips_asym0 - py$engine2_attrition_and_mnar$mnar_reversals$asym0_1mid_n),
  mnar_shifted_mid_max_diff = max_mnar_diff,
  mnar_wa_s01_diff          = abs(wa_s01_r - py$engine2_attrition_and_mnar$mnar_reversals$while_alive_upper_bound_22$wa_s01_cross_n),
  mnar_wa_s05_diff          = abs(wa_s05_r - py$engine2_attrition_and_mnar$mnar_reversals$while_alive_upper_bound_22$wa_s05_cross_n),
  mnar_ae_s05_diff          = abs(ae_s05_r - py$engine2_attrition_and_mnar$mnar_reversals$ae_discontinuation_cause_specific_22$ae_s05_cross_n),
  cohen_kappa_major_diff    = abs(round(k_major_r, 4) - py$engine3_spin_and_paradox$inter_engine_kappa$Composite_Major_Spin$kappa),
  cohen_kappa_s3_diff       = abs(round(k_s3_r, 4) - py$engine3_spin_and_paradox$inter_engine_kappa$S3_attrition_omitted$kappa),
  fleiss_kappa_dual_diff    = abs(round(fleiss_dual_r, 4) - py$engine4_regulatory_concordance$concordance$primary_4way_fleiss_kappa_dual_evaluable),
  fleiss_kappa_broad_diff   = abs(round(fleiss_dual_broad_r, 4) - py$engine4_regulatory_concordance$concordance$broad_5of50_sensitivity$fleiss_kappa_4way_dual),
  fleiss_kappa_p3_dual_diff = abs(round(fleiss_p3_dual_r, 4) - py$engine4_regulatory_concordance$concordance$phase3_only_sensitivity$fleiss_kappa_4way_dual),
  kappa_j_ema_eval_diff     = abs(round(k_j_ema_r, 4) - py$engine4_regulatory_concordance$concordance$kappa_journal_vs_ema51$kappa),
  mcnemar_j_esmo_p_diff     = abs(mc_je_p - py$engine4_regulatory_concordance$concordance$mcnemar_journal_vs_esmo$p_exact),
  mcnemar_j_esmo_broad_diff = abs(mc_jeb_p - py$engine4_regulatory_concordance$concordance$broad_5of50_sensitivity$mcnemar_journal_vs_esmo$p_exact),
  mcnemar_j_ema_p_diff      = abs(mc_jema_p - py$engine4_regulatory_concordance$concordance$mcnemar_journal_vs_ema51$p_exact),
  mcnemar_j_fda_p_diff      = abs(mc_jf_p - py$engine4_regulatory_concordance$concordance$mcnemar_journal_vs_fda14$p_exact),
  mcnemar_esmo_ema_p_diff   = abs(mc_eema_p - py$engine4_regulatory_concordance$concordance$mcnemar_esmo_vs_ema51$p_exact),
  mcnemar_esmo_fda_p_diff   = abs(mc_efda_p - py$engine4_regulatory_concordance$concordance$mcnemar_esmo_vs_fda14$p_exact),
  mcnemar_ema_fda_p_diff    = abs(mc_ef_p - py$engine4_regulatory_concordance$concordance$mcnemar_ema51_vs_fda14$p_exact)
)
max_delta <- max(unlist(deltas))

out <- list(
  r_version = R.version.string,
  n_dual_language_checks = length(deltas),
  eff_to_pro_n_pairs = nrow(eff_pairs),
  eff_to_pro_median_lag_mo = med_lag_r,
  eff_to_pro_n_negative_lags = n_neg_lag_r,
  mw_open_label_vs_blind_p = mw_ol_p_r,
  cox_schoenfeld_global_p = schoenfeld_global_p,
  cox_schoenfeld_by_cov = as.list(zph$table[, "p"]),
  cox_industry_hr = cox_ind_hr,
  cox_metastatic_hr = cox_met_hr,
  pois_nopro_industry_aRR = unname(exp(ct_nopro["is_industry", 1])),
  pois_nopro_large_aRR = unname(exp(ct_nopro["is_large", 1])),
  pois_spin_industry_aRR = unname(exp(ct_spin["is_industry", 1])),
  mnar_asym50_flips = flips_asym50,
  mnar_asym0_flips = flips_asym0,
  mnar_wa_s01_cross = wa_s01_r,
  mnar_wa_s05_cross = wa_s05_r,
  mnar_ae_s05_cross = ae_s05_r,
  cohen_kappa_major = k_major_r,
  cohen_kappa_s3 = k_s3_r,
  n_dual_evaluable = nrow(nc_dual),
  n_ema_evaluable = nrow(nc_ema),
  n_fda_evaluable = nrow(nc_fda),
  fleiss_kappa_4way_dual = fleiss_dual_r,
  fleiss_kappa_4way_dual_broad = fleiss_dual_broad_r,
  fleiss_kappa_p3_dual = fleiss_p3_dual_r,
  kappa_journal_vs_ema_eval = k_j_ema_r,
  mcnemar_j_esmo_p = mc_je_p,
  mcnemar_j_esmo_broad_p = mc_jeb_p,
  mcnemar_j_ema_p = mc_jema_p,
  mcnemar_j_fda_p = mc_jf_p,
  mcnemar_esmo_ema_p = mc_eema_p,
  mcnemar_esmo_fda_p = mc_efda_p,
  mcnemar_ema_fda_p = mc_ef_p,
  abs_deltas_vs_python = deltas,
  max_abs_delta = max_delta,
  cross_verify_pass = (max_delta < 1e-3)
)

write_json(out, file.path(res_dir, "r_cross_verification.json"), auto_unbox = TRUE, pretty = TRUE, digits = 8)
capture.output(sessionInfo(), file = file.path(ver_dir, "r_session_info.txt"))

cat("================ PHASE III BREAST CANCER PRO AUDIT R 4.5.3 CROSS-VERIFICATION ================\n")
cat(sprintf("Cox PH Schoenfeld global P = %.4f\n", schoenfeld_global_p))
for (nm in names(deltas)) {
  cat(sprintf("  %-26s : %.2e\n", nm, deltas[[nm]]))
}
cat(sprintf("MAX ABS DELTA: %.2e | PASS (<1e-3): %s\n", max_delta, out$cross_verify_pass))
if (!out$cross_verify_pass) quit(status = 1)
