source("code/figures/gallery_v1/kit.R")
source("code/figures/gallery_v1/common.R")
OUT <- "manuscript/paper_2026-12/panel_gallery_v2"
MG <- path.expand(Sys.getenv("R1_MG", "~/r1-gaia-data/ml/gallerydata_v2"))
MCHK <- fromJSON(file.path(MG, "checks.json"), simplifyVector = TRUE)
rm2 <- function(f) read_csv(file.path(MG, f), show_col_types = FALSE, guess_max = 1e6)

METH_COL <- c(paper = NAVY, plate = CRIM, gbm = TEAL, cnn = PURP, base = GREY2)
METH_LAB <- c(paper = "Fixed-rate score", plate = "Plate-model score", gbm = "Gradient boosting on top",
              cnn = "Convolutional network on top", base = "Baseline")
FEAT_LAB <- c(
  soft_26 = "Star: share of detections flagged as blends", soft_23 = "Star: share with a large radial correction",
  e_ffrac = "Same exposure: share of other stars faint", scode = "Plate series", margin = "Plate limit minus star magnitude",
  near_lim_frac = "Star: share of detections near the limit", rej_suspected_defect = "Star: share rejected as defects",
  g_minus_ref = "Gaia G minus plate magnitude", ns_ffrac = "Same night and series: share faint",
  n_ffrac = "Same night: share of other stars faint", med_err = "Star: median DASCH error", year = "Year",
  r = "Distance from plate centre", n_ncov = "Same night: other stars covered", rej_blend_c = "Star: share of Case C blends",
  e_dres = "Same exposure: mean offset of other stars", ref = "Star's plate magnitude",
  n_dres = "Same night: mean offset of other stars", r_rel = "Distance from centre / plate radius",
  soft_20 = "Star: share of Case B blends", soft_14 = "Star: share at the plate edge", season_c = "Season (cosine)",
  season_s = "Season (sine)", rej_blend_bc = "Star: share of Case B/C blends", ns_dres = "Same night and series: mean offset")
FEAT_FAM <- function(f) dplyr::case_when(
  grepl("^(soft_|rej_|near_lim|med_err|g_minus|ref$)", f) ~ "The star (crowding, flags)",
  grepl("^(e_|ns_|n_|p_)", f) ~ "Other stars on the same plates",
  TRUE ~ "The plate (depth, position, series, date)")
FAM_COL <- c("The star (crowding, flags)" = PURP, "Other stars on the same plates" = TEAL,
             "The plate (depth, position, series, date)" = NAVY)

signed0 <- function(x) { r <- round(x); ifelse(r == 0, "0", sprintf("%+d", as.integer(r))) }
