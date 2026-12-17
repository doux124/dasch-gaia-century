p01 <- function() {
  d <- rm2("plate_metrics.csv") %>%
    mutate(label = recode(model, global = "One rate for every plate", v3_table = "Rate table: series, 2-yr bin, depth",
                          ml_plate_only = "Learned, plate features only", ml = "Learned plate model"),
           label = factor(label, levels = rev(label)), col = ifelse(model == "ml", CRIM, NAVY))
  stopifnot(nrow(d) == 4, abs(d$within_star_auc[d$model == "ml"] - MCHK$plate_within_auc_ml) < 1e-9,
            abs(d$within_star_auc[d$model == "v3_table"] - MCHK$plate_within_auc_v3) < 1e-9,
            abs(d$log_loss[d$model == "ml"] - MCHK$plate_logloss_ml) < 1e-9)
  if (!"auc_lo" %in% names(d)) d$auc_lo <- d$auc_hi <- d$within_star_auc
  ggplot(d, aes(within_star_auc, label)) +
    annotate("rect", xmin = -Inf, xmax = Inf, ymin = c(0.5, 2.5), ymax = c(1.5, 3.5), fill = BAND) +
    geom_vline(xintercept = 0.5, linetype = "dashed", colour = GREY2, linewidth = 0.3) +
    geom_segment(aes(x = 0.5, xend = within_star_auc, yend = label, colour = col), linewidth = 0.5) +
    geom_errorbarh(aes(xmin = auc_lo, xmax = auc_hi, colour = col), height = 0.25, linewidth = 0.3) +
    geom_point(aes(colour = col), size = 1.8) +
    geom_text(aes(label = sprintf("%.2f", within_star_auc), colour = col), nudge_y = 0.32) +
    geom_text(aes(x = 1.13, label = sprintf("%.3f", log_loss)), hjust = 1) +
    annotate("text", 1.13, 4.62, hjust = 1, colour = GREY2, label = "Log loss") +
    annotate("text", 0.52, 4.62, hjust = 0, colour = GREY2, label = "Chance") +
    scale_colour_identity() +
    scale_x_continuous(limits = c(0.42, 1.14), breaks = seq(0.5, 1, 0.1), expand = expansion(0)) +
    scale_y_discrete(expand = expansion(add = c(0.6, 0.85))) +
    labs(x = "Faint plates ranked above normal ones (median AUC per star)", y = NULL) +
    theme(axis.line.y = element_blank(), axis.ticks.y = element_blank())
}
p01_save <- function() save_panel(p01(), "MP01", HALF, 4.6)

p02 <- function() {
  d <- rm2("plate_calibration.csv")
  stopifnot(nrow(d) == 20)
  ggplot(d, aes(p, y)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = GREY2, linewidth = 0.3) +
    annotate("text", 0.0016, 0.0024, angle = 45, hjust = 0, colour = GREY2, label = "Equal") +
    geom_line(colour = CRIM, linewidth = 0.4) + geom_point(colour = CRIM, size = 1.1) +
    scale_x_log10(breaks = c(0.001, 0.01, 0.1, 1), labels = c("0.001", "0.01", "0.1", "1")) +
    scale_y_log10(breaks = c(0.001, 0.01, 0.1, 1), labels = c("0.001", "0.01", "0.1", "1")) +
    annotate("text", 0.0008, 0.8, hjust = 0, vjust = 1, lineheight = 1.15,
             label = sprintf("Held-out stars, %s plates\n20 bins of equal size", comma0(sum(d$n)))) +
    labs(x = "Predicted chance the plate shows the star faint", y = "Observed share faint")
}
p02_save <- function() save_panel(p02(), "MP02", ONE3, 5.6)

p03 <- function() {
  d <- rm2("plate_leak.csv") %>% filter(where %in% c("in", "out")) %>%
    mutate(where = factor(recode(where, `in` = "In eclipse", out = "Out of eclipse"), levels = c("In eclipse", "Out of eclipse"))) %>%
    pivot_longer(c(obs, pred), names_to = "what", values_to = "v") %>%
    mutate(what = recode(what, obs = "Observed", pred = "Plate model"))
  stopifnot(abs(MCHK$leak_obs_in - d$v[d$where == "In eclipse" & d$what == "Observed"]) < 1e-9)
  ggplot(d, aes(where, 100 * v, fill = what)) +
    geom_col(position = position_dodge(0.75), width = 0.7) +
    geom_text(aes(label = sprintf("%.0f%%", 100 * v), colour = what), position = position_dodge(0.75), vjust = -0.4,
              show.legend = FALSE) +
    scale_fill_manual(values = c(Observed = NAVY, `Plate model` = CRIM), name = NULL) +
    scale_colour_manual(values = c(Observed = NAVY, `Plate model` = CRIM)) +
    scale_y_continuous(limits = c(0, 45), expand = expansion(c(0, 0.02))) +
    annotate("text", 2.45, 44, hjust = 1, vjust = 1, lineheight = 1.15, colour = GREY2,
             label = sprintf("%s plate-detected\neclipsing binaries", MCHK$leak_n_stars)) +
    labs(x = NULL, y = "Plates showing the star faint (%)")
}
p03_save <- function() save_panel(p03(), "MP03", ONE3, 5.6)

p04 <- function() {
  d <- rm2("plate_importance_top.csv") %>% head(15) %>%
    mutate(lab = FEAT_LAB[feature], fam = FEAT_FAM(feature), lab = factor(lab, levels = rev(lab)))
  stopifnot(!any(is.na(d$lab)))
  ggplot(d, aes(100 * gain, lab, fill = fam)) +
    geom_col(width = 0.7) +
    scale_fill_manual(values = FAM_COL, name = NULL) +
    scale_x_continuous(expand = expansion(c(0, 0.05))) +
    guides(fill = guide_legend(ncol = 1)) +
    labs(x = "Share of the model's split gain (%)", y = NULL) +
    theme(axis.line.y = element_blank(), axis.ticks.y = element_blank())
}
p04_save <- function() save_panel(p04(), "MP04", HALF, 7.2)

p05 <- function() {
  d <- rm2("plate_magtails.csv") %>%
    mutate(lab = recode(errors, dasch_err = "DASCH errors", star_mad = "Each star's own scatter",
                        ml_quantiles = "Learned plate-model quantiles"),
           lab = factor(lab, levels = c("DASCH errors", "Each star's own scatter", "Learned plate-model quantiles")),
           col = ifelse(errors == "ml_quantiles", CRIM, NAVY))
  stopifnot(nrow(d) == 3, abs(d$frac_abs_z_gt3[d$errors == "ml_quantiles"] - MCHK$mag_gt3_ml) < 1e-9)
  ggplot(d, aes(lab, 100 * frac_abs_z_gt3)) +
    geom_hline(yintercept = 0.27, linetype = "dashed", colour = GREY2, linewidth = 0.3) +
    geom_col(aes(fill = col), width = 0.6) +
    annotate("label", 3.5, 0.27, hjust = 1, colour = GREY2, label = "Gaussian, 0.27%", fill = alpha("white", 0.9),
             border.colour = NA, label.r = unit(0.08, "lines"), label.padding = unit(0.12, "lines"), size = GT) +
    geom_text(aes(label = sprintf("%.1f%%", 100 * frac_abs_z_gt3), colour = col), vjust = -0.4) +
    scale_fill_identity() + scale_colour_identity() +
    scale_x_discrete(labels = function(x) gsub(" (?=[^ ]+$)", "\n", x, perl = TRUE)) +
    scale_y_continuous(limits = c(0, 5.4), expand = expansion(c(0, 0.02))) +
    labs(x = NULL, y = "Residuals beyond 3 sigma (%)")
}
p05_save <- function() save_panel(p05(), "MP05", ONE3, 5.6)

p06 <- function() {
  r <- rm2("examples_rows.csv")
  ex <- rm2("examples_stars.csv")
  ctl <- ex %>% filter(role == "control")
  pick <- ctl$id[1]
  ref <- ctl$ref[ctl$id == pick]
  g <- r %>% filter(id == pick, lim >= ref + 0.5) %>%
    mutate(faint = !det | mag > ref + 0.75, y = ifelse(det, mag - ref, lim - ref))
  auc <- with(g, { o <- rank(p_faint); (sum(o[faint]) - sum(faint) * (sum(faint) + 1) / 2) / (sum(faint) * sum(!faint)) })
  ggplot(g, aes(year, y)) +
    geom_point(data = g %>% filter(det), aes(colour = p_faint), size = 0.55, alpha = 0.9) +
    geom_point(data = g %>% filter(!det), aes(colour = p_faint), shape = 6, size = 0.8, stroke = 0.35) +
    scale_colour_gradientn(colours = c(LGREY, GOLD, CRIM), limits = c(0, 1), name = "Predicted chance of a faint plate") +
    scale_y_reverse() +
    annotate("text", 1957, min(g$y), hjust = 0, vjust = 1, colour = GREY2, lineheight = 1.15,
             label = sprintf("Constant control star (Gaia DR4)\n%s covered plates, %.0f%% faint\nwithin-star AUC %.2f",
                             comma0(nrow(g)), 100 * mean(g$faint), auc)) +
    guides(colour = guide_colourbar(barheight = unit(0.18, "cm"), barwidth = unit(3, "cm"), title.vjust = 0.9)) +
    labs(x = "Year", y = "Magnitude or limit minus reference (mag)")
}
p06_save <- function() save_panel(p06(), "MP06", FULL, 5.4)
