p01 <- function() {
  d <- rm2("plate_metrics.csv") %>%
    mutate(label = recode(model, global = "One rate for every plate", v3_table = "Rate table: series, 2-yr bin, margin",
                          ml_plate_only = "Learned, plate features only", ml = "Learned plate model"),
           label = factor(label, levels = rev(label)), col = ifelse(model == "ml", CRIM, NAVY))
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
    labs(x = "Faint plates ranked above normal ones (median AUROC per star)", y = NULL) +
    theme(axis.line.y = element_blank(), axis.ticks.y = element_blank())
}

p02 <- function() {
  d <- rm2("plate_calibration.csv")
  ggplot(d, aes(p, y)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = GREY2, linewidth = 0.3) +
    annotate("text", 0.0030, 0.0021, angle = 45, hjust = 0, colour = GREY2, label = "Equal") +
    geom_line(colour = CRIM, linewidth = 0.4) + geom_point(colour = CRIM, size = 1.1) +
    scale_x_log10(breaks = c(0.001, 0.01, 0.1, 1), labels = c("0.001", "0.01", "0.1", "1")) +
    scale_y_log10(breaks = c(0.001, 0.01, 0.1, 1), labels = c("0.001", "0.01", "0.1", "1")) +
    annotate("text", 0.0008, 0.8, hjust = 0, vjust = 1, lineheight = 1.15,
             label = sprintf("Held-out stars, %s exposures\n20 bins of equal size", comma0(sum(d$n)))) +
    labs(x = "Predicted chance the plate shows the star faint", y = "Observed share faint")
}

p03 <- function() {
  d <- rm2("plate_leak.csv") %>% filter(where %in% c("in", "out")) %>%
    mutate(where = factor(recode(where, `in` = "In eclipse", out = "Out of eclipse"), levels = c("In eclipse", "Out of eclipse"))) %>%
    pivot_longer(c(obs, pred), names_to = "what", values_to = "v") %>%
    mutate(what = recode(what, obs = "Observed", pred = "Plate model"))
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

p04 <- function() {
  d <- rm2("plate_importance_top.csv") %>% head(15) %>%
    mutate(lab = FEAT_LAB[feature], fam = FEAT_FAM(feature), lab = factor(lab, levels = rev(lab)))
  ggplot(d, aes(100 * gain, lab, fill = fam)) +
    geom_col(width = 0.7) +
    scale_fill_manual(values = FAM_COL, name = NULL) +
    scale_x_continuous(expand = expansion(c(0, 0.05))) +
    guides(fill = guide_legend(ncol = 1)) +
    labs(x = "Share of the model's split gain (%)", y = NULL) +
    theme(axis.line.y = element_blank(), axis.ticks.y = element_blank())
}
