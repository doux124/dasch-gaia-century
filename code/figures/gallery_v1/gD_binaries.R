ERA_COL <- c("2" = LGREY, "3" = TEAL, "4" = NAVY)

ERR_K <- 2.3639067
prec <- function() rd("fig2_precision.csv", FD) %>%
  mutate(rel_err_cent = rel_err_cent * ERR_K, n_eras = factor(nchar(eras_used)), gain = rel_err_gaia / rel_err_cent)

d01 <- function(compact = FALSE) {
  p <- prec()
  lim <- if (compact) c(5e-7, 1.2e-1) else c(5e-7, 1.5e-2)
  ggplot(p, aes(rel_err_gaia, rel_err_cent)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = GREY2, linewidth = 0.3) +
    geom_abline(slope = 1, intercept = -1, linetype = "dotted", colour = GREY2, linewidth = 0.3) +
    annotate("label", if (compact) 1.5e-2 else 7e-4, (if (compact) 1.5e-2 else 7e-4) * 1.35, label = "Equal precision",
             angle = if (compact) 45 else 33, colour = GREY2, vjust = 0,
             fill = alpha("white", 0.85), linewidth = 0, label.padding = unit(0.06, "lines")) +
    annotate("label", if (compact) 2.4e-2 else 7e-3, (if (compact) 2.4e-3 else 7e-4) * 1.35, label = "10 times more precise",
             angle = if (compact) 45 else 33, colour = GREY2, vjust = 0,
             fill = alpha("white", 0.85), linewidth = 0, label.padding = unit(0.06, "lines")) +
    geom_point(aes(colour = n_eras), size = 0.8, alpha = 0.85) +
    (if (compact) list(
      annotate("text", 6e-7, 1.0e-1, hjust = 0, vjust = 1, label = "Median relative error"),
      annotate("text", 6e-7, 4.3e-2, hjust = 0, vjust = 1, parse = TRUE, label = sprintf("'century '*%.1f %%*%% 10^-5", 1e5 * median(p$rel_err_cent))),
      annotate("text", 6e-7, 1.85e-2, hjust = 0, vjust = 1, parse = TRUE, label = sprintf("'Gaia '*%.1f %%*%% 10^-5", 1e5 * median(p$rel_err_gaia))),
      annotate("text", 6e-7, 6.9e-3, hjust = 0, vjust = 1, label = sprintf("%d of %d at least", sum(p$gain >= 10), nrow(p))),
      annotate("text", 6e-7, 2.95e-3, hjust = 0, vjust = 1, label = "10 times more precise"))
     else list(
      annotate("text", 6e-7, 1.2e-2, hjust = 0, vjust = 1, parse = TRUE,
               label = sprintf("'Median relative error: century '*%.1f %%*%% 10^-5*', Gaia '*%.1f %%*%% 10^-5", 1e5 * median(p$rel_err_cent), 1e5 * median(p$rel_err_gaia))),
      annotate("text", 6e-7, 0.55e-2, hjust = 0, vjust = 1,
               label = sprintf("%d of %d at least 10 times more precise", sum(p$gain >= 10), nrow(p))))) +
    scale_x_log10(limits = lim, breaks = 10^(-6:-2), labels = lab_pow10) +
    scale_y_log10(limits = lim, breaks = 10^(-6:-2), labels = lab_pow10) +
    scale_colour_manual(values = ERA_COL, name = "Eras timed, counting Gaia") +
    coord_equal() + labs(x = "Relative period error, Gaia DR4", y = "Relative period error, century ephemeris (scaled)")
}

d08 <- function(compact = FALSE) {
  f <- rd("fig2_folds.csv", FD) %>% filter(star == "RS Cep") %>%
    mutate(era = case_when(src == "Gaia DR4" ~ "G", year < 1925 ~ "A", year < 1953 ~ "B", year >= 1968 ~ "C", TRUE ~ NA_character_)) %>%
    filter(!is.na(era))
  lab <- c(A = "Era A, before 1925", B = "Era B, 1925 to 1953", C = "Era C, 1968 to 1992", G = "Gaia DR4, 2014 to 2020")
  off <- c(A = 0, B = 4, C = 8, G = 12)
  f <- f %>% mutate(y = dmag + off[era])
  n <- f %>% group_by(era) %>% summarise(n = sum(!upper))
  dur <- f$dur_d[1]
  ggplot(f, aes(dt_d, y)) +
    annotate("rect", xmin = -dur / 2, xmax = dur / 2, ymin = -Inf, ymax = Inf, fill = BAND) +
    geom_hline(yintercept = off, colour = GOLD, linewidth = 0.45) +
    geom_point(data = f %>% filter(upper), shape = 6, size = 0.35, colour = LGREY, stroke = 0.2) +
    geom_point(data = f %>% filter(!upper, era != "G"), size = 0.3, colour = NAVY, alpha = 0.6) +
    geom_point(data = f %>% filter(era == "G"), shape = 18, size = 1.1, colour = SRC_COL[["Gaia DR4"]]) +
    annotate("text", -3.9, off - 0.95, hjust = 0, vjust = 0, label = sprintf("%s, %d points", lab[names(off)], n$n[match(names(off), n$era)])) +
    (if (!compact) annotate("text", 3.9, -0.95, hjust = 1, vjust = 0, label = sprintf("RS Cep, P = %.5f d", f$P[1]))) +
    scale_y_reverse(breaks = NULL) + coord_cartesian(xlim = c(-3.9, 3.9), ylim = c(13.8, -1.9)) +
    labs(x = if (compact) "Time from predicted minimum (d)" else "Time from predicted primary minimum, century ephemeris (d)",
         y = "Magnitude, eras offset by 4 mag")
}

vsx <- function() read_csv(path.expand("~/r1-gaia-data/paper/vsx_v1_2026-12-12/vsx.csv"), show_col_types = FALSE) %>%
  left_join(rd("eb_century_ephemerides.csv", REL) %>% select(gaia_dr4_source_id, p_gaia_d), by = "gaia_dr4_source_id") %>%
  mutate(p_ours = coalesce(p_century_d, p_gaia_d)) %>%
  mutate(gaia_named = grepl("^Gaia DR[0-9]", coalesce(vsx_name, "")), ind = n_vsx > 0 & !gaia_named,
         known = as.logical(known_variable_outside_gaia), cls = ifelse(ind & !is.na(vsx_period_d), vsx_class, NA))

d09 <- function() {
  v <- vsx() %>% filter(!is.na(cls)) %>%
    mutate(grp = case_when(cls == "1" ~ "Same period", cls == "2" ~ "VSX period half ours", TRUE ~ "Other ratio"))
  gc <- c("Same period" = NAVY, "VSX period half ours" = ORNG, "Other ratio" = LGREY)
  g <- tibble(k = c(1, 0.5, 2), lt = c("dashed", "dotted", "dotted"))
  ggplot(v, aes(p_ours, vsx_period_d)) +
    geom_abline(data = g, aes(slope = 1, intercept = log10(k), linetype = lt), colour = GREY2, linewidth = 0.3) +
    geom_point(aes(colour = grp), size = 0.7, alpha = 0.85) +
    annotate("text", 330, 330 * 1.2, label = "Same period", angle = 45, colour = NAVY, vjust = 0) +
    annotate("text", 600, 300 * 1.2, label = "VSX period half ours", angle = 45, colour = ORNG, vjust = 0) +
    annotate("text", 200, 400 * 1.2, label = "VSX period twice ours", angle = 45, colour = GREY2, vjust = 0) +
    annotate("text", 1450, 1.35, hjust = 1, vjust = 0, lineheight = 1.15,
             label = sprintf("%d of %d VSX\nperiods agree\n%d are half ours", sum(v$cls == "1"), nrow(v), sum(v$cls == "2"))) +
    scale_linetype_identity() +
    scale_colour_manual(values = gc, guide = "none") +
    scale_x_log10(limits = c(8, 1500), breaks = c(10, 30, 100, 300, 1000), labels = comma0) +
    scale_y_log10(limits = c(1.2, 1500), breaks = c(3, 10, 30, 100, 300, 1000), labels = comma0) +
    labs(x = "Our period, century ephemeris or else Gaia (d)", y = "VSX period (d)") + coord_equal()
}
