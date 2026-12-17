ERA_COL <- c("2" = LGREY, "3" = TEAL, "4" = NAVY)

ERR_K <- 2.3639067
prec <- function() rd("fig2_precision.csv", FD) %>%
  mutate(rel_err_cent = rel_err_cent * ERR_K, n_eras = factor(nchar(eras_used)), gain = rel_err_gaia / rel_err_cent)

d01 <- function(compact = FALSE) {
  p <- prec()
  stopifnot(nrow(p) == 370, abs(median(p$rel_err_cent) - 1.188e-5) < 0.005e-5, abs(median(p$rel_err_gaia) - 5.87e-5) < 0.01e-5,
            sum(p$gain >= 10) == 80, sum(p$gain > 1) == 329)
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
      annotate("text", 6e-7, 4.3e-2, hjust = 0, vjust = 1, parse = TRUE, label = "'century '*1.2 %*% 10^-5"),
      annotate("text", 6e-7, 1.85e-2, hjust = 0, vjust = 1, parse = TRUE, label = "'Gaia '*5.9 %*% 10^-5"),
      annotate("text", 6e-7, 6.9e-3, hjust = 0, vjust = 1, label = sprintf("%d of %d at least", sum(p$gain >= 10), nrow(p))),
      annotate("text", 6e-7, 2.95e-3, hjust = 0, vjust = 1, label = "10 times more precise"))
     else list(
      annotate("text", 6e-7, 1.2e-2, hjust = 0, vjust = 1, parse = TRUE,
               label = "'Median relative error: century '*1.2 %*% 10^-5*', Gaia '*5.9 %*% 10^-5"),
      annotate("text", 6e-7, 0.55e-2, hjust = 0, vjust = 1,
               label = sprintf("%d of %d at least 10 times more precise", sum(p$gain >= 10), nrow(p))))) +
    scale_x_log10(limits = lim, breaks = 10^(-6:-2), labels = lab_pow10) +
    scale_y_log10(limits = lim, breaks = 10^(-6:-2), labels = lab_pow10) +
    scale_colour_manual(values = ERA_COL, name = "Eras timed, counting Gaia") +
    coord_equal() + labs(x = "Relative period error, Gaia DR4", y = "Relative period error, century ephemeris (scaled)")
}
d01_save <- function() save_panel(d01(), "D01", HALF, 9.0)

d02 <- function() {
  p <- prec()
  med <- p %>% group_by(n_eras) %>% summarise(m = median(gain), n = n())
  ggplot(p, aes(gain, n_eras, colour = n_eras, fill = n_eras)) +
    annotate("rect", xmin = 0, xmax = 1, ymin = -Inf, ymax = Inf, fill = alpha(NAVY, 0.03)) +
    annotate("rect", xmin = 1, xmax = Inf, ymin = -Inf, ymax = Inf, fill = alpha(CRIM, 0.03)) +
    geom_vline(xintercept = c(1, 10), linetype = c("dashed", "dotted"), colour = GREY2, linewidth = 0.3) +
    ggridges::geom_density_ridges(aes(height = after_stat(density)), scale = 0.55, alpha = 0.35, linewidth = 0.25,
                                  rel_min_height = 0, position = position_nudge(y = 0.12)) +
    geom_point(size = 0.5, alpha = 0.7, position = position_jitter(height = 0.06, width = 0, seed = 1)) +
    geom_point(data = med, aes(m, n_eras), inherit.aes = FALSE, shape = 18, size = 2.2, colour = PURP) +
    geom_text(data = med, aes(m, as.numeric(n_eras) - 0.28, label = sprintf("median %.0f times, n = %d", m, n)),
              inherit.aes = FALSE, colour = PURP) +
    annotate("text", 0.12, 4.85, hjust = 0, vjust = 1, colour = NAVY, lineheight = 1.15, label = "Gaia more\nprecise") +
    annotate("text", 2000, 4.85, hjust = 1, vjust = 1, colour = CRIM, label = "Century ephemeris more precise") +
    scale_x_log10(breaks = c(0.1, 1, 10, 100, 1000), labels = c("0.1", "1", "10", "100", "1,000"), limits = c(0.1, 2000)) +
    scale_colour_manual(values = ERA_COL, guide = "none") + scale_fill_manual(values = ERA_COL, guide = "none") +
    scale_y_discrete(labels = c("2" = "2 eras", "3" = "3 eras", "4" = "4 eras"), expand = expansion(add = c(0.55, 0.95))) +
    labs(x = "Gaia period error divided by century period error", y = NULL)
}
d02_save <- function() save_panel(d02(), "D02", HALF, 5.6)

FOLD_ORDER <- c("RS Cep", "HD 112996A", "TYC 4481-358-1")
d03 <- function() {
  f <- rd("fig2_folds.csv", FD) %>% mutate(star = factor(star, FOLD_ORDER), src = ifelse(src == "DASCH plates", "Plates", src))
  hd <- f %>% group_by(star) %>% summarise(P = P[1], dur = dur_d[1], xmax = max(abs(dt_d)))
  med <- f %>% filter(src == "Plates", !upper) %>% group_by(star) %>% arrange(dt_d) %>%
    mutate(b = cut(dt_d, 60)) %>% group_by(star, b) %>% summarise(x = median(dt_d), y = median(dmag), n = n(), .groups = "drop") %>%
    filter(n >= 5)
  ggplot(f, aes(dt_d, dmag)) +
    geom_rect(data = hd, aes(xmin = -dur / 2, xmax = dur / 2, ymin = -Inf, ymax = Inf), inherit.aes = FALSE, fill = BAND) +
    geom_point(data = f %>% filter(upper), shape = 6, size = 0.35, colour = LGREY, stroke = 0.2) +
    geom_point(data = f %>% filter(src == "Plates", !upper), size = 0.25, colour = NAVY, alpha = 0.5) +
    geom_line(data = med, aes(x, y), colour = GOLD, linewidth = 0.5) +
    geom_point(data = f %>% filter(src == "Gaia DR4"), shape = 18, size = 1.0, colour = SRC_COL[["Gaia DR4"]]) +
    geom_text(data = hd, aes(-xmax, -0.75, label = sprintf("%s, P = %.4f d", star, P)), hjust = 0, vjust = 0) +
    facet_wrap(~star, scales = "free_x", nrow = 1) +
    scale_y_reverse(limits = c(3.2, -0.8), breaks = 0:3) +
    labs(x = "Time from predicted primary minimum (d)", y = "Magnitude below out of eclipse") +
    theme(strip.text = element_blank(), panel.spacing = unit(4, "mm"))
}
d03_key <- function() {
  ggplot() + void6 + xlim(0, 10) + ylim(0, 1) +
    annotate("point", 0.2, 0.5, size = 0.6, colour = NAVY) + annotate("text", 0.35, 0.5, hjust = 0, label = "Plate detection") +
    annotate("point", 2.2, 0.5, shape = 6, size = 0.7, colour = LGREY) + annotate("text", 2.35, 0.5, hjust = 0, label = "Plate limit, star not seen") +
    annotate("segment", x = 4.9, xend = 5.3, y = 0.5, yend = 0.5, colour = GOLD, linewidth = 0.5) +
    annotate("text", 5.4, 0.5, hjust = 0, label = "Running median of plates") +
    annotate("point", 7.6, 0.5, shape = 18, size = 1.2, colour = SRC_COL[["Gaia DR4"]]) + annotate("text", 7.75, 0.5, hjust = 0, label = "Gaia DR4 G") +
    annotate("rect", xmin = 9.0, xmax = 9.2, ymin = 0.3, ymax = 0.7, fill = BAND) + annotate("text", 9.3, 0.5, hjust = 0, label = "Gaia eclipse width")
}
d03_save <- function() save_panel(d03() / d03_key() + plot_layout(heights = c(1, 0.06)), "D03", FULL, 5.4)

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
    geom_hline(yintercept = off, colour = GOLD, linewidth = 0.25) +
    geom_point(data = f %>% filter(upper), shape = 6, size = 0.35, colour = LGREY, stroke = 0.2) +
    geom_point(data = f %>% filter(!upper, era != "G"), size = 0.3, colour = NAVY, alpha = 0.6) +
    geom_point(data = f %>% filter(era == "G"), shape = 18, size = 1.1, colour = SRC_COL[["Gaia DR4"]]) +
    annotate("text", -3.9, off - 0.95, hjust = 0, vjust = 0, label = sprintf("%s, %d points", lab[names(off)], n$n[match(names(off), n$era)])) +
    (if (!compact) annotate("text", 3.9, -0.95, hjust = 1, vjust = 0, label = sprintf("RS Cep, P = %.5f d", f$P[1]))) +
    scale_y_reverse(breaks = NULL) + coord_cartesian(xlim = c(-3.9, 3.9), ylim = c(13.8, -1.9)) +
    labs(x = if (compact) "Time from predicted minimum (d)" else "Time from predicted primary minimum, century ephemeris (d)",
         y = "Magnitude, eras offset by 4 mag")
}
d08_save <- function() save_panel(d08(), "D08", HALF, 8.0)

OC_NAMES <- c("gdr4_5366413103505294976" = "ASAS J103333-4637.1", "gdr4_5865723839347314816" = "SY Cen",
              "gdr4_3030157873243024640" = "V571 Pup", "gdr4_2171303712731640960" = "V536 Cyg",
              "gdr4_6025203873450179328" = "V756 Sco")
d04 <- function() {
  oc <- read_csv(file.path(DD, "search/ebmodern_v3_2026-12-08/oc.csv"), show_col_types = FALSE) %>%
    filter(id %in% names(OC_NAMES)) %>%
    mutate(star = factor(OC_NAMES[id], OC_NAMES), d = s * P, e = s_err * P,
           src = case_when(era %in% c("A", "B", "C") ~ "Plates", era == "G" ~ "Gaia DR4", era == "asas3" ~ "ASAS-3",
                           era == "ztf" ~ "ZTF", TRUE ~ "TESS"))
  fits <- read_csv(file.path(DD, "search/ebmodern_v3_2026-12-08/fits.csv"), show_col_types = FALSE) %>%
    filter(id %in% names(OC_NAMES)) %>% mutate(star = factor(OC_NAMES[id], OC_NAMES))
  stopifnot(abs(oc$d[oc$star == "ASAS J103333-4637.1" & oc$era == "A"] + 0.486) < 0.01)
  curve <- oc %>% group_by(star) %>% group_modify(function(g, k) {
    m <- lm(d ~ poly(year, 2, raw = TRUE), data = g, weights = 1 / g$e^2)
    x <- seq(min(g$year) - 2, max(g$year) + 2, length.out = 200)
    pr <- predict(m, newdata = data.frame(year = x), se.fit = TRUE)
    tibble(year = x, fit = pr$fit, se = pr$se.fit)
  })
  lab <- fits %>% transmute(star, l1 = sprintf("Delta*chi^2~'%.1f, plates and Gaia'", base_dchi2),
                            l2 = sprintf("%.1f with modern minima", all_dchi2))
  ggplot(oc, aes(year, d)) +
    geom_hline(yintercept = 0, colour = LGREY, linewidth = 0.25) +
    geom_ribbon(data = curve, aes(year, ymin = fit - se, ymax = fit + se), inherit.aes = FALSE, fill = alpha(GOLD, 0.3)) +
    geom_line(data = curve, aes(year, fit), colour = GOLD, linewidth = 0.4) +
    geom_errorbar(aes(ymin = d - e, ymax = d + e, colour = src), width = 0, linewidth = 0.3, alpha = 0.7) +
    geom_point(aes(colour = src, shape = src, fill = src), size = 1.1) +
    geom_text(data = fits, aes(1905, Inf, label = star), hjust = 0, vjust = 1.3, inherit.aes = FALSE) +
    geom_text(data = lab, aes(1905, -Inf, label = l1), hjust = 0, vjust = -1.5, inherit.aes = FALSE, colour = GREY2, parse = TRUE) +
    geom_text(data = lab, aes(1905, -Inf, label = l2), hjust = 0, vjust = -0.4, inherit.aes = FALSE, colour = GREY2) +
    facet_wrap(~star, nrow = 1, scales = "free_y") +
    scale_colour_manual(values = SRC_COL, name = NULL) + scale_fill_manual(values = SRC_COL, name = NULL) +
    scale_shape_manual(values = SRC_SHP, name = NULL) +
    scale_y_continuous(expand = expansion(mult = c(0.32, 0.18))) +
    scale_x_continuous(breaks = c(1920, 1960, 2000), limits = c(1903, 2030)) +
    labs(x = "Year", y = "O-C (d)") +
    theme(strip.text = element_blank(), panel.spacing = unit(3, "mm"))
}
d04_save <- function() save_panel(d04(), "D04", FULL, 5.4)

vsx <- function() read_csv(path.expand("~/r1-gaia-data/paper/vsx_v1_2026-12-12/vsx.csv"), show_col_types = FALSE) %>%
  left_join(rd("eb_century_ephemerides.csv", REL) %>% select(gaia_dr4_source_id, p_gaia_d), by = "gaia_dr4_source_id") %>%
  mutate(p_ours = coalesce(p_century_d, p_gaia_d)) %>%
  mutate(gaia_named = grepl("^Gaia DR[0-9]", coalesce(vsx_name, "")), ind = n_vsx > 0 & !gaia_named,
         known = as.logical(known_variable_outside_gaia), cls = ifelse(ind & !is.na(vsx_period_d), vsx_class, NA))
d05 <- function() {
  v <- vsx() %>% filter(!is.na(cls)) %>% mutate(r = log2(p_ours / vsx_period_d))
  all <- vsx() %>% filter(!is.na(cls))
  stopifnot(sum(all$cls == "1") == 234, sum(all$cls == "2") == 21, nrow(all) == 299)
  v <- v %>% mutate(grp = case_when(cls == "1" ~ "Same period", cls == "2" ~ "VSX period half ours", TRUE ~ "Other ratio"))
  gc <- c("Same period" = NAVY, "VSX period half ours" = ORNG, "Other ratio" = LGREY)
  stopifnot(nrow(v) == 299)
  v <- v %>% mutate(rr = pmin(pmax(r, -2.4), 2.4))
  ggplot(v, aes(rr, fill = grp)) +
    geom_histogram(binwidth = 0.04, boundary = 0.02, colour = NA) +
    annotate("text", 0.08, 120, hjust = 0, colour = NAVY, label = sprintf("%d agree within 0.2%%\n(median difference 6 parts in 100,000)", sum(all$cls == "1"))) +
    annotate("text", 1.08, 30, hjust = 0, colour = ORNG, label = sprintf("%d at half our period:\nGaia period doubled", sum(all$cls == "2"))) +
    annotate("text", -2.35, 60, hjust = 0, colour = GREY2, label = sprintf("%d other ratios\n(3/2, 1/2, 3 and unrelated)", nrow(all) - sum(all$cls %in% c("1", "2")))) +
    scale_fill_manual(values = gc, guide = "none") +
    scale_x_continuous(breaks = -2:2, labels = c("1/4", "1/2", "1", "2", "4"), limits = c(-2.45, 2.45)) +
    scale_y_sqrt(breaks = c(1, 5, 20, 50, 100, 200), expand = expansion(c(0, 0.05))) +
    labs(x = "Our period divided by the VSX period (log scale)", y = "Binaries (square-root scale)")
}
d05_save <- function() save_panel(d05(), "D05", HALF, 5.6)

d09 <- function() {
  v <- vsx() %>% filter(!is.na(cls)) %>%
    mutate(grp = case_when(cls == "1" ~ "Same period", cls == "2" ~ "VSX period half ours", TRUE ~ "Other ratio"))
  stopifnot(nrow(v) == 299, sum(v$cls == "1") == 234, sum(v$cls == "2") == 21)
  gc <- c("Same period" = NAVY, "VSX period half ours" = ORNG, "Other ratio" = LGREY)
  g <- tibble(k = c(1, 0.5, 2), lt = c("dashed", "dotted", "dotted"))
  ggplot(v, aes(p_ours, vsx_period_d)) +
    geom_abline(data = g, aes(slope = 1, intercept = log10(k), linetype = lt), colour = GREY2, linewidth = 0.3) +
    geom_point(aes(colour = grp), size = 0.7, alpha = 0.85) +
    annotate("text", 330, 330 * 1.2, label = "Same period", angle = 45, colour = NAVY, vjust = 0) +
    annotate("text", 600, 300 * 1.2, label = "VSX period half ours", angle = 45, colour = ORNG, vjust = 0) +
    annotate("text", 200, 400 * 1.2, label = "VSX period twice ours", angle = 45, colour = GREY2, vjust = 0) +
    annotate("text", 1450, 3.3, hjust = 1, vjust = 0, lineheight = 1.15,
             label = sprintf("%d of %d VSX periods agree\n%d are half ours", sum(v$cls == "1"), nrow(v), sum(v$cls == "2"))) +
    scale_linetype_identity() +
    scale_colour_manual(values = gc, guide = "none") +
    scale_x_log10(limits = c(8, 1500), breaks = c(10, 30, 100, 300, 1000), labels = comma0) +
    scale_y_log10(limits = c(3, 1500), breaks = c(3, 10, 30, 100, 300, 1000), labels = comma0) +
    labs(x = "Our period, century ephemeris or else Gaia (d)", y = "VSX period (d)") + coord_equal()
}
d09_save <- function() save_panel(d09(), "D09", HALF, 9.0)

d06 <- function() {
  v <- vsx() %>% mutate(cat = case_when(!known & !ind & !is.na(p_century_d) ~ "a",
                                        !known & !ind ~ "b",
                                        cls %in% "2" ~ "c",
                                        cls %in% "1" ~ "d",
                                        TRUE ~ "e"))
  cnt <- table(v$cat)
  stopifnot(cnt[["a"]] == 42, cnt[["a"]] + cnt[["b"]] == 54, cnt[["c"]] == 21, cnt[["d"]] == 234, sum(cnt) == 397)
  lab <- c(a = "No entry outside Gaia, with century ephemeris", b = "No entry outside Gaia, no ephemeris",
           c = "VSX period half ours (Gaia doubled)", d = "VSX period agrees", e = "Known variable, other or no period")
  col <- c(a = CRIM, b = alpha(CRIM, 0.35), c = ORNG, d = NAVY, e = LGREY)
  v <- v %>% arrange(cat) %>% mutate(i = row_number() - 1, x = i %% 25, y = -(i %/% 25))
  key <- tibble(cat = names(lab), n = as.integer(cnt[names(lab)]), y = -17.5 - 1.25 * (0:4))
  ggplot(v, aes(x, y, fill = cat)) +
    geom_tile(width = 0.82, height = 0.82, colour = NA) +
    geom_tile(data = key, aes(0, y), width = 0.82, height = 0.82) +
    geom_text(data = key, aes(0.9, y, label = sprintf("%s, %d", lab[cat], n)), hjust = 0) +
    scale_fill_manual(values = col, guide = "none") + coord_equal(clip = "off") + void6 +
    theme(plot.margin = margin(4, 4, 4, 4))
}
d06_save <- function() save_panel(d06(), "D06", HALF, 7.6)

d07 <- function() {
  e <- rd("eb_depth.csv") %>% filter(!is.na(depth_gaia)) %>%
    mutate(bin = cut(depth_gaia, c(0, 0.2, 0.35, 0.5, 0.75, 1.5, Inf), labels = c("<0.2", "0.2-0.35", "0.35-0.5", "0.5-0.75", "0.75-1.5", ">1.5")))
  s <- e %>% group_by(bin) %>% summarise(k = sum(pass), n = n(), .groups = "drop") %>%
    mutate(p = k / n, z = 1.96, lo = (p + z^2 / (2 * n) - z * sqrt(p * (1 - p) / n + z^2 / (4 * n^2))) / (1 + z^2 / n),
           hi = (p + z^2 / (2 * n) + z * sqrt(p * (1 - p) / n + z^2 / (4 * n^2))) / (1 + z^2 / n))
  stopifnot(round(100 * s$p[s$bin == "<0.2"]) == 2, round(100 * s$p[s$bin == "0.75-1.5"]) == 37)
  ggplot(s, aes(bin, 100 * p)) +
    geom_col(fill = alpha(NAVY, 0.85), width = 0.62) +
    geom_errorbar(aes(ymin = 100 * lo, ymax = 100 * hi), width = 0, linewidth = 0.3, colour = GREY2) +
    geom_text(aes(y = 100 * hi + 2.5, label = sprintf("%d of %s", k, comma0(n))), vjust = 0) +
    scale_y_continuous(limits = c(0, 52), expand = expansion(c(0, 0.02))) +
    labs(x = "Gaia DR4 primary eclipse depth (mag)", y = "Eclipse detected on the plates (%)")
}
d07_save <- function() save_panel(d07(), "D07", HALF, 5.6)
