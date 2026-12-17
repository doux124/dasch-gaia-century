MIRA_ORDER <- c("V391 Cyg", "V373 Cyg", "VV Aur", "FG Ori", "LX Cyg", "W Dra")
MIRA_SRC <- c("Plates, 20-yr block" = "Plates, 20-year block", "Plates, era" = "Plates, era with error",
              "Gaia DR4" = "Gaia DR4", "ZTF" = "ZTF")
MSRC_COL <- c("Plates, 20-year block" = NAVY, "Plates, era with error" = NAVY, "Gaia DR4" = SRC_COL[["Gaia DR4"]], "ZTF" = SRC_COL[["ZTF"]])
MSRC_SHP <- c("Plates, 20-year block" = 1, "Plates, era with error" = 16, "Gaia DR4" = 18, "ZTF" = 17)
GAIA_YR <- 2017.4
miras <- function() read_csv(MIRA_CSV, show_col_types = FALSE,
                              col_types = cols(gaia_dr4_source_id = col_character())) %>%
  mutate(gid = ifelse(startsWith(gaia_dr4_source_id, "gdr4_"), gaia_dr4_source_id, paste0("gdr4_", gaia_dr4_source_id)))
MIRA_MED <- if (!is.null(CHK$mira_rank$pop_median_dd)) CHK$mira_rank$pop_median_dd else -6.570124536615674e-06
MIRA_THR <- if (!is.null(CHK$mira_rank$threshold_abs_rate_dd)) CHK$mira_rank$threshold_abs_rate_dd else 0.00035703312447438206
MIRA_EXPECT <- list(pop = 1051, null = 206, pass = 83, A = 28, B = 33, C = 22, A_up = 11, A_none = 20, A_none_sm = 11)
GRADE_ALPHA <- c(strong = 1, known = 1, moderate = 0.75, weak = 0.3, alias = 0.3)
MIRA_Z_EXPECT <- c(cont = 11, within = 41, rev = 31)
mira_z <- function(p) {
  g <- log(p$p_gaia / p$P_late)
  non <- g[!(p$tier %in% c("A", "B", "C"))]
  m <- median(non); s <- 1.4826 * median(abs(non - m))
  sign(p$rate_dd) * (g - m) / s
}

e01 <- function() {
  m <- rd("fig3_mira.csv", FD) %>% mutate(star = factor(star, MIRA_ORDER), src = factor(MIRA_SRC[src], MIRA_SRC))
  v <- m %>% filter(star == "V391 Cyg")
  stopifnot(round(v$P[v$src == "Gaia DR4"]) == 425, round(v$P[v$src == "ZTF"]) == 423,
            all(round(v$P[v$src == "Plates, 20-year block"]) == c(487, 471, 455, 457)))
  status <- tibble(star = factor(MIRA_ORDER, MIRA_ORDER),
                   txt = rep(c("No published period change", "Known change, recovered blind"), c(4, 2)),
                   col = rep(c(CRIM, GREY2), c(4, 2)))
  ggplot(m, aes(year, P)) +
    annotate("rect", xmin = 1953, xmax = 1968, ymin = -Inf, ymax = Inf, fill = BAND) +
    geom_line(data = m %>% filter(src != "Plates, 20-year block"), colour = LGREY, linewidth = 0.3) +
    geom_errorbar(aes(ymin = P - err, ymax = P + err, colour = src), width = 0, linewidth = 0.3, na.rm = TRUE) +
    geom_point(aes(colour = src, shape = src), size = 1.2, stroke = 0.4) +
    geom_text(data = status, aes(1897, Inf, label = star), hjust = 0, vjust = 1.4, inherit.aes = FALSE, show.legend = FALSE) +
    geom_text(data = status, aes(1897, Inf, label = txt), colour = status$col, hjust = 0, vjust = 3.0, inherit.aes = FALSE, show.legend = FALSE) +
    facet_wrap(~star, nrow = 2, scales = "free_y") +
    scale_colour_manual(values = MSRC_COL, name = NULL) + scale_shape_manual(values = MSRC_SHP, name = NULL) +
    scale_x_continuous(limits = c(1895, 2025), breaks = c(1900, 1940, 1980, 2020)) +
    scale_y_continuous(expand = expansion(mult = c(0.08, 0.42))) +
    labs(x = "Year", y = "Period (d)") +
    theme(strip.text = element_blank(), panel.spacing.x = unit(4, "mm"), panel.spacing.y = unit(3, "mm"))
}
e01_save <- function() save_panel(e01(), "E01", FULL, 8.0)

e02 <- function() {
  pz <- rd("mira_pop.csv") %>% mutate(z = mira_z(.)) %>% select(id, z)
  a <- miras() %>% filter(tier == "A") %>% left_join(pz, by = c("gid" = "id"))
  n_up <- sum(a$dlnp_dt_plates_per_yr > 0)
  stopifnot(nrow(a) == MIRA_EXPECT$A, n_up == MIRA_EXPECT$A_up, !any(is.na(a$z)), sum(a$z > 2) == MIRA_Z_EXPECT[["cont"]])
  a <- a %>% mutate(hand_grade = ifelse(z > 2, "strong", "weak"))
  long <- bind_rows(
    a %>% transmute(name, grade = hand_grade, s = sign(dlnp_dt_plates_per_yr), year = year_early, src = "Plates, era with error", d = 0),
    a %>% transmute(name, grade = hand_grade, s = sign(dlnp_dt_plates_per_yr), year = year_late, src = "Plates, era with error", d = p_late_d / p_early_d - 1),
    a %>% transmute(name, grade = hand_grade, s = sign(dlnp_dt_plates_per_yr), year = GAIA_YR, src = "Gaia DR4", d = p_gaia_d / p_early_d - 1),
    a %>% filter(!is.na(p_ztf_d), !(if ("ztf_alias" %in% names(a)) ztf_alias %in% TRUE else FALSE)) %>%
      transmute(name, grade = hand_grade, s = sign(dlnp_dt_plates_per_yr), year = year_ztf, src = "ZTF", d = p_ztf_d / p_early_d - 1)) %>%
    mutate(col = ifelse(s > 0, CRIM, NAVY), a = GRADE_ALPHA[grade]) %>%
    arrange(name, year)
  ends <- long %>% group_by(name) %>% slice_max(year) %>% ungroup() %>% filter(name %in% c("V391 Cyg", "LX Cyg", "W Dra", "V373 Cyg", "VV Aur"))
  stopifnot(all(ends$a == 1))
  ends$y <- 100 * ends$d
  ends$y[ends$name == "VV Aur"] <- ends$y[ends$name == "VV Aur"] - 1.2
  ends$y[ends$name == "V373 Cyg"] <- ends$y[ends$name == "V373 Cyg"] + 1.2
  ggplot(long, aes(year, 100 * d, group = name)) +
    annotate("rect", xmin = -Inf, xmax = Inf, ymin = 0, ymax = Inf, fill = alpha(CRIM, 0.03)) +
    annotate("rect", xmin = -Inf, xmax = Inf, ymin = -Inf, ymax = 0, fill = alpha(NAVY, 0.03)) +
    annotate("rect", xmin = 1953, xmax = 1968, ymin = -Inf, ymax = Inf, fill = BAND) +
    geom_hline(yintercept = 0, colour = LGREY, linewidth = 0.25) +
    geom_line(aes(colour = I(col), alpha = I(a)), linewidth = 0.4) +
    geom_point(aes(colour = I(col), alpha = I(a), shape = src), size = 0.9) +
    geom_text(data = ends, aes(year + 2, y, label = name, colour = I(col)), hjust = 0) +
    annotate("text", 1931, 27, hjust = 0, vjust = 1, colour = CRIM, label = sprintf("%d periods lengthen", n_up)) +
    annotate("text", 1931, -15.5, hjust = 0, vjust = 0, colour = NAVY, label = sprintf("%d periods shorten", nrow(a) - n_up)) +
    annotate("text", 1972, 27, hjust = 0, vjust = 1, colour = GREY2,
             label = sprintf("Dark lines: Gaia continues the change beyond 2 SD, %d stars", sum(a$z > 2))) +
    annotate("text", 1960.5, 19, colour = GREY2, label = "No\nplates", lineheight = 1.05) +
    scale_shape_manual(values = MSRC_SHP, breaks = c("Plates, era with error", "Gaia DR4", "ZTF"),
                       labels = c("Plates, era", "Gaia DR4", "ZTF"), name = NULL) +
    scale_x_continuous(limits = c(1930, 2033), breaks = c(1940, 1960, 1980, 2000, 2020)) +
    scale_y_continuous(limits = c(-16, 28), breaks = seq(-15, 25, 5)) +
    labs(x = "Year", y = "Period change since the early plate era (%)") +
    guides(shape = guide_legend(override.aes = list(colour = GREY2)))
}
e02_save <- function() save_panel(e02(), "E02", HALF, 7.0)

e03 <- function() {
  p <- rd("mira_pop.csv") %>% mutate(x = 1e3 * (rate_dd - MIRA_MED))
  thr <- 1e3 * MIRA_THR
  v2 <- file.exists(file.path(GD, "mira_null_v2.csv"))
  if (v2) {
    nj <- fromJSON(file.path(GD, "mira_null_v2.json"))
    nl <- rd("mira_null_v2.csv") %>% mutate(x = 1e3 * (rate_dd - MIRA_MED))
    stopifnot(nrow(nl) == nj$n_null_both, nj$n_real_both == MIRA_EXPECT$pop, abs(MIRA_THR - nj$paper_threshold) < 1e-8)
    exp_lab <- sprintf("%.0f expected with 2%% jitter,\n%.0f with 2.5%%", nj$expected_false_at_paper_thr[["0.02"]],
                       nj$expected_false_at_paper_thr[["0.025"]])
  } else {
    nl <- rd("mira_null.csv") %>% mutate(x = 1e3 * (rate_dd - MIRA_MED), w = 1)
    stopifnot(nrow(nl) == MIRA_EXPECT$null, abs(MIRA_THR - CHK$mira_null_abs99) < 1e-12)
    exp_lab <- sprintf("%.0f expected", 0.01 * nrow(p))
  }
  stopifnot(nrow(p) == MIRA_EXPECT$pop, sum(abs(p$x) > thr) == MIRA_EXPECT$pass,
            all(p$tier[abs(p$x) > thr] %in% c("A", "B", "C")))
  bw <- thr / 4
  XL <- c(-5.8, 4.8)
  stopifnot(min(p$x) > XL[1] + bw, max(p$x) < XL[2] - bw)
  p <- p %>% mutate(grp = case_when(x > thr ~ "up", x < -thr ~ "down", TRUE ~ "in"))
  nh <- nl %>% mutate(b = floor((x - thr) / bw) * bw + thr + bw / 2) %>% count(b, wt = w) %>%
    mutate(n = n * nrow(p) / sum(nl$w))
  nh <- bind_rows(nh, tibble(b = c(min(nh$b) - bw, max(nh$b) + bw), n = 0)) %>% arrange(b)
  ggplot(p, aes(x)) +
    annotate("rect", xmin = -Inf, xmax = 0, ymin = 0, ymax = Inf, fill = alpha(NAVY, 0.03)) +
    annotate("rect", xmin = 0, xmax = Inf, ymin = 0, ymax = Inf, fill = alpha(CRIM, 0.03)) +
    geom_histogram(aes(fill = grp), binwidth = bw, boundary = thr, colour = NA) +
    geom_step(data = nh, aes(b - bw / 2, n), colour = GREY2, linewidth = 0.35, direction = "hv") +
    geom_vline(xintercept = c(-thr, thr), linetype = "dashed", colour = GREY2, linewidth = 0.3) +
    annotate("text", XL[1] + 0.1, Inf, hjust = 0, vjust = 1.5, colour = NAVY, label = "Period shortens") +
    annotate("text", XL[2] - 0.1, Inf, hjust = 1, vjust = 1.5, colour = CRIM, label = "Period lengthens") +
    annotate("text", 0.6, 140, hjust = 0, vjust = 1, lineheight = 1.15,
             label = sprintf("%d of %s beyond the threshold,\n%s", sum(abs(p$x) > thr),
                             format(nrow(p), big.mark = ","), exp_lab)) +
    annotate("text", -0.6, 33, hjust = 1, colour = GREY2, label = "Null, 2% cycle jitter") +
    scale_fill_manual(values = c(up = CRIM, down = NAVY, `in` = LGREY), guide = "none") +
    scale_x_continuous(breaks = -5:4, labels = function(x) sub("^-", "−", lab_num(x))) + coord_cartesian(xlim = XL) +
    scale_y_sqrt(breaks = c(1, 5, 20, 50, 100, 200, 300), expand = expansion(c(0, 0.03))) +
    labs(x = expression("Change of ln period per year between plate eras ("*10^-3*" yr"^-1*")"),
         y = "Mira variables (square-root scale)")
}
e03_save <- function() save_panel(e03(), "E03", HALF, 5.6)

e04 <- function() {
  p <- rd("mira_pop.csv") %>% mutate(z = mira_z(.), x = 1e3 * rate_dd, y = 1e3 * log(p_gaia / P_late) / (GAIA_YR - Y_late),
                                      tier = coalesce(tier, "none"), tier = ifelse(tier %in% c("A", "B", "C"), tier, "none"),
                                      zg = case_when(tier == "none" ~ "none", z > 2 ~ "cont", z < -2 ~ "rev", TRUE ~ "within"))
  m <- miras() %>% transmute(id = gid, name, chk = 1e3 * dlnp_dt_late_to_gaia_per_yr)
  p <- p %>% left_join(m, by = "id")
  nt <- table(factor(p$tier, c("A", "B", "C", "none")))
  stopifnot(nrow(p) == MIRA_EXPECT$pop, max(abs(p$y - p$chk) - 0.015 * abs(p$y), na.rm = TRUE) < 0.02, nt[["A"]] == MIRA_EXPECT$A,
            nt[["B"]] == MIRA_EXPECT$B, nt[["C"]] == MIRA_EXPECT$C)
  nz <- table(factor(p$zg, c("cont", "within", "rev", "none")))
  stopifnot(nz[["cont"]] == MIRA_Z_EXPECT[["cont"]], nz[["within"]] == MIRA_Z_EXPECT[["within"]], nz[["rev"]] == MIRA_Z_EXPECT[["rev"]])
  tc <- c(cont = CRIM, within = ORNG, rev = TEAL, none = LGREY)
  tl <- c(cont = sprintf("Gaia continues the change (z > 2), %d", nz[["cont"]]),
          within = sprintf("Gaia within 2 SD of the late era, %d", nz[["within"]]),
          rev = sprintf("Gaia reverses the change (z < -2), %d", nz[["rev"]]),
          none = sprintf("Within the null, %s", format(nz[["none"]], big.mark = ",")))
  lab <- p %>% filter(name %in% c("V391 Cyg", "LX Cyg", "W Dra", "Z Tau", "BK Ori"))
  thr <- 1e3 * MIRA_THR; med <- 1e3 * MIRA_MED
  XL <- c(-5.8, 4.8); YL <- c(-5.2, 8.2)
  stopifnot(min(p$x) > XL[1], max(p$x) < XL[2], min(p$y) > YL[1], max(p$y) < YL[2])
  ggplot(p, aes(x, y)) +
    annotate("rect", xmin = 0, xmax = Inf, ymin = 0, ymax = Inf, fill = alpha(CRIM, 0.04)) +
    annotate("rect", xmin = -Inf, xmax = 0, ymin = -Inf, ymax = 0, fill = alpha(CRIM, 0.04)) +
    annotate("rect", xmin = med - thr, xmax = med + thr, ymin = -Inf, ymax = Inf, fill = BAND) +
    geom_hline(yintercept = 0, colour = LGREY, linewidth = 0.25) + geom_vline(xintercept = 0, colour = LGREY, linewidth = 0.25) +
    geom_point(data = p %>% filter(zg == "none"), colour = LGREY, size = 0.5, alpha = 0.6) +
    geom_point(data = p %>% filter(zg != "none"), aes(colour = zg), size = 1.0) +
    blabel(data = lab, aes(label = name), hjust = -0.12, vjust = 0.5) +
    annotate("text", XL[2] - 0.1, YL[2] - 0.1, hjust = 1, vjust = 1, colour = CRIM, label = "Both lengthen") +
    annotate("text", XL[1] + 0.1, YL[1] + 0.1, hjust = 0, vjust = 0, colour = CRIM, label = "Both shorten") +
    annotate("text", med + thr + 0.08, YL[2] - 0.1, hjust = 0, vjust = 1, colour = GREY2, label = "Null band") +
    scale_colour_manual(values = tc, labels = tl, name = NULL) +
    scale_x_continuous(limits = XL, breaks = -5:4, labels = function(x) sub("^-", "−", x)) +
    scale_y_continuous(limits = YL, breaks = seq(-4, 8, 2), labels = function(x) sub("^-", "−", x)) +
    labs(x = expression("Rate between plate eras ("*10^-3*" yr"^-1*")"),
         y = expression("Rate from the late plate era to Gaia ("*10^-3*" yr"^-1*")")) +
    guides(colour = guide_legend(nrow = 2, override.aes = list(size = 1.4)))
}
e04_save <- function() save_panel(e04(), "E04", HALF, 7.4)

e05 <- function() {
  a <- miras() %>% filter(tier == "A") %>% arrange(rank) %>%
    mutate(row = row_number(),
           r1 = 1e3 * dlnp_dt_plates_per_yr,
           e1 = 1e3 * sqrt((p_early_err_d / p_early_d)^2 + (p_late_err_d / p_late_d)^2) / (year_late - year_early),
           r2 = 1e3 * dlnp_dt_late_to_gaia_per_yr,
           e2 = 1e3 * sqrt((p_late_err_d / p_late_d)^2 + (p_gaia_err_d / p_gaia_d)^2) / (GAIA_YR - year_late),
           ztf = case_when(is.na(p_ztf_d) ~ NA, TRUE ~ sign(log(p_ztf_d / p_late_d)) == sign(dlnp_dt_plates_per_yr)),
           per = sprintf("%.0f → %.0f → %.0f", p_early_d, p_late_d, p_gaia_d),
           pub = c(N = "None", K = "Known", O = "Opposite sign")[literature],
           grade = ifelse(hand_grade == "known", "Known", tools::toTitleCase(hand_grade)))
  stopifnot(nrow(a) == MIRA_EXPECT$A, "V391 Cyg" %in% a$name, all(a$hand_grade %in% names(GRADE_ALPHA)),
            sum(a$pub == "None") == MIRA_EXPECT$A_none,
            sum(a$pub == "None" & a$grade %in% c("Strong", "Moderate")) == MIRA_EXPECT$A_none_sm,
            abs(a$r1[1] - 1e3 * log(a$p_late_d[1] / a$p_early_d[1]) / (a$year_late[1] - a$year_early[1])) < 0.01)
  band <- a %>% filter(row %% 2 == 0)
  ylim_ <- c(nrow(a) + 0.7, -2.5)
  base <- function() list(geom_rect(data = band, aes(xmin = -Inf, xmax = Inf, ymin = row - 0.5, ymax = row + 0.5), fill = BAND, inherit.aes = FALSE),
                          scale_y_reverse(limits = ylim_, expand = expansion(0)))
  hdr <- function(x, lab, hj = 0) annotate("text", x, 0.1, label = lab, hjust = hj, vjust = 0, colour = GREY2, lineheight = 1.05)
  t1 <- ggplot(a) + base() +
    geom_text(aes(0, row, label = name), hjust = 0) + geom_text(aes(1.75, row, label = per), hjust = 0) +
    hdr(0, "Star") + hdr(1.75, "Period (d): early, late, Gaia") +
    scale_x_continuous(limits = c(0, 2.9), expand = expansion(0)) + void6 + theme(plot.margin = margin(0, 0, 13, 2))
  long <- bind_rows(a %>% transmute(row = row - 0.17, r = r1, e = e1, what = "Between plate eras"),
                    a %>% transmute(row = row + 0.17, r = r2, e = e2, what = "Late plate era to Gaia"))
  thr <- 1e3 * MIRA_THR; med <- 1e3 * MIRA_MED
  fc <- c("Between plate eras" = NAVY, "Late plate era to Gaia" = SRC_COL[["Gaia DR4"]])
  fs <- c("Between plate eras" = 16, "Late plate era to Gaia" = 18)
  f <- ggplot(long, aes(r, row)) + base() +
    annotate("rect", xmin = med - thr, xmax = med + thr, ymin = -Inf, ymax = nrow(a) + 0.5, fill = alpha(GREY2, 0.12)) +
    geom_vline(xintercept = 0, linetype = "dashed", colour = GREY2, linewidth = 0.25) +
    geom_errorbar(aes(xmin = r - 1.96 * e, xmax = r + 1.96 * e, colour = what), width = 0, linewidth = 0.3, alpha = 0.8, orientation = "y") +
    geom_point(aes(colour = what, shape = what), size = 1.1) +
    annotate("text", -2.4, 0.1, hjust = 0, vjust = 0, colour = NAVY, label = "Period shortens") +
    annotate("text", 5.2, 0.1, hjust = 1, vjust = 0, colour = CRIM, label = "Period lengthens") +
    scale_colour_manual(values = fc, name = NULL) + scale_shape_manual(values = fs, name = NULL) +
    scale_x_continuous(breaks = -2:5, labels = function(x) sub("^-", "−", x)) + coord_cartesian(xlim = c(-2.4, 5.2)) +
    labs(x = expression("Change of ln period per year ("*10^-3*" yr"^-1*"), 95% CI from bootstrap errors"), y = NULL) +
    theme(axis.line.y = element_blank(), axis.ticks.y = element_blank(), axis.text.y = element_blank(),
          legend.position = "bottom", legend.box.margin = margin(-2, 0, 0, 0), plot.margin = margin(0, 2, 2, 2))
  g <- a %>% transmute(row, rob = plate_series_robust, ztf, grade, pub)
  t2 <- ggplot(g) + base() +
    geom_point(aes(0.3, row), shape = ifelse(g$rob, 16, 1), colour = ifelse(g$rob, NAVY, LGREY), size = ifelse(g$rob, 1.3, 0.9)) +
    geom_point(data = g %>% filter(!is.na(ztf)), aes(1.0, row), shape = ifelse(g$ztf[!is.na(g$ztf)], 16, 1),
               colour = ifelse(g$ztf[!is.na(g$ztf)], NAVY, LGREY), size = ifelse(g$ztf[!is.na(g$ztf)], 1.3, 0.9)) +
    geom_text(data = g %>% filter(is.na(ztf)), aes(1.0, row, label = "no data"), colour = GREY2) +
    geom_text(aes(1.75, row, label = grade), hjust = 0) +
    geom_text(aes(2.6, row, label = pub, colour = I(ifelse(pub == "None", CRIM, "#262626"))), hjust = 0) +
    hdr(0.3, "Series\nrobust", 0.5) + hdr(1.0, "ZTF\ncontinues", 0.5) + hdr(1.75, "By eye") + hdr(2.6, "Published\nchange") +
    scale_x_continuous(limits = c(0, 3.7), expand = expansion(0)) + void6 + theme(plot.margin = margin(0, 2, 13, 0))
  (t1 | f | t2) + plot_layout(widths = c(2.9, 3.0, 2.35))
}
e05_save <- function() save_panel(e05(), "E05", FULL, 9.6)

e06 <- function() {
  d <- rd("v391_lc.csv")
  blk <- tibble(y0 = c(1920, 1940, 1960, 1980), P = c(487, 471, 455, 457))
  m <- rd("fig3_mira.csv", FD) %>% filter(star == "V391 Cyg", src == "Plates, 20-yr block")
  stopifnot(nrow(d) == 1197, sum(d$kind == "det" & d$year >= 1925 & d$year < 1953) >= 222, all(round(m$P) == blk$P))
  ggplot(d, aes(year, mag)) +
    annotate("rect", xmin = 1953, xmax = 1968, ymin = -Inf, ymax = Inf, fill = BAND) +
    geom_point(data = d %>% filter(kind == "ul"), shape = 6, size = 0.4, colour = LGREY, stroke = 0.25) +
    geom_point(data = d %>% filter(kind == "det"), size = 0.45, colour = NAVY, alpha = 0.75) +
    geom_segment(data = blk, aes(x = y0 + 0.5, xend = pmin(y0 + 19.5, 1992.5), y = 10.55, yend = 10.55), colour = GOLD, linewidth = 0.5) +
    geom_text(data = blk, aes(y0 + 10, 10.45, label = sprintf("%d d", P)), vjust = 0, colour = "#262626") +
    annotate("text", 1960.5, 17.6, label = "No plates", colour = GREY2) +
    annotate("text", 1887, 10.0, hjust = 0, vjust = 0, label = "V391 Cyg. Period in each 20-year block of plates:") +
    scale_y_reverse(limits = c(17.8, 9.85)) + scale_x_continuous(limits = c(1885, 1993), breaks = seq(1890, 1990, 20)) +
    labs(x = "Year", y = "B magnitude (APASS calibrated)")
}
e06_save <- function() save_panel(e06(), "E06", TWO3, 5.0)

e07 <- function() {
  l <- rd("v391_ls.csv")
  pk <- l %>% slice_max(power)
  stopifnot(abs(pk$period_d - 478.7) < 0.05, abs(pk$period_d - CHK$v391$ls_peak_d) < 0.05)
  ggplot(l, aes(period_d, power)) +
    geom_vline(xintercept = 405, linetype = "dashed", colour = CRIM, linewidth = 0.35) +
    geom_line(colour = NAVY, linewidth = 0.35) +
    annotate("text", 398, 0.66, hjust = 1, vjust = 1, colour = CRIM, lineheight = 1.15, label = "GCVS\n405 d\n(1937)") +
    annotate("text", pk$period_d + 18, pk$power, hjust = 0, vjust = 1, colour = NAVY, lineheight = 1.15,
             label = sprintf("Peak\n%.0f d", pk$period_d)) +
    annotate("text", 690, 0.66, hjust = 1, vjust = 1, colour = GREY2, label = "222 detections,\n1925 to 1953", lineheight = 1.15) +
    scale_x_continuous(limits = c(300, 700), breaks = seq(300, 700, 100)) +
    scale_y_continuous(limits = c(0, 0.67), expand = expansion(c(0, 0.02))) +
    labs(x = "Trial period (d)", y = "Lomb-Scargle power")
}
e07_save <- function() save_panel(e07(), "E07", ONE3, 5.0)
