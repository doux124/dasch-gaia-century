MSRC_SHP <- c("Plates, 20-year block" = 1, "Plates, era with error" = 16, "Gaia DR4" = 18, "ZTF" = 17)
GAIA_YR <- 2017.4
miras <- function() read_csv(MIRA_CSV, show_col_types = FALSE,
                              col_types = cols(gaia_dr4_source_id = col_character())) %>%
  mutate(gid = ifelse(startsWith(gaia_dr4_source_id, "gdr4_"), gaia_dr4_source_id, paste0("gdr4_", gaia_dr4_source_id)))
MIRA_MED <- if (!is.null(CHK$mira_rank$pop_median_dd)) CHK$mira_rank$pop_median_dd else -6.570124536615674e-06
MIRA_THR <- if (!is.null(CHK$mira_rank$threshold_abs_rate_dd)) CHK$mira_rank$threshold_abs_rate_dd else 0.00035703312447438206
MIRA_EXPECT <- list(pop = 1049, null = 226, pass = 82, A = 28, B = 28, C = 26, A_up = 11, A_none = 20, A_none_sm = 11)
GRADE_ALPHA <- c(strong = 1, known = 1, moderate = 0.75, weak = 0.3, alias = 0.3)
MIRA_Z_EXPECT <- c(cont = 11, within = 40, rev = 31, cont_new_sm = 5)
mira_z <- function(p) {
  g <- log(p$p_gaia / p$P_late)
  non <- g[!(p$tier %in% c("A", "B", "C"))]
  m <- median(non); s <- 1.4826 * median(abs(non - m))
  sign(p$rate_dd) * (g - m) / s
}

e02 <- function() {
  pz <- rd("mira_pop.csv") %>% mutate(z = mira_z(.)) %>% select(id, z)
  a <- miras() %>% filter(tier == "A") %>% left_join(pz, by = c("gid" = "id"))
  n_up <- sum(a$dlnp_dt_plates_per_yr > 0)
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
    annotate("text", 1960.5, 19, colour = GREY2, label = "Few\nplates", lineheight = 1.05) +
    scale_shape_manual(values = MSRC_SHP, breaks = c("Plates, era with error", "Gaia DR4", "ZTF"),
                       labels = c("Plates, era", "Gaia DR4", "ZTF"), name = NULL) +
    scale_x_continuous(limits = c(1930, 2033), breaks = c(1940, 1960, 1980, 2000, 2020)) +
    scale_y_continuous(limits = c(-16, 28), breaks = seq(-15, 25, 5)) +
    labs(x = "Year", y = "Period change since the early plate era (%)") +
    guides(shape = guide_legend(override.aes = list(colour = GREY2)))
}

e03 <- function() {
  p <- rd("mira_pop.csv") %>% mutate(x = 1e3 * (rate_dd - MIRA_MED))
  thr <- 1e3 * MIRA_THR
  v2 <- file.exists(file.path(GD, "mira_null_v2.csv"))
  if (v2) {
    nj <- fromJSON(file.path(GD, "mira_null_v2.json"))
    nl <- rd("mira_null_v2.csv") %>% mutate(x = 1e3 * (rate_dd - MIRA_MED))
    exp_lab <- sprintf("%.0f expected with 2%% jitter,\n%.0f with 2.5%%", nj$expected_false_at_paper_thr[["0.02"]],
                       nj$expected_false_at_paper_thr[["0.025"]])
  } else {
    nl <- rd("mira_null.csv") %>% mutate(x = 1e3 * (rate_dd - MIRA_MED), w = 1)
    exp_lab <- sprintf("%.0f expected", 0.01 * nrow(p))
  }
  bw <- thr / 4
  XL <- c(-5.8, 4.8)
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

e04 <- function() {
  p <- rd("mira_pop.csv") %>% mutate(z = mira_z(.), x = 1e3 * rate_dd, y = 1e3 * log(p_gaia / P_late) / (GAIA_YR - Y_late),
                                      tier = coalesce(tier, "none"), tier = ifelse(tier %in% c("A", "B", "C"), tier, "none"),
                                      zg = case_when(tier == "none" ~ "none", z > 2 ~ "cont", z < -2 ~ "rev", TRUE ~ "within"))
  m <- miras() %>% transmute(id = gid, name, chk = 1e3 * dlnp_dt_late_to_gaia_per_yr)
  p <- p %>% left_join(m, by = "id")
  nt <- table(factor(p$tier, c("A", "B", "C", "none")))
  nz <- table(factor(p$zg, c("cont", "within", "rev", "none")))
  tc <- c(cont = CRIM, within = ORNG, rev = TEAL, none = LGREY)
  tl <- c(cont = sprintf("Gaia continues the change (z > 2), %d", nz[["cont"]]),
          within = sprintf("Gaia within 2 SD of the late era, %d", nz[["within"]]),
          rev = sprintf("Gaia reverses the change (z < -2), %d", nz[["rev"]]),
          none = sprintf("Within the null, %s", format(nz[["none"]], big.mark = ",")))
  lab <- p %>% filter(name %in% c("V391 Cyg", "LX Cyg", "W Dra", "Z Tau", "BK Ori"))
  thr <- 1e3 * MIRA_THR; med <- 1e3 * MIRA_MED
  XL <- c(-5.8, 4.8); YL <- c(-5.2, 8.2)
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

e07 <- function() {
  l <- rd("v391_ls.csv")
  pk <- l %>% slice_max(power)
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
