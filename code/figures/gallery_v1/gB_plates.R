TIER_COL <- c("A1" = NAVY, "A2" = TEAL, "B" = PURP, "D" = GREY2)
TIER_LAB <- c("A1" = "A1 eclipsing binaries", "A2" = "A2 single dips", "B" = "B long-period variables", "D" = "D controls")

b01 <- function() {
  u <- rd("fig1_usable.csv", FD) %>% mutate(x = (pmax(b_lo, 10) + pmin(b_hi, 18)) / 2)
  stopifnot(nrow(u) == 32)
  bright <- u %>% filter(b_hi <= 14) %>% group_by(tier) %>% summarise(s = sum(usable_share * n) / sum(n))
  stopifnot(round(100 * min(bright$s)) == 89, round(100 * max(bright$s)) == 96)
  ends <- u %>% group_by(tier) %>% filter(x == min(x))
  ggplot(u, aes(x, 100 * usable_share, colour = tier)) +
    geom_line(linewidth = 0.45) + geom_point(aes(size = n), alpha = 0.9) +
    annotate("text", 17.6, 97, hjust = 1, vjust = 1, label = sprintf("Brighter than B = 14: %.0f to %.0f%% usable", 100 * min(bright$s), 100 * max(bright$s))) +
    geom_text(data = tibble(tier = names(TIER_LAB), x = 10.6, y = c(40, 32, 24, 16)), aes(x, y, label = TIER_LAB[tier]),
              hjust = 0, show.legend = FALSE) +
    scale_colour_manual(values = TIER_COL, guide = "none") +
    scale_size_area(max_size = 2.4, breaks = c(100, 1000, 4000), labels = comma0, name = "Targets in bin") +
    scale_x_continuous(breaks = c(10.5, 11.5, 12.5, 13.5, 14.5, 15.5, 16.5, 17.5),
                       labels = c("<11", "11-12", "12-13", "13-14", "14-15", "15-16", "16-17", ">17")) +
    scale_y_continuous(limits = c(0, 100), expand = expansion(c(0.02, 0.02))) +
    labs(x = "APASS B magnitude", y = "Usable century light curve (%)")
}
b01_save <- function() save_panel(b01(), "B01", HALF, 6.2)

b02 <- function() {
  m <- rd("fig1_missed.csv", FD) %>% filter(n >= 200)
  a <- rd("fig1_missed.csv", FD) %>% filter(series == "all")
  r1 <- with(a %>% filter(margin_mid > 0.5, margin_mid < 1), sum(n_missed) / sum(n))
  r2 <- with(a %>% filter(margin_mid > 1.5, margin_mid < 3), sum(n_missed) / sum(n))
  stopifnot(abs(r1 - 0.22) < 0.015)
  lab <- c(all = "All series", md = "Series md", ac = "Series ac", ax = "Series ax")
  ends <- m %>% group_by(series) %>% filter(margin_mid == max(margin_mid)) %>% ungroup() %>% arrange(rate) %>%
    mutate(y = 100 * rate)
  ends$y[1] <- max(ends$y[1], 3.5)
  for (i in 2:nrow(ends)) ends$y[i] <- max(ends$y[i], ends$y[i - 1] + 7)
  ggplot(m, aes(margin_mid, 100 * rate, group = series)) +
    annotate("rect", xmin = 0.5, xmax = 1, ymin = -Inf, ymax = Inf, fill = BAND) +
    geom_line(data = m %>% filter(series != "all"), colour = LGREY, linewidth = 0.35) +
    geom_line(data = m %>% filter(series == "all"), colour = NAVY, linewidth = 0.6) +
    geom_point(data = m %>% filter(series == "all"), colour = NAVY, size = 0.9) +
    geom_text(data = ends, aes(margin_mid + 0.06, y, label = lab[series],
                               colour = series == "all"), hjust = 0, show.legend = FALSE) +
    annotate("text", 0.75, 98, vjust = 1, lineheight = 1.15,
             label = sprintf("%.0f%% missed with\nthe limit 0.5 to 1 mag deeper", 100 * r1)) +
    annotate("text", 2.25, 60, lineheight = 1.15, label = sprintf("%.0f%% missed even\n1.5 to 3 mag deeper", 100 * r2)) +
    scale_colour_manual(values = c("TRUE" = NAVY, "FALSE" = GREY2)) +
    scale_x_continuous(limits = c(-0.5, 3.45), breaks = 0:3) +
    scale_y_continuous(limits = c(0, 100), expand = expansion(c(0.01, 0.02))) +
    labs(x = "Plate limit minus the star's reference magnitude (mag)", y = "Constant star not detected (%)")
}
b02_save <- function() save_panel(b02(), "B02", HALF, 6.2)

b03 <- function() {
  d <- rd("tyc_lc.csv"); ref <- d$ref[1]
  w <- d %>% filter(year > 1942.5, year < 1945.5)
  stopifnot(nrow(w) == 117, all(w$kind == "ul" | w$mag > ref + 0.5))
  base <- function(x) ggplot(x, aes(year, mag)) +
    geom_hline(yintercept = ref, colour = GOLD, linewidth = 0.3) +
    geom_point(data = x %>% filter(kind == "ul"), shape = 6, size = 0.45, colour = LGREY, stroke = 0.25) +
    geom_point(data = x %>% filter(kind == "det"), size = 0.35, colour = NAVY, alpha = 0.7) +
    scale_y_reverse() + labs(x = "Year", y = "B magnitude")
  yl <- c(16.6, 11.3)
  full <- base(d) + annotate("rect", xmin = 1942.5, xmax = 1945.5, ymin = -Inf, ymax = Inf, fill = alpha(CRIM, 0.12)) +
    annotate("text", 1960, 16.5, hjust = 0, vjust = 0, colour = CRIM,
             label = "1942.5 to 1945.5:\n117 of 117 exposures\nfaint or undetected", lineheight = 1.1) +
    annotate("text", 1888, 16.5, hjust = 0, vjust = 0, colour = GREY2,
             label = "Dots: detections. Triangles: plate limits where the star was not seen") +
    coord_cartesian(ylim = yl) + scale_x_continuous(breaks = seq(1890, 1990, 10))
  zoom <- base(d %>% filter(year > 1936, year < 1952)) +
    annotate("rect", xmin = 1942.5, xmax = 1945.5, ymin = -Inf, ymax = Inf, fill = alpha(CRIM, 0.12)) +
    annotate("text", 1951.8, 11.45, hjust = 1, vjust = 1, label = "TYC 2505-672-1") +
    coord_cartesian(ylim = yl) + scale_x_continuous(breaks = seq(1936, 1952, 4)) + labs(y = NULL)
  full + zoom + plot_layout(widths = c(2.3, 1))
}
b03_save <- function() save_panel(b03(), "B03", FULL, 4.6)

c01 <- function() {
  depth_col <- c("0.3" = LGREY, "0.5" = TEAL, "0.75" = "#3d4ea8", "1" = NAVY)
  eb <- rd("eb_inj.csv") %>% mutate(bin = cut(n_det_in_true, c(-1, 4, 9, 19, 39, 1e6),
                                              labels = c("0-4", "5-9", "10-19", "20-39", "40+")))
  e <- eb %>% group_by(depth, bin) %>% summarise(r = mean(rec_either), n = n(), .groups = "drop") %>%
    mutate(depth = factor(lab_num(depth), names(depth_col)))
  chk <- e %>% filter(depth == "0.3", bin == "10-19") %>% pull(r)
  stopifnot(abs(chk - 0.614) < 0.005)
  pa <- ggplot(e, aes(bin, 100 * r, colour = depth, group = depth)) + geom_line(linewidth = 0.45) + geom_point(size = 0.9) +
    annotate("text", 5.2, 50, hjust = 1, label = "Injected depth") +
    annotate("text", 5.2, c(40, 31, 22, 13), hjust = 1, colour = rev(depth_col), label = paste(rev(names(depth_col)), "mag")) +
    scale_colour_manual(values = depth_col, guide = "none") +
    scale_x_discrete(expand = expansion(add = c(0.3, 0.3))) +
    labs(x = "Detections inside the injected eclipse", y = "Recovered (%)") +
    annotate("text", 5.2, 1, hjust = 1, vjust = 0, colour = GREY2, label = "Eclipses on the Gaia ephemeris")
  se <- rd("se_inj.csv") %>% mutate(bin = cut(n_inside, c(0, 9, 19, 39, 79, 1e6), labels = c("1-9", "10-19", "20-39", "40-79", "80+")))
  s <- se %>% filter(!is.na(bin)) %>% group_by(depth, bin) %>% summarise(r = mean(rec), n = n(), .groups = "drop") %>%
    filter(lab_num(depth) %in% names(depth_col)) %>% mutate(depth = factor(lab_num(depth), names(depth_col)))
  stopifnot(abs(s %>% filter(depth == "1", bin == "40-79") %>% pull(r) - 0.78) < 0.01)
  pb <- ggplot(s, aes(bin, 100 * r, colour = depth, group = depth)) + geom_line(linewidth = 0.45) + geom_point(size = 0.9) +
    scale_colour_manual(values = depth_col, guide = "none") + scale_x_discrete(expand = expansion(add = c(0.3, 0.3))) +
    labs(x = "Plates inside the injected fade", y = NULL) +
    annotate("text", 0.8, 100, hjust = 0, vjust = 1, colour = GREY2, label = "Single fades, blind")
  bl <- rd("bls_inj.csv") %>% mutate(bin = cut(P_inj, c(400, 1000, 2500, 8000), labels = c("400-1,000", "1,000-2,500", "2,500-8,000")))
  b <- bl %>% group_by(depth, bin) %>% summarise(r = mean(rec), .groups = "drop") %>%
    mutate(depth = factor(lab_num(depth), names(depth_col)))
  pc <- ggplot(b, aes(bin, 100 * r, colour = depth, group = depth)) + geom_line(linewidth = 0.45) + geom_point(size = 0.9) +
    scale_colour_manual(values = depth_col, guide = "none") + scale_x_discrete(expand = expansion(add = c(0.4, 0.4))) +
    labs(x = "Injected period (d)", y = NULL) +
    annotate("text", 3.5, 100, hjust = 1, vjust = 1, colour = GREY2, label = "Periodic eclipses, blind BLS")
  (pa | pb | pc) + plot_layout(widths = c(1.15, 1.15, 0.8)) &
    scale_y_continuous(limits = c(0, 100), expand = expansion(c(0.01, 0.03)))
}
c01_save <- function() save_panel(c01(), "C01", FULL, 5.4)

c02 <- function() {
  d <- tribble(~search, ~obs, ~exp, ~note,
               "Eclipses on the Gaia ephemeris\n(2,470 binaries)", 397, 25, "",
               "Mira period changes\n(783 Miras)", 46, 8, "",
               "Single fades, before the screen\n(1,514 single dips)", 33, 15, "",
               "Bent O-C, period change\n(177 binaries)", 5, 1.8, "") %>%
    mutate(search = factor(search, rev(search)))
  ggplot(d, aes(y = search)) +
    geom_segment(aes(x = exp, xend = obs, yend = search), colour = LGREY, linewidth = 0.8) +
    geom_point(aes(x = exp), shape = 21, fill = "white", colour = GREY2, size = 1.8, stroke = 0.4) +
    geom_point(aes(x = obs), colour = CRIM, size = 1.8) +
    geom_text(aes(x = obs * 1.25, label = sprintf("%s found, %s expected", comma0(obs), lab_num(exp))), hjust = 0) +
    annotate("text", 1.12, 4.55, hjust = 0, colour = GREY2, label = "Expected at the 1% false-alarm threshold") +
    annotate("point", 0.9, 4.55, shape = 21, fill = "white", colour = GREY2, size = 1.4) +
    annotate("text", 1.12, 0.45, hjust = 0, colour = CRIM, label = "Found") + annotate("point", 0.9, 0.45, colour = CRIM, size = 1.4) +
    scale_x_log10(limits = c(0.8, 15000), breaks = c(1, 3, 10, 30, 100, 300, 1000), labels = comma0) +
    scale_y_discrete(expand = expansion(add = 0.7)) +
    labs(x = "Stars passing (log scale)", y = NULL)
}
c02_save <- function() save_panel(c02(), "C02", HALF, 4.6)
