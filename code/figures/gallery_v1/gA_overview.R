a01 <- function() {
  t <- rd("timeline_year.csv")
  ns <- t$n_stars[1]
  t <- t %>% mutate(det = n_det / ns, ul = n_ul / ns)
  stopifnot(min(t$yr) == 1885, max(t$yr) == 1992)
  long <- t %>% select(yr, det, ul) %>% pivot_longer(-yr) %>%
    mutate(name = factor(name, c("ul", "det"), c("Upper limit (no detection)", "Detection")))
  eras <- tibble(x0 = c(1885, 1925, 1953, 1968), x1 = c(1925, 1953, 1968, 1993),
                 lab = c("Era A", "Era B", "Menzel gap", "Era C"), fill = c(BAND, "white", "#E9EBEF", BAND))
  ymax <- max(t$det + t$ul) * 1.18
  top <- ggplot() +
    geom_rect(data = eras, aes(xmin = x0, xmax = x1, ymin = 0, ymax = ymax), fill = eras$fill, colour = NA) +
    geom_col(data = long, aes(yr + 0.5, value, fill = name), width = 0.9) +
    geom_text(data = eras, aes((x0 + x1) / 2, ymax * 0.95, label = lab), colour = GREY2, vjust = 1) +
    annotate("text", 2028, ymax * 0.95, label = "DASCH plates, 1885 to 1992", hjust = 1, vjust = 1) +
    annotate("text", 2028, ymax * 0.80, hjust = 1, vjust = 1, colour = GREY2,
             label = sprintf("Cleaned exposures per control star (%s stars)", comma0(ns))) +
    annotate("text", 2028, ymax * 0.62, hjust = 1, vjust = 1, colour = NAVY, label = "Detections") +
    annotate("text", 2028, ymax * 0.50, hjust = 1, vjust = 1, colour = LGREY, label = "Upper limits (star not detected)") +
    scale_fill_manual(values = c("Detection" = NAVY, "Upper limit (no detection)" = LGREY), guide = "none") +
    scale_x_continuous(limits = c(1883, 2029), expand = c(0, 0), breaks = seq(1890, 2020, 10)) +
    scale_y_continuous(expand = c(0, 0), limits = c(0, ymax)) +
    labs(x = NULL, y = "Exposures per star per year") +
    theme(axis.text.x = element_blank(), axis.ticks.x = element_blank(), axis.line.x = element_blank())
  sv <- tibble(s = c("ASAS-3", "Gaia DR4", "ZTF", "TESS"), x0 = c(2000.9, 2014.6, 2018.2, 2018.6),
               x1 = c(2009.9, 2020.1, 2026.9, 2026.9), row = c(1, 2, 1, 3))
  bot <- ggplot(sv) +
    annotate("segment", x = 1885, xend = 2026.9, y = 0.2, yend = 0.2, colour = GREY2, linewidth = 0.25) +
    annotate("segment", x = c(1885, 2026.9), xend = c(1885, 2026.9), y = 0.2, yend = 0.55, colour = GREY2, linewidth = 0.25) +
    annotate("label", 1955, 0.2, colour = GREY2, label = "Up to 140 years of photometry for the same star", fill = "white",
             border.colour = NA, label.padding = unit(0.15, "lines"), family = "Arial", size = GT) +
    geom_segment(aes(x = x0, xend = x1, y = row, yend = row, colour = s), linewidth = 2.2, lineend = "round") +
    geom_text(aes(x0 - 1.5, row, label = s), hjust = 1) +
    scale_colour_manual(values = SRC_COL, guide = "none") +
    scale_x_continuous(limits = c(1883, 2029), expand = c(0, 0), breaks = seq(1890, 2020, 10)) +
    scale_y_reverse(limits = c(3.6, -0.3)) + labs(x = "Year", y = NULL) +
    theme(axis.text.y = element_blank(), axis.ticks.y = element_blank(), axis.line.y = element_blank())
  top / bot + plot_layout(heights = c(2.3, 1))
}
a01_save <- function() save_panel(a01(), "A01", FULL, 5.2)

a02 <- function() {
  r <- read_csv(file.path(REL, "eb_century_ephemerides.csv"), show_col_types = FALSE) %>% filter(name == "RS Cep")
  er <- rd("eb_eras.csv") %>% filter(id == paste0("gdr4_", r$gaia_dr4_source_id))
  stopifnot(nrow(r) == 1, nrow(er) == 4)
  yr0 <- er$year[er$era == "G"] - er$E[er$era == "G"] * r$p_century_d / 365.25
  E <- seq(-3400, 50, by = 10)
  cone <- tibble(E, year = yr0 + E * r$p_century_d / 365.25,
                 g_mid = (r$p_gaia_d - r$p_century_d) * E, g_sd = abs(E) * r$p_gaia_err_d,
                 c_sd = sqrt((E * r$p_century_err_d)^2 + r$tmin_err_d^2))
  hw <- r$eclipse_width_phase * r$p_century_d / 2
  pts <- er %>% mutate(oc = s * P, err = s_err * P, src = ifelse(era == "G", "Gaia DR4", "Plates"))
  off1911 <- (r$p_gaia_d - r$p_century_d) * er$E[er$era == "A"]
  ggplot(cone, aes(year)) +
    annotate("rect", xmin = -Inf, xmax = Inf, ymin = -hw, ymax = hw, fill = BAND) +
    geom_ribbon(aes(ymin = g_mid - g_sd, ymax = g_mid + g_sd), fill = alpha(CRIM, 0.12)) +
    geom_line(aes(y = g_mid), colour = CRIM, linewidth = 0.4) +
    geom_ribbon(aes(ymin = -c_sd, ymax = c_sd), fill = alpha(GOLD, 0.35)) +
    geom_hline(yintercept = 0, colour = GOLD, linewidth = 0.4) +
    geom_errorbar(data = pts, aes(ymin = oc - err, ymax = oc + err, colour = src), width = 0, linewidth = 0.3) +
    geom_point(data = pts, aes(y = oc, colour = src, shape = src), size = 1.3) +
    annotate("text", 1906, max(cone$g_mid + cone$g_sd) * 0.98, hjust = 0, vjust = 1, colour = CRIM,
             label = "Gaia DR4 period alone, ±1σ") +
    annotate("text", 2016, -hw - 0.25, hjust = 1, vjust = 1, colour = "#8a6d00", label = "Century ephemeris, ±1σ") +
    annotate("text", 2016, hw + 0.2, hjust = 1, vjust = 0, colour = GREY2, label = "Eclipse half-width") +
    annotate("text", 2020, max(cone$g_mid + cone$g_sd) * 0.98, hjust = 1, vjust = 1,
             label = sprintf("RS Cep, P = %.4f d", r$p_century_d)) +
    annotate("text", 1906, -5.4, hjust = 0, vjust = 0, lineheight = 1.1,
             label = sprintf("For 1911, Gaia's period puts the eclipse %.1f d %s,\n%.0f half-widths off; the plates find it on time",
                             abs(off1911), ifelse(off1911 < 0, "early", "late"), abs(off1911) / hw)) +
    scale_colour_manual(values = SRC_COL, name = NULL) + scale_shape_manual(values = SRC_SHP, name = NULL) +
    scale_x_continuous(breaks = seq(1900, 2020, 20), limits = c(1905, 2021)) +
    labs(x = "Year", y = "Predicted minus century time of minimum (d)") +
    theme(legend.position = c(0.98, 0.3), legend.justification = c(1, 0.5), legend.direction = "vertical",
          legend.background = element_blank())
}
a02_save <- function() save_panel(a02(), "A02", HALF, 6.2)

a04_draw <- function(W, H) {
  local({
    box <- function(x, y, w, h, txt, fill = "white", col = "#262626", lwd = 0.6) {
      grid.roundrect(nat(x), nat(y), unit(w, "mm"), unit(h, "mm"), r = unit(1.1, "mm"),
                     gp = gpar(fill = fill, col = col, lwd = lwd))
      grid.text(txt, nat(x), nat(y), gp = gpar(fontfamily = FONT, fontsize = 6, lineheight = 1.15, col = "#262626"))
    }
    arr <- function(x0, y0, x1, y1) grid.lines(nat(c(x0, x1)), nat(c(y0, y1)), gp = gpar(lwd = 0.6, col = "#262626", fill = "#262626"),
                                              arrow = arrow(length = unit(1.1, "mm"), type = "closed"))
    seg <- function(x0, y0, x1, y1) grid.lines(nat(c(x0, x1)), nat(c(y0, y1)), gp = gpar(lwd = 0.6, col = "#262626"))
    cols <- list(
      list(h = "Tier A1, eclipsing binaries", c = NAVY, n = "10,205", nm = "439", p = "9,766", u = "2,500",
           s = "2,470 with a Gaia\neclipse model searched", r = "397 eclipses detected\n370 century ephemerides\n42 first periods outside Gaia"),
      list(h = "Tier A2, single dips", c = TEAL, n = "2,629", nm = "19", p = "2,610", u = "1,514",
           s = "1,514 searched\nfor single fades", r = "33 fades flagged, 6 kept:\n5 R CrB stars, 1 young star\nno single eclipses"),
      list(h = "Tier B, long-period variables", c = PURP, n = "21,430", nm = "1,476", p = "19,954", u = "6,512",
           s = sprintf("%s Miras with both\nplate eras reliable", format(MIRA_EXPECT$pop, big.mark = ",")),
           r = sprintf("%d period changes\n(11 expected by chance)\n%d strong or moderate, unpublished", MIRA_EXPECT$pass, MIRA_EXPECT$A_none_sm)),
      list(h = "Tier D, constant controls", c = GREY2, n = "12,000", nm = "69", p = "11,931", u = "6,047",
           s = "Null and injection\ntests for every detector", r = "Thresholds at 1% false alarms\nTrend floor -0.66 to +0.18\nmag per century"))
    cw <- W / 4; top <- H - 2
    for (i in seq_along(cols)) {
      k <- cols[[i]]; x0 <- cw * (i - 1); x <- x0 + cw / 2
      xm <- x0 + 1.5 + 12.5; mw <- 25; xe <- min(x0 + 1.5 + mw + 2 + 9.25, x0 + cw - 2 - 9.25)
      grid.rect(nat(x), nat(top - 2.4), unit(cw - 2, "mm"), unit(4.8, "mm"), gp = gpar(fill = k$c, col = NA))
      grid.text(k$h, nat(x), nat(top - 2.4), gp = gpar(fontfamily = FONT, fontsize = 6, col = "white"))
      y1 <- top - 9.5; y2 <- top - 22.5; y3 <- top - 34; y4 <- top - 46.5; y5 <- top - 62
      box(xm, y1, mw, 7.5, paste0("Gaia DR4 targets\nn = ", k$n))
      box(xm, y2, mw, 7.5, paste0("With plate data\nn = ", k$p))
      box(xm, y3, mw, 7.5, paste0("Usable light curve\nn = ", k$u))
      box(xe, (y1 + y2) / 2, 18.5, 7.5, paste0("No APASS match\nn = ", k$nm), fill = BAND, col = LGREY)
      box(x, y4, cw - 5, 9, k$s, fill = alpha(k$c, 0.07), col = k$c, lwd = 1.4)
      box(x, y5, cw - 3, 12, k$r, fill = if (i < 4) "#FBEAF0" else "#FBF3E0", col = if (i < 4) CRIM else GOLD, lwd = 1.0)
      arr(xm, y1 - 3.75, xm, y2 + 3.75)
      arr(xm, (y1 + y2) / 2, xe - 9.25, (y1 + y2) / 2)
      arr(xm, y2 - 3.75, xm, y3 + 3.75); arr(xm, y3 - 3.75, xm, y4 + 4.5); arr(xm, y4 - 4.5, xm, y5 + 6)
    }
    grid.text("Usable: at least 50 good detections in at least four decades. Boxes at the bottom give each search's result.", nat(W / 2), nat(2.5),
              gp = gpar(fontfamily = FONT, fontsize = 6, col = GREY2))
  })
}
a04 <- function() grid_panel("A04", FULL, 7.7, a04_draw)
