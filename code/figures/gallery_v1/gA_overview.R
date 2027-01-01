a01 <- function() {
  t <- rd("timeline_year.csv")
  ns <- t$n_stars[1]
  t <- t %>% mutate(det = n_det / ns, ul = n_ul / ns)
  long <- t %>% select(yr, det, ul) %>% pivot_longer(-yr) %>%
    mutate(name = factor(name, c("ul", "det"), c("Upper limit (no detection)", "Detection")))
  eras <- tibble(x0 = c(1885, 1925, 1953, 1968), x1 = c(1925, 1953, 1968, 1993),
                 lab = c("Era A", "Era B", "Menzel gap", "Era C"), fill = c(BAND, "white", "#E9EBEF", BAND))
  ymax <- max(t$det + t$ul) * 1.18
  top <- ggplot() +
    geom_rect(data = eras, aes(xmin = x0, xmax = x1, ymin = 0, ymax = ymax), fill = eras$fill, colour = NA) +
    geom_col(data = long, aes(yr + 0.5, value, fill = name), width = 0.9) +
    geom_text(data = eras, aes((x0 + x1) / 2, ymax * 0.95, label = lab), colour = GREY2, vjust = 1) +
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

a04_draw <- function(W, H) {
  local({
    txt_gp <- gpar(fontfamily = FONT, fontsize = 6, lineheight = 1.15, col = "#262626")
    box <- function(x, y, w, h, txt, fill = "white", col = "#262626", lwd = 0.6) {
      tg <- textGrob(txt, nat(x), nat(y), gp = txt_gp)
      grid.roundrect(nat(x), nat(y), unit(w, "mm"), unit(h, "mm"), r = unit(1.1, "mm"),
                     gp = gpar(fill = fill, col = col, lwd = lwd))
      grid.draw(tg)
    }
    arr <- function(x0, y0, x1, y1) grid.lines(nat(c(x0, x1)), nat(c(y0, y1)), gp = gpar(lwd = 0.6, col = "#262626", fill = "#262626"),
                                              arrow = arrow(length = unit(1.1, "mm"), type = "closed"))
    cols <- list(
      list(h = "Tier A1, eclipsing binaries", c = NAVY, n = "10,205", nm = "439", p = "9,766", u = "2,500",
           s = "2,470 with a Gaia\neclipse model searched", r = "415 eclipses detected\n380 century ephemerides\n46 not known outside Gaia"),
      list(h = "Tier A2, single dips", c = TEAL, n = "2,629", nm = "19", p = "2,610", u = "1,514",
           s = "1,492 searched\nfor single fades", r = "Fixed rate: 31 flagged, 6 kept\nPlate model: 43 flagged, 20 kept\n(9 R CrB), no single eclipses"),
      list(h = "Tier B, long-period variables", c = PURP, n = "21,430", nm = "1,476", p = "19,954", u = "6,512",
           s = sprintf("%s Miras with both\nplate eras reliable", format(MIRA_EXPECT$pop, big.mark = ",")),
           r = sprintf("%d passes (6 to 27 under random jitter)\n%d continued by Gaia, %d reversed\n%d of the %d new, strong or moderate",
                       MIRA_EXPECT$pass, MIRA_Z_EXPECT[["cont"]], MIRA_Z_EXPECT[["rev"]], MIRA_Z_EXPECT[["cont_new_sm"]], MIRA_Z_EXPECT[["cont"]])),
      list(h = "Tier D, constant controls", c = GREY2, n = "12,000", nm = "69", p = "11,931", u = "6,047",
           s = "Null and injection\ntests for every detector", r = "Thresholds at 1% false alarms\nTrend floor -0.66 to +0.18\nmag per century"))
    cw <- W / 4; top <- H - 2
    mw <- 21; ew <- 19; pad <- 1.5
    for (i in seq_along(cols)) {
      k <- cols[[i]]; x0 <- cw * (i - 1); x <- x0 + cw / 2
      xm <- x0 + pad + mw / 2; xe <- x0 + cw - pad - ew / 2
      grid.rect(nat(x), nat(top - 2.4), unit(cw - 2, "mm"), unit(4.8, "mm"), gp = gpar(fill = k$c, col = NA))
      grid.text(k$h, nat(x), nat(top - 2.4), gp = gpar(fontfamily = FONT, fontsize = 6, col = "white"))
      y1 <- top - 9.5; y2 <- top - 22.5; y3 <- top - 34; y4 <- top - 46.5; y5 <- top - 62
      box(xm, y1, mw, 7.5, paste0("Gaia DR4 targets\nn = ", k$n))
      box(xm, y2, mw, 7.5, paste0("With plate data\nn = ", k$p))
      box(xm, y3, mw, 7.5, paste0("Usable light curve\nn = ", k$u))
      box(xe, (y1 + y2) / 2, ew, 7.5, paste0("No APASS match\nn = ", k$nm), fill = BAND, col = LGREY)
      box(x, y4, cw - 5, 9, k$s, fill = alpha(k$c, 0.07), col = k$c, lwd = 1.4)
      box(x, y5, cw - 3, 12, k$r, fill = if (i < 4) "#FBEAF0" else "#FBF3E0", col = if (i < 4) CRIM else GOLD, lwd = 1.0)
      arr(xm, y1 - 3.75, xm, y2 + 3.75)
      arr(xm, (y1 + y2) / 2, xe - ew / 2, (y1 + y2) / 2)
      arr(xm, y2 - 3.75, xm, y3 + 3.75); arr(xm, y3 - 3.75, xm, y4 + 4.5); arr(xm, y4 - 4.5, xm, y5 + 6)
    }
  })
}
