card <- function(x, y, w, h) {
  grid.roundrect(nat(x + 0.5), nat(y - 0.6), nat(w), nat(h), r = unit(1.6, "mm"), just = c(0, 0),
                 gp = gpar(col = NA, fill = alpha("black", 0.07)))
  grid.roundrect(nat(x), nat(y), nat(w), nat(h), r = unit(1.6, "mm"), just = c(0, 0),
                 gp = gpar(col = "#D5DAE0", lwd = 0.5, fill = linearGradient(c("white", "#F7F8FA"), x1 = .5, y1 = 1, x2 = .5, y2 = 0)))
}
mini_axes <- function(xlab, ylab) {
  grid.lines(unit(c(0, 1), "npc"), unit(c(0, 0), "npc"), gp = gpar(col = "#262626", lwd = 0.5))
  grid.lines(unit(c(0, 0), "npc"), unit(c(0, 1), "npc"), gp = gpar(col = "#262626", lwd = 0.5))
  grid.text(xlab, unit(0.5, "npc"), unit(-2.2, "mm"), gp = gp_txt(), vjust = 1)
  grid.text(ylab, unit(-1.6, "mm"), unit(0.5, "npc"), rot = 90, gp = gp_txt(), vjust = 0)
}
star_blob <- function(x, y, r, a = 0.95, col = "#151515") {
  grid.circle(nat(x), nat(y), nat(r), gp = gpar(col = NA, fill = radialGradient(c(alpha(col, a), alpha(col, a * 0.6), alpha(col, 0)),
                                                                                  stops = c(0, 0.45, 1))))
}

a03_draw <- function(W, H) {
  f <- rd("fig2_folds.csv", FD) %>% filter(star == "RS Cep")
  r <- read_csv(file.path(REL, "eb_century_ephemerides.csv"), show_col_types = FALSE) %>% filter(name == "RS Cep")
  er <- rd("eb_eras.csv") %>% filter(id == paste0("gdr4_", r$gaia_dr4_source_id)) %>% mutate(oc = s * P, err = s_err * P)
  stopifnot(nrow(r) == 1, nrow(er) == 4, nrow(f) > 2000, abs(r$p_century_d - 12.42) < 0.001)
  local({
    x0 <- 4; y0 <- 15; w <- 27; th <- 1.3; d <- 20; dx <- 0.6; dy <- 0.6
    shadow(x0 + w / 2 + 5, y0 + 0.4, 21, 2.6, a = 0.16)
    slab(x0, y0, w, th, d = d, base = "#BFD3E0", top = "#EEF4F8", dx = dx, dy = dy)
    uv <- function(u, v) list(x = x0 + w * u + d * dx * v, y = y0 + th + d * dy * v)
    set.seed(7)
    n <- 70; u <- runif(n, 0.04, 0.96); v <- runif(n, 0.06, 0.94); rr <- 0.18 + rexp(n, 7)
    p <- uv(u, v)
    for (i in seq_len(n)) star_blob(p$x[i], p$y[i], min(rr[i], 0.9))
    tg <- uv(0.52, 0.55)
    star_blob(tg$x, tg$y, 0.75)
    grid.circle(nat(tg$x), nat(tg$y), nat(1.5), gp = gpar(col = CRIM, fill = NA, lwd = 0.7))
    ix <- 34; iy <- 50; ir <- 7
    zoom_cone(tg$x, tg$y, 1.5, ix, iy, ir, col = "#8E9AA6")
    inset_circle(ix, iy, ir, function(R) {
      grid.rect(gp = gpar(col = NA, fill = "#EEF4F8"))
      star_blob(0.4, -0.3, 2.6); star_blob(-4.1, 3.2, 0.9); star_blob(3.9, -4.3, 1.2); star_blob(-3.2, -4.6, 0.55)
      grid.circle(nat(0.4), nat(-0.3), nat(3.6), gp = gpar(col = CRIM, fill = NA, lwd = 0.6, lty = "22"))
    })
    lab(ix - ir - 1.8, iy + 3.2, "Target star:\nmeasured, or an\nupper limit when\nnot detected", hjust = 1, vjust = 1, lineheight = 1.1)
    lab(x0, 8.5, "Harvard glass plates, 1885 to 1992\n(DASCH DR7, 100 million exposures)", vjust = 1, lineheight = 1.15)

    block_arrow(46.5, 52.5, 29, h = 2.2)
    cx <- 54; cw <- 41; cy <- 13; ch <- 31
    card(cx, cy, cw, ch)
    pushViewport(viewport(nat(cx + 6.5), nat(cy + 6), unit(cw - 9, "mm"), unit(ch - 9.5, "mm"), just = c(0, 0),
                          xscale = c(1884, 1994), yscale = c(3.5, -0.9)))
    grid.rect(unit(1953, "native"), unit(0, "npc"), unit(15, "native"), unit(1, "npc"), just = c(0, 0), gp = gpar(col = NA, fill = BAND))
    fp <- f %>% filter(src == "DASCH plates")
    grid.points(unit(fp$year[fp$upper], "native"), unit(pmin(fp$dmag[fp$upper], 3.4), "native"), pch = 6,
                size = unit(0.55, "mm"), gp = gpar(col = alpha(LGREY, 0.8), lwd = 0.3))
    grid.points(unit(fp$year[!fp$upper], "native"), unit(fp$dmag[!fp$upper], "native"), pch = 16,
                size = unit(0.35, "mm"), gp = gpar(col = alpha(NAVY, 0.45)))
    mini_axes("Year, 1885 to 1992", "Magnitude")
    popViewport()
    lab(cx, 8.5, "One star's century light curve:\ndetections and upper limits", vjust = 1, lineheight = 1.15)

    block_arrow(96, 102, 29, h = 2.2)
    fx <- 103.5; fw <- 41
    card(fx, cy, fw, ch)
    pushViewport(viewport(nat(fx + 6.5), nat(cy + 6), unit(fw - 9, "mm"), unit(ch - 9.5, "mm"), just = c(0, 0),
                          xscale = c(-4, 4), yscale = c(3.5, -0.9)))
    hw <- f$dur_d[1] / 2
    grid.rect(unit(-hw, "native"), unit(0, "npc"), unit(2 * hw, "native"), unit(1, "npc"), just = c(0, 0), gp = gpar(col = NA, fill = BAND))
    grid.points(unit(fp$dt_d[fp$upper], "native"), unit(pmin(fp$dmag[fp$upper], 3.4), "native"), pch = 6,
                size = unit(0.55, "mm"), gp = gpar(col = alpha(LGREY, 0.8), lwd = 0.3))
    grid.points(unit(fp$dt_d[!fp$upper], "native"), unit(fp$dmag[!fp$upper], "native"), pch = 16,
                size = unit(0.35, "mm"), gp = gpar(col = alpha(NAVY, 0.45)))
    fg <- f %>% filter(src == "Gaia DR4")
    grid.points(unit(fg$dt_d, "native"), unit(fg$dmag, "native"), pch = 18, size = unit(1.1, "mm"), gp = gpar(col = SRC_COL[["Gaia DR4"]]))
    mini_axes("Days from predicted eclipse", "Magnitude")
    popViewport()
    lab(fx, 8.5, "Folded on Gaia's period: the plates\nshow the eclipse (397 binaries)", vjust = 1, lineheight = 1.15)
    gx <- 116; gy <- 51.5
    grid.polygon(nat(ellipse_xy(gx, gy, 12.5, 3.1)$x), nat(ellipse_xy(gx, gy, 12.5, 3.1)$y),
                 gp = gpar(col = "#22385E", lwd = 0.3, fill = linearGradient(c("#2C4D86", "#6F92C9", "#2C4D86"), x1 = 0, y1 = .5, x2 = 1, y2 = .5)))
    for (k in seq(-10, 10, 2.5)) grid.lines(nat(c(gx + k, gx + k * 0.9)), nat(c(gy - 3.0 * sqrt(max(0, 1 - (k / 12.5)^2)), gy + 3.0 * sqrt(max(0, 1 - (k / 12.5)^2)))),
                                            gp = gpar(col = alpha("#1A2C4E", 0.35), lwd = 0.25))
    e2 <- ellipse_xy(gx, gy + 0.9, 11.6, 2.5)
    grid.polygon(nat(e2$x), nat(e2$y), gp = gpar(col = "#9C7F2E", lwd = 0.3,
                 fill = radialGradient(c("#FFF3C4", "#E3C46A", "#B08A2E"), cx1 = .4, cy1 = .65, r2 = .7)))
    grid.rect(nat(gx - 4), nat(gy + 1.3), nat(8), nat(6.2), just = c(0, 0),
              gp = gpar(col = "#4A5560", lwd = 0.3, fill = linearGradient(c("#56626E", "#D7DEE5", "#7D8894", "#4A5560"), stops = c(0, 0.35, 0.7, 1),
                                                                          x1 = 0, y1 = .5, x2 = 1, y2 = .5)))
    e3 <- ellipse_xy(gx, gy + 7.5, 4, 1.05)
    grid.polygon(nat(e3$x), nat(e3$y), gp = gpar(col = "#4A5560", lwd = 0.3, fill = "#E9EEF2"))
    for (k in c(-2, 0, 2)) grid.lines(nat(c(gx + k, gx + k)), nat(c(gy + 2.2, gy + 6.6)), gp = gpar(col = alpha("#3A444E", 0.45), lwd = 0.3))
    flow_arrow(c(gx, gx), c(gy - 3.6, cy + ch + 0.6), col = GREY2, lwd = 0.6)
    lab(gx + 14, gy + 3.2, "Gaia DR4, 2014 to 2020:\nperiod, eclipse time\nand depth", vjust = 1, lineheight = 1.1)

    block_arrow(145.5, 151.5, 29, h = 2.2)
    ox <- 153; ow <- W - ox - 1.5
    card(ox, cy, ow, ch)
    yr0 <- er$year[er$era == "G"] - er$E[er$era == "G"] * r$p_century_d / 365.25
    E <- seq(-3400, 50, by = 10)
    cone <- tibble(E, year = yr0 + E * r$p_century_d / 365.25, g = (r$p_gaia_d - r$p_century_d) * E, gs = abs(E) * r$p_gaia_err_d)
    pushViewport(viewport(nat(ox + 6.5), nat(cy + 6), unit(ow - 9, "mm"), unit(ch - 9.5, "mm"), just = c(0, 0),
                          xscale = c(1905, 2022), yscale = c(-5.2, 1.6), clip = "on"))
    grid.polygon(unit(c(cone$year, rev(cone$year)), "native"), unit(c(cone$g - cone$gs, rev(cone$g + cone$gs)), "native"),
                 gp = gpar(col = NA, fill = alpha(CRIM, 0.14)))
    grid.lines(unit(cone$year, "native"), unit(cone$g, "native"), gp = gpar(col = CRIM, lwd = 0.7))
    grid.lines(unit(c(1905, 2022), "native"), unit(c(0, 0), "native"), gp = gpar(col = GOLD, lwd = 1.0))
    for (i in seq_len(nrow(er))) grid.lines(unit(rep(er$year[i], 2), "native"), unit(er$oc[i] + c(-1, 1) * er$err[i], "native"),
                                            gp = gpar(col = NAVY, lwd = 0.5))
    pe <- er$era != "G"
    grid.points(unit(er$year[pe], "native"), unit(er$oc[pe], "native"), pch = 16, size = unit(1.1, "mm"), gp = gpar(col = NAVY))
    grid.points(unit(er$year[!pe], "native"), unit(er$oc[!pe], "native"), pch = 18, size = unit(1.4, "mm"), gp = gpar(col = SRC_COL[["Gaia DR4"]]))
    grid.text("Gaia's period alone", unit(1912, "native"), unit(-4.85, "native"), hjust = 0, vjust = 0, gp = gp_txt(CRIM))
    grid.text("Century ephemeris", unit(2018, "native"), unit(0.45, "native"), hjust = 1, vjust = 0, gp = gp_txt("#8a6d00"))
    popViewport()
    pushViewport(viewport(nat(ox + 6.5), nat(cy + 6), unit(ow - 9, "mm"), unit(ch - 9.5, "mm"), just = c(0, 0)))
    mini_axes("Year, 1911 to 2017", "O-C (d)")
    popViewport()
    lab(ox, 8.5, "Eclipse timed in each era:\n370 century ephemerides", vjust = 1, lineheight = 1.15)
  })
}
a03 <- function() grid_panel("A03", FULL, 6.2, a03_draw)
a03_save <- function() a03()
