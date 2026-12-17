library(circlize)
if (!exists("CIRC_TAG")) CIRC_TAG <- "v1"
CIRC <- function() path.expand(file.path("~/r1-gaia-data/ml", paste0("circos_", CIRC_TAG)))

O_SEC <- c("A1", "A2", "B", "D")
O_SECLAB <- c(A1 = "Eclipsing binaries", A2 = "Single-dip stars", B = "Mira variables", D = "Constant control stars")
O_SECCOL <- c(A1 = NAVY, A2 = TEAL, B = NAVY, D = TEAL)
O_CAP <- 14
o_y <- function(s) { s <- pmin(pmax(s, 0), O_CAP); ifelse(s <= 2, s, 2 + (s - 2) * 0.25) }
O_YMAX <- o_y(O_CAP)

o_load <- function() {
  d <- read_csv(file.path(CIRC(), "circos.csv"), show_col_types = FALSE, guess_max = 1e5)
  lab <- read_csv(file.path(CIRC(), "labels.csv"), show_col_types = FALSE)
  sm <- fromJSON(file.path(CIRC(), "summary.json"))
  d$x <- d$ra / 15
  lab$x <- lab$ra / 15
  n <- table(d$sector); np <- table(d$sector[d$cls == "pass"])
  stopifnot(n[["A1"]] == 2470, np[["A1"]] == 449, n[["A2"]] == 1492, np[["A2"]] == 15,
            sum(d$sector == "A2" & d$cls == "screened") == 25, n[["D"]] == 2991, np[["D"]] == 33)
  list(d = d, lab = lab, sm = sm, n = n, np = np)
}

o_draw <- function(L) {
  d <- L$d; n <- L$n; np <- L$np
  par(mar = c(0, 0, 0, 0), cex = 1, family = "Arial", lwd = 0.5)
  circos.clear()
  circos.par(start.degree = 90, gap.degree = 5, cell.padding = c(0, 0, 0, 0), track.margin = c(0.005, 0.005),
             points.overflow.warning = FALSE, canvas.xlim = c(-0.89, 0.89), canvas.ylim = c(-0.89, 0.89))
  circos.initialize(factor(O_SEC, levels = O_SEC), xlim = cbind(rep(0, 4), rep(24, 4)))
  circos.track(ylim = c(0, 1), track.height = 0.09, bg.border = NA, panel.fun = function(x, y) {
    s <- CELL_META$sector.index
    found <- if (s == "D") sprintf("%s false alarms of %s", comma0(np[[s]]), comma0(n[[s]]))
             else sprintf("%s found of %s", comma0(np[[s]]), comma0(n[[s]]))
    circos.text(12, 0.68, O_SECLAB[[s]], facing = "bending.inside", niceFacing = TRUE, cex = 1, col = "#262626")
    circos.text(12, 0.22, found, facing = "bending.inside", niceFacing = TRUE, cex = 1,
                col = if (s == "D") GREY2 else CRIM)
  })
  circos.track(ylim = c(0, 1), track.height = 0.035, bg.border = NA, panel.fun = function(x, y) {
    circos.lines(c(0, 24), c(0, 0), col = GREY2, lwd = 0.25)
    for (h in c(0, 6, 12, 18, 24)) circos.lines(c(h, h), c(0, 0.35), col = GREY2, lwd = 0.25)
  })
  circos.track(ylim = c(0, O_YMAX), track.height = 0.36, bg.border = NA, panel.fun = function(x, y) {
    s <- CELL_META$sector.index
    g <- d[d$sector == s, ]
    for (yy in o_y(c(2, 6, 10))) circos.lines(c(0, 24), c(yy, yy), col = "grey92", lwd = 0.25)
    bg <- g[g$cls == "none", ]
    circos.points(bg$x, o_y(bg$score), pch = 16, cex = 0.16, col = adjustcolor(O_SECCOL[[s]], 0.55))
    one <- g[g$cls == "one_series", ]
    circos.points(one$x, o_y(one$score), pch = 16, cex = 0.2, col = LGREY)
    scr <- g[g$cls == "screened", ]
    circos.points(scr$x, o_y(scr$score), pch = 16, cex = 0.32, col = ORNG)
    hit <- g[g$cls == "pass", ]
    circos.points(hit$x, o_y(hit$score), pch = 16, cex = 0.32, col = CRIM)
    circos.lines(c(0, 24), c(1, 1), col = GREY2, lty = 2, lwd = 0.5)
  })
  circos.yaxis(side = "left", sector.index = "A1", at = o_y(c(0, 1, 2, 6, 10, 14)), labels = c(0, 1, 2, 6, 10, 14),
               labels.cex = 1, tick.length = convert_x(0.6, "mm", "A1"), lwd = 0.25, col = GREY2, labels.col = GREY2)
  lb <- L$lab
  circos.genomicLabels(data.frame(chr = lb$sector, start = lb$x, end = lb$x, label = lb$name),
                       labels.column = 4, side = "inside", cex = 1, col = "#262626", line_col = GOLD,
                       line_lwd = 0.4, connection_height = mm_h(2.2), labels_height = mm_h(17), padding = 0.6)
  circos.clear()
}

o_legend <- function() {
  par(mar = c(0, 0, 0, 0), cex = 1, family = "Arial")
  plot.new(); plot.window(c(0, 100), c(0, 10))
  y1 <- 8.2; y2 <- 5.0; y3 <- 1.8
  points(3, y1, pch = 16, col = CRIM, cex = 0.7); text(5, y1, "Above threshold (found)", adj = 0)
  points(52, y1, pch = 16, col = ORNG, cex = 0.7); text(54, y1, "Fade removed by the artefact screen", adj = 0)
  points(3, y2, pch = 16, col = LGREY, cex = 0.7); text(5, y2, "Above threshold in one plate series only", adj = 0)
  segments(50.5, y2, 53.5, y2, lty = 2, col = GREY2, lwd = 0.5); text(55, y2, "Threshold, 1% false alarms", adj = 0)
  text(1.5, y3, "Radius: score / threshold of its search", adj = 0, col = GREY2)
  text(52, y3, "Angle: right ascension, clockwise", adj = 0, col = GREY2)
}

o_render <- function(file, width_cm, height_cm, dev = c("png", "pdf"), res = DPI) {
  dev <- match.arg(dev)
  L <- o_load()
  if (dev == "png") agg_png(file, width = width_cm, height = height_cm, units = "cm", res = res, pointsize = TXT,
                            background = "white")
  else cairo_pdf(file, width = width_cm / 2.54, height = height_cm / 2.54, pointsize = TXT, family = "Arial")
  leg_cm <- 1.2
  layout(matrix(1:2, ncol = 1), heights = c(height_cm - leg_cm, leg_cm))
  o_draw(L)
  o_legend()
  dev.off()
}

O_W <- HALF; O_H <- 10.75
o01 <- function() {
  dir.create(OUT, showWarnings = FALSE, recursive = TRUE)
  file <- file.path(OUT, "R1-MO01.png")
  retire_existing(file)
  o_render(file, O_W, O_H, "png")
  px <- dim(readPNG(file, native = TRUE))
  if (abs(px[2] - round(O_W / 2.54 * DPI)) > 1) stop("MO01 width ", px[2])
  cat(sprintf("MO01: %d x %d px\n", px[2], px[1]))
}
