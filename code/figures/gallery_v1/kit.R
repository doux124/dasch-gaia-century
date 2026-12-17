suppressPackageStartupMessages({
  library(grid)
})

tone <- function(base, t) {
  if (t >= 0) grDevices::colorRampPalette(c(base, "white"))(101)[round(t * 100) + 1]
  else grDevices::colorRampPalette(c(base, "black"))(101)[round(-t * 100) + 1]
}

alpha <- function(col, a) {
  if (length(a) == 1) return(grDevices::adjustcolor(col, alpha.f = a))
  mapply(function(cc, aa) grDevices::adjustcolor(cc, alpha.f = aa), rep_len(col, length(a)), a, USE.NAMES = FALSE)
}

PAL <- list(
  text = "#262626", polymer = "#C7D1DB", text2 = "#5c5c5c"
)

FONT <- "Arial"

gp_txt <- function(col = PAL$text, ...) gpar(fontfamily = FONT, fontsize = 6, fontface = "plain", col = col, ...)

open_canvas <- function(file, w, h, bg = "white") {
  ragg::agg_png(file, width = w, height = h, units = "mm", res = 300, background = bg)
  grid.newpage()
  pushViewport(viewport(xscale = c(0, w), yscale = c(0, h), name = "canvas"))
  invisible(NULL)
}

close_canvas <- function() { upViewport(0); invisible(dev.off()) }

nat <- function(v) unit(v, "native")

lab <- function(x, y, label, hjust = 0, vjust = 0.5, col = PAL$text, rot = 0, lineheight = 1.05) {
  grid.text(label, nat(x), nat(y), hjust = hjust, vjust = vjust, rot = rot,
            gp = gpar(fontfamily = FONT, fontsize = 6, fontface = "plain", col = col, lineheight = lineheight))
}

shadow <- function(x, y, rx, ry, a = 0.22, n = 10) {
  for (k in 0:(n - 1)) {
    f <- 1 - k / n
    e <- ellipse_xy(x, y, rx * f, ry * f)
    grid.polygon(nat(e$x), nat(e$y), gp = gpar(col = NA, fill = alpha("black", a / n * 1.6)))
  }
}

slab <- function(x, y, w, h, d = 4, base = PAL$polymer, a = 1, top = NULL, dx = 0.6, dy = 0.45) {
  ox <- d * dx; oy <- d * dy
  grid.polygon(nat(c(x, x + w, x + w + ox, x + ox)), nat(c(y + h, y + h, y + h + oy, y + h + oy)),
    gp = gpar(col = alpha(tone(base, -.3), a), lwd = .3, fill = alpha(if (is.null(top)) tone(base, .35) else top, a)))
  grid.polygon(nat(c(x + w, x + w + ox, x + w + ox, x + w)), nat(c(y, y + oy, y + h + oy, y + h)),
    gp = gpar(col = alpha(tone(base, -.3), a), lwd = .3, fill = alpha(tone(base, -.22), a)))
  grid.rect(nat(x), nat(y), nat(w), nat(h), just = c(0, 0),
    gp = gpar(col = alpha(tone(base, -.3), a), lwd = .3,
      fill = linearGradient(alpha(c(tone(base, .12), tone(base, -.1)), a), x1 = .5, y1 = 1, x2 = .5, y2 = 0)))
}

block_arrow <- function(x0, x1, y, h = 1.6, base = "#B9C2CB", head = 2.2) {
  hw <- h / 2; hh <- h * 0.95
  grid.polygon(nat(c(x0, x1 - head, x1 - head, x1, x1 - head, x1 - head, x0)),
               nat(c(y - hw, y - hw, y - hh, y, y + hh, y + hw, y + hw)),
    gp = gpar(col = NA, fill = linearGradient(c(tone(base, .3), base), x1 = .5, y1 = 1, x2 = .5, y2 = 0)))
}

flow_arrow <- function(xs, ys, col = PAL$text2, lwd = 0.6, len = 1.1) {
  grid.lines(nat(xs), nat(ys), arrow = arrow(angle = 25, length = unit(len, "mm"), type = "closed"),
             gp = gpar(col = col, fill = col, lwd = lwd))
}

ellipse_xy <- function(x, y, rx, ry, from = 0, to = 2 * pi, n = 80) {
  t <- seq(from, to, length.out = n); list(x = x + rx * cos(t), y = y + ry * sin(t))
}

inset_circle <- function(x, y, r, content, ring = "#8E9AA6", bg = "white") {
  grid.circle(nat(x), nat(y - 0.35), nat(r + 0.3), gp = gpar(col = NA, fill = alpha("black", 0.12)))
  pushViewport(viewport(nat(x), nat(y), unit(2 * r, "mm"), unit(2 * r, "mm"),
                        xscale = c(-r, r), yscale = c(-r, r),
                        clip = circleGrob(r = unit(0.5, "npc"))))
  grid.rect(gp = gpar(col = NA, fill = bg))
  content(r)
  popViewport()
  grid.circle(nat(x), nat(y), nat(r), gp = gpar(fill = NA, col = ring, lwd = 1.1))
  grid.circle(nat(x), nat(y), nat(r - 0.35), gp = gpar(fill = NA, col = alpha("white", .7), lwd = .5))
}

zoom_cone <- function(sx, sy, sr, tx, ty, tr, col = "#8E9AA6") {
  ang <- atan2(ty - sy, tx - sx)
  for (s in c(-1, 1)) {
    a2 <- ang + s * pi / 2
    grid.lines(nat(c(sx + sr * cos(a2), tx + tr * cos(a2))), nat(c(sy + sr * sin(a2), ty + tr * sin(a2))),
               gp = gpar(col = alpha(col, .7), lwd = .4, lty = "22"))
  }
  grid.circle(nat(sx), nat(sy), nat(sr), gp = gpar(fill = alpha(col, .08), col = col, lwd = .5))
}
