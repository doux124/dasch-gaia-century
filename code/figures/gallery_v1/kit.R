suppressPackageStartupMessages({
  library(grid)
})

alpha <- function(col, a) {
  if (length(a) == 1) return(grDevices::adjustcolor(col, alpha.f = a))
  mapply(function(cc, aa) grDevices::adjustcolor(cc, alpha.f = aa), rep_len(col, length(a)), a, USE.NAMES = FALSE)
}

FONT <- "Arial"

nat <- function(v) unit(v, "native")

lab <- function(x, y, label, hjust = 0, vjust = 0.5, col = PAL$text, rot = 0, lineheight = 1.05) {
  grid.text(label, nat(x), nat(y), hjust = hjust, vjust = vjust, rot = rot,
            gp = gpar(fontfamily = FONT, fontsize = 6, fontface = "plain", col = col, lineheight = lineheight))
}
