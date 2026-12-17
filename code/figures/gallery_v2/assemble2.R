args <- commandArgs(trailingOnly = TRUE)
suppressPackageStartupMessages({ library(circlize); library(grid) })
V1 <- "code/figures/gallery_v1"; V2 <- "code/figures/gallery_v2"

source(file.path(V1, "kit.R")); source(file.path(V1, "common.R"))
gd_new <- Sys.getenv("R1_GD", "")
e1 <- new.env()
if (nzchar(gd_new)) { assign("GD", path.expand(gd_new), e1); assign("CHK", fromJSON(file.path(path.expand(gd_new), "checks.json")), e1) }
for (f in list.files(V1, "^g[A-Z]_.*\\.R$", full.names = TRUE)) sys.source(f, envir = e1)
e2 <- new.env()
sys.source(file.path(V2, "common2.R"), envir = e2)
assign("CIRC_TAG", Sys.getenv("R1_CIRC", "v1"), e2)
for (f in list.files(V2, "^g[A-Z]_.*\\.R$", full.names = TRUE)) sys.source(f, envir = e2)
FIGDIR <- "manuscript/paper_2026-12"

TAGM <- element_text(size = 9, family = "Arial", face = "bold", hjust = 0, margin = margin(0, 0, 4, 0))
tw <- function(p, tag) wrap_elements(plot = p) + labs(tag = tag) + theme(plot.tag = TAGM, plot.tag.position = "top")
twg <- function(g, tag) tw(g, tag) + theme(plot.margin = margin(0, 0, 0, 0))
gridgrob <- function(draw, w_mm, h_mm) gTree(draw = draw, w = w_mm, h = h_mm, cl = "r1grid")
drawDetails.r1grid <- function(x, recording = TRUE) {
  w <- min(x$w, convertWidth(unit(1, "npc"), "mm", valueOnly = TRUE) - 1)
  pushViewport(viewport(y = unit(0, "npc"), just = "bottom", width = unit(w, "mm"), height = unit(x$h, "mm"),
                        xscale = c(0, w), yscale = c(0, x$h)))
  x$draw(w, x$h)
  popViewport()
}
TAGROW <- 0.45
MAXH <- 24.0

circ_grob <- function(w_cm, h_cm) {
  f <- tempfile(fileext = ".png")
  e2$o_render(f, w_cm, h_cm, "png", res = 600)
  rasterGrob(readPNG(f), interpolate = TRUE)
}

save_fig <- function(fig, name, height) {
  if (height > MAXH) stop(name, ": ", height, " cm is taller than the ", MAXH, " cm page limit")
  for (ext in c("png", "pdf")) {
    file <- file.path(FIGDIR, paste0(name, ".", ext))
    retire_existing(file)
    if (ext == "png") ggsave(file, fig, width = FULL, height = height, units = "cm", dpi = DPI, device = agg_png, bg = "white")
    else ggsave(file, fig, width = FULL, height = height, units = "cm", device = cairo_pdf, bg = "white")
  }
  px <- dim(readPNG(file.path(FIGDIR, paste0(name, ".png")), native = TRUE))
  if (abs(px[2] - round(FULL / 2.54 * DPI)) > 1) stop(name, ": width ", px[2], " px")
  cat(sprintf("%s: %d x %d px (%.2f x %.2f cm)\n", name, px[2], px[1], px[2] / DPI * 2.54, px[1] / DPI * 2.54))
}

fig1 <- function() {
  hb <- 4.4; hc <- 6.6
  h1 <- hb + hc + 2 * TAGROW
  right <- tw(e2$p01(), "b") / tw(e2$p04(), "c") + plot_layout(heights = c(hb + TAGROW, hc + TAGROW))
  left <- wrap_elements(full = circ_grob(HALF, h1 - TAGROW)) + labs(tag = "a") +
    theme(plot.tag = TAGM, plot.tag.position = "top", plot.margin = margin(0, 0, 0, 0))
  h <- c(h1, 5.2 + TAGROW)
  f <- (left | right) / (tw(e2$p02(), "d") | tw(e2$p03(), "e")) + plot_layout(heights = h)
  save_fig(f, "fig1_plate", sum(h))
}
fig2 <- function() {
  h <- c(5.2, 5.6, 6.4) + TAGROW
  f <- tw(e2$e01(), "a") / ((tw(e2$e02(compact = TRUE), "b") | tw(e2$f01(), "c")) + plot_layout(widths = c(1, 2))) /
    tw(e2$f03(), "d") + plot_layout(heights = h)
  save_fig(f, "fig2_gains", sum(h))
}
fig3 <- function() {
  h <- c(6.0, 6.2, 5.0) + TAGROW
  f <- (tw(e1$d08(compact = TRUE), "a") | tw(e1$d01(compact = TRUE), "b")) / (tw(e1$e03(), "c") | tw(e1$e04(), "d")) /
    tw(e1$e02(), "e") + plot_layout(heights = h)
  save_fig(f, "fig3_century", sum(h))
}
figS1 <- function() {
  h <- c(8.05, 4.7, 5.0) + TAGROW
  f <- twg(gridgrob(e1$a04_draw, FULL * 10, 77), "a") / tw(e1$a01(), "b") / (tw(e1$b01(), "c") | tw(e1$b02(), "d")) +
    plot_layout(heights = h)
  save_fig(f, "figS1_pipeline", sum(h))
}
figS2 <- function() {
  h <- c(4.6, 5.4, 5.6) + TAGROW
  f <- tw(e1$b03(), "a") / tw(e1$c01(), "b") / (tw(e1$g01(), "c") | tw(e1$g02(), "d")) + plot_layout(heights = h)
  save_fig(f, "figS2_validation", sum(h))
}
figS3 <- function() {
  h <- c(4.6, 5.6, 5.4) + TAGROW
  f <- tw(e2$f02(), "a") / (tw(e2$g02(), "b") | tw(e2$c01(), "c")) / (tw(e1$d09(), "d") | tw(e1$e07(), "e")) +
    plot_layout(heights = h)
  save_fig(f, "figS3_checks", sum(h))
}

ids <- if (length(args)) args else c("fig1", "fig2", "fig3", "figS1", "figS2", "figS3")
for (id in ids) { t0 <- Sys.time(); get(id)(); cat(id, "done in", round(as.numeric(Sys.time() - t0, units = "secs"), 1), "s\n") }
