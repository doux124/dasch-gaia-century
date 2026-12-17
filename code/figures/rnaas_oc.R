suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
})

inp <- file.path(Sys.getenv("HOME"), "r1-gaia-data/dasch/search/ebnote_v2_2026-12-09/points.csv")
od <- "manuscript/rnaas_2026-12"
dir.create(od, showWarnings = FALSE, recursive = TRUE)
for (f in file.path(od, c("fig1_oc.png", "fig1_oc.pdf"))) {
  if (file.exists(f)) stop(f, " exists; move it to ~/Downloads/discard first")
}

pts <- read.csv(inp)
pts$src <- ifelse(grepl("^DASCH", pts$src), "DASCH plates", pts$src)
lev <- c("DASCH plates", "ASAS-3", "Gaia DR4", "TESS")
pts$src <- factor(pts$src, levels = lev)
cols <- c("DASCH plates" = "#0072B2", "ASAS-3" = "#E69F00", "Gaia DR4" = "#009E73", "TESS" = "#D55E00")
shps <- c("DASCH plates" = 16, "ASAS-3" = 15, "Gaia DR4" = 18, "TESS" = 17)
labs_star <- c("ASAS J103333-4637.1" = "ASAS J103333-4637.1, P = 15.22 d",
               "SY Cen" = "SY Cen, P = 6.631 d")

theme_set(theme_bw(base_size = 6, base_family = "Arial") +
  theme(text = element_text(size = 6, family = "Arial", face = "plain"),
        axis.text = element_text(size = 6, colour = "black", face = "plain"),
        axis.title = element_text(size = 6, face = "plain"),
        legend.text = element_text(size = 6, face = "plain"),
        legend.title = element_text(size = 6, face = "plain"),
        legend.position = "bottom",
        legend.margin = margin(0, 0, 0, 0),
        panel.grid.minor = element_blank(),
        plot.tag = element_text(size = 9, face = "bold", family = "Arial"),
        plot.tag.position = c(0, 1),
        plot.margin = margin(8, 6, 3, 3)))

panel <- function(star) {
  d <- pts[pts$name == star, ]
  d$x <- d$year - 2000
  pl <- d[d$src == "DASCH plates", ]
  lp <- lm(oc ~ x, data = pl, weights = 1 / err^2)
  tt <- d[d$src == "TESS", ]
  lt <- lm(oc ~ x, data = tt, weights = 1 / err^2)
  g <- data.frame(year = seq(1905, 2030, by = 0.5))
  g$x <- g$year - 2000
  lines <- rbind(data.frame(year = g$year, oc = predict(lp, g), what = "Plate-era period"),
                 data.frame(year = g$year, oc = predict(lt, g), what = "TESS period"))
  lines$what <- factor(lines$what, levels = c("Plate-era period", "TESS period"))
  yr <- range(c(d$oc - d$err, d$oc + d$err))
  yr <- yr + c(-0.08, 0.12) * diff(yr)
  ggplot(d, aes(year, oc)) +
    geom_hline(yintercept = 0, colour = "grey80", linewidth = 0.25) +
    geom_line(data = lines, aes(year, oc, linetype = what), colour = "grey30", linewidth = 0.4) +
    geom_errorbar(aes(ymin = oc - err, ymax = oc + err, colour = src), width = 0, linewidth = 0.35) +
    geom_point(aes(colour = src, shape = src), size = 1.3) +
    annotate("text", x = 1907, y = yr[2], label = labs_star[[star]], hjust = 0, vjust = 1, size = 6 / .pt,
             family = "Arial") +
    scale_colour_manual(values = cols, drop = FALSE, name = NULL) +
    scale_shape_manual(values = shps, drop = FALSE, name = NULL) +
    scale_linetype_manual(values = c("Plate-era period" = "solid", "TESS period" = "22"), name = NULL) +
    scale_x_continuous(limits = c(1905, 2030), breaks = seq(1910, 2030, by = 20), expand = c(0, 0)) +
    coord_cartesian(ylim = yr) +
    scale_y_continuous(labels = function(v) sub("^-", "\u2212", format(v, trim = TRUE, drop0trailing = TRUE))) +
    labs(x = "Year", y = "O − C (d)")
}

fig <- (panel("ASAS J103333-4637.1") | panel("SY Cen")) +
  plot_layout(guides = "collect") +
  plot_annotation(tag_levels = "a") &
  theme(legend.position = "bottom")

w_cm <- 19.05; h_cm <- 7.0
ggsave(file.path(od, "fig1_oc.png"), fig, width = w_cm, height = h_cm, units = "cm", dpi = 300,
       device = ragg::agg_png)
ggsave(file.path(od, "fig1_oc.pdf"), fig, width = w_cm, height = h_cm, units = "cm", device = cairo_pdf)
px <- dim(png::readPNG(file.path(od, "fig1_oc.png")))[2]
cat("png width px:", px, "expected:", round(w_cm / 2.54 * 300), "\n")
