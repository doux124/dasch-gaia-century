suppressPackageStartupMessages({
  library(ggplot2); library(patchwork); library(dplyr); library(readr); library(tidyr); library(ragg); library(png)
  library(jsonlite); library(scales)
})

GD <- path.expand(Sys.getenv("R1_GD", "~/r1-gaia-data/paper/gallerydata_v3_2026-12-12"))
FD <- path.expand(Sys.getenv("R1_FD", "~/r1-gaia-data/paper/figdata_v2_2026-12-12"))
REL <- path.expand("~/r1-gaia-data/paper/release_v5_2026-12-12")
MIRA_CSV <- path.expand(Sys.getenv("R1_MIRA", file.path(REL, "mira_period_changes.csv")))
DD <- path.expand("~/r1-gaia-data/dasch")
OUT <- "manuscript/paper_2026-12/panel_gallery_v1"
CHK <- fromJSON(file.path(GD, "checks.json"))

FULL <- 19.05; TWO3 <- 12.7; HALF <- 9.525; ONE3 <- 6.35
DPI <- 300; TXT <- 6; GT <- TXT / .pt
plain <- element_text(size = TXT, family = "Arial", face = "plain", colour = "#262626")

NAVY <- "#000075"; TEAL <- "#0E7A75"; CRIM <- "#C0003B"; ORNG <- "#FB9309"; GOLD <- "#D4A017"
GREY2 <- "#646A70"; LGREY <- "#9AA5B1"; BAND <- "#F3F4F7"; PURP <- "#7B2D8E"
SRC_COL <- c("Plates" = NAVY, "Gaia DR4" = "#009e73", "ZTF" = "#e69f00", "TESS" = "#5e3c99", "ASAS-3" = TEAL)
SRC_SHP <- c("Plates" = 16, "Gaia DR4" = 18, "ZTF" = 17, "TESS" = 15, "ASAS-3" = 25)

theme_set(theme_classic(base_size = TXT, base_family = "Arial") +
  theme(text = plain, axis.text = plain, axis.title = plain, legend.text = plain, legend.title = plain,
        strip.text = plain, strip.background = element_blank(), plot.title = element_blank(),
        plot.subtitle = element_blank(), axis.line = element_line(linewidth = 0.25, colour = "#262626"),
        axis.ticks = element_line(linewidth = 0.25, colour = "#262626"), axis.ticks.length = unit(0.8, "mm"),
        legend.key.size = unit(0.28, "cm"), legend.position = "bottom", legend.margin = margin(0, 0, 0, 0),
        legend.box.margin = margin(-4, 0, 0, 0), plot.margin = margin(4, 6, 2, 2), panel.background = element_blank(),
        plot.background = element_rect(fill = "white", colour = NA)))
update_geom_defaults("text", list(family = "Arial", size = GT, fontface = "plain", colour = "#262626"))
update_geom_defaults("label", list(family = "Arial", size = GT, fontface = "plain"))
void6 <- theme_void(base_size = TXT, base_family = "Arial") +
  theme(text = plain, legend.text = plain, legend.title = plain, strip.text = plain, plot.margin = margin(0, 0, 0, 0))

blabel <- function(...) geom_label(..., fill = alpha("white", 0.9), label.r = unit(0.08, "lines"),
                                   label.padding = unit(0.12, "lines"), linewidth = 0.2, family = "Arial", size = GT)

lab_num <- function(x) sub("[.]?0+$", "", sprintf("%.2f", x))
comma0 <- function(x) format(x, big.mark = ",", trim = TRUE, scientific = FALSE)
lab_pow10 <- function(x) parse(text = ifelse(is.na(x), "", paste0("10^", round(log10(x)))))
sci_math <- function(v, digits = 1) {
  e <- floor(log10(abs(v))); m <- v / 10^e
  sprintf("%s %%*%% 10^%d", formatC(m, format = "f", digits = digits), e)
}

retire_existing <- function(file) {
  if (!file.exists(file)) return(invisible())
  discard <- path.expand("~/Downloads/discard"); dir.create(discard, showWarnings = FALSE, recursive = TRUE)
  dest <- file.path(discard, basename(file))
  if (file.exists(dest)) dest <- file.path(discard, sprintf("%s_%s.%s", tools::file_path_sans_ext(basename(file)),
                                                           format(Sys.time(), "%Y-%m-%d_%H%M%S"), tools::file_ext(file)))
  if (!file.rename(file, dest)) stop("could not move ", file)
}

save_panel <- function(p, id, width, height) {
  force(p)
  dir.create(OUT, showWarnings = FALSE, recursive = TRUE)
  file <- file.path(OUT, sprintf("R1-%s.png", id))
  retire_existing(file)
  ggsave(file, p, width = width, height = height, units = "cm", dpi = DPI, device = agg_png, bg = "white")
  px <- dim(readPNG(file, native = TRUE))
  want <- round(width / 2.54 * DPI)
  if (abs(px[2] - want) > 1) stop(id, ": width ", px[2], " px, expected ", want)
  cat(sprintf("%s: %d x %d px (%.2f x %.2f cm)\n", id, px[2], px[1], px[2] / DPI * 2.54, px[1] / DPI * 2.54))
}

grid_panel <- function(id, width_cm, height_cm, draw) {
  dir.create(OUT, showWarnings = FALSE, recursive = TRUE)
  file <- file.path(OUT, sprintf("R1-%s.png", id))
  retire_existing(file)
  open_canvas(file, width_cm * 10, height_cm * 10)
  draw(width_cm * 10, height_cm * 10)
  close_canvas()
  px <- dim(readPNG(file, native = TRUE))
  cat(sprintf("%s: %d x %d px\n", id, px[2], px[1]))
}

rd <- function(f, dir = GD) read_csv(file.path(dir, f), show_col_types = FALSE)
