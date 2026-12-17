args <- commandArgs(trailingOnly = TRUE)
dir <- "code/figures/gallery_v1"
source(file.path(dir, "kit.R")); source(file.path(dir, "common.R"))
for (f in list.files(dir, "^g[A-Z]_.*\\.R$", full.names = TRUE)) source(f)
ids <- if (length(args)) args else sort(ls(pattern = "^[a-g][0-9]{2}$"))
for (id in ids) {
  fn <- if (exists(paste0(id, "_save"))) get(paste0(id, "_save")) else get(id)
  t0 <- Sys.time(); fn(); cat(id, "done in", round(as.numeric(Sys.time() - t0, units = "secs"), 1), "s\n")
}
