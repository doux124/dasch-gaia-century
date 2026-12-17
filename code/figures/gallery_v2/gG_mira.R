MIRA_COL <- c(paper = NAVY, gp = CRIM)
MIRA_LAB <- c(paper = "Two-era Lomb-Scargle periods", gp = "Gaussian-process phase model")

g01 <- function(name = "V391 Cyg") {
  pts <- rm2("mira_example_points.csv") %>% filter(name == !!name)
  mod <- rm2("mira_example_model.csv") %>% filter(name == !!name)
  per <- rm2("mira_example_period.csv") %>% filter(name == !!name)
  real <- rm2("mira_real.csv") %>% filter(id == pts$id[1])
  stopifnot(nrow(real) == 1)
  chk <- per %>% distinct(era, P_mean, P_mean_soc)
  stopifnot(all(abs(chk$P_mean / chk$P_mean_soc - 1) < 0.005))
  ls <- tibble(year = c(real$v2_Y_early, real$v2_Y_late), P = c(real$v2_P_early, real$v2_P_late),
               se = c(real$v2_boot_early, real$v2_boot_late), src = "Plates, Lomb-Scargle")
  pg <- if ("p_gaia" %in% names(real)) real$p_gaia else real$p_gaia_x
  gaia <- tibble(year = 2017.1, P = pg, src = "Gaia DR4")
  top <- ggplot(pts %>% filter(det | lim > 0), aes(year, ifelse(det, mag, lim))) +
    geom_point(data = function(x) filter(x, !det), shape = 6, size = 0.45, stroke = 0.25, colour = LGREY) +
    geom_point(data = function(x) filter(x, det), size = 0.3, colour = NAVY, alpha = 0.7) +
    geom_line(data = mod, aes(year, mag, group = era), inherit.aes = FALSE, colour = GOLD, linewidth = 0.25) +
    scale_y_reverse() + scale_x_continuous(limits = c(1888, 2020), breaks = seq(1900, 2020, 20)) +
    annotate("text", 2019, -Inf, hjust = 1, vjust = 1.4, colour = GREY2,
             label = "Plate magnitudes (navy), limits (grey), GP model (gold)") +
    labs(x = NULL, y = "Plate magnitude") +
    theme(axis.text.x = element_blank(), axis.ticks.x = element_blank(), axis.line.x = element_blank())
  bot <- ggplot() +
    geom_line(data = per, aes(year, P, group = era), colour = CRIM, linewidth = 0.45) +
    geom_point(data = ls, aes(year, P), shape = 23, size = 1.4, fill = NAVY, colour = NAVY) +
    geom_point(data = gaia, aes(year, P), shape = 23, size = 1.4, fill = "#009e73", colour = "#009e73") +
    annotate("text", 2019, Inf, hjust = 1, vjust = 1.3, colour = GREY2,
             label = "Period: GP track (crimson), era periods (navy), Gaia DR4 (green)") +
    scale_x_continuous(limits = c(1888, 2020), breaks = seq(1900, 2020, 20)) +
    labs(x = "Year", y = "Period (d)")
  top / bot + plot_layout(heights = c(1.5, 1))
}
g01_save <- function() save_panel(g01(), "MG01", FULL, 6.4)

g02 <- function() {
  s <- rm2("mira_sim.csv")
  st <- list(paper = list(v = "rate_dd", ok = s$v2_both %in% TRUE), gp = list(v = "rate_gp", ok = !is.na(s$rate_gp)))
  rows <- list()
  for (m in names(st)) {
    x <- s[st[[m]]$ok, ]; v <- x[[st[[m]]$v]]
    thr <- quantile(abs(v[x$rate_inj == 0]), 0.99, na.rm = TRUE)
    for (r in sort(unique(x$rate_inj))) {
      y <- v[x$rate_inj == r]
      hit <- if (r == 0) mean(abs(y) > thr) else mean(abs(y) > thr & sign(y) == sign(r))
      rows[[length(rows) + 1]] <- tibble(method = m, rate = r, hit = hit, n = length(y), thr = thr,
                                         elig = mean(st[[m]]$ok[s$rate_inj == r]))
    }
  }
  d <- bind_rows(rows)
  rep <- MCHK$mira
  stopifnot(abs(d$thr[d$method == "paper"][1] - rep$paper_rate_dd$thr_abs_99) < 1e-9,
            abs(d$thr[d$method == "gp"][1] - rep$gp_rate$thr_abs_99) < 1e-9)
  lab <- d %>% group_by(method) %>% summarise(thr = thr[1], elig = mean(elig)) %>%
    mutate(txt = sprintf("%s\nnull threshold %.1f\n%.0f%% measured", c(paper = "Two-era periods", gp = "Gaussian process")[method],
                         1e4 * thr, 100 * elig))
  ggplot(d, aes(factor(rate * 1e4), 100 * hit, colour = method, group = method)) +
    geom_line(linewidth = 0.45) + geom_point(size = 1.1) +
    geom_text(data = lab, aes(x = 3, y = ifelse(method == "paper", 99, 76), label = txt, colour = method),
              inherit.aes = FALSE, hjust = 0.5, vjust = 1, lineheight = 1.1) +
    scale_colour_manual(values = MIRA_COL, guide = "none") +
    scale_x_discrete(labels = function(x) sub("^-", "\u2212", x)) +
    scale_y_continuous(limits = c(0, 100)) +
    labs(x = expression("Injected rate of change of ln period (" * 10^-4 * " yr"^-1 * ")"),
         y = "Called a change of that sign (%)")
}
g02_save <- function() save_panel(g02(), "MG02", HALF, 5.6)

g03 <- function() {
  rep <- MCHK$mira
  r <- rm2("mira_real.csv") %>% filter(paper_both %in% TRUE, !is.na(rate_gp)) %>%
    mutate(x = 1e4 * paper_rate_dd, y = 1e4 * rate_gp, tier = coalesce(paper_tier, "none"))
  thr_g <- 1e4 * rep$gp_rate$thr_abs_99
  rho <- cor(r$rate_gp, r$paper_rate_dd)
  L <- c(-95, 60)
  stopifnot(nrow(r) == rep$real$n_paper_both_gp_ok, abs(rho - rep$real$corr_rate_gp_vs_paper_dd) < 1e-9,
            sum(r$tier != "none") == rep$real$paper46_n, min(r$x, r$y) > L[1], max(r$x, r$y) < L[2])
  tr <- scales::pseudo_log_trans(sigma = 3)
  br <- c(-50, -20, -10, -5, 0, 5, 10, 20, 50)
  mlab <- function(x) sub("^-", "−", x)
  ggplot(r, aes(x, y)) +
    annotate("rect", xmin = -Inf, xmax = Inf, ymin = -thr_g, ymax = thr_g, fill = BAND) +
    geom_abline(linetype = "dashed", colour = GREY2, linewidth = 0.3) +
    geom_point(data = function(d) filter(d, tier == "none"), size = 0.5, colour = LGREY, alpha = 0.7) +
    geom_point(data = function(d) filter(d, tier != "none"), aes(colour = tier), size = 0.9) +
    annotate("text", -60, 55, hjust = 0, vjust = 1, colour = GREY2, lineheight = 1.1,
             label = sprintf("%s Miras\nr = %.2f", comma0(nrow(r)), rho)) +
    annotate("text", L[2], -thr_g, hjust = 1.05, vjust = 1.5, colour = GREY2, label = "GP threshold") +
    scale_colour_manual(values = c(A = CRIM, B = ORNG, C = TEAL), guide = "none") +
    scale_x_continuous(trans = tr, breaks = br, labels = mlab) +
    scale_y_continuous(trans = tr, breaks = br, labels = mlab) +
    coord_cartesian(xlim = L, ylim = L, expand = FALSE) +
    labs(x = expression("Two-era rate (" * 10^-4 * " yr"^-1 * ")"),
         y = expression("Gaussian-process rate (" * 10^-4 * " yr"^-1 * ")"))
}
g03_save <- function() save_panel(g03(), "MG03", HALF, 5.6)
