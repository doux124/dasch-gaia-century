KIC <- 0.164
slopes <- function() rd("fig4_slopes.csv", FD) %>% rename(slope = slope_mag_per_century)
minus_lab <- function(x) sub("^-", "−", format(x, trim = TRUE, drop0trailing = TRUE))

g01 <- function() {
  s <- slopes()
  q <- quantile(s$slope, c(0.05, 0.95)); qb <- quantile(s$slope[s$ref < 14], c(0.05, 0.95))
  stopifnot(nrow(s) == 4137, round(q[[1]], 2) == -0.66, round(q[[2]], 2) == 0.18, round(qb[[1]], 2) == -0.41, round(qb[[2]], 2) == 0.18)
  br <- seq(floor(min(s$ref) * 2) / 2, ceiling(max(s$ref) * 2) / 2, 0.5)
  qs <- s %>% mutate(bin = cut(ref, br)) %>% group_by(bin) %>% filter(n() >= 30) %>%
    summarise(ref = mean(range(ref)), lo = quantile(slope, 0.05), mid = median(slope), hi = quantile(slope, 0.95), .groups = "drop")
  ggplot(s, aes(ref, slope)) +
    annotate("rect", xmin = -Inf, xmax = Inf, ymin = 0, ymax = Inf, fill = alpha(CRIM, 0.03)) +
    annotate("rect", xmin = -Inf, xmax = Inf, ymin = -Inf, ymax = 0, fill = alpha(NAVY, 0.03)) +
    geom_point(size = 0.3, alpha = 0.35, colour = LGREY) +
    geom_ribbon(data = qs, aes(ref, ymin = lo, ymax = hi), inherit.aes = FALSE, fill = alpha(GOLD, 0.3)) +
    geom_line(data = qs, aes(ref, mid), colour = GOLD, linewidth = 0.5) +
    geom_hline(yintercept = KIC, colour = CRIM, linewidth = 0.4, linetype = "dashed") +
    annotate("text", 9.75, KIC + 0.04, hjust = 0, vjust = 0, colour = CRIM, label = sprintf("KIC 8462852, %.3f mag per century", KIC)) +
    annotate("text", 9.75, 0.98, hjust = 0, vjust = 1, colour = CRIM, label = "Fading") +
    annotate("text", 9.75, -1.48, hjust = 0, vjust = 0, colour = NAVY, label = "Brightening") +
    annotate("label", 16.1, -1.48, hjust = 1, vjust = 0, lineheight = 1.15, fill = alpha("white", 0.85), border.colour = NA,
             label.padding = unit(0.12, "lines"), family = "Arial", size = GT,
             label = "4,137 constant control stars. 5th to 95th percentile:\n−0.66 to +0.18 mag per century, −0.41 to +0.18 for B < 14") +
    coord_cartesian(ylim = c(-1.5, 1), xlim = c(9.7, 16.15)) +
    scale_y_continuous(breaks = seq(-1.5, 1, 0.5), labels = minus_lab) +
    labs(x = "Plate reference magnitude (APASS B scale)", y = "Century slope (mag per century)")
}
g01_save <- function() save_panel(g01(), "G01", HALF, 6.4)

g02 <- function() {
  s <- slopes()
  q <- quantile(s$slope, c(0.05, 0.95)); above <- mean(s$slope > KIC)
  stopifnot(round(100 * above, 1) == 5.6)
  ggplot(s, aes(slope)) +
    annotate("rect", xmin = 0, xmax = Inf, ymin = 0, ymax = Inf, fill = alpha(CRIM, 0.03)) +
    annotate("rect", xmin = -Inf, xmax = 0, ymin = 0, ymax = Inf, fill = alpha(NAVY, 0.03)) +
    geom_histogram(aes(fill = slope > KIC), binwidth = 0.05, boundary = KIC, colour = NA) +
    geom_vline(xintercept = q, colour = GREY2, linewidth = 0.3) +
    geom_vline(xintercept = KIC, colour = CRIM, linewidth = 0.4, linetype = "dashed") +
    annotate("text", q[[1]] - 0.03, 330, hjust = 1, vjust = 1, colour = GREY2, label = "5th\npercentile", lineheight = 1.05) +
    annotate("text", q[[2]] + 0.18, 330, hjust = 0, vjust = 1, colour = GREY2, label = "95th\npercentile", lineheight = 1.05) +
    annotate("text", KIC + 0.05, 200, hjust = 0, vjust = 1, colour = CRIM, lineheight = 1.15,
             label = sprintf("KIC 8462852's fade.\n%.1f%% of constant\nstars fade faster", 100 * above)) +
    annotate("text", -1.45, 330, hjust = 0, vjust = 1, colour = NAVY, label = "Brightening") +
    annotate("text", 0.98, 330, hjust = 1, vjust = 1, colour = CRIM, label = "Fading") +
    scale_fill_manual(values = c(`TRUE` = CRIM, `FALSE` = LGREY), guide = "none") +
    scale_x_continuous(breaks = seq(-1.5, 1, 0.5), labels = minus_lab) +
    scale_y_continuous(expand = expansion(c(0, 0.04))) +
    coord_cartesian(xlim = c(-1.5, 1)) +
    labs(x = "Century slope (mag per century)", y = "Control stars")
}
g02_save <- function() save_panel(g02(), "G02", HALF, 5.6)
