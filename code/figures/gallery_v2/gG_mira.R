MIRA_COL <- c(paper = NAVY, gp = CRIM)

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
