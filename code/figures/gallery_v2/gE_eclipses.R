BIN_LEV <- c("0-4", "5-9", "10-19", "20-39", "40+")

e01 <- function() {
  d <- rm2("eb_recovery.csv") %>% filter(bin %in% BIN_LEV, depth %in% c(0.3, 0.5)) %>%
    mutate(bin = factor(bin, levels = BIN_LEV),
           facet = factor(sprintf("%s eclipse, %.1f mag", ifelse(shape == "box", "Box-shaped", "Rounded"), depth),
                          levels = c("Box-shaped eclipse, 0.3 mag", "Box-shaped eclipse, 0.5 mag",
                                     "Rounded eclipse, 0.3 mag", "Rounded eclipse, 0.5 mag")),
           method = factor(method, levels = c("paper", "plate", "gbm", "cnn")))
  ra <- MCHK$eb_recovery_all
  g <- d %>% filter(bin == "10-19", method %in% c("paper", "plate")) %>% select(facet, method, rec) %>%
    pivot_wider(names_from = method, values_from = rec)
  ggplot(d, aes(bin, 100 * rec, colour = method, group = method)) +
    geom_line(aes(linetype = method), linewidth = 0.45) + geom_point(aes(shape = method), size = 0.9) +
    geom_text(data = g, aes(x = 3, y = 100 * plate, label = sprintf("%.0f%% vs %.0f%%", 100 * plate, 100 * paper)),
              inherit.aes = FALSE, colour = CRIM, hjust = 1.08, vjust = -0.6) +
    facet_wrap(~facet, nrow = 1) +
    scale_colour_manual(values = METH_COL, labels = METH_LAB, name = NULL) +
    scale_linetype_manual(values = c(paper = "solid", plate = "solid", gbm = "22", cnn = "13"), labels = METH_LAB, name = NULL) +
    scale_shape_manual(values = c(paper = 16, plate = 16, gbm = 17, cnn = 5), labels = METH_LAB, name = NULL) +
    scale_y_continuous(limits = c(0, 100), expand = expansion(c(0.01, 0.02))) +
    labs(x = "Plate detections inside the injected eclipse", y = "Recovered at 1% false alarms (%)") +
    theme(panel.spacing = unit(3, "mm"))
}

e02 <- function(compact = FALSE) {
  ra <- MCHK$eb_recovery_all
  d <- bind_rows(lapply(names(ra), function(m) tibble(method = m, key = names(ra[[m]]), rec = unlist(ra[[m]])))) %>%
    filter(method %in% c("paper", "plate")) %>%
    mutate(shape = ifelse(grepl("^box", key), "Box-shaped", "Rounded"), depth = as.numeric(sub(".*_", "", key)),
           lab = sprintf("%s, %.2g mag", if (compact) sub("Box-shaped", "Box", shape) else shape, depth))
  w <- d %>% select(lab, method, rec, shape, depth) %>% pivot_wider(names_from = method, values_from = rec) %>%
    arrange(shape, desc(depth)) %>% mutate(lab = factor(lab, levels = rev(lab)))
  ggplot(w) +
    geom_segment(aes(x = 100 * paper, xend = 100 * plate, y = lab, yend = lab), colour = LGREY, linewidth = 0.5) +
    geom_point(aes(100 * paper, lab), colour = NAVY, size = 1.6) +
    geom_point(aes(100 * plate, lab), colour = CRIM, size = 1.6) +
    geom_text(aes(x = 59, y = lab, label = signed0(100 * (plate - paper))), hjust = 1,
              colour = ifelse(round(100 * (w$plate - w$paper)) == 0, GREY2, ifelse(w$plate > w$paper, CRIM, NAVY))) +
    annotate("text", 59, 8.75, hjust = 1, colour = GREY2, label = if (compact) "Change" else "Change (points)") +
    (if (!compact) list(annotate("text", 24, 8.75, hjust = 0, colour = NAVY, label = "Fixed-rate score"),
                        annotate("text", 38, 8.75, hjust = 0, colour = CRIM, label = "Plate-model score"))) +
    scale_x_continuous(limits = c(24, 59.5), expand = expansion(0)) +
    scale_y_discrete(expand = expansion(add = c(0.6, 1))) +
    labs(x = if (compact) "Recovered at 1% false alarms (%)" else "Injected eclipses recovered at 1% false alarms (%)", y = NULL) +
    theme(axis.line.y = element_blank(), axis.ticks.y = element_blank())
}
