CLS_LAB <- c(A1 = "Eclipsing binary", A2 = "Single dip", B = "Long-period variable", D = "Constant")

c01 <- function() {
  d <- rm2("cls_confusion_gbm.csv") %>% group_by(true) %>% mutate(share = n / sum(n)) %>% ungroup() %>%
    mutate(true = factor(CLS_LAB[true], levels = rev(CLS_LAB)), pred = factor(CLS_LAB[pred], levels = CLS_LAB))
  ggplot(d, aes(pred, true, fill = share)) +
    geom_tile(colour = "white", linewidth = 0.4) +
    geom_text(aes(label = sprintf("%.0f%%", 100 * share), colour = share > 0.5)) +
    scale_fill_gradient(low = "white", high = NAVY, limits = c(0, 1), guide = "none") +
    scale_colour_manual(values = c(`TRUE` = "white", `FALSE` = "#262626"), guide = "none") +
    scale_x_discrete(labels = function(x) gsub(" ", "\n", x)) +
    labs(x = "Predicted from the plates alone", y = "Gaia DR4 class") +
    theme(axis.line = element_blank(), axis.ticks = element_blank())
}
