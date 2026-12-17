CLS_LAB <- c(A1 = "Eclipsing binary", A2 = "Single dip", B = "Long-period variable", D = "Constant")
CLS_COL <- c(A1 = NAVY, A2 = TEAL, B = CRIM, D = LGREY)

c01 <- function() {
  d <- rm2("cls_confusion_gbm.csv") %>% group_by(true) %>% mutate(share = n / sum(n)) %>% ungroup() %>%
    mutate(true = factor(CLS_LAB[true], levels = rev(CLS_LAB)), pred = factor(CLS_LAB[pred], levels = CLS_LAB))
  stopifnot(sum(d$n) == sum(unlist(MCHK$cls_n)))
  ggplot(d, aes(pred, true, fill = share)) +
    geom_tile(colour = "white", linewidth = 0.4) +
    geom_text(aes(label = sprintf("%.0f%%", 100 * share), colour = share > 0.5)) +
    scale_fill_gradient(low = "white", high = NAVY, limits = c(0, 1), guide = "none") +
    scale_colour_manual(values = c(`TRUE` = "white", `FALSE` = "#262626"), guide = "none") +
    scale_x_discrete(labels = function(x) gsub(" ", "\n", x)) +
    labs(x = "Predicted from the plates alone", y = "Gaia DR4 class") +
    theme(axis.line = element_blank(), axis.ticks = element_blank())
}
c01_save <- function() save_panel(c01(), "MC01", ONE3, 5.6)

c02 <- function() {
  e <- rm2("cls_embed.csv") %>% mutate(tier = factor(tier, levels = c("D", "A1", "A2", "B"))) %>% arrange(tier)
  stopifnot(nrow(e) == sum(unlist(MCHK$cls_n)))
  e2 <- e %>% mutate(facet = factor(sprintf("%s (%s)", CLS_LAB[as.character(tier)], comma0(table(tier)[as.character(tier)])),
                                     levels = sprintf("%s (%s)", CLS_LAB[c("B", "A1", "A2", "D")],
                                                      comma0(as.integer(table(e$tier)[c("B", "A1", "A2", "D")])))))
  ggplot(e2, aes(u1, u2)) +
    geom_point(data = e %>% select(u1, u2), colour = "#E4E7EB", size = 0.1) +
    geom_point(aes(colour = tier), size = 0.12, alpha = 0.6) +
    facet_wrap(~facet, nrow = 2) +
    scale_colour_manual(values = c(CLS_COL[c("A1", "A2", "B")], D = GREY2), guide = "none") +
    labs(x = "UMAP 1", y = "UMAP 2") +
    theme(axis.text = element_blank(), axis.ticks = element_blank(), panel.spacing = unit(2, "mm"))
}
c02_save <- function() save_panel(c02(), "MC02", HALF, 7.6)

c03 <- function() {
  d <- rm2("cls_recall.csv") %>% filter(model %in% c("gbm", "cnn", "base")) %>%
    mutate(class = factor(CLS_LAB[class], levels = rev(CLS_LAB)), model = factor(model, levels = c("base", "cnn", "gbm")))
  f1 <- MCHK$cls
  ggplot(d, aes(100 * recall, class, colour = model)) +
    geom_point(size = 1.5, position = position_dodge(0.6)) +
    scale_colour_manual(values = c(gbm = CRIM, cnn = PURP, base = GREY2),
                        labels = c(gbm = sprintf("Gradient boosting, macro F1 %.2f", f1$gbm$macro_f1),
                                   cnn = sprintf("CNN on dm-dt images, %.2f", f1$cnn$macro_f1),
                                   base = sprintf("Three-feature baseline, %.2f", f1$base$macro_f1)), name = NULL,
                        breaks = c("gbm", "cnn", "base")) +
    guides(colour = guide_legend(ncol = 1)) +
    scale_x_continuous(limits = c(0, 100)) +
    labs(x = "Recall (%)", y = NULL) +
    theme(axis.line.y = element_blank(), axis.ticks.y = element_blank())
}
c03_save <- function() save_panel(c03(), "MC03", ONE3, 5.6)
