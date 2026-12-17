FADE_NAMES <- c("gdr4_6074408844166501760" = "UW Cen", "gdr4_4108821596706832000" = "GV Oph",
                "gdr4_4273215283809210112" = "VV Ser", "gdr4_145209618758377856" = "HQ Tau",
                "gdr4_486689205611050496" = "Gaia DR4 486689205611050496", "gdr4_5992529686406981248" = "QS Nor",
                "gdr4_5795404504440710784" = "S Aps", "gdr4_4656300596812752896" = "OGLE-LMC-LPV-02510",
                "gdr4_4661329488170008448" = "EROS2-LMC-RCB-3", "gdr4_5394927765039143552" = "UX Ant",
                "gdr4_3209539488764556416" = "EZ Ori", "gdr4_4514355466770931328" = "SV Sge")
FADE_TYPE <- c("UW Cen" = "R CrB star", "GV Oph" = "R CrB star", "VV Ser" = "UX Ori young star",
               "HQ Tau" = "UX Ori young star", "Gaia DR4 486689205611050496" = "No VSX entry",
               "QS Nor" = "Symbiotic star", "S Aps" = "R CrB star", "OGLE-LMC-LPV-02510" = "R CrB star (VSX)",
               "EROS2-LMC-RCB-3" = "R CrB star", "UX Ant" = "R CrB star", "EZ Ori" = "T Tauri young star",
               "SV Sge" = "R CrB star")

f01 <- function() {
  d <- rm2("fade_recovery.csv") %>% filter(depth >= 1) %>% group_by(score, nb) %>%
    summarise(rec = sum(mean * size) / sum(size), n = sum(size), .groups = "drop") %>%
    mutate(nb = factor(nb, levels = c("<10", "10-19", "20-39", "40-79", ">=80")),
           score = recode(score, v1 = "paper", bp = "plate"))
  fr <- MCHK$fade_report
  stopifnot(abs(d$rec[d$score == "paper" & d$nb == "10-19"] - fr$v1$recovery_depth_ge1_by_plates_inside$`10-19`) < 0.002,
            abs(d$rec[d$score == "plate" & d$nb == "10-19"] - fr$bp$recovery_depth_ge1_by_plates_inside$`10-19`) < 0.002)
  w <- d %>% select(nb, score, rec) %>% pivot_wider(names_from = score, values_from = rec)
  ggplot(d, aes(nb, 100 * rec, colour = score, group = score)) +
    geom_line(linewidth = 0.45) + geom_point(size = 1.1) +
    geom_text(data = w %>% filter(nb != "<10"), aes(nb, 100 * plate, label = signed0(100 * (plate - paper))),
              inherit.aes = FALSE, colour = CRIM, vjust = -0.9) +
    annotate("text", 0.7, 99, hjust = 0, vjust = 1, colour = CRIM, label = "Plate-model score") +
    annotate("text", 0.7, 91, hjust = 0, vjust = 1, colour = NAVY, label = "Fixed-rate score") +
    annotate("text", 5.3, 3, hjust = 1, vjust = 0, colour = GREY2, lineheight = 1.15,
             label = sprintf("Fades of 1 to 2.5 mag, %s injections\nboth at 1%% false alarms, 2 series",
                             comma0(sum(d$n[d$score == "paper"])))) +
    scale_colour_manual(values = METH_COL, guide = "none") +
    scale_y_continuous(limits = c(0, 100), expand = expansion(c(0.01, 0.02))) +
    labs(x = "Plates inside the injected fade", y = "Recovered (%)")
}
f01_save <- function() save_panel(f01(), "MF01", HALF, 5.6)

f02 <- function() {
  nul <- rm2("fade_screen_null.csv") %>% mutate(score = recode(score, v1 = "paper", bp = "plate"))
  p <- rm2("fade_passes_vsx.csv")
  a <- bind_rows(p %>% filter(pass_v1) %>% transmute(score = "paper", contra = contra_v1win, faint_det = faint_det_v1win, vsx_type),
                 p %>% filter(pass_bp) %>% transmute(score = "plate", contra = contra_bpwin, faint_det = faint_det_bpwin, vsx_type))
  keep <- function(d) d$contra <= 0.1 & d$faint_det >= 0.05
  fs <- MCHK$fade_screen
  stopifnot(sum(keep(a[a$score == "plate", ])) == fs$bp$A2_pass_kept_by_screen,
            sum(keep(a[a$score == "paper", ])) == fs$v1$A2_pass_kept_by_screen)
  lab <- c(paper = sprintf("Fixed-rate score: %d passes, %d kept", sum(a$score == "paper"), sum(keep(a[a$score == "paper", ]))),
           plate = sprintf("Plate-model score: %d passes, %d kept", sum(a$score == "plate"), sum(keep(a[a$score == "plate", ]))))
  ggplot(a, aes(contra, faint_det)) +
    annotate("rect", xmin = -Inf, xmax = 0.1, ymin = 0.05, ymax = Inf, fill = alpha(CRIM, 0.06)) +
    geom_vline(xintercept = 0.1, linetype = "dashed", colour = GREY2, linewidth = 0.3) +
    geom_hline(yintercept = 0.05, linetype = "dashed", colour = GREY2, linewidth = 0.3) +
    geom_point(data = nul, shape = 4, size = 0.9, stroke = 0.4, colour = LGREY) +
    geom_point(aes(colour = score), size = 1.0, alpha = 0.85) +
    facet_wrap(~score, labeller = as_labeller(lab)) +
    scale_colour_manual(values = METH_COL, guide = "none") +
    geom_text(data = tibble(score = c("paper", "plate"),
                            lab = sprintf("Grey crosses: the 30 control false alarms\nat this threshold, %d kept by the screen",
                                          c(fs$v1$null_kept_by_screen, fs$bp$null_kept_by_screen))),
              aes(x = 0.98, y = 0.72, label = lab), inherit.aes = FALSE, hjust = 1, vjust = 1, colour = GREY2,
              lineheight = 1.15) +
    scale_x_continuous(limits = c(0, 1), breaks = c(0, 0.25, 0.5, 0.75, 1)) +
    scale_y_continuous(limits = c(0, 0.75)) +
    labs(x = "Faint plates with a normal detection within 2 days", y = "Faint plates that are measured detections")
}
f02_save <- function() save_panel(f02(), "MF02", FULL, 5.4)

f03 <- function() {
  r <- rm2("examples_rows.csv"); ex <- rm2("examples_stars.csv"); p <- rm2("fade_passes_vsx.csv")
  ids <- c("gdr4_6074408844166501760", "gdr4_4108821596706832000", "gdr4_4661329488170008448",
           "gdr4_5394927765039143552", "gdr4_145209618758377856", "gdr4_3209539488764556416")
  stopifnot(all(ids %in% p$id[p$pass_bp & !p$pass_v1 & p$keep_bpwin]))
  w <- p %>% filter(id %in% ids) %>% transmute(id, lo = cen_bp - dur_bp / 2, hi = cen_bp + dur_bp / 2)
  d <- r %>% filter(id %in% ids) %>% left_join(ex %>% select(id, ref), by = "id") %>%
    mutate(y = ifelse(det, mag - ref, lim - ref), name = FADE_NAMES[id],
           facet = factor(sprintf("%s, %s", name, FADE_TYPE[name]), levels = sprintf("%s, %s", FADE_NAMES[ids], FADE_TYPE[FADE_NAMES[ids]])))
  w <- w %>% mutate(name = FADE_NAMES[id], facet = factor(sprintf("%s, %s", name, FADE_TYPE[name]), levels = levels(d$facet)))
  ggplot(d %>% filter(lim >= ref + 0.5 | det), aes(year, y)) +
    geom_rect(data = w, aes(xmin = lo, xmax = hi, ymin = -Inf, ymax = Inf), inherit.aes = FALSE, fill = alpha(CRIM, 0.12)) +
    geom_hline(yintercept = 0, colour = GOLD, linewidth = 0.3) +
    geom_point(data = function(x) filter(x, !det), shape = 6, size = 0.55, stroke = 0.3, colour = LGREY) +
    geom_point(data = function(x) filter(x, det), size = 0.35, colour = NAVY) +
    facet_wrap(~facet, ncol = 2, scales = "free_y") +
    scale_y_reverse() +
    scale_x_continuous(limits = c(1885, 1993), breaks = seq(1900, 1980, 20)) +
    labs(x = "Year", y = "Magnitude or limit minus reference (mag)")
}
f03_save <- function() save_panel(f03(), "MF03", FULL, 8.4)

f04 <- function() {
  k <- rm2("fade_known_classes.csv")
  rcb <- k[k$class == "R CrB", ]
  stopifnot(rcb$n == 14, rcb$pass_bp == 11, rcb$pass_v1 == 5, rcb$kept_bp == 10,
            sum(k$kept_bp) == MCHK$fade_screen$bp$A2_pass_kept_by_screen,
            sum(k$kept_v1) == MCHK$fade_screen$v1$A2_pass_kept_by_screen,
            sum(k$pass_bp) == MCHK$fade_screen$bp$A2_pass, sum(k$pass_v1) == MCHK$fade_screen$v1$A2_pass)
  lev <- rev(sprintf("%s (%s)", k$class, comma0(k$n)))
  d <- k %>% mutate(class = factor(sprintf("%s (%s)", class, comma0(n)), levels = lev)) %>%
    pivot_longer(c(pass_v1, pass_bp, kept_v1, kept_bp), names_to = c("what", "score"), names_sep = "_",
                 values_to = "k") %>%
    mutate(score = factor(recode(score, v1 = "paper", bp = "plate"), levels = c("plate", "paper")))
  fl <- d %>% filter(what == "pass"); kp <- d %>% filter(what == "kept")
  pd <- position_dodge(0.78)
  ggplot(fl, aes(k, class, group = score)) +
    geom_col(aes(fill = score), position = pd, width = 0.72, alpha = 0.28) +
    geom_col(data = kp, aes(fill = score), position = pd, width = 0.72) +
    geom_text(aes(label = ifelse(k > 0, sprintf("%d flagged", k), ""), colour = score), position = pd,
              hjust = -0.12, show.legend = FALSE) +
    scale_fill_manual(values = METH_COL, labels = METH_LAB[c("paper", "plate")], name = NULL, breaks = c("paper", "plate")) +
    scale_colour_manual(values = METH_COL, guide = "none") +
    scale_x_continuous(expand = expansion(c(0, 0.32))) +
    annotate("text", Inf, 4, hjust = 1.02, colour = GREY2, lineheight = 1.1,
             label = "Light bars: flagged by the score\nSolid bars: also kept by the artefact screen") +
    labs(x = "Usable Tier A2 stars flagged at 1% false alarms", y = NULL) +
    theme(legend.position = "bottom", panel.grid.major.y = element_blank())
}
f04_save <- function() save_panel(f04(), "MF04", HALF, 5.8)
