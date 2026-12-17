A2_DIR <- file.path(DD, "search/a2_v1_2026-12-06")
A2_NAMES <- c("gdr4_4042876909344951552" = "V1783 Sgr", "gdr4_4651821079153433216" = "W Men",
              "gdr4_4661329488170008448" = "EROS2-LMC-RCB-3", "gdr4_4756255339167227648" = "HV 12842",
              "gdr4_5795404504440710784" = "S Aps", "gdr4_5806700234062962560" = "ASASSN-V J161545.32-720121.7",
              "gdr4_5831891213733627264" = "RT Nor")

f01 <- function() {
  s <- read_csv(file.path(A2_DIR, "screen.csv"), show_col_types = FALSE) %>% filter(best)
  n <- read_csv(file.path(A2_DIR, "screen_null.csv"), show_col_types = FALSE)
  keep <- function(d) d$contra <= 0.1 & d$faint_det >= 0.05
  s <- s %>% mutate(k = keep(s), grp = case_when(k & pass ~ "kept", k ~ "kept1", pass ~ "flag", TRUE ~ "below"))
  stopifnot(sum(s$pass) == 33, nrow(n) == 30, sum(keep(n)) == 0, sum(s$k) == 7, sum(s$k & s$pass) == 6,
            setequal(s$id[s$k], names(A2_NAMES)), abs(s$ra[s$id == "gdr4_5795404504440710784"] - 227.352) < 0.01)
  s <- s %>% filter(grp != "below" | k) %>% mutate(name = A2_NAMES[id])
  solo <- s %>% filter(name %in% c("V1783 Sgr", "EROS2-LMC-RCB-3", "ASASSN-V J161545.32-720121.7")) %>%
    mutate(lab = case_when(name == "EROS2-LMC-RCB-3" ~ "EROS2-LMC-RCB-3 (one plate series, not flagged)",
                           name == "ASASSN-V J161545.32-720121.7" ~ "ASASSN-V J161545.32-720121.7 (young star)",
                           TRUE ~ name))
  clus <- s %>% filter(name %in% c("S Aps", "RT Nor", "W Men", "HV 12842"))
  ggplot(s, aes(contra, faint_det)) +
    annotate("rect", xmin = -Inf, xmax = 0.1, ymin = 0.05, ymax = Inf, fill = alpha(CRIM, 0.06)) +
    geom_vline(xintercept = 0.1, linetype = "dashed", colour = GREY2, linewidth = 0.3) +
    geom_hline(yintercept = 0.05, linetype = "dashed", colour = GREY2, linewidth = 0.3) +
    geom_point(data = n, shape = 4, size = 1.0, colour = GREY2, stroke = 0.4) +
    geom_point(data = s %>% filter(grp == "flag"), colour = NAVY, size = 1.0) +
    geom_point(data = s %>% filter(grp == "kept"), colour = CRIM, size = 1.3) +
    geom_point(data = s %>% filter(grp == "kept1"), colour = CRIM, size = 1.3, shape = 1, stroke = 0.5) +
    blabel(data = solo %>% filter(name == "V1783 Sgr"), aes(label = lab), hjust = 0, nudge_x = 0.02) +
    blabel(data = solo %>% filter(name == "ASASSN-V J161545.32-720121.7"), aes(label = lab), hjust = 0.05, vjust = -0.35) +
    blabel(data = solo %>% filter(name == "EROS2-LMC-RCB-3"), aes(label = lab), hjust = 0, vjust = 1.25, nudge_x = 0.015) +
    blabel(data = clus %>% summarise(contra = max(contra), faint_det = mean(faint_det)),
           aes(label = "S Aps, RT Nor, W Men, HV 12842"), hjust = 0, nudge_x = 0.02) +
    annotate("text", 0.98, 0.62, hjust = 1, vjust = 1, colour = CRIM, label = "Kept: 6 of 33 flagged, 5 R CrB stars and 1 young star") +
    annotate("text", 0.98, 0.57, hjust = 1, vjust = 1, colour = NAVY, label = "Flagged stars, 33") +
    annotate("text", 0.98, 0.52, hjust = 1, vjust = 1, colour = GREY2, label = "Control false alarms, 30, none kept") +
    annotate("text", 0.98, 0.44, hjust = 1, vjust = 1, colour = GREY2, lineheight = 1.15,
             label = "Injected 1-mag fades: 90% have at most\n6.7% contradicted, median 33% measured") +
    scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2), labels = function(x) paste0(100 * x, "%")) +
    scale_y_continuous(limits = c(0, 0.62), breaks = seq(0, 0.6, 0.1), labels = function(x) paste0(100 * x, "%")) +
    labs(x = "Faint plates with a normal detection within 2 days", y = "Faint plates that are measured detections")
}
f01_save <- function() save_panel(f01(), "F01", HALF, 7.0)

f02 <- function() {
  d <- rd("saps_lc.csv"); ref <- d$ref[1]
  w <- read_csv(file.path(A2_DIR, "screen.csv"), show_col_types = FALSE) %>% filter(id == "gdr4_5795404504440710784", best)
  stopifnot(nrow(w) == 1, w$cen == 1946, w$dur == 6, CHK$s_aps_match == 1)
  ggplot(d, aes(year, mag)) +
    annotate("rect", xmin = w$cen - w$dur / 2, xmax = w$cen + w$dur / 2, ymin = -Inf, ymax = Inf, fill = alpha(CRIM, 0.08)) +
    annotate("rect", xmin = 1953, xmax = 1968, ymin = -Inf, ymax = Inf, fill = BAND) +
    geom_hline(yintercept = ref, colour = GOLD, linewidth = 0.3) +
    geom_point(data = d %>% filter(kind == "ul"), shape = 6, size = 0.4, colour = LGREY, stroke = 0.25) +
    geom_point(data = d %>% filter(kind == "det"), size = 0.4, colour = NAVY, alpha = 0.7) +
    annotate("text", w$cen - w$dur / 2 - 0.8, 16.9, hjust = 1, vjust = 0, colour = CRIM, lineheight = 1.1, label = "Window flagged by\nthe fade search,\n1943 to 1949") +
    annotate("text", 1960.5, 9.9, colour = GREY2, label = "No\nplates", lineheight = 1.05) +
    scale_y_reverse(limits = c(17.3, 9.6)) + scale_x_continuous(limits = c(1888, 1991), breaks = seq(1890, 1990, 20)) +
    labs(x = "Year", y = "B magnitude (APASS calibrated)")
}
f02_save <- function() save_panel(f02(), "F02", TWO3, 4.8)
