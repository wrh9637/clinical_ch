## =====================================================================
## 09_figs_v3.R — revised figures (v3)
##   Figure 1  flow diagram (sequential exclusions, RECORD/STROBE)
##   Figure 2  cumulative incidence of in-hospital death (competing risk)
##             with numbers at risk
##   Figure 3  restricted cubic splines (one source of P values)
##   Figure 4  subgroup forest plot (explicitly labelled exploratory)
##   Figure S1 ROC curves (+ 95% CI)
##   Figure S2 calibration plots (+ Brier, slope, Hosmer-Lemeshow P)
##   Figure S3 decision curve analysis
## =====================================================================
local({ a <- commandArgs(trailingOnly = FALSE); f <- sub("^--file=", "", a[grepl("^--file=", a)]); SCRIPT_DIR <<- if (length(f)) dirname(normalizePath(f[1])) else getwd() })
source(file.path(SCRIPT_DIR, "00_common.R"))
suppressPackageStartupMessages({
  library(ggplot2); library(patchwork); library(pROC); library(dplyr)
})

theme_set(theme_bw(base_size = 10) + theme(panel.grid.minor = element_blank()))
col_q <- c(Q1 = "#2166AC", Q2 = "#92C5DE", Q3 = "#F4A582", Q4 = "#B2182B")
col_m <- c(".p0" = "grey45", ".p3" = "#2166AC", ".p4" = "#D6604D", ".p2" = "#7B9E89")



cif <- read.csv(file.path(OUT, "survival_cif_curves.csv"))
nr  <- read.csv(file.path(OUT, "numbers_at_risk.csv"))
ci_tab <- read.csv(file.path(OUT, "cumulative_incidence.csv"))
make_cif <- function(cohort_label, tag_short) {
  d <- cif[cif$cohort == cohort_label, ]
  d$quartile <- factor(d$quartile, levels = c("Q1", "Q2", "Q3", "Q4"))
  p <- ggplot(d, aes(time, cif, colour = quartile, fill = quartile)) +
    geom_ribbon(aes(ymin = lo, ymax = hi), alpha = 0.15, colour = NA) +
    geom_step(linewidth = 0.6) +
    scale_colour_manual(values = col_q) + scale_fill_manual(values = col_q) +
    coord_cartesian(xlim = c(0, 28), ylim = c(0, 0.40)) +
    labs(x = "Days from ICU admission", y = "Cumulative incidence of\nin-hospital death",
         colour = "RAR quartile", fill = "RAR quartile", title = tag_short)
  nrt <- nr[nr$cohort == cohort_label, ]
  nrt$quartile <- factor(nrt$quartile, levels = c("Q1", "Q2", "Q3", "Q4"))
  pn <- ggplot(nrt, aes(day, quartile, label = n_risk)) +
    geom_text(size = 2.8) +
    scale_x_continuous(breaks = c(0, 7, 14, 21, 28), limits = c(-1, 28)) +
    labs(x = NULL, y = NULL, title = "Numbers at risk") +
    theme(panel.grid = element_blank(), axis.text.x = element_text(size = 6))
  p / pn + plot_layout(heights = c(4, 1))
}
f2_m <- make_cif("MIMIC-IV", "MIMIC-IV (derivation)")
f2_e <- make_cif("eICU (MIMIC cut-points)", "eICU (external validation,\nfixed MIMIC cut-points)")
ggsave(file.path(FIG, "Figure2_cumulative_incidence.png"), f2_m | f2_e,
       width = 9, height = 5.2, dpi = 300)

rcs <- read.csv(file.path(OUT, "rcs_curve_data.csv"))
st  <- read.csv(file.path(OUT, "rcs_stats.csv"))
spl <- function(tag) {
  d <- rcs[rcs$cohort == tag, ]; s <- st[st$cohort == tag, ]
  ggplot(d, aes(RAR, OR)) +
    geom_ribbon(aes(ymin = lo, ymax = hi), fill = "#2166AC", alpha = 0.15) +
    geom_line(colour = "#2166AC", linewidth = 0.7) +
    geom_hline(yintercept = 1, linetype = 2, colour = "grey40") +
    scale_y_log10() +
    labs(x = "RAR (RDW / albumin)", y = "Adjusted odds ratio (log scale)",
         title = tag,
         subtitle = sprintf("P overall = %s; P non-linearity = %s",
                            fmt_p(s$p_overall), fmt_p(s$p_nonlinear))) +
    coord_cartesian(ylim = c(0.3, 12))
}
ggsave(file.path(FIG, "Figure3_rcs.png"),
       spl("MIMIC-IV") | spl("eICU"), width = 9, height = 4, dpi = 300)

sg <- read.csv(file.path(OUT, "subgroups.csv"))
it <- read.csv(file.path(OUT, "subgroup_interactions.csv"))
make_forest <- function(tag) {
  d <- sg[sg$cohort == tag, ]
  d$subgroup <- factor(d$subgroup, levels = rev(unique(d$subgroup)))
  ann <- it[it$cohort == tag, ]
  labs_ann <- setNames(sprintf("P interaction = %s", fmt_p(ann$p_interaction)), ann$var)
  ggplot(d, aes(OR, subgroup)) +
    geom_vline(xintercept = 1, linetype = 2, colour = "grey50") +
    geom_errorbarh(aes(xmin = lo, xmax = hi), height = 0.2, colour = "grey30") +
    geom_point(size = 1.8, colour = "#B2182B") +
    scale_x_log10() +
    labs(x = , y = NULL, title = tag,
         caption = '') +
    theme(plot.caption = element_text(size = 7, hjust = 0))
}
ggsave(file.path(FIG, "subgroups.png"),
       make_forest("MIMIC-IV") | make_forest("eICU"), width = 10, height = 6, dpi = 300)


cc <- read.csv(file.path(OUT, "calibration_curve_data.csv"))
cb <- read.csv(file.path(OUT, "Table5d_calibration.csv"))
cc$model <- factor(cc$model, levels = c("M3", "M4"), labels = c("Base + RAR", "Base + RDW + albumin"))
cc$cohort <- factor(cc$cohort, levels = c("MIMIC-IV", "eICU"))
figs2 <- ggplot(cc, aes(predicted, observed, colour = model)) +
  geom_abline(slope = 1, intercept = 0, linetype = 3, colour = "grey60") +
  geom_errorbar(aes(ymin = obs_lo, ymax = obs_hi), width = 0, alpha = 0.6) +
  geom_point(size = 1.4) + geom_line(linewidth = 0.5) +
  scale_colour_manual(values = c("Base + RAR" = "#2166AC", "Base + RDW + albumin" = "#D6604D")) +
  facet_wrap(~cohort, scales = "free") +
  labs(x = "Predicted risk (decile mean)", y = "Observed risk (95% CI)",
       colour = "Model") +
  theme(legend.position = "bottom")
ggsave(file.path(FIG, "FigureS2_calibration.png"), figs2, width = 9, height = 4.6, dpi = 300)

