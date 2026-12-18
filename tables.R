
local({ a <- commandArgs(trailingOnly = FALSE); f <- sub("^--file=", "", a[grepl("^--file=", a)]); SCRIPT_DIR <<- if (length(f)) dirname(normalizePath(f[1])) else getwd() })
source(file.path(SCRIPT_DIR, "00_common.R"))

m <- read_mimic(); e <- read_eicu()
ma <- analysis_set(m, "MIMIC"); ea <- analysis_set(e, "eICU")
ma <- prep(ma, "sofa_norenal")
cut_m <- attr(ma, "rar_cut")
ea <- prep(ea, "sofa", cut = cut_m)

cont_vars <- c("age", "bmi", "rdw", "albumin", "RAR", "wbc", "hemoglobin", "platelet",
               "creatinine", "bun", "bilirubin", "lactate", "sofa")

bin_vars  <- c("male", "HTN", "DM", "CAD", "CVD", "CKD", "Liver", "Cancer", "AF",
               "mv_inv", "mv_niv", "vaso", "transfusion", "diuretic", "x_steroid", "rrt_24h",
               "inhosp28")
cat_vars  <- c("adm_dx", "icu_type")

table1 <- function(d, tag) {
  out <- list()
  for (v in cont_vars) {
    if (!v %in% names(d)) next
    x <- suppressWarnings(as.numeric(d[[v]]))
    cells <- tapply(x, d$rar_q, function(z) sprintf("%.1f (%.1f)", mean(z, na.rm = TRUE), sd(z, na.rm = TRUE)))
    p <- summary(aov(x ~ d$rar_q))[[1]][["Pr(>F)"]][1]
    out[[length(out) + 1]] <- data.frame(cohort = tag, variable = v, type = "mean (SD)",
                                          Q1 = cells[["Q1"]], Q2 = cells[["Q2"]],
                                          Q3 = cells[["Q3"]], Q4 = cells[["Q4"]],
                                          p = p, n_missing = sum(is.na(x)))
  }
  for (v in bin_vars) {
    if (!v %in% names(d)) next
    x <- suppressWarnings(as.numeric(d[[v]]))
    cells <- tapply(x, d$rar_q, function(z) sprintf("%d (%.1f)", sum(z == 1, na.rm = TRUE),
                                                    100 * mean(z == 1, na.rm = TRUE)))
    p <- suppressWarnings(chisq.test(table(d$rar_q, x))$p.value)
    out[[length(out) + 1]] <- data.frame(cohort = tag, variable = v, type = "n (%)",
                                          Q1 = cells[["Q1"]], Q2 = cells[["Q2"]],
                                          Q3 = cells[["Q3"]], Q4 = cells[["Q4"]],
                                          p = p, n_missing = sum(is.na(x)))
  }
  for (v in cat_vars) {
    if (!v %in% names(d)) next
    tab <- table(d$rar_q, d[[v]])
    p <- suppressWarnings(chisq.test(tab)$p.value)
    for (i in seq_len(ncol(tab))) {
      lv <- colnames(tab)[i]
      cells <- sprintf("%d (%.1f)", tab[, i], 100 * tab[, i] / rowSums(tab))
      names(cells) <- rownames(tab)
      out[[length(out) + 1]] <- data.frame(cohort = tag,
        variable = paste0(v, ": ", lv), type = "n (%)",
        Q1 = cells[["Q1"]], Q2 = cells[["Q2"]], Q3 = cells[["Q3"]], Q4 = cells[["Q4"]],
        p = if (i == 1) p else NA, n_missing = sum(is.na(d[[v]])))
    }
  }
  ## column header counts
  hdr <- as.data.frame(table(d$rar_q))
  attr(out, "n") <- setNames(hdr$Freq, as.character(hdr$Var1))
  do.call(rbind, out)
}

t1_m <- table1(ma, "MIMIC-IV")
t1_e <- table1(ea, "eICU (MIMIC cut-points)")
t1 <- rbind(t1_m, t1_e)
t1$p <- fmt_p(t1$p)
write.csv(t1, file.path(OUT, "Table1_baseline_by_quartile.csv"), row.names = FALSE)
cat("\nn per quartile  MIMIC:", attr(t1_m, "n"), "\n")
cat("n per quartile  eICU :", attr(t1_e, "n"), "\n")
print(t1[t1$cohort == "MIMIC-IV", -1], digits = 2)

## cohort-level summary used in the text / abstract
summarise_cohort <- function(d, tag) {
  data.frame(cohort = tag, n = nrow(d), events = sum(d$inhosp28),
             pct = round(100 * mean(d$inhosp28), 1),
             age = mean(d$age, na.rm = TRUE), male_pct = round(100 * mean(d$male), 1),
             RAR_mean = mean(d$RAR), RAR_sd = sd(d$RAR),
             RDW_mean = mean(d$rdw), RDW_sd = sd(d$rdw),
             alb_mean = mean(d$albumin), alb_sd = sd(d$albumin),
             sofa_mean = mean(d$sofa_v2, na.rm = TRUE),
             mv_inv_pct = round(100 * mean(d$mv_inv), 1),
             mv_niv_pct = round(100 * mean(d$mv_niv), 1),
             vaso_pct = round(100 * mean(d$vaso), 1))
}
coh <- rbind(summarise_cohort(ma, "MIMIC-IV"), summarise_cohort(ea, "eICU"))
print(coh, digits = 3)
write.csv(coh, file.path(OUT, "TableS_cohort_summary.csv"), row.names = FALSE)

## absolute risk by quartile (for the risk table that accompanies the tool)
risk_tab <- function(d, tag) {
  fit <- glm(as.formula(paste("inhosp28 ~ rar_z +", paste(M3_COVARS, collapse = " + "))),
             data = d, family = binomial())
  pr <- rep(NA_real_, nrow(d))
  pr[as.integer(names(fitted(fit)))] <- fitted(fit)
  do.call(rbind, lapply(levels(d$rar_q), function(q) {
    dd <- d[d$rar_q == q, ]
    data.frame(cohort = tag, quartile = q, n = nrow(dd),
               RAR_range = sprintf("%.2f-%.2f", min(dd$RAR), max(dd$RAR)),
               observed_risk = mean(dd$inhosp28),
               mean_predicted = mean(pr[d$rar_q == q], na.rm = TRUE))
  }))
}
rt <- rbind(risk_tab(ma, "MIMIC-IV"), risk_tab(ea, "eICU"))
rt$observed_risk <- round(100 * rt$observed_risk, 1)
rt$mean_predicted <- round(100 * rt$mean_predicted, 1)
print(rt)

