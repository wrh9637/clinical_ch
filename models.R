
local({ a <- commandArgs(trailingOnly = FALSE); f <- sub("^--file=", "", a[grepl("^--file=", a)]); SCRIPT_DIR <<- if (length(f)) dirname(normalizePath(f[1])) else getwd() })
source(file.path(SCRIPT_DIR, "00_common.R"))

m <- read_mimic(); e <- read_eicu()
ma <- m[m$has_rar == 1, ]; rownames(ma) <- NULL
ea <- e[e$has_rar == 1, ]; rownames(ea) <- NULL

ma <- prep(ma, "sofa_norenal")
cut_m <- attr(ma, "rar_cut")                  # MIMIC cut-points (derivation cohort)
ea <- prep(ea, "sofa_norenal", cut = cut_m)        # fixed MIMIC cut-points for external validation
ea$rar_q_own <- cut(ea$RAR, breaks = c(-Inf, attr(prep(ea, "sofa_norenal"), "rar_cut"), Inf),
                    labels = c("Q1", "Q2", "Q3", "Q4"))

cat(sprintf("MIMIC analytic n=%d events=%d | RAR mean %.3f SD %.3f | cut %.3f/%.3f/%.3f\n",
            nrow(ma), sum(ma$inhosp28), mean(ma$RAR), sd(ma$RAR), cut_m[1], cut_m[2], cut_m[3]))
cat(sprintf("eICU  analytic n=%d events=%d | RAR mean %.3f SD %.3f | own cut %.3f/%.3f/%.3f\n",
            nrow(ea), sum(ea$inhosp28), mean(ea$RAR), sd(ea$RAR),
            quantile(ea$RAR, .25), quantile(ea$RAR, .5), quantile(ea$RAR, .75)))


cont_m <- fit_models(ma, cluster = NULL); cont_m$cohort <- "MIMIC-IV"
cont_e <- fit_models(ea, cluster = ea$hospitalid); cont_e$cohort <- "eICU"
cont <- rbind(cont_m, cont_e)[, c("cohort", "model", "n", "OR", "lo", "hi", "p")]
print(cont, digits = 3)

## eICU: same model with naive (non-clustered) SEs for the response letter
cont_e_naive <- fit_models(ea, cluster = NULL); cont_e_naive$cohort <- "eICU (naive SE)"
print(cont_e_naive, digits = 3)

quart <- function(d, qvar, cohort, cluster = NULL) {
  out <- list()
  for (nm in c("M1", "M2", "M3")) {
    rhs <- switch(nm,
                  M1 = qvar,
                  M2 = paste(qvar, "+ age + male"),
                  M3 = paste(qvar, "+", paste(M3_COVARS, collapse = " + ")))
    fit <- glm(as.formula(paste("inhosp28 ~", rhs)), data = d, family = binomial())
    for (lv in c("Q2", "Q3", "Q4")) {
      term <- paste0(qvar, lv)
      if (!term %in% names(coef(fit))) next
      t <- tidy_glm(fit, term, cluster = cluster)
      out[[length(out) + 1]] <- data.frame(cohort = cohort, model = nm, level = lv,
                                           n = nrow(fit$model), OR = t$OR, lo = t$lo,
                                           hi = t$hi, p = t$p)
    }
    if (nm == "M3") {
      fit_t <- glm(as.formula(paste("inhosp28 ~ rar_qnum +", paste(M3_COVARS, collapse = " + "))),
                   data = d, family = binomial())
      tt <- tidy_glm(fit_t, "rar_qnum", cluster = cluster)
      out[[length(out) + 1]] <- data.frame(cohort = cohort, model = "M3 trend", level = "per quartile",
                                           n = nrow(fit_t$model), OR = tt$OR, lo = tt$lo,
                                           hi = tt$hi, p = tt$p)
    }
  }
  do.call(rbind, out)
}

q_m <- quart(ma, "rar_q", "MIMIC-IV")
q_e <- quart(ea, "rar_q", "eICU (MIMIC cut-points)", cluster = ea$hospitalid)
q_e_own <- quart(ea, "rar_q_own", "eICU (own quartiles)", cluster = ea$hospitalid)
qall <- rbind(q_m, q_e, q_e_own)
print(qall[qall$model == "M3", ], digits = 3)


sens <- list()

t <- tidy_glm(glm(as.formula(paste("mort28_all ~ rar_z +", paste(M3_COVARS, collapse = " + "))),
                  data = ma, family = binomial()), "rar_z")
sens[[1]] <- data.frame(cohort = "MIMIC-IV", analysis = "secondary endpoint: 28-day all-cause death",
                        n = sum(ma$mort28_all >= 0, na.rm = TRUE), OR = t$OR, lo = t$lo, hi = t$hi, p = t$p)

ma$x_diuretic <- ma$diuretic_iv; ea$x_diuretic <- ea$diuretic_24h
ma$x_steroid <- ma$steroid_24h;   ea$x_steroid <- ea$steroid_24h
ma$transfusion <- as.numeric(ma$transfusion); ea$transfusion <- as.numeric(ea$transfusion)
ext <- function(d, cohort, cluster = NULL) {
  vars <- c("lactate", "x_diuretic", "x_steroid", "transfusion")
  dd <- d[complete.cases(d[, c("inhosp28", "rar_z", M3_COVARS, vars)]), ]
  f <- as.formula(paste("inhosp28 ~ rar_z +", paste(c(M3_COVARS, vars), collapse = " + ")))
  t <- tidy_glm(glm(f, data = dd, family = binomial()), "rar_z",
                cluster = if (is.null(cluster)) NULL else cluster)
  data.frame(cohort = cohort,
             analysis = "extended adjustment: Model 3 + lactate, transfusion, diuretic, corticosteroid (complete cases)",
             n = nrow(dd), OR = t$OR, lo = t$lo, hi = t$hi, p = t$p)
}
sens[[3]] <- ext(ma, "MIMIC-IV")
sens[[4]] <- ext(ea, "eICU", cluster = ea$hospitalid)


## ---------------------------------------------------------------------
write.csv(cont, file.path(OUT, "Table2_continuous_perSD.csv"), row.names = FALSE)
write.csv(cont_e_naive, file.path(OUT, "TableS_continuous_eICU_naiveSE.csv"), row.names = FALSE)
write.csv(qall, file.path(OUT, "Table3_quartiles.csv"), row.names = FALSE)
write.csv(sens_df, file.path(OUT, "Table4_sensitivity.csv"), row.names = FALSE)

saveRDS(list(ma = ma, ea = ea, cut_m = cut_m,
             cont = cont, quart = qall, sens = sens_df))
