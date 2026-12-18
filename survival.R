
local({ a <- commandArgs(trailingOnly = FALSE); f <- sub("^--file=", "", a[grepl("^--file=", a)]); SCRIPT_DIR <<- if (length(f)) dirname(normalizePath(f[1])) else getwd() })
source(file.path(SCRIPT_DIR, "00_common.R"))
suppressPackageStartupMessages({
  library(cmprsk); library(survival); library(riskRegression)
})

m <- read_mimic(); e <- read_eicu()
ma <- m[m$has_rar == 1, ]; rownames(ma) <- NULL
ea <- e[e$has_rar == 1, ]; rownames(ea) <- NULL
ma <- prep(ma, "sofa")
cut_m <- attr(ma, "rar_cut")
ea <- prep(ea, "sofa", cut = cut_m)
ea$rar_q_own <- cut(ea$RAR, breaks = c(-Inf, quantile(ea$RAR, c(.25, .5, .75)), Inf),
                    labels = c("Q1", "Q2", "Q3", "Q4"))

days <- c(0, 7, 14, 21, 28)

cif_summary <- function(d, qvar, tag) {
  fit <- cmprsk::cuminc(ftime = d$cr_time, fstatus = d$cr_event, group = d[[qvar]], cencode = 0)
  strata <- levels(droplevels(as.factor(d[[qvar]])))
  out <- list(); nr <- list()
  for (s in strata) {
    el <- fit[[paste(s, 1)]]              # event 1 = in-hospital death
    ## CIF at each day (last estimate at or before day)
    for (t in days[-1]) {
      idx <- max(which(el$time <= t))
      est <- if (length(idx)) el$est[idx] else 0
      se  <- if (length(idx)) sqrt(el$var[idx]) else NA
      out[[length(out) + 1]] <- data.frame(cohort = tag, quartile = s, day = t,
                                           cif = est, cif_lo = max(0, est - 1.96 * se),
                                           cif_hi = min(1, est + 1.96 * se))
    }
    for (t in days) nr[[length(nr) + 1]] <- data.frame(cohort = tag, quartile = s, day = t,
                                                       n_risk = sum(d[[qvar]] == s & d$cr_time >= t))
    ## full curve for plotting
    if (length(out)) NULL
  }
  ## full step curves (for the figure)
  curve <- do.call(rbind, lapply(strata, function(s) {
    el <- fit[[paste(s, 1)]]
    data.frame(cohort = tag, quartile = s, time = c(0, el$time), cif = c(0, el$est),
               lo = c(0, pmax(0, el$est - 1.96 * sqrt(el$var))),
               hi = c(0, pmin(1, el$est + 1.96 * sqrt(el$var))))
  }))
  p <- fit$Tests["1", "pv"]               # Gray's test for event 1
  list(summary = do.call(rbind, out), nrisk = do.call(rbind, nr), curve = curve, gray_p = p)
}

cs_m <- cif_summary(ma, "rar_q", "MIMIC-IV")
cs_e <- cif_summary(ea, "rar_q", "eICU (MIMIC cut-points)")
cs_eo <- cif_summary(ea, "rar_q_own", "eICU (own quartiles)")

cat("Gray's test P (in-hospital death):",
    sprintf("MIMIC %.4f | eICU(cut) %.4f | eICU(own) %.4f", cs_m$gray_p, cs_e$gray_p, cs_eo$gray_p), "\n")
print(cs_m$summary, digits = 3); print(cs_e$summary, digits = 3)


scale_d <- function(d) { d$rar_z <- (d$RAR - mean(d$RAR)) / sd(d$RAR); d }

run_models <- function(d, tag, cluster_var = NULL) {
  d <- scale_d(d)
  rhs <- paste(M3_COVARS, collapse = " + ")
  fgr <- tryCatch({
    dd <- d[, c("cr_time", M3_COVARS, "rar_z", if (!is.null(cluster_var)) cluster_var)]
    dd$.ev <- factor(ifelse(d$cr_event == 1, "death",
                            ifelse(d$cr_event == 2, "discharge", "censor")),
                     levels = c("censor", "death", "discharge"))
    fg <- survival::finegray(survival::Surv(cr_time, .ev) ~ ., data = dd, etype = "death")
    fit <- coxph(as.formula(paste("survival::Surv(fgstart, fgstop, fgstatus) ~ rar_z +", rhs)),
                 data = fg, weights = fgwt,
                 cluster = if (is.null(cluster_var)) NULL else fg[[cluster_var]])
    sf <- summary(fit)$coefficients
    se_col <- grep("^se\\(|robust se", colnames(sf), value = TRUE)[1]
    data.frame(cohort = tag, model = "Fine-Gray subdistribution HR", n = nrow(d),
               HR = sf["rar_z", "exp(coef)"],
               lo = sf["rar_z", "exp(coef)"] * exp(-1.96 * sf["rar_z", se_col]),
               hi = sf["rar_z", "exp(coef)"] * exp(1.96 * sf["rar_z", se_col]),
               p = sf["rar_z", "Pr(>|z|)"])
  }, error = function(e) { cat("Fine-Gray failed for", tag, ":", conditionMessage(e), "\n"); NULL })

  ## cause-specific Cox (competing event = censoring)
  d$.status <- ifelse(d$cr_event == 1, 1, 0)
  cph <- coxph(as.formula(paste("Surv(cr_time, .status) ~ rar_z +", rhs)),
               data = d, cluster = if (is.null(cluster_var)) NULL else d[[cluster_var]])
  sc <- summary(cph)$coefficients
  se_col <- grep("^se\\(|robust se", colnames(sc), value = TRUE)[1]
  cs <- data.frame(cohort = tag, model = "cause-specific Cox HR", n = nrow(d),
                   HR = sc["rar_z", "exp(coef)"],
                   lo = sc["rar_z", "exp(coef)"] * exp(-1.96 * sc["rar_z", se_col]),
                   hi = sc["rar_z", "exp(coef)"] * exp(1.96 * sc["rar_z", se_col]),
                   p = sc["rar_z", "Pr(>|z|)"])
  rbind(fgr, cs)
}

mod_m <- run_models(ma, "MIMIC-IV")
mod_e <- run_models(ea, "eICU", cluster_var = "hospitalid")
print(rbind(mod_m, mod_e), digits = 3)

