local({ a <- commandArgs(trailingOnly = FALSE); f <- sub("^--file=", "", a[grepl("^--file=", a)]); SCRIPT_DIR <<- if (length(f)) dirname(normalizePath(f[1])) else getwd() })
source(file.path(SCRIPT_DIR, "00_common.R"))
suppressPackageStartupMessages({ library(rms); library(survival) })

m <- read_mimic(); e <- read_eicu()
ma <- m[m$has_rar == 1, ]; rownames(ma) <- NULL
ea <- e[e$has_rar == 1, ]; rownames(ea) <- NULL
ma <- prep(ma, "sofa_norenal"); ea <- prep(ea, "sofa_norenal")

rcs_analysis <- function(d, tag, knots = 4) {
  dd <<- datadist(d); options(datadist = "dd")
  f <- as.formula(paste("inhosp28 ~ rcs(RAR,", knots, ") +", paste(M3_COVARS, collapse = " + ")))
  fit <- lrm(f, data = d, x = TRUE, y = TRUE)
  a <- anova(fit)
  row_nl <- grep("Nonlinear", rownames(a), value = TRUE)[1]
  row_all <- grep("RAR", rownames(a), value = TRUE)[1]
  p_overall <- a[row_all, "P"]
  p_nonlin  <- a[row_nl, "P"]
  ## predicted OR curve, reference = 10th percentile of RAR
  ref <- as.numeric(quantile(d$RAR, 0.10))
  grid <- seq(as.numeric(quantile(d$RAR, 0.01)), as.numeric(quantile(d$RAR, 0.99)), length.out = 200)
  ## build a contrast data.frame: covariates at their modal/median value
  base_row <- d[1, , drop = FALSE]
  for (v in M3_COVARS) {
    base_row[[v]] <- if (is.numeric(d[[v]])) median(d[[v]], na.rm = TRUE) else
      factor(names(sort(table(d[[v]]), decreasing = TRUE))[1], levels = levels(d[[v]]))
  }
  nd <- base_row[rep(1, length(grid)), , drop = FALSE]
  nd$RAR <- grid
  nd_ref <- base_row; nd_ref$RAR <- ref
  lp  <- predict(fit, newdata = nd)
  lp0 <- predict(fit, newdata = nd_ref)
  se  <- predict(fit, newdata = nd, se.fit = TRUE)$se.fit
  se0 <- predict(fit, newdata = nd_ref, se.fit = TRUE)$se.fit
  ## delta-method SE for the difference (conservative: sqrt of sum of variances)
  sed <- sqrt(se^2 + se0^2)
  curve <- data.frame(cohort = tag, RAR = grid, OR = exp(lp - lp0),
                      lo = exp((lp - lp0) - 1.96 * sed), hi = exp((lp - lp0) + 1.96 * sed))
  list(stats = data.frame(cohort = tag, knots = knots, ref = ref,
                          p_overall = p_overall, p_nonlinear = p_nonlin,
                          n = nrow(d), events = sum(d$inhosp28)),
       curve = curve, fit = fit)
}

r_m <- rcs_analysis(ma, "MIMIC-IV")
r_e <- rcs_analysis(ea, "eICU")
print(rbind(r_m$stats, r_e$stats))

