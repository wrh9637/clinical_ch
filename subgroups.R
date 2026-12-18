## =====================================================================
## 05c_subgroups.R — pre-specified subgroup analyses (exploratory)
##   Strata are analysed in BOTH cohorts with the same Model-3 adjustment;
##   interaction P values are from a single model with the exposure x
##   subgroup product term. Nine subgroups per cohort = 18 interaction
##   tests, so all of these are reported as exploratory and no subgroup is
##   presented as a confirmatory finding.
## =====================================================================
local({ a <- commandArgs(trailingOnly = FALSE); f <- sub("^--file=", "", a[grepl("^--file=", a)]); SCRIPT_DIR <<- if (length(f)) dirname(normalizePath(f[1])) else getwd() })
source(file.path(SCRIPT_DIR, "00_common.R"))

m <- read_mimic(); e <- read_eicu()
ma <- m[m$has_rar == 1, ]; rownames(ma) <- NULL
ea <- e[e$has_rar == 1, ]; rownames(ea) <- NULL
ma <- prep(ma, "sofa"); ea <- prep(ea, "sofa")
ma$age65 <- as.integer(ma$age >= 65); ea$age65 <- as.integer(ea$age >= 65)

sub_analysis <- function(d, tag, cluster = NULL) {
  out <- list()
  for (s in sg_defs) {
    dd <- d[d[[s[[2]]]] == s[[3]], ]
    f <- as.formula(paste("inhosp28 ~ rar_z +", paste(M3_COVARS, collapse = " + ")))
    fit <- try(glm(f, data = dd, family = binomial()), silent = TRUE)
    if (inherits(fit, "try-error")) next
    t <- tidy_glm(fit, "rar_z", cluster = if (is.null(cluster)) NULL else cluster)
    out[[length(out) + 1]] <- data.frame(cohort = tag, subgroup = s[[1]],
                                          var = s[[2]], level = s[[3]],
                                          n = nrow(fit$model), events = sum(fit$y),
                                          OR = t$OR, lo = t$lo, hi = t$hi, p = t$p)
  }
  ## interaction P values (one test per stratifying variable)
  vars <- unique(sapply(sg_defs, function(x) x[[2]]))
  ints <- lapply(vars, function(v) {
    f <- as.formula(paste("inhosp28 ~ rar_z *", v, "+", paste(M3_COVARS, collapse = " + ")))
    fit <- glm(f, data = d, family = binomial())
    ct <- summary(fit)$coefficients
    rn <- grep(paste0("rar_z:", v), rownames(ct), value = TRUE)[1]
    data.frame(cohort = tag, var = v, p_interaction = if (is.na(rn)) NA else ct[rn, 4])
  })
  list(strata = do.call(rbind, out), interaction = do.call(rbind, ints))
}

s_m <- sub_analysis(ma, "MIMIC-IV")
s_e <- sub_analysis(ea, "eICU", cluster = ea$hospitalid)


