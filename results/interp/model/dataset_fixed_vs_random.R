# Dataset as a FIXED vs a RANDOM effect, for both experiments' GLMMs (2026-11-05).
#
# Fixed (the article):   cbind(k, n-k) ~ cond * dataset + (1|seed)
# Random A:                cbind(k, n-k) ~ cond + (1|dataset) + (1|seed) + (1|dataset:seed)
# Random B (+ cond x ds): Random A + (1|cond:dataset)
#   B is the random-effect analogue of the article's interaction: each condition's effect is
#   allowed to differ by dataset, as a draw around the mean rather than a free parameter.
#
# Each mean structure is fitted with three response families, so the dispersion choice is
# tested alongside the dataset term: beta-binomial with one phi shared by all datasets,
# beta-binomial with one phi per dataset (dispformula ~ dataset), and plain binomial (no phi,
# i.e. phi -> infinity). The article uses shared phi in Experiment 1 and phi per dataset in
# Experiment 2. Information criteria use the number of rows as n for BIC.
# Misfit = largest |observed - fitted| cell mean (pp), fitted with re.form = NULL, i.e. the
# dataset and seed intercepts included (population-level predictions would overstate it).
#
# Usage (from the repo root):
#   Rscript results/interp/model/dataset_fixed_vs_random.R
suppressPackageStartupMessages(library(glmmTMB))
CTRL <- glmmTMBControl(optCtrl = list(iter.max = 5000, eval.max = 5000))
d <- read.csv("results/interp/model/model_data.csv", stringsAsFactors = TRUE)
d$seed <- factor(d$seed)

# As in the article's scripts: when the Hessian is not positive definite because a seed
# variance is ~0 (singular), drop the seed terms the data cannot identify and refit.
# Tries (1) as given, (2) without (1|dataset:seed), (3) without both seed terms.
# Fitted dispersion per row (phi; one value, or one per dataset when phi ~ dataset).
phis <- function(m) unique(round(predict(m, type = "disp"), 6))

fit <- function(f, dat, disp, fam = "betabinomial") {
  # Also reject boundary fits where phi runs off to infinity (beta-binomial -> binomial):
  # their Hessian is unreliable, and the article's scripts drop the seed term instead.
  # A binomial fit has no phi, so only convergence is checked.
  ok <- function(m) !is.null(m) && isTRUE(m$sdr$pdHess) && is.finite(AIC(m)) &&
    (fam == "binomial" || (all(is.finite(phis(m))) && all(phis(m) < 1e7)))
  # Two optimizers (nlminb, BFGS); keep the converged fit with the higher likelihood, since
  # these likelihoods have local optima and one optimizer alone can stop short.
  # The likelihood does not depend on which dataset is the reference level, but the
  # optimizer's starting point does (Exp. 2 random A stalls at -414.0 with MNIST as reference
  # and reaches -405.6 otherwise), so every reference level is tried as well. The MNIST-
  # reference fit is listed first and wins ties, so reported coefficients stay MNIST-based.
  refs <- c("mnist", setdiff(levels(dat$dataset), "mnist"))
  try1 <- function(f) {
    ctrls <- list(CTRL, glmmTMBControl(optimizer = optim, optArgs = list(method = "BFGS"),
                                       optCtrl = list(maxit = 5000)))
    grid <- expand.grid(ci = seq_along(ctrls), ref = refs, stringsAsFactors = FALSE)
    ms <- lapply(seq_len(nrow(grid)), function(i) {
      q <- dat; q$dataset <- relevel(q$dataset, ref = grid$ref[i])
      tryCatch(suppressWarnings(
        if (fam == "binomial") glmmTMB(f, family = binomial(), data = q,
                                       control = ctrls[[grid$ci[i]]])
        else glmmTMB(f, family = betabinomial(), dispformula = disp, data = q,
                     control = ctrls[[grid$ci[i]]])), error = function(e) NULL)
    })
    ms <- Filter(ok, ms)
    if (!length(ms)) return(NULL)
    ll <- sapply(ms, function(m) as.numeric(logLik(m)))
    ms[[which(ll >= max(ll) - 0.01)[1]]]     # first within 0.01 of the best: MNIST ref wins ties
  }
  tf <- attr(terms(f), "term.labels")
  cands <- list(f)
  if (any(grepl("dataset:seed", tf))) cands <- c(cands, list(update(f, . ~ . - (1|dataset:seed))))
  if (any(grepl("\\| seed", tf)))
    cands <- c(cands, list(update(f, . ~ . - (1|dataset:seed) - (1|seed))))
  for (g in cands) {
    m <- try1(g)
    if (ok(m)) { attr(m, "used") <- deparse(formula(m)); return(m) }
  }
  NULL
}

summ <- function(m, dat, label, fam) {
  if (is.null(m)) return(data.frame(model = label, family = fam, df = NA, logLik = NA,
                                    AIC = NA, BIC = NA, pdHess = NA, misfit_pp = NA,
                                    max_phi = NA, seed_sd = NA,
                                    formula = "did not converge"))
  mu <- predict(m, type = "response", re.form = NULL)
  dat$fit <- mu; dat$obs <- dat$k / dat$n
  cell <- aggregate(cbind(obs, fit) ~ cond + dataset, data = dat, FUN = mean)
  ll <- logLik(m)
  vs <- VarCorr(m)$cond$seed
  data.frame(model = label, family = fam, df = attr(ll, "df"),
             logLik = round(as.numeric(ll), 1), AIC = round(AIC(m), 1),
             BIC = round(BIC(m), 1), pdHess = m$sdr$pdHess,
             misfit_pp = round(100 * max(abs(cell$obs - cell$fit)), 2),
             max_phi = if (fam == "binomial") NA else signif(max(phis(m)), 3),
             # "dropped": the term was removed because it was singular (see fit()).
             seed_sd = if (is.null(vs)) "dropped" else format(signif(sqrt(as.numeric(vs)), 2)),
             formula = gsub("cbind\\(k, n - k\\) ~ ", "", paste(attr(m, "used"), collapse = " ")))
}

run <- function(dat, ref, disp, label) {
  dat$cond <- relevel(dat$cond, ref = ref)
  dat$dataset <- relevel(dat$dataset, ref = "mnist")
  forms <- list(
    "fixed: cond * dataset"          = cbind(k, n - k) ~ cond * dataset + (1|seed),
    "random A: cond + (1|dataset)"   = cbind(k, n - k) ~ cond + (1|dataset) + (1|seed) +
                                         (1|dataset:seed),
    "random B: A + (1|cond:dataset)" = cbind(k, n - k) ~ cond + (1|dataset) +
                                         (1|cond:dataset) + (1|seed) + (1|dataset:seed))
  # Response families: beta-binomial with one shared phi, beta-binomial with one phi per
  # dataset, and plain binomial (no phi).
  fams <- list("betabin, shared phi"      = list(fam = "betabinomial", disp = ~ 1),
               "betabin, phi per dataset" = list(fam = "betabinomial", disp = ~ dataset),
               "binomial"                 = list(fam = "binomial",     disp = ~ 1))
  out <- list(); mods <- list()
  for (fl in names(fams)) for (lab in names(forms)) {
    m <- fit(forms[[lab]], dat, fams[[fl]]$disp, fams[[fl]]$fam)
    mods[[paste(fl, "|", lab)]] <- m
    out[[paste(fl, lab)]] <- summ(m, dat, lab, fams[[fl]]$fam)
    out[[paste(fl, lab)]]$family <- fl
  }
  out <- do.call(rbind, out)
  out$dBIC <- out$BIC - min(out$BIC, na.rm = TRUE)
  out$dAIC <- out$AIC - min(out$AIC, na.rm = TRUE)
  cat("\n", strrep("=", 92), "\n", label, "   (n = ", nrow(dat), " runs)\n",
      strrep("=", 92), "\n", sep = "")
  print(out[, c("family", "model", "df", "logLik", "BIC", "dBIC", "AIC", "misfit_pp",
                "max_phi", "seed_sd")], row.names = FALSE)
  cat("  formulas used:\n"); for (i in seq_len(nrow(out)))
    cat(sprintf("    %-25s %-32s %s\n", out$family[i], out$model[i],
                gsub("\\s+", " ", out$formula[i])))
  # The condition effects each model reports (logit scale, vs the reference), and the
  # random-effect SDs of the random-dataset models.
  cat("\n  condition fixed effects (logit, z) and random SDs:\n")
  for (nm in names(mods)) {
    m <- mods[[nm]]; if (is.null(m)) next
    cf <- summary(m)$coefficients$cond; cf <- cf[grepl("^cond", rownames(cf)) &
                                                   !grepl(":", rownames(cf)), , drop = FALSE]
    cat(sprintf("    %-45s %s\n", nm, paste(sprintf("%s %+.3f (z %.1f)", sub("^cond", "",
        rownames(cf)), cf[, 1], cf[, 3]), collapse = "  ")))
    vc <- VarCorr(m)$cond
    if (length(vc)) cat(sprintf("    %-45s SDs: %s\n", "", paste(sprintf("%s %.3g", names(vc),
        sapply(vc, function(v) sqrt(as.numeric(v)))), collapse = "  ")))
  }
  out$experiment <- label
  out
}

p1 <- droplevels(subset(d, phase == 1 & response == "probe"))
p2 <- droplevels(subset(d, phase == 2 & response == "learned"))
res <- rbind(run(p1, "base_ori", NULL, "EXPERIMENT 1  linear probe"),
             run(p2, "oriented", NULL, "EXPERIMENT 2  learned readout"))
write.csv(res, "results/interp/model/dataset_fixed_vs_random.csv", row.names = FALSE)
cat("\nwrote results/interp/model/dataset_fixed_vs_random.csv\n")
