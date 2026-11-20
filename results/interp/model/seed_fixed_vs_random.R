# Seed as a FIXED vs a RANDOM effect, crossed with the dataset-term and response-family
# alternatives of dataset_fixed_vs_random.R (2026-11-19).
#
# Mean structures (as in dataset_fixed_vs_random.R):
#   fixed:    cbind(k, n-k) ~ cond * dataset + SEED
#   random A: cbind(k, n-k) ~ cond + (1|dataset) + SEED + (1|dataset:seed)
#   random B: random A + (1|cond:dataset)
# SEED is either (1|seed) (random intercept, the article) or seed (fixed main effect, 4 df
# with five seeds). The (1|dataset:seed) term of random A/B stays random in both versions,
# so only the seed main effect changes. Each mean structure x seed treatment is fitted with
# beta-binomial (shared phi), beta-binomial (phi per dataset), and binomial.
#
# As in dataset_fixed_vs_random.R, a random seed term that is singular is dropped and the
# model refitted, so "random seed" rows may end up with no seed term at all.
#
# Usage (from the repo root):
#   Rscript results/interp/model/seed_fixed_vs_random.R
suppressPackageStartupMessages(library(glmmTMB))
CTRL <- glmmTMBControl(optCtrl = list(iter.max = 5000, eval.max = 5000))
d <- read.csv("results/interp/model/model_data.csv", stringsAsFactors = TRUE)
d$seed <- factor(d$seed)

phis <- function(m) unique(round(predict(m, type = "disp"), 6))

# Identical to fit() in dataset_fixed_vs_random.R.
fit <- function(f, dat, disp, fam = "betabinomial") {
  ok <- function(m) !is.null(m) && isTRUE(m$sdr$pdHess) && is.finite(AIC(m)) &&
    (fam == "binomial" || (all(is.finite(phis(m))) && all(phis(m) < 1e7)))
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
    ms[[which(ll >= max(ll) - 0.01)[1]]]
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

summ <- function(m, dat, label, seedtype, fam) {
  if (is.null(m)) return(data.frame(model = label, seed = seedtype, family = fam, df = NA,
                                    logLik = NA, AIC = NA, BIC = NA, misfit_pp = NA,
                                    max_phi = NA, seed_term = NA,
                                    formula = "did not converge"))
  mu <- predict(m, type = "response", re.form = NULL)
  dat$fit <- mu; dat$obs <- dat$k / dat$n
  cell <- aggregate(cbind(obs, fit) ~ cond + dataset, data = dat, FUN = mean)
  ll <- logLik(m)
  used <- paste(attr(m, "used"), collapse = " ")
  cf <- summary(m)$coefficients$cond
  sf <- cf[grepl("^seed", rownames(cf)), , drop = FALSE]
  vs <- VarCorr(m)$cond$seed
  seed_term <- if (nrow(sf)) sprintf("fixed: %s", paste(sprintf("%+.3f", sf[, 1]), collapse = " "))
               else if (!is.null(vs)) sprintf("random SD %.2g", sqrt(as.numeric(vs)))
               else "dropped (singular)"
  data.frame(model = label, seed = seedtype, family = fam, df = attr(ll, "df"),
             logLik = round(as.numeric(ll), 1), AIC = round(AIC(m), 1),
             BIC = round(BIC(m), 1),
             misfit_pp = round(100 * max(abs(cell$obs - cell$fit)), 2),
             max_phi = if (fam == "binomial") NA else signif(max(phis(m)), 3),
             seed_term = seed_term,
             formula = gsub("\\s+", " ", gsub("cbind\\(k, n - k\\) ~ ", "", used)))
}

run <- function(dat, ref, label) {
  dat$cond <- relevel(dat$cond, ref = ref)
  dat$dataset <- relevel(dat$dataset, ref = "mnist")
  forms <- list(
    "fixed"    = list(random = cbind(k, n - k) ~ cond * dataset + (1|seed),
                      fixed  = cbind(k, n - k) ~ cond * dataset + seed),
    "random A" = list(random = cbind(k, n - k) ~ cond + (1|dataset) + (1|seed) + (1|dataset:seed),
                      fixed  = cbind(k, n - k) ~ cond + (1|dataset) + seed + (1|dataset:seed)),
    "random B" = list(random = cbind(k, n - k) ~ cond + (1|dataset) + (1|cond:dataset) +
                                 (1|seed) + (1|dataset:seed),
                      fixed  = cbind(k, n - k) ~ cond + (1|dataset) + (1|cond:dataset) +
                                 seed + (1|dataset:seed)))
  fams <- list("betabin, shared phi"      = list(fam = "betabinomial", disp = ~ 1),
               "betabin, phi per dataset" = list(fam = "betabinomial", disp = ~ dataset),
               "binomial"                 = list(fam = "binomial",     disp = ~ 1))
  out <- list(); mods <- list()
  for (fl in names(fams)) for (lab in names(forms)) for (st in c("random", "fixed")) {
    m <- fit(forms[[lab]][[st]], dat, fams[[fl]]$disp, fams[[fl]]$fam)
    key <- paste(fl, "|", lab, "| seed", st)
    mods[[key]] <- m
    out[[key]] <- summ(m, dat, lab, st, fl)
  }
  out <- do.call(rbind, out)
  out$dBIC <- out$BIC - min(out$BIC, na.rm = TRUE)
  out$dAIC <- out$AIC - min(out$AIC, na.rm = TRUE)
  cat("\n", strrep("=", 100), "\n", label, "   (n = ", nrow(dat), " runs)\n",
      strrep("=", 100), "\n", sep = "")
  print(out[, c("family", "model", "seed", "df", "logLik", "BIC", "dBIC", "AIC", "dAIC",
                "misfit_pp", "max_phi")], row.names = FALSE)
  cat("\n  seed term and formula used:\n")
  for (i in seq_len(nrow(out)))
    cat(sprintf("    %-25s %-9s seed %-7s %-40s %s\n", out$family[i], out$model[i],
                out$seed[i], out$seed_term[i], out$formula[i]))
  cat("\n  condition main effects (logit, z):\n")
  for (nm in names(mods)) {
    m <- mods[[nm]]; if (is.null(m)) next
    cf <- summary(m)$coefficients$cond
    cf <- cf[grepl("^cond", rownames(cf)) & !grepl(":", rownames(cf)), , drop = FALSE]
    cat(sprintf("    %-58s %s\n", nm, paste(sprintf("%s %+.3f (z %.1f)", sub("^cond", "",
        rownames(cf)), cf[, 1], cf[, 3]), collapse = "  ")))
  }
  out$experiment <- label
  out
}

p1 <- droplevels(subset(d, phase == 1 & response == "probe"))
p2 <- droplevels(subset(d, phase == 2 & response == "learned"))
res <- rbind(run(p1, "base_ori", "EXPERIMENT 1  linear probe"),
             run(p2, "oriented", "EXPERIMENT 2  learned readout"))
write.csv(res, "results/interp/model/seed_fixed_vs_random.csv", row.names = FALSE)
cat("\nwrote results/interp/model/seed_fixed_vs_random.csv\n")
