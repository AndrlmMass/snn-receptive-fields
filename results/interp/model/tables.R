# GLMM summary tables for the article:
# one row per fixed effect (Est. / z / p / stars), random-effect variances and the
# dispersion in a footer block, significance legend in a caption*.
#
#   phase 1  cbind(k, n-k) ~ cond * dataset + (1|seed)      [linear probe]
#   phase 2  cbind(k, n-k) ~ cond * dataset + (1|seed)      [learned readout]
#
# Phase 2 mirrors contrasts.R exactly, and the seed intercept is dropped when the fit is
# singular. Both phases share ONE dispersion phi across datasets (decision 2026-11-05, for
# consistency between the experiments; the comparison with phi per dataset is in
# dataset_fixed_vs_random.R and the appendix). Set PHI_PER_DATASET <- TRUE to let Phase 2
# estimate phi per dataset again (used when it fits better by AIC and converges).
# Writing the tables from the fitted objects means the LaTeX can never drift from the fit.
#
# Usage (from the repo root):
#   Rscript results/interp/model/tables.R

suppressPackageStartupMessages(library(glmmTMB))
CTRL <- glmmTMBControl(optCtrl = list(iter.max = 5000, eval.max = 5000))
PHI_PER_DATASET <- FALSE
OUT  <- "results/tables"
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)

d <- read.csv("results/interp/model/model_data.csv", stringsAsFactors = TRUE)
d$seed <- factor(d$seed)
ok <- function(m) !is.null(m) && is.finite(AIC(m)) && m$sdr$pdHess

# ---------- formatting helpers ----------------------------------------------
num <- function(x, dig = 3) {               # .024 / -.024, no leading zero
  s <- formatC(abs(x), format = "f", digits = dig)
  s <- sub("^0\\.", ".", s)
  paste0(ifelse(x < 0, "$-$", ""), s)
}
zed <- function(x) {
  s <- formatC(abs(x), format = "f", digits = 2)
  paste0(ifelse(x < 0, "$-$", ""), s)
}
pval <- function(p) ifelse(p < .001, "$<.001$",
                    paste0("$", sub("^0\\.", ".", formatC(p, format = "f", digits = 3)), "$"))
stars <- function(p) ifelse(p < .001, "***", ifelse(p < .01, "**", ifelse(p < .05, "*", "")))

# Readable names for the reference-coded terms glmmTMB reports.
pretty_term <- function(tm) {
  tm <- gsub("^\\(Intercept\\)$", "intercept", tm)
  # Base/+/- names as in the Methods: signed labels add or remove a component,
  # unsigned ones replace it.
  tm <- gsub("condbase_ori",  "Baseline",           tm)
  tm <- gsub("condbase_rnd",  "Random",         tm)
  tm <- gsub("condfrozen",    "Frozen",         tm)
  tm <- gsub("condtriplet",   "Triplet",        tm)
  tm <- gsub("condvogels",    "$+$iSTDP",       tm)
  tm <- gsub("condee_off",    "$-$Recurrence",  tm)
  tm <- gsub("condie_off",    "$-$Inhibition",  tm)
  tm <- gsub("condrandom",    "Random",         tm)   # phase 2
  tm <- gsub("condoriented",  "RF",             tm)   # phase 2 reference
  tm <- gsub("priororiented", "oriented RF",    tm)
  tm <- gsub("datasetfmnist", "FMNIST",         tm)
  tm <- gsub("datasetkmnist", "KMNIST",         tm)
  tm <- gsub("datasetnotmnist", "notMNIST",     tm)
  tm <- gsub("datasetmnist",  "MNIST",          tm)
  gsub(":", "$\\\\times$", tm)
}

# A phi in the tens of thousands means the beta-binomial has collapsed to a binomial;
# print it in scientific form and say so rather than showing six digits of noise.
fmt_phi <- function(x) if (x >= 1e4)
  sprintf("$\\hat{\\phi}=%s\\times 10^{%d}$", formatC(x / 10^floor(log10(x)),
          format = "f", digits = 1), floor(log10(x))) else
  sprintf("$\\hat{\\phi}=%s$", formatC(x, format = "f", digits = if (x >= 100) 0 else 1))

# p is the unadjusted Wald p of each coefficient (decision 2026-11-11: no multiple-testing
# correction on a single model's coefficient table, as in papers I and II). Set HOLM <- TRUE
# to restore Holm over every fixed effect except the intercept. p_raw is always unadjusted.
HOLM <- FALSE
coefs <- function(m) {
  s <- summary(m)$coefficients$cond
  o <- data.frame(term = rownames(s), est = s[, 1], z = s[, 3], p_raw = s[, 4],
                  stringsAsFactors = FALSE)
  o$p <- o$p_raw
  if (HOLM) {
    fam <- o$term != "(Intercept)"
    o$p[fam] <- p.adjust(o$p_raw[fam], "holm")
  }
  o
}
# NA when the seed intercept was dropped or estimated at zero (singular): either way the
# data cannot identify it, and the table says so rather than printing .0000.
seed_var <- function(m) {
  v <- VarCorr(m)$cond$seed
  if (is.null(v) || as.numeric(v) < 1e-6) NA else as.numeric(v)
}
phi <- function(m) {
  if (length(fixef(m)$disp) > 1) NA else exp(unname(fixef(m)$disp[1]))
}

# ---------- phase 1: one model ----------------------------------------------
p1 <- droplevels(subset(d, phase == 1 & response == "probe"))
# Referenced to the base configuration, so every configuration coefficient is one change
# from it -- the same reading as the Base/+/- labels in the phase-1 figure.
p1$cond <- relevel(p1$cond, ref = "base_ori")
p1$dataset <- relevel(p1$dataset, ref = "mnist")
m1 <- glmmTMB(cbind(k, n - k) ~ cond * dataset + (1 | seed),
              family = betabinomial(), data = p1, control = CTRL)
if (!ok(m1)) m1 <- glmmTMB(cbind(k, n - k) ~ cond * dataset,
                           family = betabinomial(), data = p1, control = CTRL)

C1 <- coefs(m1)

# Long form, one row per fixed effect, in glmmTMB's coefficient order so that row k is
# beta_k and the Results text can cite it. p and the stars follow coefs() (unadjusted unless HOLM).
row1 <- function(i) sprintf("    $\\hat{\\beta}_{%d}$ (%s) & %s & %s & %s & %s\\\\",
  i - 1, pretty_term(C1$term[i]), num(C1$est[i]), zed(C1$z[i]), pval(C1$p[i]), stars(C1$p[i]))
grp <- function(re) which(grepl(re, C1$term))
icf <- grp("^cond[^:]*$"); ids <- grp("^dataset"); iix <- grp(":")

L <- c(
  "\\footnotesize{",
  "\\begin{longtable}{lrrrl}",
  "    \\caption{Experiment 1 beta-binomial GLMM of linear classifier accuracy: fixed-effect estimates",
  "    on the logit scale. The reference cell is \\textit{Baseline} (oriented receptive fields",
  "    under trace-STDP, with recurrent excitation and fixed lateral inhibition) on MNIST,",
  "    so each \\textit{configuration} row is the effect on MNIST of changing that one",
  "    component and each interaction row is how that effect changes on the named",
  "    dataset.\\label{tab:glmm_phase1}}\\\\",
  "    \\toprule",
  "    \\textbf{Fixed effect} & Est. & \\textit{z} & \\textit{p} & \\\\",
  "    \\midrule",
  "    \\endfirsthead",
  "    \\toprule",
  "    Fixed effect & Est. & \\textit{z} & \\textit{p} & \\\\",
  "    \\midrule",
  "    \\endhead",
  sprintf("    $\\hat{\\beta}_0$ (intercept) & %s & %s & %s & %s\\\\",
          num(C1$est[1]), zed(C1$z[1]), pval(C1$p[1]), stars(C1$p[1])),
  "    \\multicolumn{5}{l}{\\textit{Configuration (vs.\\ Baseline)}}\\\\",
  sapply(icf, row1),
  "    \\multicolumn{5}{l}{\\textit{Dataset (vs.\\ MNIST)}}\\\\",
  sapply(ids, row1),
  "    \\multicolumn{5}{l}{\\textit{Configuration $\\times$ dataset}}\\\\",
  sapply(iix, row1),
  "    \\midrule",
  "    \\multicolumn{5}{l}{\\textbf{Random effect variance}}\\\\",
  sprintf("    Seed & \\multicolumn{2}{r}{%s} & &\\\\",
          if (is.na(seed_var(m1))) "---" else num(seed_var(m1), 4)),
  "    \\multicolumn{5}{l}{\\textbf{Dispersion}}\\\\",
  sprintf("    Model & \\multicolumn{2}{r}{%s} & &\\\\", fmt_phi(phi(m1))),
  "    \\bottomrule",
  sprintf(paste0("    \\caption*{Wald $p$-values. ",
                 "Significance: * $p<.05$, ** $p<.01$, *** $p<.001$.%s%s}"),
          if (is.na(seed_var(m1))) " The seed intercept was singular and was dropped." else "",
          if (phi(m1) >= 1e4) " The estimated dispersion is large, so the fit is effectively binomial." else ""),
  "\\end{longtable}",
  "}")
writeLines(unlist(L), file.path(OUT, "tab_glmm_phase1.tex"))

# ---------- phase 2: learned readout --------------------------------------------
# The article reports only the network's own decoder here; the linear classifier's model is
# still fitted in contrasts.R and fit_model.R.
fit2 <- function(resp) {
  p2 <- droplevels(subset(d, phase == 2 & response == resp))
  p2$cond <- factor(p2$cond, levels = c("oriented", "random", "frozen"))   # RF first
  p2$dataset <- relevel(p2$dataset, ref = "mnist")
  m0 <- glmmTMB(cbind(k, n - k) ~ cond * dataset + (1 | seed),
                family = betabinomial(), data = p2, control = CTRL)
  m1 <- if (PHI_PER_DATASET) tryCatch(glmmTMB(cbind(k, n - k) ~ cond * dataset + (1 | seed),
                         family = betabinomial(), dispformula = ~ dataset,
                         data = p2, control = CTRL), error = function(e) NULL) else NULL
  use_var <- PHI_PER_DATASET && ok(m1) && (!ok(m0) || AIC(m1) < AIC(m0))
  m <- if (use_var) m1 else m0
  re <- TRUE
  if (!ok(m)) {
    m <- glmmTMB(cbind(k, n - k) ~ cond * dataset,
                 family = betabinomial(), data = p2, control = CTRL)
    use_var <- FALSE; re <- FALSE
  }
  list(m = m, var_disp = use_var, re = re, n = nrow(p2))
}
FL <- fit2("learned")
CL <- coefs(FL$m)

row2 <- function(i, lab) sprintf("    %s & %s & %s & %s & %s\\\\",
  lab, num(CL$est[i]), zed(CL$z[i]), pval(CL$p[i]), stars(CL$p[i]))

ii  <- grepl(":", CL$term)
ids <- !ii & grepl("^dataset", CL$term)
ipr <- !ii & grepl("^cond", CL$term)
singular <- !FL$re || is.na(seed_var(FL$m))

# Dispersion per dataset when it was modelled that way; otherwise the single fitted phi.
phi_by <- function(m, lv) {
  b <- fixef(m)$disp
  sapply(lv, function(ds) exp(if (ds == lv[1]) b[[1]] else b[[1]] + b[[paste0("dataset", ds)]]))
}
phi_num <- function(x) if (x >= 1e4)          # the value alone; the row label names it
  sprintf("$%s\\times 10^{%d}$", formatC(x / 10^floor(log10(x)), format = "f", digits = 1),
          floor(log10(x))) else formatC(x, format = "f", digits = 0)
LV2 <- c("mnist", setdiff(levels(droplevels(subset(d, phase == 2)$dataset)), "mnist"))
disp_rows <- if (FL$var_disp)                 # values under Est.
  sprintf("    $\\hat{\\phi}_{\\text{%s}}$ & %s & & &\\\\",
          sapply(LV2, function(x) pretty_term(paste0("dataset", x))),
          sapply(unname(phi_by(FL$m, LV2)), phi_num)) else
  sprintf("    Model & %s & & &\\\\", phi_num(phi(FL$m)))

# Two longtables, back to back, with identical fixed column widths so they line up as one
# table. A longtable can only repeat one header, so the fixed effects and the random-effect
# block each get their own: whichever one continues onto a new page is headed by the column
# names that describe it. LTpost/LTpre are zeroed between them (local to the group).
COLS2 <- paste0(">{\\raggedright\\arraybackslash}p{4.3cm}",
                paste(rep(">{\\raggedleft\\arraybackslash}p{1.2cm}", 3), collapse = ""),
                ">{\\raggedright\\arraybackslash}p{0.6cm}")
L2 <- c(
  # \footnotesize is a switch, not a command with an argument; the group scopes it.
  "\\begingroup\\footnotesize",
  "\\setlength{\\LTpost}{0pt}",
  sprintf("\\begin{longtable}{%s}", COLS2),
  "    \\caption{Experiment 2 beta-binomial GLMM of learned-readout accuracy: fixed-effect",
  "    estimates on the logit scale. The reference cell is \\textit{RF} (receptive",
  "    fields trained with R-Hebb) on MNIST, so \\textit{Random} and \\textit{Frozen} are the effects on",
  "    MNIST of replacing the receptive fields with random connectivity and of disabling",
  "    R-Hebb, and each interaction row is how that effect changes on the named",
  "    dataset.\\label{tab:glmm_phase2}}\\\\",
  "    \\toprule",
  "    \\textbf{Fixed effect} & Est. & \\textit{z} & \\textit{p} & \\\\",
  "    \\midrule",
  "    \\endfirsthead",
  "    \\toprule",
  "    Fixed effect & Est. & \\textit{z} & \\textit{p} & \\\\",
  "    \\midrule",
  "    \\endhead",
  row2(1, "$\\hat{\\beta}_0$ (intercept)"),
  "    \\multicolumn{5}{l}{\\textit{Configuration (vs.\\ \\textit{RF})}}\\\\",
  sapply(which(ipr), function(i)
    row2(i, sprintf("$\\hat{\\beta}_{%d}$ (%s)", i - 1, pretty_term(CL$term[i])))),
  "    \\multicolumn{5}{l}{\\textit{Dataset (vs.\\ MNIST)}}\\\\",
  sapply(which(ids), function(i)
    row2(i, sprintf("$\\hat{\\beta}_{%d}$ (%s)", i - 1, pretty_term(CL$term[i])))),
  "    \\multicolumn{5}{l}{\\textit{Configuration $\\times$ dataset}}\\\\",
  sapply(which(ii), function(i)
    row2(i, sprintf("$\\hat{\\beta}_{%d}$ (%s)", i - 1, pretty_term(CL$term[i])))),
  "\\end{longtable}",
  "\\setlength{\\LTpre}{0pt}\\setlength{\\LTpost}{\\bigskipamount}",
  sprintf("\\begin{longtable}{%s}", COLS2),
  "    \\midrule",
  "    \\textbf{Parameter} & Est. & & & \\\\",
  "    \\midrule",
  "    \\endfirsthead",
  "    \\toprule",
  "    Parameter & Est. & & & \\\\",
  "    \\midrule",
  "    \\endhead",
  "    \\multicolumn{5}{l}{\\textit{Random effect variance}}\\\\",
  sprintf("    Seed & %s & & &\\\\", if (singular) "---" else num(seed_var(FL$m), 4)),
  "    \\multicolumn{5}{l}{\\textit{Dispersion}}\\\\",
  disp_rows,
  "    \\bottomrule",
  sprintf(paste0("    \\caption*{Wald $p$-values. ",
                 "Significance: * $p<.05$, ** $p<.01$, *** $p<.001$.%s%s}\\\\"),
          if (FL$var_disp) " The dispersion is estimated separately for each dataset." else "",
          if (singular) " The seed intercept was singular and was dropped." else ""),
  "\\end{longtable}",
  "\\endgroup")
writeLines(unlist(L2), file.path(OUT, "tab_glmm_phase2.tex"))

cat("wrote", file.path(OUT, "tab_glmm_phase1.tex"), "and tab_glmm_phase2.tex\n")
