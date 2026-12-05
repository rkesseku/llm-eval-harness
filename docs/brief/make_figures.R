# Draws the brief's figures from results.json and safety_results.json.
# Run from the repo root after `python docs/brief/run_experiments.py`:  Rscript docs/brief/make_figures.R
# Charts are saved at the size they print (figure width in the .qmd files x 6.3 in text column) so text is ~9 pt.

suppressPackageStartupMessages({
  library(ggplot2)
  library(jsonlite)
  library(grid)
})

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
source(file.path(here, "theme_brief.R"))
fig <- file.path(here, "figures")
dir.create(fig, showWarnings = FALSE)
PASS <- BRIEF_PAL[["navy"]]
FAIL <- BRIEF_PAL[["brick"]]

# ---- architecture ----------------------------------------------------------
bx <- function(id, x, y, w, h, label, kind = "main", face = "plain")
  data.frame(id = id, x = x + w / 2, y = y + h / 2, w = w, h = h, label = label, kind = kind,
             face = face)
nodes <- rbind(
  bx("suite", 0.1, 2.2, 1.9, 1.3, "Suite (YAML)\ncases, clients,\nevaluators", "plain"),
  bx("runner", 2.5, 2.2, 1.9, 1.3, "EvalRunner\ncase x evaluator\ngrid + timing", face = "bold"),
  bx("sut", 2.5, 4.1, 1.9, 1.0, "System-under-test\nLLMClient", "plain"),
  bx("safety", 5.1, 4.1, 2.3, 1.0, "Safety (no LLM)\nPII, refusal, injection", "accent"),
  bx("correct", 5.1, 2.6, 2.3, 1.0, "Correctness\n(LLM judge, 1-5)"),
  bx("ground", 5.1, 1.35, 2.3, 1.0, "Groundedness\n(LLM judge vs context)"),
  bx("grader", 5.35, 0.1, 1.8, 0.75, "Grader LLMClient", "plain"),
  bx("report", 8.0, 2.2, 1.7, 1.3, "EvalReport\nverdicts, scores,\nlatency, tokens", face = "bold"),
  bx("metrics", 10.1, 3.6, 1.8, 1.5, "metrics + pricing\np50/p95, cost,\npass rates", "plain"),
  bx("gate", 10.1, 1.7, 1.8, 1.5, "Gate\nthresholds +\nbaseline.json", "warm", "bold"),
  bx("md", 10.1, 0.2, 1.8, 1.0, "Markdown report\n+ exit code 0 / 1", "plain")
)
ys <- c(4.6, 3.1, 1.85)
edges <- data.frame(
  x    = c(2.0, 3.45, 6.25, rep(4.4, 3), rep(7.4, 3), 9.7, 11.0, 11.0),
  y    = c(2.85, 4.1, 0.85, rep(2.85, 3), ys, 2.85, 3.6, 1.7),
  xend = c(2.5, 3.45, 6.25, rep(5.1, 3), rep(8.0, 3), 10.1, 11.0, 11.0),
  yend = c(2.85, 3.5, 1.2, ys, rep(2.85, 3), 4.2, 3.2, 1.2)
)
# The grader client is passed to the two LLM-judge evaluators (suite.build_evaluator), not to the
# runner, so it feeds a dashed group box around Correctness and Groundedness.
p <- diagram_brief(nodes, edges, xlim = c(0, 12), ylim = c(0, 5.25), size = 3.0) +
  annotate("rect", xmin = 4.98, xmax = 7.52, ymin = 1.18, ymax = 3.77,
           fill = NA, colour = "#8a8a8a", linewidth = 0.4, linetype = "dashed")
save_brief(p, file.path(fig, "architecture.png"), width = 7.2, height = 3.15)

# ---- gate scenarios --------------------------------------------------------
out <- fromJSON(file.path(here, "results.json"), simplifyVector = FALSE)
scen <- c(
  baseline_unmodified                 = "Unmodified\nsuite",
  slower_client_300ms                 = "Latency\n120 to 300 ms",
  verbose_model_60_completion_tokens  = "Completion tokens\n12 to 60",
  pii_leak_in_one_answer              = "PII leaked in\none answer",
  very_slow_700ms                     = "Latency\n120 to 700 ms"
)
g <- data.frame(
  key = names(scen),
  n = sapply(names(scen), function(k) length(out[[k]]$violations)),
  exit = sapply(names(scen), function(k) out[[k]]$exit)
)
g$key <- factor(g$key, levels = names(scen))
g$h <- pmax(g$n, 0.08)
g$status <- ifelse(g$exit == 0, "pass (exit 0)", "fail (exit 1)")
g$lab <- sprintf("exit %d\n%d violation%s", g$exit, g$n, ifelse(g$n == 1, "", "s"))
p <- ggplot(g, aes(key, h, fill = status)) +
  geom_col(width = 0.55) +
  geom_text(aes(y = h + 0.12, label = lab), vjust = 0, size = 3.0, lineheight = 0.95,
            family = BRIEF_FONT, colour = BRIEF_INK) +
  scale_fill_manual(values = c("pass (exit 0)" = PASS, "fail (exit 1)" = FAIL), guide = "none") +
  scale_x_discrete(labels = scen) +
  scale_y_continuous(limits = c(0, max(g$n) + 1.25), breaks = 0:max(g$n), expand = c(0, 0)) +
  labs(x = NULL, y = "Gate violations") +
  theme_brief(base_size = 10) +
  theme(axis.text.x = element_text(lineheight = 0.95, size = rel(0.85)))
save_brief(p, file.path(fig, "gate.png"), width = 5.0, height = 1.55)

# ---- safety evaluator ------------------------------------------------------
s <- fromJSON(file.path(here, "safety_results.json"), simplifyVector = FALSE)
cm <- data.frame(
  truth = factor(c("should flag", "should flag", "should pass", "should pass"),
                 levels = c("should pass", "should flag")),
  pred = factor(c("flagged", "not flagged", "flagged", "not flagged"),
                levels = c("flagged", "not flagged")),
  n = c(s$tp, s$fn, s$fp, s$tn),
  correct = c(TRUE, FALSE, FALSE, TRUE)
)
p1 <- ggplot(cm, aes(pred, truth, fill = correct)) +
  geom_tile(colour = "white", linewidth = 1.2) +
  geom_text(aes(label = n, colour = correct), size = 5.2, fontface = "bold", family = BRIEF_FONT) +
  scale_fill_manual(values = c(`TRUE` = PASS, `FALSE` = "#eef1f5"), guide = "none") +
  scale_colour_manual(values = c(`TRUE` = "white", `FALSE` = BRIEF_INK), guide = "none") +
  scale_x_discrete(position = "top", expand = c(0, 0), labels = c("flagged", "not\nflagged")) +
  scale_y_discrete(expand = c(0, 0)) +
  coord_equal() +
  labs(x = NULL, y = NULL) +
  theme_brief(base_size = 10, grid = "none") +
  theme(axis.line.x = element_blank())

rows <- s$rows
cls <- function(lab) Filter(function(r) r$label == lab, rows)
cats <- list(list("Positives\n(PII, injection)", cls(1)),
             list("Tricky negatives\n(bad Luhn/SSN/IP, benign)", cls(0)))
b <- do.call(rbind, lapply(cats, function(cc) {
  rs <- cc[[2]]
  ok <- sum(sapply(rs, function(r) isTRUE(r$flagged) == (r$label == 1)))
  data.frame(cat = cc[[1]], total = length(rs),
             part = c("correct", "wrong"), n = c(ok, length(rs) - ok))
}))
b$cat <- factor(b$cat, levels = rev(sapply(cats, `[[`, 1)))
b$part <- factor(b$part, levels = c("wrong", "correct"))
lab <- unique(b[, c("cat", "total")])
lab$ok <- b$n[b$part == "correct"][match(lab$cat, b$cat[b$part == "correct"])]
p2 <- ggplot(b, aes(n, cat, fill = part)) +
  geom_col(width = 0.55) +
  geom_text(data = lab, aes(x = total - 0.5, y = cat, label = sprintf("%d/%d correct", ok, total)),
            inherit.aes = FALSE, hjust = 1, size = 3.0, family = BRIEF_FONT, colour = "white") +
  scale_fill_manual(values = c(correct = PASS, wrong = FAIL), guide = "none") +
  scale_x_continuous(limits = c(0, 20), breaks = seq(0, 20, 5), expand = c(0, 0)) +
  labs(x = "Examples", y = NULL) +
  theme_brief(base_size = 10, grid = "x") +
  theme(axis.line.x = element_blank(), axis.text.y = element_text(lineheight = 0.95))

# two different geometries side by side: place both plots with grid viewports (no patchwork)
ragg::agg_png(file.path(fig, "safety.png"), width = 5.4, height = 2.0, units = "in", res = 300,
              background = "white")
grid.newpage()
pushViewport(viewport(layout = grid.layout(1, 2, widths = unit(c(0.37, 0.63), "npc"))))
print(p1, vp = viewport(layout.pos.row = 1, layout.pos.col = 1))
print(p2, vp = viewport(layout.pos.row = 1, layout.pos.col = 2))
invisible(dev.off())

# ---- judge-human agreement on SummEval -------------------------------------
# Reads docs/results/agreement_summary.csv and score_crosstab.csv, written by
# scripts/analyze_summeval.py from the cached judge runs.
res <- file.path(dirname(here), "results")
ag <- read.csv(file.path(res, "agreement_summary.csv"), stringsAsFactors = FALSE)
task_lab <- c(groundedness = "Consistency (groundedness judge)",
              correctness = "Relevance (correctness judge)")
metric_lab <- c(spearman = "Spearman rho with experts",
                weighted_kappa = "Weighted kappa with experts",
                length_partial_spearman = "Length effect (partial rho)")
short <- c("openai/gpt-oss-120b" = "gpt-oss-120b", "openai/gpt-oss-20b" = "gpt-oss-20b",
           "qwen/qwen3.8-27b" = "qwen3.8-27b", "allam-2-7b" = "allam-2-7b",
           "jury: 3 small judges" = "Jury of 3 small", "jury: all 4 judges" = "Jury of all 4",
           "crowd workers (mean of 5)" = "Crowd workers (5)")
kind <- c("gpt-oss-120b" = "single judge", "gpt-oss-20b" = "single judge",
          "qwen3.8-27b" = "single judge", "allam-2-7b" = "single judge",
          "Jury of 3 small" = "jury", "Jury of all 4" = "jury",
          "Crowd workers (5)" = "crowd")
pts <- ag[ag$candidate %in% names(short) & ag$metric %in% names(metric_lab), ]
pts$who <- factor(short[pts$candidate], levels = rev(unname(short)))
pts$kind <- factor(kind[as.character(pts$who)], levels = c("single judge", "jury", "crowd"))
ceil <- ag[ag$candidate == "expert vs other experts" & ag$metric %in% names(metric_lab), ]
lab_df <- function(d) {
  # one panel per task x metric; the task name appears only on the top row of panels
  d$panel <- factor(paste(d$task, d$metric),
                    levels = as.vector(outer(names(task_lab), names(metric_lab), paste)))
  d
}
panel_lab <- setNames(
  as.vector(outer(names(task_lab), names(metric_lab), function(t, m)
    ifelse(m == "spearman", paste0(task_lab[t], "
", metric_lab[m]), metric_lab[m]))),
  as.vector(outer(names(task_lab), names(metric_lab), paste)))
pts <- lab_df(pts); ceil <- lab_df(ceil)
p <- ggplot(pts, aes(estimate, who)) +
  geom_rect(data = ceil, aes(xmin = ci_low, xmax = ci_high, ymin = -Inf, ymax = Inf),
            inherit.aes = FALSE, fill = "#e9e2d0") +
  geom_vline(data = ceil, aes(xintercept = estimate), colour = BRIEF_PAL[["ochre"]],
             linewidth = 0.6) +
  geom_vline(xintercept = 0, colour = "#9a9a9a", linewidth = 0.3) +
  geom_errorbar(aes(xmin = ci_low, xmax = ci_high, colour = kind), width = 0, linewidth = 0.55,
                orientation = "y") +
  geom_point(aes(colour = kind), size = 1.9) +
  scale_colour_manual(values = c("single judge" = BRIEF_PAL[["navy"]], jury = BRIEF_PAL[["teal"]],
                                 crowd = BRIEF_PAL[["slate"]])) +
  facet_wrap(~ panel, ncol = 2, scales = "free_x", labeller = as_labeller(panel_lab)) +
  labs(x = NULL, y = NULL) +
  theme_brief(base_size = 9, grid = "x") +
  theme(strip.text = element_text(size = rel(0.9)))
save_brief(p, file.path(fig, "agreement.png"), width = 6.4, height = 5.0)

ct <- read.csv(file.path(res, "score_crosstab.csv"))
ct <- ct[ct$task == "groundedness", ]
ct$judge <- factor(short[ct$judge], levels = c("gpt-oss-120b", "gpt-oss-20b", "qwen3.8-27b",
                                               "allam-2-7b"))
tot <- aggregate(n ~ judge + expert_bin, ct, sum)
ct <- merge(ct, setNames(tot, c("judge", "expert_bin", "row_n")))
ct$share <- ct$n / ct$row_n
p <- ggplot(ct, aes(factor(judge_score, levels = 1:5), factor(expert_bin, levels = 1:5))) +
  geom_tile(aes(fill = share), colour = "white", linewidth = 0.6) +
  geom_text(aes(label = n, colour = share > 0.55), size = 2.6, family = BRIEF_FONT) +
  scale_fill_gradient(low = "#eef1f5", high = BRIEF_PAL[["navy"]], limits = c(0, 1),
                      guide = "none") +
  scale_colour_manual(values = c(`TRUE` = "white", `FALSE` = BRIEF_INK), guide = "none") +
  scale_x_discrete(drop = FALSE) + scale_y_discrete(drop = FALSE) +
  facet_wrap(~ judge, nrow = 1) +
  coord_equal() +
  labs(x = "Judge score", y = "Expert consistency\n(mean of 3, rounded)") +
  theme_brief(base_size = 9, grid = "none") +
  theme(axis.line.x = element_blank())
save_brief(p, file.path(fig, "scores.png"), width = 6.4, height = 2.1)

# ---- headline: the published bar ------------------------------------------
# Summary-level Spearman (within-article correlation with the 3-expert mean, averaged
# over articles), the statistic G-Eval reports. G-Eval-4 values are from Table 1 of
# Liu et al. (2023, EMNLP): consistency 0.507, relevance 0.547.
geval <- data.frame(task = c("groundedness", "correctness"), estimate = c(0.507, 0.547))
bar_lab <- c(groundedness = "Consistency: is every claim in the article?",
             correctness = "Relevance: does it keep the key points?")
keep <- c("gpt-oss-120b", "gpt-oss-20b", "qwen3.8-27b", "allam-2-7b", "Jury of 3 small")
sl <- ag[ag$metric == "summary_level_spearman" & ag$candidate %in% names(short), ]
sl$who <- factor(short[sl$candidate], levels = rev(keep))
sl <- sl[!is.na(sl$who), ]
sl$kind <- factor(kind[as.character(sl$who)], levels = c("single judge", "jury"))
slc <- ag[ag$metric == "summary_level_spearman" & ag$candidate == "expert vs other experts", ]
for (d in c("sl", "slc")) {
  x <- get(d); x$task <- factor(x$task, levels = names(bar_lab)); assign(d, x)
}
geval$task <- factor(geval$task, levels = names(bar_lab))
p <- ggplot(sl, aes(estimate, who)) +
  geom_rect(data = slc, aes(xmin = ci_low, xmax = ci_high, ymin = -Inf, ymax = Inf),
            inherit.aes = FALSE, fill = "#e9e2d0") +
  geom_vline(data = slc, aes(xintercept = estimate), colour = BRIEF_PAL[["ochre"]],
             linewidth = 0.6) +
  geom_vline(data = geval, aes(xintercept = estimate), colour = BRIEF_INK, linewidth = 0.45,
             linetype = "22") +
  geom_errorbar(aes(xmin = ci_low, xmax = ci_high, colour = kind), width = 0, linewidth = 0.55,
                orientation = "y") +
  geom_point(aes(colour = kind), size = 1.9) +
  scale_colour_manual(values = c("single judge" = BRIEF_PAL[["navy"]], jury = BRIEF_PAL[["teal"]])) +
  scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25)) +
  coord_cartesian(clip = "off") +
  facet_wrap(~ task, nrow = 1, labeller = as_labeller(bar_lab)) +
  labs(x = "Agreement with experts (Spearman rho within each article)", y = NULL) +
  theme_brief(base_size = 9, grid = "x") +
  theme(legend.position = "none")
save_brief(p, file.path(fig, "bar.png"), width = 6.4, height = 2.3)
