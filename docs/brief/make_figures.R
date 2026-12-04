# Draws the brief's figures from results.json and safety_results.json.
# Run from the repo root after `python docs/brief/run_experiments.py`:  Rscript docs/brief/make_figures.R
# Charts are saved at the size they print (figure width in brief.qmd x 6.3 in text column) so text is ~9 pt.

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
