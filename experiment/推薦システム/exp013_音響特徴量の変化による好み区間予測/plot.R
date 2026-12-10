library(ggplot2)

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1)
out <- "experiment/推薦システム/exp013_音響特徴量の変化による好み区間予測"
pictures <- file.path(out, "pictures")
dir.create(pictures, recursive = TRUE, showWarnings = FALSE)
importance <- read.csv(args[1])
importance <- head(importance[order(-importance$mean_abs_coefficient), ], 15)
scores <- read.csv(file.path(out, "statistics.csv"), stringsAsFactors = FALSE)
scores <- subset(scores, metric == "log_loss" &
                   model_or_comparison %in% c("time_only", "time_plus_change",
                                              "time_plus_level", "time_plus_level_and_change"))
model_names <- c(time_only = "Time", time_plus_change = "Time + change",
                 time_plus_level = "Time + level", time_plus_level_and_change = "Time + level + change")
scores$model <- factor(model_names[scores$model_or_comparison], levels = unname(model_names))
scheme_names <- c(leave_stimulus_out = "Hold out one stimulus",
                  leave_source_out = "Hold out a source-track group")
scores$scheme <- factor(scheme_names[scores$scheme], levels = unname(scheme_names))
folds <- subset(scores, fold != "all")
folds$fold_label <- ifelse(folds$scheme == unname(scheme_names[2]), folds$holdout, folds$fold)
summaries <- subset(scores, fold == "all")
summaries$summary <- sprintf("%s  %.3f (SD %.3f)", summaries$model, summaries$estimate,
                             summaries$fold_sd)
labels <- aggregate(summary ~ scheme, summaries, paste, collapse = "\n")
stimulus_labels <- sort(as.integer(folds$fold[folds$scheme == unname(scheme_names[1])]))
source_labels <- sort(unique(folds$holdout[folds$scheme == unname(scheme_names[2])]))
labels$column <- ifelse(labels$scheme == unname(scheme_names[1]),
                        as.character(max(stimulus_labels)), tail(source_labels, 1))

theme <- theme_minimal(base_size = 12)
importance_plot <- ggplot(importance, aes(mean_abs_coefficient,
                                          reorder(feature, mean_abs_coefficient))) +
  geom_col(fill = "#21658B") +
  labs(title = "Acoustic change features with the largest coefficients",
       subtitle = "Time + change model across source-track folds | Top 15",
       x = "Mean absolute coefficient per training SD", y = NULL) +
  theme + theme(panel.grid.major.y = element_blank())
ggsave(file.path(pictures, "feature_importance.png"), importance_plot,
       width = 8, height = 6, dpi = 160, bg = "white")

# Fold numbers follow sorted filenames. Text reports pooled means and fold SDs.
folds$fold_label <- factor(folds$fold_label,
                           levels = c(as.character(unique(stimulus_labels)), source_labels))
labels$column <- factor(labels$column, levels = levels(folds$fold_label))
fold_plot <- ggplot(folds, aes(fold_label, estimate, color = model, shape = model, group = model)) +
  geom_line(linewidth = .45, alpha = .75) +
  geom_point(size = 2.1) +
  geom_text(data = labels, aes(x = column, y = Inf, label = summary), inherit.aes = FALSE,
            hjust = 1, vjust = 1.12, size = 3.15, lineheight = 1.04) +
  facet_wrap(~scheme, ncol = 1, scales = "free_x") +
  scale_y_continuous(expand = expansion(mult = c(.05, .46))) +
  scale_color_manual(values = c("#3F464E", "#21658B", "#985322", "#8A438E")) +
  labs(title = "Prediction of the selected 4-second window",
       subtitle = "Panel text shows pooled mean and unweighted across-fold SD",
       x = "Held-out stimulus number or source-track identifier",
       y = "Log loss in nats (lower is better)", color = NULL, shape = NULL) +
  theme + theme(legend.position = "bottom", panel.grid.minor = element_blank(),
                panel.spacing = grid::unit(1.2, "lines"))
ggsave(file.path(pictures, "log_loss_scores.png"), fold_plot,
       width = 9, height = 8, dpi = 160, bg = "white")
