library(readxl)
library(ggplot2)

# Port of the supplied Colab analysis. Run from the repository root.
args <- commandArgs(trailingOnly = TRUE)
diagnostics <- identical(args, "--diagnostics")
exclude_crossing <- identical(args, "--compare-halves-no-crossing")
compare_halves <- exclude_crossing || identical(args, "--compare-halves")
stopifnot(length(args) == 0 || compare_halves || diagnostics)
out <- if (exclude_crossing) "experiment/統計分析/exp011_境界をまたがない好み区間の比較" else if (compare_halves)
  "experiment/統計分析/exp008_好み区間の前半後半比較" else
  "experiment/統計分析/exp007_提示コードのFDR再現"
source("experiment/統計分析/exp007_提示コードのFDR再現/trial_differences.R")
data <- read_exp007_trial_differences(compare_halves, exclude_crossing)
trials <- data$trials
eligible <- data$eligible
delta <- data$delta
features <- data$features
start <- data$start
end <- data$end
if (compare_halves) {
  first <- end[eligible] <= 16
  song_id <- trials$song_id[eligible]
  early <- aggregate(delta[first, ], list(song = song_id[first]), mean)
  late <- aggregate(delta[!first, ], list(song = song_id[!first]), mean)
  stopifnot(identical(early$song, late$song), !exclude_crossing || all(is.finite(start)))
  song_means <- late[features] - early[features]
} else {
  song_means <- aggregate(delta, list(song = trials$song_id[eligible]), mean)
}
if (diagnostics) {
  source("src/song_difference_diagnostics.R")
  save_song_difference_diagnostics(as.matrix(song_means[features]), out, "exp007")
  quit(save = "no")
}
result <- do.call(rbind, lapply(features, function(feature) {
  x <- song_means[[feature]]
  test <- t.test(x)
  row <- data.frame(feature, method = if (compare_halves) "song_level_paired_t" else "song_level_one_sample_t",
             mean_diff = mean(x), ci_low = test$conf.int[1], ci_high = test$conf.int[2],
             statistic = unname(test$statistic), df = unname(test$parameter),
             p_value = test$p.value, n_songs = length(x), n_trials = sum(eligible))
  if (compare_halves) {
    row$first_mean <- mean(early[[feature]])
    row$second_mean <- mean(late[[feature]])
    row$n_first <- sum(first)
    row$n_second <- sum(!first)
  }
  row
}))
result$p_fdr <- p.adjust(result$p_value, "BH")
result$significant_fdr <- result$p_fdr < .05
result <- result[order(result$mean_diff), ]
write.csv(result, file.path(out, "statistics.csv"), row.names = FALSE)

result$feature <- factor(result$feature, levels = result$feature)
plot <- ggplot(result, aes(mean_diff, feature, color = significant_fdr)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "grey55") +
  geom_pointrange(aes(xmin = ci_low, xmax = ci_high), orientation = "y", linewidth = .35) +
  scale_color_manual(values = c("#2166AC", "#C9252D"),
                     labels = c("Not significant", "FDR p < 0.05")) +
  labs(title = if (compare_halves) "Preferred segments in the first and second halves" else
         "Mean difference and 95% confidence interval",
       x = if (compare_halves) "Second half − first half (within-song z-score), 95% CI" else
         "Preferred − non-selected (within-song z-score)", y = NULL, color = NULL) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "top", panel.grid.major.y = element_blank())
ggsave(file.path(out, "pictures", "confidence_intervals.png"), plot,
       width = 9, height = 12, dpi = 160, bg = "white")
cat(sprintf("Pressed trials: %d | compared: %d | participants: %d | songs: %d | BH significant: %d\n",
            nrow(trials), sum(eligible), length(unique(trials$participant_id[eligible])),
            nrow(song_means), sum(result$significant_fdr)))
print(subset(result, significant_fdr)[c("feature", "mean_diff", "p_fdr")], row.names = FALSE)
if (compare_halves) {
  print(table(song_id, first) |> apply(2, range))
  cat(sprintf("First half: %d | Second half: %d | Crosses 16 s: %d | Excluded: %d\n",
              sum(first), sum(!first), sum(start < 16 & end > 16), sum(!eligible)))
}
