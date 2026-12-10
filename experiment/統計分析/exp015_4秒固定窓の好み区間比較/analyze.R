library(ggplot2)
source("src/common_song_trials.R")

args <- commandArgs(trailingOnly = TRUE)
diagnostics <- identical(args, "--diagnostics")
stopifnot(length(args) == 0 || diagnostics)

out <- "experiment/統計分析/exp015_4秒固定窓の好み区間比較"
source("experiment/統計分析/exp015_4秒固定窓の好み区間比較/trial_differences.R")
inputs <- read_exp015_trial_inputs()
features <- inputs$features

compare <- function(data, condition) {
  song_means <- data$song_means
  errors <- data$errors
  counts <- data$counts
  cat(sprintf("%s | songs: %d | participants: %d | trials: %d | max match error: %.6f s | reference windows: %d–%d\n",
              condition, nrow(song_means), length(unique(data$trials$participant_id)), length(errors),
              max(errors), min(counts), max(counts)))

  result <- do.call(rbind, lapply(features, function(feature) {
    test <- t.test(song_means[, feature])
    data.frame(condition, feature, method = "song_level_one_sample_t",
               mean_diff = unname(test$estimate), ci_low = test$conf.int[1],
               ci_high = test$conf.int[2], statistic = unname(test$statistic),
               df = unname(test$parameter), p_value = test$p.value,
               n_songs = nrow(song_means), n_trials = length(errors))
  }))
  result$p_fdr <- p.adjust(result$p_value, method = "BH")
  result$significant_fdr <- result$p_fdr < 0.05
  result[order(result$mean_diff, decreasing = TRUE), ]
}

main_data <- collect_exp015_trial_differences(inputs, 1)
if (diagnostics) {
  source("src/song_difference_diagnostics.R")
  save_song_difference_diagnostics(main_data$song_means, out, "exp015（0.1秒刻み）")
  quit(save = "no")
}
main <- compare(main_data, "step_0.1sec")
sensitivity <- compare(collect_exp015_trial_differences(inputs, 10), "step_1sec")
result <- rbind(main, sensitivity)
print(subset(result, significant_fdr, c(condition, feature, mean_diff, ci_low, ci_high, p_fdr)),
      row.names = FALSE)
write.csv(result, file.path(out, "statistics.csv"), row.names = FALSE)

main$feature <- factor(main$feature, levels = rev(main$feature))
main$significance <- ifelse(main$significant_fdr, "p < 0.05", "p ≥ 0.05")
plot <- ggplot(main, aes(mean_diff, feature, color = significance, shape = significance)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "grey55") +
  geom_pointrange(aes(xmin = ci_low, xmax = ci_high), orientation = "y", linewidth = 0.4) +
  scale_color_manual(values = c("p < 0.05" = "#AD3027", "p ≥ 0.05" = "#255987")) +
  scale_shape_manual(values = c("p < 0.05" = 18, "p ≥ 0.05" = 16)) +
  labs(title = "好み区間 vs 非好み区間：固定4秒窓を用いる",
       subtitle = "共通曲15曲・41音響特徴量・0.1秒刻み",
       x = "好み区間 − 非好み区間の平均差（曲内zスコア）",
       y = NULL, color = "BH法で調整済みのp値", shape = "BH法で調整済みのp値",
       caption = "横線は未調整の95%信頼区間。非好み区間は最終選択窓に重ならない窓。") +
  theme_minimal(base_size = 12) +
  theme(legend.position = "top", panel.grid.major.y = element_blank(),
        plot.title = element_text(face = "bold"),
        plot.margin = margin(12, 18, 12, 12))
dir.create(file.path(out, "pictures"), showWarnings = FALSE)
ggsave(file.path(out, "pictures", "confidence_intervals.png"), plot,
       device = ragg::agg_png, width = 8, height = 11, dpi = 170, bg = "white")
