library(ggplot2)
source("src/common_song_trials.R")
source("experiment/統計分析/exp007_提示コードのFDR再現/trial_differences.R")
source("experiment/統計分析/exp015_4秒固定窓の好み区間比較/trial_differences.R")
source("src/participant_window_tests.R")

out <- "experiment/統計分析/exp016_参加者単位の好み区間比較"
exp007 <- read_exp007_trial_differences()
exp007$trials <- exp007$trials[exp007$eligible, c("participant_id", "song_id")]
fixed_inputs <- read_exp015_trial_inputs()
fixed_main <- collect_exp015_trial_differences(fixed_inputs, 1)
fixed_sensitivity <- collect_exp015_trial_differences(fixed_inputs, 10)

stopifnot(identical(ordered_keys(exp007$trials), ordered_keys(fixed_main$trials)),
          identical(ordered_keys(fixed_main$trials), ordered_keys(fixed_sensitivity$trials)))
result <- rbind(participant_tests(fixed_main, "exp015_step_0.1sec"),
                participant_tests(fixed_sensitivity, "exp015_step_1sec"),
                participant_tests(exp007, "exp007_step_1sec"))
write.csv(result, file.path(out, "statistics.csv"), row.names = FALSE)

condition_labels <- c("exp015_step_0.1sec" = "固定4秒窓・0.1秒刻み",
                      "exp015_step_1sec" = "固定4秒窓・1秒刻み",
                      "exp007_step_1sec" = "最大4秒窓・1秒刻み（exp007）")
plot_data <- result
primary <- subset(result, condition == "exp015_step_0.1sec")
plot_data$feature <- factor(plot_data$feature, levels = primary$feature[order(primary$mean_diff)])
plot_data$condition <- factor(plot_data$condition, levels = names(condition_labels),
                              labels = unname(condition_labels))
plot_data$significance <- ifelse(plot_data$significant_fdr, "p < 0.05", "p ≥ 0.05")
plot <- ggplot(plot_data, aes(mean_diff, feature, color = significance, shape = significance)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "grey55") +
  geom_pointrange(aes(xmin = ci_low, xmax = ci_high), orientation = "y", linewidth = 0.36) +
  facet_wrap(vars(condition), nrow = 1) +
  scale_color_manual(values = c("p < 0.05" = "#AD3027", "p ≥ 0.05" = "#255987")) +
  scale_shape_manual(values = c("p < 0.05" = 18, "p ≥ 0.05" = 16)) +
  labs(title = "好み区間と非選択区間の特徴量差（参加者単位）",
       subtitle = sprintf("共通曲%d曲・%d名・41音響特徴量", primary$n_songs[1], primary$n_participants[1]),
       x = "好み区間 − 非選択区間の平均差（曲内zスコア）", y = NULL,
       color = "BH法で調整済みのp値", shape = "BH法で調整済みのp値",
       caption = "横線は未調整の95%信頼区間。特徴量は固定4秒窓・0.1秒刻みの平均差順。") +
  theme_minimal(base_size = 12) +
  theme(legend.position = "top", panel.grid.major.y = element_blank(),
        plot.title = element_text(face = "bold"),
        strip.background = element_rect(fill = "#edf2f6", color = NA),
        strip.text = element_text(face = "bold", margin = margin(7, 3, 7, 3)),
        plot.caption = element_text(hjust = 0),
        plot.margin = margin(14, 18, 14, 14))

dir.create(file.path(out, "pictures"), showWarnings = FALSE)
ggsave(file.path(out, "pictures", "confidence_intervals.png"), plot,
       device = ragg::agg_png, width = 15, height = 11, dpi = 165, bg = "white")
print(aggregate(significant_fdr ~ condition, result, sum), row.names = FALSE)
