library(ggplot2)
source("src/common_song_trials.R")
source("src/participant_window_tests.R")
source("experiment/統計分析/exp015_4秒固定窓の好み区間比較/trial_differences.R")

out <- "experiment/統計分析/exp019_固定4秒窓の参加者単位比較"
fixed <- collect_exp015_trial_differences(read_exp015_trial_inputs(), 1)
fixed_result <- participant_tests(fixed, "fixed_4sec_step_0.1sec")
write.csv(fixed_result, file.path(out, "statistics.csv"), row.names = FALSE)

limit <- ceiling(max(abs(c(fixed_result$ci_low, fixed_result$ci_high))) * 10) / 10
dir.create(file.path(out, "pictures"), showWarnings = FALSE)

save_result_plot <- function(data) {
  data$feature <- factor(data$feature, levels = rev(data$feature))
  data$significance <- ifelse(data$significant_fdr, "p < 0.05", "p ≥ 0.05")
  chart <- ggplot(data, aes(mean_diff, feature, color = significance, shape = significance)) +
    geom_vline(xintercept = 0, linetype = "dashed", color = "grey55") +
    geom_pointrange(aes(xmin = ci_low, xmax = ci_high), orientation = "y", linewidth = 0.4) +
    scale_color_manual(values = c("p < 0.05" = "#AD3027", "p ≥ 0.05" = "#255987")) +
    scale_shape_manual(values = c("p < 0.05" = 18, "p ≥ 0.05" = 16)) +
    coord_cartesian(xlim = c(-limit, limit)) +
    labs(title = "好み区間と非選択区間の差（固定4秒窓）",
         subtitle = sprintf("0.1秒刻み・共通曲%d曲・参加者%d名・41音響特徴量",
                            data$n_songs[1], data$n_participants[1]),
         x = "好み区間 − 非選択区間の平均差（曲内zスコア）", y = NULL,
         color = "BH法で調整済みのp値", shape = "BH法で調整済みのp値",
         caption = "横線は未調整の95%信頼区間。特徴量はこの条件での平均差が大きい順。") +
    theme_minimal(base_size = 12) +
    theme(legend.position = "top", panel.grid.major.y = element_blank(),
          plot.title = element_text(face = "bold"), plot.caption = element_text(hjust = 0),
          plot.margin = margin(14, 18, 14, 14))
  ggsave(file.path(out, "pictures", "confidence_intervals.png"), chart,
         device = ragg::agg_png, width = 9, height = 11, dpi = 170, bg = "white")
}

save_result_plot(fixed_result[order(-fixed_result$mean_diff), ])

features <- colnames(fixed$delta)
means <- as.matrix(participant_window_means(fixed)[features])
points <- data.frame(feature = factor(rep(features, each = nrow(means)), levels = features),
                     difference = as.vector(means))
plot <- ggplot(points, aes(sample = difference)) +
  stat_qq_line(color = "#7D6854", linewidth = 0.5) +
  stat_qq(color = "#255987", alpha = 0.8, size = 1.4) +
  facet_wrap(vars(feature), ncol = 6, scales = "free_y") +
  scale_x_continuous(breaks = c(-2, 0, 2)) +
  labs(title = "参加者ごとの平均差の正規Q–Qプロット（固定4秒窓）",
       subtitle = sprintf("0.1秒刻み・各パネルに参加者%d名・全%d音響特徴量",
                          nrow(means), ncol(means)),
       x = "標準正規分布の理論分位点", y = "参加者ごとの平均差（曲内zスコア）",
       caption = "基準線は第1・第3四分位点を通る。縦軸の目盛りは特徴量ごとに異なる。") +
  theme_minimal(base_size = 12) +
  theme(plot.title = element_text(face = "bold"),
        panel.grid.minor = element_blank(),
        panel.spacing = grid::unit(12, "pt"),
        strip.background = element_rect(fill = "#edf2f6", color = NA),
        strip.text = element_text(size = 10, face = "bold"),
        plot.caption = element_text(hjust = 0),
        plot.margin = margin(14, 16, 14, 14))

ggsave(file.path(out, "pictures", "fixed_4sec_participant_qq.png"), plot, device = ragg::agg_png,
       width = 15, height = 12.5, dpi = 170, bg = "white")
