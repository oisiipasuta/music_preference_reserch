library(ggplot2)
source("src/common_song_trials.R")
source("src/participant_window_tests.R")
source("experiment/統計分析/exp007_提示コードのFDR再現/trial_differences.R")
source("experiment/統計分析/exp015_4秒固定窓の好み区間比較/trial_differences.R")

out <- "experiment/統計分析/exp018_0.1秒刻みの窓条件比較"
fixed <- collect_exp015_trial_differences(read_exp015_trial_inputs(), 1)
maximum <- read_exp007_trial_differences(step_sec = 0.1)
maximum$trials <- maximum$trials[maximum$eligible, c("participant_id", "song_id")]
stopifnot(identical(ordered_keys(fixed$trials), ordered_keys(maximum$trials)),
          setequal(colnames(fixed$delta), names(maximum$delta)))

features <- colnames(fixed$delta)
save_qq <- function(data, window_label, filename) {
  means <- as.matrix(participant_window_means(data)[features])
  points <- data.frame(feature = factor(rep(features, each = nrow(means)), levels = features),
                       difference = as.vector(means))
  plot <- ggplot(points, aes(sample = difference)) +
    stat_qq_line(color = "#7D6854", linewidth = 0.5) +
    stat_qq(color = "#255987", alpha = 0.8, size = 1.4) +
    facet_wrap(vars(feature), ncol = 6, scales = "free_y") +
    scale_x_continuous(breaks = c(-2, 0, 2)) +
    labs(title = sprintf("参加者ごとの平均差の正規Q–Qプロット（%s）", window_label),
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

  ggsave(file.path(out, "pictures", filename), plot, device = ragg::agg_png,
         width = 15, height = 12.5, dpi = 170, bg = "white")
}

save_qq(fixed, "固定4秒窓", "fixed_4sec_participant_qq.png")
save_qq(maximum, "最大4秒窓", "max_4sec_participant_qq.png")
