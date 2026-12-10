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

fixed_result <- participant_tests(fixed, "fixed_4sec_step_0.1sec")
maximum_result <- participant_tests(maximum, "max_4sec_step_0.1sec")
result <- rbind(fixed_result, maximum_result)
write.csv(result, file.path(out, "statistics.csv"), row.names = FALSE)

limit <- ceiling(max(abs(c(result$ci_low, result$ci_high))) * 10) / 10
dir.create(file.path(out, "pictures"), showWarnings = FALSE)

save_result_plot <- function(data, window_label, filename) {
  data$feature <- factor(data$feature, levels = rev(data$feature))
  data$significance <- ifelse(data$significant_fdr, "p < 0.05", "p ≥ 0.05")
  chart <- ggplot(data, aes(mean_diff, feature, color = significance, shape = significance)) +
    geom_vline(xintercept = 0, linetype = "dashed", color = "grey55") +
    geom_pointrange(aes(xmin = ci_low, xmax = ci_high), orientation = "y", linewidth = 0.4) +
    scale_color_manual(values = c("p < 0.05" = "#AD3027", "p ≥ 0.05" = "#255987")) +
    scale_shape_manual(values = c("p < 0.05" = 18, "p ≥ 0.05" = 16)) +
    coord_cartesian(xlim = c(-limit, limit)) +
    labs(title = sprintf("好み区間と非選択区間の差（%s）", window_label),
         subtitle = sprintf("0.1秒刻み・共通曲%d曲・参加者%d名・41音響特徴量",
                            data$n_songs[1], data$n_participants[1]),
         x = "好み区間 − 非選択区間の平均差（曲内zスコア）", y = NULL,
         color = "BH法で調整済みのp値", shape = "BH法で調整済みのp値",
         caption = "横線は未調整の95%信頼区間。特徴量はこの条件での平均差が大きい順。") +
    theme_minimal(base_size = 12) +
    theme(legend.position = "top", panel.grid.major.y = element_blank(),
          plot.title = element_text(face = "bold"), plot.caption = element_text(hjust = 0),
          plot.margin = margin(14, 18, 14, 14))
  ggsave(file.path(out, "pictures", filename), chart,
         device = ragg::agg_png, width = 9, height = 11, dpi = 170, bg = "white")
}

rank_by_mean <- function(data) data[order(-data$mean_diff, data$feature), ]
fixed_ranked <- rank_by_mean(fixed_result)
maximum_ranked <- rank_by_mean(maximum_result)
save_result_plot(fixed_ranked, "固定4秒窓", "fixed_4sec_step_0_1sec.png")
save_result_plot(maximum_ranked, "最大4秒窓", "max_4sec_step_0_1sec.png")

format_signed <- function(x) sub("^-", "−", sprintf("%+.4f", x))
format_table <- function(data, window_label) {
  c(sprintf("## %s", window_label), "",
    "| 順位 | 特徴量 | 平均差 | 未調整95%信頼区間 | 未調整p値 | BH調整済みp値 |",
    "|---:|---|---:|---:|---:|---:|",
    sprintf("| %d | `%s` | %s | [%s, %s] | %.6g | %.6g |",
            seq_len(nrow(data)), data$feature, format_signed(data$mean_diff),
            format_signed(data$ci_low), format_signed(data$ci_high),
            data$p_value, data$p_fdr))
}
writeLines(c(
  "# 音響特徴量の平均差一覧（0.1秒刻み）", "",
  "平均差は好み区間 − 非選択区間（曲内zスコア）。各条件で丸める前の平均差が大きい順に並べた。",
  "", format_table(fixed_ranked, "固定4秒窓"), "",
  format_table(maximum_ranked, "最大4秒窓")
), file.path(out, "mean_difference_tables.md"), useBytes = TRUE)
print(aggregate(significant_fdr ~ condition, result, sum), row.names = FALSE)
