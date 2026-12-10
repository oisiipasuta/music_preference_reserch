library(ggplot2)
source("src/common_song_trials.R")

experiment <- "experiment/統計分析/exp017_好み区間内の前半後半比較"
windows4 <- read.csv(
  "datas/acoustic_features_fixed4sec_step0_1sec_experiment60_2026-11-19.csv",
  fileEncoding = "UTF-8-BOM"
)
all_trials <- read_common_song_trials()
participants <- sort(unique(all_trials$participant_id))
selected <- subset(all_trials, has_press == "TRUE")
trials <- subset(selected, selected_segment_end_sec <= 16 | selected_segment_start_sec >= 16)
songs <- sort(unique(all_trials$song))
late_song <- trials$selected_segment_start_sec >= 16
features <- setdiff(names(windows4), c("filename", "window_start_sec", "window_end_sec", "window_sec"))
stopifnot(length(features) == 41)

standardize_windows <- function(windows) {
  windows <- subset(windows, filename %in% songs)
  windows$tick <- round(10 * windows$window_end_sec)
  stopifnot(setequal(unique(windows$filename), songs),
            !anyDuplicated(windows[c("filename", "tick")]),
            all(windows$window_sec == 4),
            all(abs(windows$window_end_sec - windows$tick / 10) < 1e-8),
            all(abs(windows$window_start_sec - (windows$tick / 10 - 4)) < 1e-8),
            all(vapply(split(windows$tick, windows$filename), function(tick)
              identical(as.integer(sort(tick)), 40:320), logical(1))))
  for (rows in split(seq_len(nrow(windows)), windows$filename)) {
    windows[rows, features] <- scale(windows[rows, features])
  }
  stopifnot(all(is.finite(as.matrix(windows[features]))))
  windows
}

windows4 <- standardize_windows(windows4)
end_tick <- ceiling(10 * trials$selected_segment_end_sec - 0.5 - 1e-9)
stopifnot(all(abs(end_tick / 10 - trials$selected_segment_end_sec) <= 0.05 + 1e-8),
          all(abs(end_tick / 10 - 4 - trials$selected_segment_start_sec) <= 0.05 + 1e-8),
          all(end_tick[!late_song] <= 160),
          all(end_tick[late_song] - 40 >= 160))
matched_rows <- match(paste(trials$song, end_tick), paste(windows4$filename, windows4$tick))
stopifnot(!anyNA(matched_rows))
chosen4 <- as.matrix(windows4[matched_rows, features])

# 各曲内の平均差を等重みで集計。参加者単位で残差の寄与を合算する。
set.seed(1619)
participant_count <- length(participants)
bootstrap <- t(rmultinom(3999, participant_count, rep(1, participant_count)))
estimate <- function(id, scores, group, sign, cell_song) {
  cell_mean <- rowsum(scores, group)
  counts <- as.numeric(table(factor(group, levels = seq_along(sign))))
  stopifnot(all(counts > 1), nrow(cell_mean) == length(sign))
  average <- cell_mean / counts
  weights <- sign / length(songs)
  effect <- as.numeric(crossprod(weights, average))

  contributions <- (scores - average[group, , drop = FALSE]) * (weights[group] / counts[group])
  participant <- match(trials$participant_id, participants)
  participant_scores <- matrix(0, nrow = participant_count, ncol = length(features))
  cluster_sums <- rowsum(contributions, participant)
  participant_scores[as.integer(rownames(cluster_sums)), ] <- cluster_sums
  stopifnot(max(abs(colSums(participant_scores))) < 1e-10)
  df <- participant_count - 1
  se <- sqrt(colSums(participant_scores^2) * participant_count / df)
  stopifnot(all(se > 0))
  statistic <- effect / se
  p <- 2 * pt(-abs(statistic), df)
  simultaneous_margin <- qt(1 - 0.05 / (2 * length(features)), df) * se

  bootstrap_effect <- matrix(0, nrow(bootstrap), length(features))
  for (g in seq_along(sign)) {
    rows <- which(group == g)
    sampled_weights <- bootstrap[, participant[rows], drop = FALSE]
    sampled_n <- rowSums(sampled_weights)
    stopifnot(all(sampled_n > 0))
    bootstrap_effect <- bootstrap_effect + weights[g] *
      (sampled_weights %*% scores[rows, , drop = FALSE]) / sampled_n
  }
  boot_ci <- apply(bootstrap_effect, 2, quantile, c(0.025, 0.975))

  song_effects <- rowsum(average * sign, cell_song)
  leave_song <- (length(songs) * rep(effect, each = length(songs)) - song_effects) /
    (length(songs) - 1)
  leave_person <- vapply(seq_len(participant_count), function(i) {
    keep <- participant != i
    cell_total <- rowsum(scores[keep, , drop = FALSE], group[keep])
    cell_n <- as.numeric(table(factor(group[keep], levels = seq_along(sign))))
    as.numeric(crossprod(weights, cell_total / cell_n))
  }, numeric(length(features)))

  statistics <- data.frame(
    analysis = id, feature = features, model = "equal_song_weight_participant_cluster_t",
    term = "late_minus_early", estimate = effect, std_error = se,
    ci_low = effect - qt(0.975, df) * se, ci_high = effect + qt(0.975, df) * se,
    t = statistic, df = df, p = p, p_holm = p.adjust(p, method = "holm"),
    participant_boot_ci_low = boot_ci[1, ], participant_boot_ci_high = boot_ci[2, ],
    leave_one_song_min = apply(leave_song, 2, min), leave_one_song_max = apply(leave_song, 2, max),
    leave_one_participant_min = apply(leave_person, 1, min),
    leave_one_participant_max = apply(leave_person, 1, max),
    max_participant_variance_share = apply(participant_scores^2, 2, max) / colSums(participant_scores^2),
    trials = nrow(trials), contributing_participants = length(unique(participant)),
    participant_clusters = participant_count, songs = length(songs),
    smallest_cell = min(counts),
    p_bonferroni = p.adjust(p, method = "bonferroni"),
    ci_bonferroni_low = effect - simultaneous_margin,
    ci_bonferroni_high = effect + simultaneous_margin,
    p_bh = p.adjust(p, method = "BH"),
    p_by = p.adjust(p, method = "BY"),
    row.names = NULL
  )
  statistics
}

song_index <- match(trials$song, songs)
song_half_cell <- song_index + length(songs) * late_song
results <- estimate("between_song_halves_no_crossing", chosen4, song_half_cell,
                    rep(c(-1, 1), each = length(songs)), rep(seq_along(songs), 2))
write.csv(results, file.path(experiment, "statistics.csv"), row.names = FALSE)

plot_effects <- function(filename, simultaneous = FALSE) {
  plot_data <- results
  plot_data$feature <- factor(plot_data$feature, levels = rev(features))
  if (simultaneous) {
    plot_data$ci_low <- plot_data$ci_bonferroni_low
    plot_data$ci_high <- plot_data$ci_bonferroni_high
    p_adjusted <- plot_data$p_bonferroni
    correction <- "ボンフェローニ補正後"
    caption <- "横線は41項目の同時95%信頼区間（ボンフェローニ法）。"
  } else {
    p_adjusted <- plot_data$p_bh
    correction <- "FDR補正後（BH法）"
    caption <- "横線は特徴量ごとの95%信頼区間（未補正）。各分析で41項目にBH法を適用。"
  }
  plot_data$significance <- ifelse(p_adjusted < 0.05, "p < 0.05", "p ≥ 0.05")
  figure <- ggplot(plot_data, aes(estimate, feature, colour = significance)) +
    geom_vline(xintercept = 0, colour = "#778391", linetype = 2) +
    geom_errorbar(aes(xmin = ci_low, xmax = ci_high), orientation = "y", width = 0.23) +
    geom_point(size = 1.8) +
    scale_colour_manual(values = c("p < 0.05" = "#B42318", "p ≥ 0.05" = "#606F81")) +
    labs(title = "曲の前半16秒と後半16秒に選ばれた好み区間",
         x = "後半 − 前半（曲内zスコア）", y = NULL,
         subtitle = "曲の16秒をまたぐ区間を除外", colour = correction, caption = caption) +
    theme_minimal(base_family = "Hiragino Sans", base_size = 11) +
    theme(panel.grid.major.y = element_blank(), panel.grid.minor = element_blank(),
          legend.position = "top", plot.title.position = "plot")
  ggsave(file.path(experiment, "pictures", filename), figure, device = ragg::agg_png,
         width = 9, height = 11, dpi = 140, bg = "white")
}

plot_effects("between_song_halves.png")
plot_effects("between_song_halves_bonferroni.png", simultaneous = TRUE)

# 両群に選択区間がある参加者について、群ごとの平均から差を求める。
early_means <- aggregate(chosen4[!late_song, , drop = FALSE],
                         list(participant = trials$participant_id[!late_song]), mean)
late_means <- aggregate(chosen4[late_song, , drop = FALSE],
                        list(participant = trials$participant_id[late_song]), mean)
paired_ids <- intersect(early_means$participant, late_means$participant)
differences <- late_means[match(paired_ids, late_means$participant), features] -
  early_means[match(paired_ids, early_means$participant), features]
paired_count <- length(paired_ids)
qq_data <- data.frame(
  feature = factor(rep(features, each = paired_count), levels = features),
  difference = as.vector(as.matrix(differences))
)
qq_figure <- ggplot(qq_data, aes(sample = difference)) +
  stat_qq_line(colour = "#6B7280", linetype = 2, linewidth = 0.5) +
  stat_qq(colour = "#0A6961", size = 1.4, alpha = 0.8) +
  facet_wrap(vars(feature), ncol = 6, scales = "free_y") +
  scale_x_continuous(breaks = c(-2, 0, 2)) +
  labs(
    title = "前半16秒・後半16秒における参加者ごとの平均差の正規Q–Qプロット",
    subtitle = sprintf("前半と後半の両方で区間を選んだ%d名・全%d特徴量",
                       paired_count, length(features)),
    x = "標準正規分布の理論分位点",
    y = "参加者ごとの後半平均 − 前半平均（曲内zスコア）",
    caption = "破線は第1・第3四分位点を通る。縦軸の目盛りは特徴量ごとに異なる。"
  ) +
  theme_minimal(base_family = "Hiragino Sans", base_size = 12) +
  theme(panel.grid.minor = element_blank(), panel.spacing = grid::unit(11, "pt"),
        strip.text = element_text(face = "bold", size = 9),
        plot.caption = element_text(hjust = 0))
ggsave(file.path(experiment, "pictures", "participant_mean_difference_qq.png"), qq_figure,
       device = ragg::agg_png, width = 14, height = 13, dpi = 170, bg = "white")

print(c(前半 = sum(!late_song), 後半 = sum(late_song), 除外 = nrow(selected) - nrow(trials)))
