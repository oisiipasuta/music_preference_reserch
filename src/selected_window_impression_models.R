impression_rating_labels <- c(bright_dark = "明るい／暗い", smooth_rough = "滑らか／粗い",
            rich_thin = "豊か／貧弱", clear_muddy = "澄んだ／濁った",
            intense_calm = "激しい／穏やか", heavy_light = "重い／軽い",
            soft_hard = "柔らかい／硬い", thick_thin = "厚い／薄い",
            like_dislike = "好き／嫌い")

run_selected_window_impression_models <- function(trials, out, song_scope, workers) {
  labels <- impression_rating_labels
  fixed <- read_fixed_song_windows(trials$song)
  matches <- match_fixed_song_windows(trials, fixed$windows)$rows
  predictors <- scale(as.matrix(fixed$windows[matches, fixed$features]))
  stopifnot(all(is.finite(predictors)), qr(predictors)$rank == length(fixed$features))

  fit_rating <- function(impression) {
    fit <- fit_stepwise_ordinal(impression, trials, predictors, list(fixed$features))
    estimates <- fit$estimates
    estimate <- if (length(fit$chosen)) estimates[, 1] else NA_real_
    se <- if (length(fit$chosen)) estimates[, 2] else NA_real_
    coefficients <- data.frame(
      model = "累積ロジット混合効果モデル（AIC増減法）", impression,
      feature = if (length(fit$chosen)) fit$chosen else NA_character_,
      estimate = estimate, std_error = se, odds_ratio = exp(estimate),
      odds_ratio_ci_low = exp(estimate - qnorm(0.975) * se),
      odds_ratio_ci_high = exp(estimate + qnorm(0.975) * se),
      statistic = if (length(fit$chosen)) estimates[, 3] else NA_real_,
      p_value = if (length(fit$chosen)) estimates[, 4] else NA_real_,
      n_features = length(fit$chosen), aic_null = fit$aic_null, aic_selected = fit$aic_selected,
      participant_sd = fit$participant_sd, song_sd = fit$song_sd,
      n_trials = fit$n_trials, n_participants = fit$n_participants, n_songs = fit$n_songs,
      models_evaluated = fit$models_evaluated, row.names = NULL
    )
    cat(sprintf("%s  選択完了 %d項目  AIC %.3f\n", impression, length(fit$chosen), fit$aic_selected))
    flush(stdout())
    list(coefficients = coefficients, path = fit$path)
  }

  stopifnot(length(workers) == 1L, !is.na(workers), workers >= 1L)
  if (.Platform$OS.type == "windows") workers <- 1L
  results <- parallel::mclapply(names(labels), fit_rating, mc.cores = workers, mc.preschedule = FALSE)
  failed <- vapply(results, inherits, logical(1), what = "try-error")
  if (any(failed)) stop(paste(unlist(results[failed]), collapse = "\n"))
  stopifnot(length(results) == length(labels), all(vapply(results, is.list, logical(1))))
  statistics <- do.call(rbind, lapply(results, "[[", "coefficients"))
  path <- do.call(rbind, lapply(results, "[[", "path"))
  write.csv(statistics, file.path(out, "statistics.csv"), row.names = FALSE, na = "")
  write.csv(path, file.path(out, "selection_path.csv"), row.names = FALSE, na = "")

  chart_data <- statistics[!duplicated(statistics$impression), ]
  chart_data$rating <- factor(unname(labels[chart_data$impression]), levels = rev(unname(labels)))
  chart_data$gain <- chart_data$aic_null - chart_data$aic_selected
  chart <- ggplot2::ggplot(chart_data, ggplot2::aes(gain, rating)) +
    ggplot2::geom_col(fill = "#285D82", width = 0.62) +
    ggplot2::geom_vline(xintercept = 0, color = "grey45") +
    ggplot2::geom_text(ggplot2::aes(label = sprintf("%.1f", gain)), hjust = -0.18, size = 4) +
    ggplot2::scale_x_continuous(expand = ggplot2::expansion(mult = c(0.02, 0.12))) +
    ggplot2::labs(title = "好み区間の音響特徴量によるAICの改善",
         subtitle = sprintf("%s%d曲・押下あり%d試行・%dつの印象評定",
                            song_scope, length(unique(trials$song)), nrow(trials), length(labels)),
         x = "ランダム切片のみのモデルのAIC − 選択モデルのAIC", y = NULL,
         caption = "両モデルとも参加者と楽曲のランダム切片を含む。AICは変数選択に使った試行で計算した。") +
    ggplot2::theme_minimal(base_size = 12, base_family = "Hiragino Sans") +
    ggplot2::theme(plot.title = ggplot2::element_text(face = "bold"), panel.grid.major.y = ggplot2::element_blank(),
          panel.grid.minor = ggplot2::element_blank(), plot.caption = ggplot2::element_text(hjust = 0),
          plot.margin = ggplot2::margin(15, 25, 15, 15))
  dir.create(file.path(out, "pictures"), showWarnings = FALSE)
  ggplot2::ggsave(file.path(out, "pictures", "aic_improvement.png"), chart,
         device = ragg::agg_png, width = 9.5, height = 5.8, dpi = 160, bg = "white")
}
