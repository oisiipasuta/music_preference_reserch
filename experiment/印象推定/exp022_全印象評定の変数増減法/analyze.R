library(ordinal)
source("src/common_song_trials.R")
source("src/fixed_song_windows.R")
source("src/stepwise_ordinal.R")

out <- "experiment/印象推定/exp022_全印象評定の変数増減法"
labels <- c(bright_dark = "明るい／暗い", smooth_rough = "滑らか／粗い",
            rich_thin = "豊か／貧弱", clear_muddy = "澄んだ／濁った",
            intense_calm = "激しい／穏やか", heavy_light = "重い／軽い",
            soft_hard = "柔らかい／硬い", thick_thin = "厚い／薄い",
            like_dislike = "好き／嫌い")
trials <- subset(read_common_song_trials(names(labels)), has_press == "TRUE")
fixed <- read_fixed_song_windows(trials$song)
features <- fixed$features
windows <- fixed$windows
matched <- match_fixed_song_windows(trials, windows)$rows
song_means <- summarize_fixed_song_windows(windows, features)
song_rows <- match(trials$song, song_means$song)
stopifnot(!anyNA(song_rows))
whole <- scale(as.matrix(song_means[features]))[song_rows, , drop = FALSE]
deviation <- scale(as.matrix(windows[matched, features]) -
                     as.matrix(song_means[song_rows, features]))
colnames(whole) <- paste0("whole_", features)
colnames(deviation) <- paste0("deviation_", features)
predictors <- cbind(whole, deviation)
stopifnot(all(is.finite(predictors)))
whole_terms <- colnames(whole)
deviation_terms <- colnames(deviation)
max_whole <- 3L

fit_models <- function(impression) {
  fit <- fit_stepwise_ordinal(impression, trials, predictors,
                             list(whole_terms, deviation_terms), whole_terms, max_whole,
                             reference_terms = whole_terms)
  chosen <- fit$chosen
  estimates <- fit$estimates
  coefficient <- if (length(chosen)) estimates[, 1] else NA_real_
  se <- if (length(chosen)) estimates[, 2] else NA_real_
  coefficients <- data.frame(
    model = "累積ロジット混合効果モデル（AIC増減法）", impression,
    feature = if (length(chosen)) sub("^(whole|deviation)_", "", chosen) else NA_character_,
    term = if (length(chosen)) chosen else NA_character_,
    predictor_type = if (length(chosen))
      ifelse(chosen %in% whole_terms, "曲全体", "好み区間と曲全体の差") else NA_character_,
    estimate = coefficient, std_error = se, odds_ratio = exp(coefficient),
    odds_ratio_ci_low = exp(coefficient - qnorm(0.975) * se),
    odds_ratio_ci_high = exp(coefficient + qnorm(0.975) * se),
    statistic = if (length(chosen)) estimates[, 3] else NA_real_,
    p_value = if (length(chosen)) estimates[, 4] else NA_real_,
    row.names = NULL
  )
  summary <- data.frame(impression, n_trials = fit$n_trials, n_participants = fit$n_participants,
                        n_songs = fit$n_songs, n_whole = sum(chosen %in% whole_terms),
                        n_deviation = sum(chosen %in% deviation_terms), aic_null = fit$aic_null,
                        aic_whole_only = fit$aic_reference, aic_selected = fit$aic_selected,
                        participant_sd = fit$participant_sd, song_sd = fit$song_sd,
                        models_evaluated = fit$models_evaluated)
  list(coefficients = coefficients, path = fit$path, summary = summary)
}

workers <- as.integer(Sys.getenv("EXP022_WORKERS", unset = "8"))
stopifnot(length(workers) == 1L, !is.na(workers), workers >= 1L)
if (.Platform$OS.type == "windows") workers <- 1L
results <- parallel::mclapply(names(labels), fit_models, mc.cores = workers, mc.preschedule = FALSE)
failed <- vapply(results, inherits, logical(1), what = "try-error")
if (any(failed)) stop(paste(unlist(results[failed]), collapse = "\n"))

bind <- function(name) do.call(rbind, lapply(results, "[[", name))
summary <- bind("summary")
statistics <- merge(bind("coefficients"), summary, by = "impression", sort = FALSE)
write.csv(statistics, file.path(out, "statistics.csv"), row.names = FALSE, na = "")
write.csv(bind("path"), file.path(out, "selection_path.csv"), row.names = FALSE, na = "")

library(ggplot2)
summary$rating <- factor(unname(labels[summary$impression]), levels = rev(unname(labels)))
summary$improvement <- summary$aic_whole_only - summary$aic_selected
chart <- ggplot(summary, aes(improvement, rating)) +
  geom_col(fill = "#285D82", width = 0.62) +
  geom_vline(xintercept = 0, color = "grey45") +
  geom_text(aes(label = sprintf("%.1f", improvement)), hjust = -0.18, size = 4) +
  scale_x_continuous(expand = expansion(mult = c(0.02, 0.12))) +
  labs(title = "好み区間の特徴量を含めたモデルのAICの改善",
       subtitle = "共通15曲・押下あり964試行・9つの印象評定",
       x = "曲全体の項だけ残したモデルのAIC − 選択モデルのAIC", y = NULL,
       caption = "正の値が大きいほど、選んだ好み区間の項を含めたモデルのAICが低い。") +
  theme_minimal(base_size = 12, base_family = "Hiragino Sans") +
  theme(plot.title = element_text(face = "bold"), panel.grid.major.y = element_blank(),
        panel.grid.minor = element_blank(), plot.caption = element_text(hjust = 0),
        plot.margin = margin(15, 25, 15, 15))
dir.create(file.path(out, "pictures"), showWarnings = FALSE)
ggsave(file.path(out, "pictures", "aic_improvement.png"), chart,
       device = ragg::agg_png, width = 9.5, height = 5.8, dpi = 160, bg = "white")
