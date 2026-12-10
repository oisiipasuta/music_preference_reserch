library(ordinal)
library(ggplot2)
source("src/common_song_trials.R")
source("src/fixed_song_windows.R")

out <- "experiment/印象推定/exp021_楽曲印象の順序混合効果モデル"
rating_labels <- c(bright_dark = "明るい／暗い", smooth_rough = "滑らか／粗い",
                   rich_thin = "豊か／貧弱", clear_muddy = "澄んだ／濁った",
                   intense_calm = "激しい／穏やか", heavy_light = "重い／軽い",
                   soft_hard = "柔らかい／硬い", thick_thin = "厚い／薄い",
                   like_dislike = "好き／嫌い")
ratings <- names(rating_labels)

# Largest adjusted absolute correlation for each rating in exp020, plus
# the strongest unadjusted pair. Keep the candidates fixed on reruns.
pairs <- data.frame(
  impression = c(ratings, "intense_calm"),
  feature = c("low_peaks", "middle_peaks", "middle_peaks", "rms",
              "chroma_mean_G_sharp", "high_peaks", "mfcc_1", "mfcc_8",
              "chroma_mean_B", "low_peaks")
)
trials <- subset(read_common_song_trials(ratings), has_press == "TRUE")
trials[ratings] <- lapply(trials[ratings], as.numeric)
stopifnot(all(vapply(trials[ratings], function(x) setequal(x, 1:7), logical(1))))
fixed <- read_fixed_song_windows(trials$song)
windows <- fixed$windows
matched <- match_fixed_song_windows(trials, windows)$rows
features <- unique(pairs$feature)
selected <- windows[matched, features]
song_means <- summarize_fixed_song_windows(windows, features)
whole <- song_means[match(trials$song, song_means$song), features]
stopifnot(!anyNA(whole))

standardize <- function(x, reference = x) {
  stopifnot(sd(reference) > 0)
  (x - mean(reference)) / sd(reference)
}

model_name <- "累積ロジット混合効果モデル"
base_terms <- rating ~ whole_z + (1 | participant) + (1 | song)
added_terms <- update(base_terms, . ~ . + deviation_z)
compare <- function(i) {
  impression <- pairs$impression[i]
  feature <- pairs$feature[i]
  model_data <- data.frame(
    rating = ordered(trials[[impression]], levels = 1:7),
    participant = factor(trials$participant_id),
    song = factor(trials$song_id),
    whole_z = standardize(whole[[feature]], song_means[[feature]]),
    deviation_z = standardize(selected[[feature]] - whole[[feature]])
  )
  base <- clmm(base_terms, data = model_data, link = "logit", nAGQ = 1, Hess = TRUE)
  added <- clmm(added_terms, data = model_data, link = "logit", nAGQ = 1, Hess = TRUE)
  for (model in list(base, added)) {
    stopifnot(model$optRes$convergence == 0L, length(model$gradient) > 0L,
              all(is.finite(model$gradient)),
              max(abs(model$gradient)) < 0.01,
              min(eigen(model$Hessian, symmetric = TRUE, only.values = TRUE)$values) > 0,
              nobs(model) == nrow(trials))
  }
  estimates <- summary(added)$coefficients[c("whole_z", "deviation_z"), , drop = FALSE]
  estimate <- estimates[, "Estimate"]
  se <- estimates[, "Std. Error"]
  statistic <- 2 * as.numeric(logLik(added) - logLik(base))
  stopifnot(statistic >= -1e-7, attr(logLik(added), "df") - attr(logLik(base), "df") == 1L)
  sds <- sqrt(vapply(VarCorr(added), function(x) x[1, 1], numeric(1)))
  rows <- data.frame(
    model = model_name, impression = impression, feature = feature,
    test = c("尤度比検定", "Wald検定", "Wald検定"),
    term = c("好み区間の追加", "曲全体", "好み区間と曲全体の差"),
    estimate = c(NA_real_, estimate), std_error = c(NA_real_, se),
    odds_ratio = c(NA_real_, exp(estimate)),
    ci_low = c(NA_real_, exp(estimate - qnorm(0.975) * se)),
    ci_high = c(NA_real_, exp(estimate + qnorm(0.975) * se)),
    statistic = c(max(0, statistic), estimates[, "z value"]),
    p_value = c(pchisq(max(0, statistic), df = 1, lower.tail = FALSE), estimates[, "Pr(>|z|)"]),
    aic_base = AIC(base), aic_added = AIC(added), delta_aic = AIC(added) - AIC(base),
    participant_sd = unname(sds["participant"]), song_sd = unname(sds["song"]),
    base_song_sd = sqrt(VarCorr(base)$song[1, 1]),
    n_trials = nrow(trials), n_participants = nlevels(model_data$participant),
    n_songs = nlevels(model_data$song)
  )
  rownames(rows) <- NULL
  rows
}

results <- do.call(rbind, lapply(seq_len(nrow(pairs)), compare))
results$p_holm <- ave(results$p_value, results$term, FUN = function(p) p.adjust(p, "holm"))
write.csv(results, file.path(out, "statistics.csv"), row.names = FALSE, na = "")

added <- subset(results, term == "好み区間と曲全体の差")
added$label <- paste0(rating_labels[added$impression], "　", added$feature)
added$label <- factor(added$label, levels = rev(added$label))
chart <- ggplot(added, aes(odds_ratio, label)) +
  geom_vline(xintercept = 1, color = "#777777", linetype = "dashed") +
  geom_pointrange(aes(xmin = ci_low, xmax = ci_high), color = "#285D82",
                  orientation = "y", linewidth = 0.45) +
  scale_x_log10(breaks = c(0.75, 0.8, 0.9, 1, 1.1, 1.2, 1.3)) +
  labs(title = "好み区間の特徴量と楽曲全体の印象",
       subtitle = sprintf("順序ロジスティック混合モデル・共通%d曲・押下あり%d試行",
                          added$n_songs[1], added$n_trials[1]),
       x = "高い評定値を付けるオッズ比（好み区間と曲全体の特徴量の差が1標準偏差増加）",
       y = NULL,
       caption = "線は未調整の95％信頼区間。曲全体の特徴量と参加者・楽曲のランダム切片を含む。") +
  theme_minimal(base_size = 12, base_family = "Hiragino Sans") +
  theme(plot.title = element_text(face = "bold"), plot.caption = element_text(hjust = 0),
        panel.grid.minor = element_blank(), panel.grid.major.y = element_blank(),
        plot.margin = margin(15, 25, 15, 15))

dir.create(file.path(out, "pictures"), showWarnings = FALSE)
ggsave(file.path(out, "pictures", "selected_window_odds_ratios.png"), chart,
       device = ragg::agg_png, width = 10, height = 6.3, dpi = 160, bg = "white")
