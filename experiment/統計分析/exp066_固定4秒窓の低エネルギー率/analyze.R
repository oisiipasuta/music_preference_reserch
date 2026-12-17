library(ggplot2)
source("src/common_song_trials.R")
source("src/participant_window_tests.R")
source("experiment/統計分析/exp015_4秒固定窓の好み区間比較/trial_differences.R")
source("experiment/統計分析/exp007_提示コードのFDR再現/trial_differences.R")

out <- "experiment/統計分析/exp066_固定4秒窓の低エネルギー率"
derived <- read.csv("outputs/exp066/run01/window_features.csv")
fixed <- read_exp015_trial_inputs()
maximum <- read_exp007_trial_differences(step_sec = .1)
maximum$trials <- maximum$trials[maximum$eligible, ]
stopifnot(length(fixed$by_song) == 15, nrow(fixed$trials) == 964)
raw_fixed <- read.csv("datas/acoustic_features_fixed4sec_step0_1sec_experiment60_2026-11-19.csv")
raw_max <- read.csv("datas/acoustic_features_sliding_max4sec_step0_1sec.csv")

join <- function(raw, sign) {
  raw <- subset(raw, filename %in% names(fixed$by_song))
  raw$tick <- sign * round(raw$window_end_sec * 10)
  result <- merge(raw, derived, by = c("filename", "tick"), all.x = TRUE)
  stopifnot(nrow(result) == nrow(raw), !anyNA(result$low_energy), !anyNA(result$rms_recomputed))
  result
}
fixed_raw <- join(raw_fixed, -1)
max_raw <- join(raw_max, 1)

summary_cor <- function(data, label) {
  by_song <- split(data, data$filename)
  per_song <- vapply(by_song, function(d) cor(d$rms, d$low_energy), numeric(1))
  z_rms <- unlist(lapply(by_song, function(d) scale(d$rms)))
  z_low <- unlist(lapply(by_song, function(d) scale(d$low_energy)))
  observed <- data.frame(
    condition = label, windows = nrow(data),
    pearson = cor(data$rms, data$low_energy),
    spearman = cor(data$rms, data$low_energy, method = "spearman"),
    within_song_pearson = cor(z_rms, z_low),
    song_r_min = min(per_song), song_r_median = median(per_song), song_r_max = max(per_song),
    rms_agreement_min = min(vapply(by_song, function(d) cor(d$rms, d$rms_recomputed), numeric(1))),
    rms_max_abs_error = max(abs(data$rms - data$rms_recomputed))
  )
  observed
}
correlations <- rbind(summary_cor(fixed_raw, "固定4秒窓"), summary_cor(max_raw, "最大4秒窓"))
print(correlations)
write.csv(correlations, file.path(out, "correlations.csv"), row.names = FALSE)

fixed_low <- fixed
fixed_low$features <- "low_energy"
for (name in names(fixed_low$by_song)) {
  song <- fixed_low$by_song[[name]]
  raw <- subset(fixed_raw, filename == name)
  index <- match(-(song$tick + 40), raw$tick)
  stopifnot(!anyNA(index))
  song$low_energy <- as.numeric(scale(raw$low_energy[index]))
  fixed_low$by_song[[name]] <- song
}
fixed_base <- collect_exp015_trial_differences(fixed, 1)
fixed_data <- collect_exp015_trial_differences(fixed_low, 1)
base_part <- rbind(
  participant_tests(fixed_base, "fixed_4sec_step_0.1sec"),
  participant_tests(list(trials = maximum$trials[c("participant_id", "song_id")],
                         delta = maximum$delta), "max_4sec_step_0.1sec")
)
saved_part <- read.csv("experiment/統計分析/exp018_0.1秒刻みの窓条件比較/statistics.csv")
check <- merge(base_part, saved_part, by = c("condition", "feature"))
stopifnot(nrow(check) == 82, max(abs(check$p_value.x - check$p_value.y)) < 1e-10)

max_by_song <- lapply(split(max_raw, max_raw$filename), function(d) {
  d <- d[order(d$tick), ]
  d$z <- as.numeric(scale(d$low_energy))
  d
})
max_delta <- vapply(seq_len(nrow(maximum$trials)), function(i) {
  trial <- maximum$trials[i, ]
  d <- max_by_song[[trial$filename]]
  error <- abs(d$window_end_sec - as.numeric(trial$selected_segment_end_sec))
  j <- which(error <= min(error) + 1e-9)[1]
  reference <- d$window_end_sec <= d$window_start_sec[j] + 1e-7 |
    d$window_start_sec >= d$window_end_sec[j] - 1e-7
  d$z[j] - mean(d$z[reference])
}, numeric(1))

add_test <- function(base, values, method) {
  t <- t.test(values)
  baseline <- data.frame(condition = base$condition, feature = base$feature,
                         method = method, mean_diff = base$mean_diff, ci_low = base$ci_low,
                         ci_high = base$ci_high, statistic = base$statistic, df = base$df,
                         p_value = base$p_value, p_bh_before = base$p_fdr)
  low <- data.frame(condition = base$condition[1], feature = "low_energy", method = method,
                    mean_diff = unname(t$estimate), ci_low = t$conf.int[1],
                    ci_high = t$conf.int[2], statistic = unname(t$statistic),
                    df = unname(t$parameter), p_value = t$p.value, p_bh_before = NA_real_)
  full <- rbind(baseline, low)
  full$p_bh_after <- p.adjust(full$p_value, "BH")
  full$changed <- with(full, (p_bh_before < .05) != (p_bh_after < .05))
  full
}

fixed_means <- aggregate(fixed_data$delta, list(fixed_data$trials$participant_id), mean)
max_means <- aggregate(max_delta, list(maximum$trials$participant_id), mean)
saved_song <- read.csv("experiment/統計分析/exp015_4秒固定窓の好み区間比較/statistics.csv")
song_conditions <- c("step_0.1sec" = 1, "step_1sec" = 10)
song_results <- lapply(names(song_conditions), function(label) {
  ticks <- song_conditions[[label]]
  baseline <- subset(saved_song, condition == label)
  reconstructed <- collect_exp015_trial_differences(fixed, ticks)$song_means
  p <- vapply(baseline$feature, function(f) t.test(reconstructed[, f])$p.value, numeric(1))
  stopifnot(max(abs(p - baseline$p_value)) < 1e-10)
  low <- collect_exp015_trial_differences(fixed_low, ticks)
  add_test(baseline, low$song_means[, "low_energy"], "曲単位")
})
result <- do.call(rbind, c(list(
  add_test(subset(base_part, condition == "fixed_4sec_step_0.1sec"), fixed_means$low_energy, "参加者単位"),
  add_test(subset(base_part, condition == "max_4sec_step_0.1sec"), max_means$x, "参加者単位")
), song_results))
write.csv(result, file.path(out, "statistics.csv"), row.names = FALSE)
print(subset(result, feature == "low_energy" | (!is.na(changed) & changed)), row.names = FALSE)
for (group in split(result, result$condition)) {
  cat(group$condition[1], sum(group$p_bh_before < .05, na.rm = TRUE), sum(group$p_bh_after < .05), "\n")
}

fixed_raw$plot_rms <- ave(fixed_raw$rms, fixed_raw$filename, FUN = function(x) as.numeric(scale(x)))
fixed_raw$plot_low <- ave(fixed_raw$low_energy, fixed_raw$filename, FUN = function(x) as.numeric(scale(x)))
chart <- ggplot(fixed_raw, aes(plot_rms, plot_low)) +
  geom_point(alpha = .14, size = .85, colour = "#22577A") +
  labs(title = "固定4秒窓の平均RMSと低エネルギー率",
       subtitle = sprintf("共通15曲・4,215窓・曲内ピアソン相関 %.3f", correlations$within_song_pearson[1]),
       x = "rms（曲内zスコア）", y = "low_energy（曲内zスコア）") +
  theme_minimal(base_size = 13)
ggsave(file.path(out, "pictures", "rms_correlation.png"), chart,
       device = ragg::agg_png, width = 7, height = 5, dpi = 160, bg = "white")
