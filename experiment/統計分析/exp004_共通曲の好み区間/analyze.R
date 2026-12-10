library(readxl)
library(lme4)
library(ggplot2)

# Run from the repository root.
args <- commandArgs(trailingOnly = TRUE)
within_song_z <- identical(args, "--fdr-within-song")
exclude_pressed <- within_song_z || identical(args, "--exclude-own-presses")
stopifnot(length(args) == 0 || exclude_pressed)
out <- if (within_song_z) "experiment/統計分析/exp006_好み区間のFDR検証" else if (exclude_pressed)
  "experiment/統計分析/exp005_本人の押下区間を除いた比較" else
  "experiment/統計分析/exp004_共通曲の好み区間"
workbook <- "datas/本実験データ_92名 (1).xlsx"
sheet <- "除外後データ"
column_types <- c(participant_id = "text", song_id = "text", song_type = "text",
                  is_practice = "logical", has_press = "logical",
                  selected_segment_start_sec = "numeric", selected_segment_end_sec = "numeric",
                  selected_segment_duration_sec = "numeric")
headers <- names(read_excel(workbook, sheet = sheet, n_max = 0))
if (exclude_pressed) {
  column_types <- c(column_types, press_time_sec_history = "text", press_count = "numeric",
                    selected_audio_time_sec = "numeric", selected_segment_rule = "text")
}
stopifnot(all(names(column_types) %in% headers))
types <- unname(column_types[headers])
types[is.na(types)] <- "skip"
trials <- read_excel(workbook, sheet = sheet, col_types = types)
trials <- subset(trials, !is_practice & song_type == "common" & has_press == 1)
windows <- read.csv("datas/acoustic_features_sliding_max4sec_step0_1sec.csv",
                    fileEncoding = "UTF-8-BOM")
windows <- subset(windows, startsWith(source_path, "music_wav/common/") & window_sec == 4)
features <- setdiff(names(windows), c("filename", "source_path", "window_start_sec",
                                     "window_end_sec", "window_sec"))
windows$song <- tools::file_path_sans_ext(basename(windows$source_path))
trials$song <- sub("^common__", "", trials$song_id)
trials$tick <- round(10 * trials$selected_segment_end_sec)
window_keys <- paste(windows$song, round(10 * windows$window_end_sec))
idx <- match(paste(trials$song, trials$tick), window_keys)
stopifnot(!anyDuplicated(window_keys), !anyNA(idx), all(trials$selected_segment_duration_sec == 4),
          all(abs(windows$window_end_sec[idx] - trials$selected_segment_end_sec) <= .050001),
          all(abs(windows$window_start_sec[idx] - trials$selected_segment_start_sec) <= .050001),
          all(is.finite(as.matrix(windows[features]))),
          !anyDuplicated(trials[c("participant_id", "song")]))

reference <- lapply(trials$song, function(song) which(windows$song == song))
if (exclude_pressed) {
  overlaps <- function(rows, start, end) {
    vapply(rows, function(i) any(windows$window_start_sec[i] < end - 1e-9 &
                                  windows$window_end_sec[i] > start + 1e-9), logical(1))
  }
  shared_counts <- sapply(unique(trials$song), function(song) {
    rows <- trials$song == song
    sum(!overlaps(which(windows$song == song), trials$selected_segment_start_sec[rows],
                  trials$selected_segment_end_sec[rows]))
  })
  times <- lapply(strsplit(trials$press_time_sec_history, ";", fixed = TRUE), as.numeric)
  stopifnot(all(lengths(times) == trials$press_count),
            all(is.finite(unlist(times))),
            all(trials$selected_segment_rule == "pre_4sec"),
            all(abs(pmax(0, trials$selected_audio_time_sec - 4) -
                    trials$selected_segment_start_sec) < 1e-6),
            all(vapply(seq_len(nrow(trials)), function(i)
              any(abs(times[[i]] - trials$selected_audio_time_sec[i]) < 1e-6), logical(1))))
  reference <- lapply(seq_len(nrow(trials)), function(i) {
    start <- pmax(0, times[[i]] - 4)
    rows <- reference[[i]]
    # Also exclude the actual CSV window used for the selected observation.
    blocked_start <- c(start, windows$window_start_sec[idx[i]])
    blocked_end <- c(start + 4, windows$window_end_sec[idx[i]])
    keep <- !overlaps(rows, blocked_start, blocked_end)
    stopifnot(!idx[i] %in% rows[keep])
    rows[keep]
  })
  cat(sprintf("Shared reference: %d windows across %d songs. Own-press reference window counts: %s\n",
              sum(shared_counts), sum(shared_counts > 0),
              paste(summary(lengths(reference)), collapse = ", ")))
  eligible <- lengths(reference) > 0
  cat(sprintf("Excluded trials with no reference: %d\n", sum(!eligible)))
  stopifnot(any(eligible))
  trials <- trials[eligible, ]
  idx <- idx[eligible]
  reference <- reference[eligible]
}
results <- lapply(features, function(feature) {
  values <- windows[[feature]]
  baseline <- vapply(reference, function(rows) mean(values[rows]), numeric(1))
  difference <- values[idx] - baseline
  scale <- sd(values)
  if (within_song_z) {
    song_sd <- tapply(values, windows$song, sd)
    stopifnot(all(is.finite(song_sd)), all(song_sd > 0))
    difference <- difference / unname(song_sd[trials$song])
    scale <- 1
  }
  stopifnot(scale > 0)
  participant_mean <- tapply(difference, trials$participant_id, mean)
  paired <- t.test(participant_mean)
  data <- data.frame(delta = unname(difference / scale),
                     participant = factor(trials$participant_id), song = factor(trials$song))
  fit <- lmer(delta ~ 1 + (1 | participant) + (1 | song), data, REML = FALSE)
  # With an intercept fixed at zero the same model represents the null.
  null <- lmer(delta ~ 0 + (1 | participant) + (1 | song), data, REML = FALSE)
  stat <- max(0, 2 * as.numeric(logLik(fit) - logLik(null)))
  beta <- unname(fixef(fit)[1])
  interval <- beta + c(-1, 1) * qnorm(.975) * sqrt(vcov(fit)[1, 1])
  effect <- c(unname(paired$estimate), beta * scale)
  intervals <- rbind(paired$conf.int[1:2], interval * scale)
  data.frame(feature, method = c("paired_t_participant", "crossed_mixed"),
             estimate = effect, ci_low = intervals[,1], ci_high = intervals[,2],
             estimate_sd = effect / scale, ci_low_sd = intervals[,1] / scale,
             ci_high_sd = intervals[,2] / scale,
             statistic = c(unname(paired$statistic), stat),
             statistic_type = c("t", "likelihood_ratio_chi_square"),
             df = c(unname(paired$parameter), 1),
             p = c(paired$p.value, pchisq(stat, 1, lower.tail = FALSE)),
             singular_fit = c(NA, isSingular(fit)),
             convergence_warning = c(NA, any(fit@optinfo$conv$opt != 0) ||
               any(grepl("failed|unable|degenerate", fit@optinfo$conv$lme4$messages))),
             n_trials = nrow(trials), n_participants = length(participant_mean),
             n_songs = length(unique(trials$song)))
})
results <- do.call(rbind, results)
results$p_holm <- ave(results$p, results$method, FUN = function(x) p.adjust(x, "holm"))
if (within_song_z) results$p_fdr_bh <- ave(results$p, results$method, FUN = function(x) p.adjust(x, "BH"))
write.csv(results, file.path(out, "statistics.csv"), row.names = FALSE, na = "")
plot_data <- results
plot_data$feature <- factor(plot_data$feature, levels = rev(features))
plot_data$method <- factor(plot_data$method, levels = c("paired_t_participant", "crossed_mixed"),
                           labels = c("Participant-level paired t-test", "Participant + song mixed model"))
chart <- ggplot(plot_data, aes(estimate_sd, feature, color = method)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "grey55") +
  geom_pointrange(aes(xmin = ci_low_sd, xmax = ci_high_sd), orientation = "y",
                  position = position_dodge(width = .65), linewidth = .35) +
  scale_color_manual(values = c("#16638A", "#B24D2F")) +
  labs(title = "Preferred segments in common songs",
       subtitle = if (exclude_pressed) "Selected window minus same-song mean excluding overlap with own presses" else
         "Selected 4-second window minus its song's mean across all 4-second windows",
       x = if (within_song_z) "Within-song z-score difference with pointwise 95% CI" else
         "Estimated difference (in SD units) with pointwise 95% CI",
       y = NULL, color = NULL) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "top", panel.grid.major.y = element_blank(),
        plot.title = element_text(face = "bold"))
if (within_song_z) {
  chart <- chart + aes(shape = p_fdr_bh < .05) +
    scale_shape_manual(values = c(1, 16), labels = c("q >= 0.05", "q < 0.05"), name = "BH FDR")
}
ggsave(file.path(out, "pictures", "confidence_intervals.png"), chart,
       width = 10, height = 12, dpi = 160, bg = "white")
cat(sprintf("Trials %d | participants %d | songs %d | reference windows %d | features %d\n",
            nrow(trials), length(unique(trials$participant_id)),
            length(unique(trials$song)), nrow(windows), length(features)))
