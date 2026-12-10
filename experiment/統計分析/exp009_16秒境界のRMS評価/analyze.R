library(readxl)
library(ggplot2)

out <- "experiment/統計分析/exp009_16秒境界のRMS評価"
python <- Sys.getenv("RMS_PYTHON", ".venv/bin/python")
short_rms <- read.csv(pipe(paste(shQuote(python), shQuote(file.path(out, "measure_rms.py")))))
songs <- split(short_rms, short_rms$song)
stopifnot(length(songs) == 15, all(vapply(songs, nrow, integer(1)) == 80))
seam <- do.call(rbind, lapply(songs, function(song) {
  song <- song[order(song$midpoint), ]
  seam_index <- sum(song$midpoint < 16)
  jumps <- diff(song$dbfs)
  data.frame(jump_db = jumps[seam_index],
             within_song_percentile = mean(abs(jumps[-seam_index]) <= abs(jumps[seam_index])),
             typical_abs_jump_db = median(abs(jumps[-seam_index])))
}))

trials <- read_excel("datas/本実験データ_92名 (1).xlsx", col_types = "text")
trials <- subset(trials, song_type == "common" & has_press %in% c("TRUE", "1", "1.0"))
trials$filename <- sub("^common__", "", trials$song_id)
start <- as.numeric(trials$selected_segment_start_sec)
end <- as.numeric(trials$selected_segment_end_sec)
stopifnot(!anyNA(start), !anyNA(end))
audio <- read.csv("datas/acoustic_features_sliding_max4sec_step0_1sec.csv", fileEncoding = "UTF-8-BOM")
audio <- subset(audio, filename %in% trials$filename)
by_song <- lapply(split(audio, audio$filename), function(song) {
  song <- song[order(song$window_end_sec), ]
  song$z <- as.numeric(scale(song$rms))
  subset(song, abs(window_end_sec - round(window_end_sec)) <= 1e-5)
})
matches <- do.call(rbind, lapply(seq_len(nrow(trials)), function(i) {
  song <- by_song[[trials$filename[i]]]
  song[which.min(abs(song$window_end_sec - end[i])), c("window_start_sec","window_end_sec","z")]
}))

compare <- function(label, keep) {
  first <- keep & end <= 16
  second <- keep & end > 16
  early <- tapply(matches$z[first], trials$filename[first], mean)
  late <- tapply(matches$z[second], trials$filename[second], mean)
  stopifnot(identical(names(early), names(late)), length(early) == 15)
  test <- t.test(late, early, paired = TRUE)
  data.frame(condition = label, feature = "rms", method = "song_level_paired_t",
             estimate = unname(test$estimate), ci_low = test$conf.int[1], ci_high = test$conf.int[2],
             statistic = unname(test$statistic), df = unname(test$parameter), p_value = test$p.value,
             n_songs = length(early), n_first = sum(first), n_second = sum(second))
}

no_cross <- !(start < 16 & end > 16) &
  !(matches$window_start_sec < 16 & matches$window_end_sec > 16)
away <- (end <= 15 & matches$window_end_sec <= 15) |
  (start >= 17 & matches$window_start_sec >= 17)
stats <- rbind(compare("all", rep(TRUE, nrow(trials))),
               compare("exclude_crossing", no_cross),
               compare("leave_one_second_margin", away))
write.csv(stats, file.path(out, "statistics.csv"), row.names = FALSE)
print(stats)
print(summary(seam))
print(sum(seam$within_song_percentile >= .95))

chart <- ggplot(short_rms, aes(midpoint, dbfs)) +
  geom_vline(xintercept = 16, color = "#B24D2F", linetype = "dashed") +
  geom_line(color = "#16638A", linewidth = .5) +
  facet_wrap(~ song, ncol = 3, labeller = as_labeller(setNames(seq_along(songs), names(songs)))) +
  labs(title = "50 ms RMS around the 16 s boundary", x = "Time (s)", y = "RMS (dBFS)") +
  theme_minimal(base_size = 12)
ggsave(file.path(out, "pictures", "rms_boundary.png"), chart, width = 10, height = 9, dpi = 160, bg = "white")

stats$display_condition <- factor(stats$condition, levels = rev(stats$condition),
  labels = c("1 s guard band", "Exclude straddling windows", "All selected windows"))
ci_plot <- ggplot(stats, aes(estimate, display_condition)) +
  geom_vline(xintercept = 0, color = "grey55", linetype = "dashed") +
  geom_pointrange(aes(xmin = ci_low, xmax = ci_high), orientation = "y", color = "#16638A") +
  labs(title = "Sensitivity of the first-half vs second-half RMS difference",
       x = "Second half − first half (within-song z-score), 95% CI", y = NULL) +
  theme_minimal(base_size = 12)
ggsave(file.path(out, "pictures", "rms_sensitivity.png"), ci_plot, width = 9, height = 3.5, dpi = 160, bg = "white")
