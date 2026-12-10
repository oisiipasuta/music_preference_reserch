library(ggplot2)

out <- "experiment/統計分析/exp010_対応する4秒区間のRMS比較"
audio <- read.csv("datas/acoustic_features_sliding_max4sec_step0_1sec.csv",
                  fileEncoding = "UTF-8-BOM")
common <- subset(audio, startsWith(source_path, "music_wav/common/"))
stopifnot(length(unique(common$source_path)) == 15)
windows <- subset(common, window_sec == 4 & window_start_sec %in% c(0:12, 16:28))
stopifnot(nrow(windows) == 15 * 26, !anyDuplicated(windows[c("source_path", "window_start_sec")]),
          all(is.finite(windows$rms)), all(windows$window_end_sec == windows$window_start_sec + 4))
early <- subset(windows, window_start_sec <= 12, c(source_path, window_start_sec, rms))
late <- subset(windows, window_start_sec >= 16, c(source_path, window_start_sec, rms))
late$window_start_sec <- late$window_start_sec - 16
pairs <- merge(early, late, by = c("source_path", "window_start_sec"), suffixes = c("_early", "_late"))
stopifnot(nrow(pairs) == nrow(early), nrow(pairs) == nrow(late))

compare <- function(label, data) {
  by_song <- aggregate(cbind(rms_early, rms_late) ~ source_path, data, mean)
  test <- t.test(by_song$rms_late, by_song$rms_early, paired = TRUE)
  data.frame(condition = label, feature = "rms", method = "song_level_paired_t",
             first_mean = mean(by_song$rms_early), second_mean = mean(by_song$rms_late),
             estimate = unname(test$estimate), ci_low = test$conf.int[1], ci_high = test$conf.int[2],
             statistic = unname(test$statistic), df = unname(test$parameter),
             p_value = test$p.value, n_songs = nrow(by_song), windows_per_half_per_song = nrow(data) / nrow(by_song))
}
starts <- c(0, 4, 8, 12)
labels <- sprintf("%d–%d s vs %d–%d s", starts, starts + 4, starts + 16, starts + 20)
overall <- compare("Four non-overlapping windows", subset(pairs, window_start_sec %in% starts))
sensitivity <- compare("Thirteen windows, 1 s step", pairs)
phase <- do.call(rbind, lapply(seq_along(starts), function(i) {
  compare(labels[i], subset(pairs, window_start_sec == starts[i]))
}))
phase$p_holm <- p.adjust(phase$p_value, "holm")
overall$p_holm <- sensitivity$p_holm <- NA_real_
result <- rbind(overall, phase, sensitivity)
write.csv(result, file.path(out, "statistics.csv"), row.names = FALSE, na = "")
print(result, row.names = FALSE)

result$condition <- factor(result$condition, levels = rev(result$condition))
plot <- ggplot(result, aes(estimate, condition)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "grey55") +
  geom_pointrange(aes(xmin = ci_low, xmax = ci_high), orientation = "y", color = "#16638A") +
  labs(title = "RMS in matched four-second windows", y = NULL,
       x = "Second half − first half (RMS), 95% CI") +
  theme_minimal(base_size = 12)
ggsave(file.path(out, "pictures", "confidence_intervals.png"), plot,
       width = 9, height = 4.5, dpi = 160, bg = "white")
