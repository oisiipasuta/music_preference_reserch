library(ggplot2)
source("src/common_song_trials.R")

out <- "experiment/統計分析/exp015_4秒固定窓の好み区間比較"
input <- "datas/acoustic_features_fixed4sec_step0_1sec_experiment60_2026-11-19.csv"
trials <- subset(read_common_song_trials(), has_press == "TRUE")
audio <- read.csv(input, fileEncoding = "UTF-8-BOM")
windows <- audio[audio$filename %in% trials$song, ]
starts <- (0:280) / 10
stopifnot(setequal(windows$filename, trials$song), all(windows$window_sec == 4))

count_matches <- function(song, song_trials, tolerance) {
  errors <- abs(outer(song_trials$selected_segment_end_sec, song$window_end_sec, "-"))
  nearest <- apply(errors, 1, function(error) which(error <= min(error) + 1e-9)[1])
  stopifnot(all(abs(song_trials$selected_segment_end_sec - song$window_end_sec[nearest]) <= tolerance),
            all(abs(song_trials$selected_segment_start_sec - song$window_start_sec[nearest]) <= tolerance))
  tabulate(nearest, nbins = nrow(song))
}

four_second_starts <- seq(0, 28, by = 4)
counts_by_song <- lapply(split(trials, trials$song), function(song_trials) {
  song <- windows[windows$filename == song_trials$song[1], ]
  song <- song[order(song$window_start_sec), ]
  stopifnot(isTRUE(all.equal(song$window_start_sec, starts)),
            all(abs(song$window_end_sec - song$window_start_sec - 4) < 1e-8))
  disjoint <- song[match(four_second_starts, song$window_start_sec), ]
  list(sliding = count_matches(song, song_trials, 0.050001),
       disjoint = count_matches(disjoint, song_trials, 2.000001))
})

counts <- data.frame(start = starts, count = Reduce("+", lapply(counts_by_song, "[[", "sliding")))
stopifnot(sum(counts$count) == nrow(trials))
first_count <- counts$count[1]
first_label <- sprintf("0〜4秒の窓  %d件（%.1f%%）", first_count, 100 * first_count / nrow(trials))

plot <- ggplot(counts, aes(start, count)) +
  geom_col(width = 0.09, fill = "#255987") +
  geom_col(data = counts[1, ], width = 0.09, fill = "#AD3027") +
  annotate("point", x = 0, y = first_count, color = "#AD3027", size = 2.6) +
  annotate("text", x = 0.65, y = first_count, label = first_label, hjust = 0,
           color = "#8C261F", fontface = "bold", size = 4.5) +
  scale_x_continuous(breaks = seq(0, 28, by = 4), expand = expansion(add = c(0.35, 0.35))) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.11))) +
  labs(title = "4秒固定窓ごとの好み区間の件数",
       subtitle = sprintf("共通曲%d曲・好み区間%d件・窓の刻み0.1秒",
                          length(counts_by_song), nrow(trials)),
       x = "4秒窓の開始時刻（秒）", y = "好み区間の件数",
       caption = "各好み区間を終了時刻が最も近い窓に割り当てた。再生開始4秒未満の最終押下は記録上0〜4秒の区間に対応する。") +
  theme_minimal(base_size = 13) +
  theme(plot.title = element_text(face = "bold"),
        panel.grid.minor = element_blank(),
        panel.grid.major.x = element_blank(),
        plot.caption = element_text(hjust = 0, margin = margin(t = 12)),
        plot.margin = margin(14, 18, 14, 14))

ggsave(file.path(out, "pictures", "preferred_window_counts.png"), plot,
       device = ragg::agg_png, width = 11, height = 6.2, dpi = 165, bg = "white")
cat(sprintf("0〜4秒: %d件 | 全窓: %d件 | 他の窓の最大: %d件\n",
            first_count, sum(counts$count), max(counts$count[-1])))

disjoint <- data.frame(start = four_second_starts,
                       count = Reduce("+", lapply(counts_by_song, "[[", "disjoint")))
stopifnot(sum(disjoint$count) == nrow(trials))
disjoint$midpoint <- disjoint$start + 2
disjoint$interval <- sprintf("%d〜%d", disjoint$start, disjoint$start + 4)
histogram <- ggplot(disjoint, aes(midpoint, count)) +
  geom_col(aes(fill = start == 0), width = 4, color = "white", linewidth = 0.4) +
  geom_text(aes(label = count), vjust = -0.55, size = 4) +
  scale_fill_manual(values = c("TRUE" = "#AD3027", "FALSE" = "#255987"), guide = "none") +
  scale_x_continuous(breaks = disjoint$midpoint, labels = disjoint$interval,
                     expand = expansion(add = 0.2)) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.13))) +
  labs(title = "好み区間の分布（4秒間隔）",
       subtitle = sprintf("共通曲%d曲・好み区間%d件・重ならない8つの固定窓",
                          length(counts_by_song), nrow(trials)),
       x = "再生時間の区間（秒）", y = "好み区間の件数",
       caption = "各好み区間を終了時刻が最も近い固定窓に割り当てた。") +
  theme_minimal(base_size = 13) +
  theme(plot.title = element_text(face = "bold"),
        panel.grid.minor = element_blank(),
        panel.grid.major.x = element_blank(),
        plot.caption = element_text(hjust = 0, margin = margin(t = 12)),
        plot.margin = margin(14, 18, 14, 14))

ggsave(file.path(out, "pictures", "preferred_window_histogram_4sec.png"), histogram,
       device = ragg::agg_png, width = 9, height = 5.4, dpi = 165, bg = "white")
print(disjoint[c("interval", "count")], row.names = FALSE)

by_song <- do.call(rbind, lapply(names(counts_by_song), function(song) {
  data.frame(song = song, start = disjoint$start, midpoint = disjoint$midpoint,
             count = counts_by_song[[song]]$disjoint)
}))
expected_song_totals <- table(trials$song)
observed_song_totals <- tapply(by_song$count, by_song$song, sum)
stopifnot(all(observed_song_totals[names(expected_song_totals)] == expected_song_totals),
          all(tapply(by_song$count, by_song$start, sum) == disjoint$count))

song_histograms <- (histogram %+% by_song) +
  facet_wrap(vars(song), ncol = 3) +
  expand_limits(y = max(by_song$count) + 3) +
  labs(title = "曲別の好み区間の分布（4秒間隔）") +
  theme(panel.spacing.x = grid::unit(18, "pt"),
        panel.spacing.y = grid::unit(10, "pt"),
        axis.text.x = element_text(size = 9),
        strip.background = element_rect(fill = "#edf2f6", color = NA),
        strip.text = element_text(face = "bold", margin = margin(6, 2, 6, 2)))

ggsave(file.path(out, "pictures", "preferred_window_histogram_4sec_by_song.png"), song_histograms,
       device = ragg::agg_png, width = 14, height = 10, dpi = 165, bg = "white")
