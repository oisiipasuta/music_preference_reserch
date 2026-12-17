library(ggplot2)
source("src/common_song_trials.R")

trials <- read_common_song_trials()
pressed <- subset(trials, has_press == "TRUE")
times <- lapply(strsplit(pressed$press_time_sec_history, ";", fixed = TRUE), as.numeric)
stopifnot(all(lengths(times) == pressed$press_count),
          all(trials$press_count[trials$has_press == "FALSE"] == 0))
presses <- data.frame(song = rep(pressed$song, lengths(times)),
                      second = unlist(times, use.names = FALSE))
stopifnot(all(is.finite(presses$second)),
          all(presses$second >= 0 & presses$second <= 32))

seconds <- 0:31
presses$bin <- pmin(floor(presses$second), 31L)
counts <- as.data.frame(table(
  曲 = factor(presses$song, levels = sort(unique(trials$song))),
  秒 = factor(presses$bin, levels = seconds)
))
labels <- levels(counts$曲)
labels <- sub("_山型([0-9]+)_", "_アーチ型\\1_", labels)
labels <- sub("_一定([0-9]+)_", "_同一音連打型\\1_", labels)
labels <- sub("_上昇([0-9]+)_", "_上昇型\\1_", labels)
labels <- sub("_下降([0-9]+)_", "_下降型\\1_", labels)
stopifnot(!anyDuplicated(labels))
levels(counts$曲) <- labels
counts$midpoint <- seconds[as.integer(counts$秒)] + 0.5
stopifnot(sum(counts$Freq) == sum(trials$press_count))

plot <- ggplot(counts, aes(midpoint, Freq)) +
  geom_col(width = 0.92, fill = "#255987") +
  facet_wrap(vars(曲), ncol = 3) +
  scale_x_continuous(breaks = seq(0, 32, by = 8), limits = c(0, 32),
                     expand = expansion(mult = 0)) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.08))) +
  labs(title = "共通曲ごとの押下時刻の分布",
       subtitle = sprintf("共通曲%d曲・%d名・計%s回の押下を1秒ごとに集計",
                          nlevels(counts$曲), length(unique(trials$participant_id)),
                          format(sum(counts$Freq), big.mark = ",")),
       x = "再生時刻（秒）", y = "押下回数（回）") +
  theme_minimal(base_size = 12) +
  theme(plot.title = element_text(face = "bold"),
        panel.grid.minor = element_blank(),
        panel.grid.major.x = element_blank(),
        panel.spacing.x = grid::unit(18, "pt"),
        panel.spacing.y = grid::unit(10, "pt"),
        strip.background = element_rect(fill = "#edf2f6", color = NA),
        strip.text = element_text(face = "bold", margin = margin(6, 2, 6, 2)),
        plot.margin = margin(14, 16, 14, 14))

ggsave("experiment/統計分析/exp012_好み区間の発生傾向/pictures/press_count_histogram_melody_types.png",
       plot, device = ragg::agg_png, width = 12, height = 10, dpi = 165, bg = "white")
cat(sprintf("%d曲・%d試行・%d回の押下を集計\n",
            nlevels(counts$曲), nrow(trials), sum(counts$Freq)))
