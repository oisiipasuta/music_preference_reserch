library(ggplot2)
source("src/common_song_trials.R")
source("src/fixed_song_windows.R")

out <- "experiment/統計分析/exp020_好み区間と楽曲全体の印象"
rating_labels <- c(bright_dark = "明るい／暗い", smooth_rough = "滑らか／粗い",
                   rich_thin = "豊か／貧弱", clear_muddy = "澄んだ／濁った",
                   intense_calm = "激しい／穏やか", heavy_light = "重い／軽い",
                   soft_hard = "柔らかい／硬い", thick_thin = "厚い／薄い",
                   like_dislike = "好き／嫌い")
ratings <- names(rating_labels)
all_trials <- read_common_song_trials(ratings)
trials <- subset(all_trials, has_press == "TRUE")
trials[ratings] <- lapply(trials[ratings], as.numeric)
stopifnot(all(as.matrix(trials[ratings]) %in% 1:7))

fixed <- read_fixed_song_windows(trials$song)
windows <- fixed$windows
features <- fixed$features
matched <- match_fixed_song_windows(trials, windows)
errors <- matched$errors
acoustics <- as.matrix(windows[matched$rows, features])
impressions <- as.matrix(trials[ratings])

# Remove both additive effects jointly because the pressed-trial design is unbalanced.
ranked <- apply(cbind(acoustics, impressions), 2, rank, ties.method = "average")
design <- model.matrix(~ factor(participant_id) + factor(song_id), trials)
residual_ranks <- qr.resid(qr(design), ranked)
raw <- cor(acoustics, impressions, method = "spearman")
adjusted <- cor(residual_ranks[, features], residual_ranks[, ratings])
stopifnot(all(is.finite(raw)), all(is.finite(adjusted)))

raw_name <- "Spearmanの順位相関"
adjusted_name <- "参加者・楽曲を調整した順位相関"
correlation_rows <- function(values, method) {
  pairs <- expand.grid(feature = features, impression = ratings, stringsAsFactors = FALSE)
  data.frame(method = method, pairs, correlation = as.vector(values),
             n_trials = nrow(trials), n_participants = length(unique(trials$participant_id)),
             n_songs = length(unique(trials$song_id)), statistic = NA_real_, p_value = NA_real_)
}
results <- rbind(correlation_rows(raw, raw_name), correlation_rows(adjusted, adjusted_name))
write.csv(results, file.path(out, "statistics.csv"), row.names = FALSE, na = "")

plot_theme <- theme_minimal(base_size = 12, base_family = "Hiragino Sans") +
  theme(plot.title = element_text(face = "bold"), plot.caption = element_text(hjust = 0),
        plot.margin = margin(14, 18, 14, 14), panel.grid.minor = element_blank())
picture_dir <- file.path(out, "pictures")
dir.create(picture_dir, showWarnings = FALSE)
save_plot <- function(filename, chart, width, height) {
  ggsave(file.path(picture_dir, filename), chart, device = ragg::agg_png,
         width = width, height = height, dpi = 155, bg = "white")
}

heatmap <- transform(results,
                     feature = factor(feature, levels = rev(features)),
                     impression = factor(impression, levels = ratings),
                     method = factor(method, levels = c(raw_name, adjusted_name)))
largest <- max(abs(results$correlation))
limit <- ceiling(largest * 10) / 10
heatmap_chart <- ggplot(heatmap, aes(impression, feature, fill = correlation)) +
  geom_tile(color = "white", linewidth = 0.3) +
  facet_wrap(vars(method), nrow = 1) +
  scale_x_discrete(labels = rating_labels, position = "top") +
  scale_fill_gradient2(low = "#285D98", mid = "#F8F7F3", high = "#A43125",
                       midpoint = 0, limits = c(-limit, limit),
                       breaks = seq(-limit, limit, length.out = 5)) +
  labs(title = "好み区間の音響特徴量と楽曲全体の印象",
       subtitle = sprintf("共通%d曲・押下あり%d試行・41特徴量 × 9評定項目",
                          length(unique(trials$song_id)), nrow(trials)),
       x = NULL, y = NULL, fill = "相関係数",
       caption = "正の相関は、特徴量が高いほど記録上の評定値も大きい傾向を示す。") +
  plot_theme +
  theme(panel.grid = element_blank(), axis.text.x = element_text(angle = 58, hjust = 0),
        axis.text.y = element_text(size = 9), strip.text = element_text(face = "bold"),
        panel.spacing = grid::unit(12, "pt"), legend.position = "bottom")
save_plot("correlations.png", heatmap_chart, 13, 12)

top_pairs <- function(values) {
  indices <- apply(abs(values), 2, which.max)
  data.frame(feature = features[indices], impression = ratings,
             correlation = values[cbind(indices, seq_along(ratings))])
}

plot_top_pairs <- function(values, x, y, residual = FALSE) {
  pairs <- top_pairs(values)
  panels <- sprintf("%s\n%s  相関係数 %+.2f",
                    rating_labels[pairs$impression], pairs$feature, pairs$correlation)
  points <- do.call(rbind, lapply(seq_len(nrow(pairs)), function(i) {
    data.frame(x = x[, pairs$feature[i]], y = y[, pairs$impression[i]], panel = panels[i])
  }))
  points$panel <- factor(points$panel, levels = panels)
  chart <- ggplot(points, aes(x, y)) +
    geom_point(color = "#285D82", alpha = 0.22, size = 1.05) +
    facet_wrap(vars(panel), ncol = 3, scales = "free_x") +
    plot_theme +
    theme(strip.text = element_text(face = "bold"), panel.spacing = grid::unit(14, "pt"))
  if (residual) {
    chart + geom_smooth(method = "lm", formula = y ~ x, se = FALSE,
                        color = "#A43125", linewidth = 0.55) +
      labs(title = "参加者・楽曲を調整した好み区間と印象の関係",
           subtitle = "評定項目ごとに絶対値が最大の調整後相関を表示",
           x = "好み区間の特徴量の順位残差", y = "楽曲全体の評定の順位残差",
           caption = "各点は1試行。直線は散布の傾向を表す。パネルによって横軸の目盛りが異なる。")
  } else {
    chart + scale_y_continuous(breaks = 1:7) +
      labs(title = "好み区間の特徴量と楽曲全体の評定の散布図",
           subtitle = "評定項目ごとに絶対値が最大のSpearman順位相関を表示",
           x = "好み区間の特徴量（元の尺度）", y = "楽曲全体の評定値（1〜7）",
           caption = "各点は1試行。点の重なりで色が濃くなる。パネルによって横軸の単位と目盛りが異なる。")
  }
}
save_plot("scatter_raw.png", plot_top_pairs(raw, acoustics, impressions), 12, 9)
save_plot("scatter_adjusted.png",
          plot_top_pairs(adjusted, residual_ranks, residual_ranks, residual = TRUE), 12, 9)

cat(sprintf("共通曲試行 %d、押下あり %d、参加者 %d、楽曲 %d、最大照合誤差 %.6f 秒\n",
            nrow(all_trials), nrow(trials), length(unique(trials$participant_id)),
            length(unique(trials$song_id)), max(errors)))
