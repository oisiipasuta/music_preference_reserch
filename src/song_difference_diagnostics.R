save_song_difference_diagnostics <- function(song_means, out, analysis_label) {
  features <- colnames(song_means)
  stopifnot(is.matrix(song_means), nrow(song_means) == 15L, length(features) == 41L,
            all(is.finite(song_means)))
  points <- data.frame(
    song_number = rep(seq_len(nrow(song_means)), times = length(features)),
    feature = factor(rep(features, each = nrow(song_means)), levels = features),
    difference = as.vector(song_means)
  )
  subtitle <- sprintf("%s・共通曲%d曲・%d音響特徴量",
                      analysis_label, nrow(song_means), length(features))
  style <- ggplot2::theme_minimal(base_size = 12) +
    ggplot2::theme(plot.title = ggplot2::element_text(face = "bold"),
                   panel.grid.minor = ggplot2::element_blank(),
                   panel.spacing = grid::unit(12, "pt"),
                   strip.background = ggplot2::element_rect(fill = "#edf2f6", color = NA),
                   strip.text = ggplot2::element_text(size = 10, face = "bold"),
                   plot.caption = ggplot2::element_text(hjust = 0),
                   plot.margin = ggplot2::margin(14, 16, 14, 14))

  differences <- ggplot2::ggplot(points, ggplot2::aes(song_number, difference)) +
    ggplot2::geom_hline(yintercept = 0, linetype = "dashed", color = "grey55") +
    ggplot2::geom_point(color = "#255987", size = 1.9) +
    ggplot2::facet_wrap(ggplot2::vars(feature), ncol = 6) +
    ggplot2::scale_x_continuous(breaks = c(1, 5, 10, 15)) +
    ggplot2::labs(title = "曲ごとの好み区間と非選択区間の平均差", subtitle = subtitle,
                  x = "曲番号（音源名順）", y = "曲ごとの平均差（曲内zスコア）") +
    style

  qq <- ggplot2::ggplot(points, ggplot2::aes(sample = difference)) +
    ggplot2::stat_qq_line(color = "grey45", linewidth = 0.5) +
    ggplot2::stat_qq(color = "#255987", size = 1.9) +
    ggplot2::facet_wrap(ggplot2::vars(feature), ncol = 6, scales = "free_y") +
    ggplot2::scale_x_continuous(breaks = c(-1, 0, 1)) +
    ggplot2::labs(title = "曲ごとの平均差の正規Q–Qプロット", subtitle = subtitle,
                  x = "標準正規分布の理論分位点", y = "曲ごとの平均差（曲内zスコア）",
                  caption = "直線は第1・第3四分位点を通る基準線。縦軸の目盛りは特徴量ごとに異なる。") +
    style

  pictures <- file.path(out, "pictures")
  dir.create(pictures, showWarnings = FALSE)
  ggplot2::ggsave(file.path(pictures, "song_mean_differences.png"), differences,
                  device = ragg::agg_png, width = 15, height = 12.5, dpi = 170, bg = "white")
  ggplot2::ggsave(file.path(pictures, "song_mean_differences_qq.png"), qq,
                  device = ragg::agg_png, width = 15, height = 12.5, dpi = 170, bg = "white")
}
