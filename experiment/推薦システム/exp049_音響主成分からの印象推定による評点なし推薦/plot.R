library(ggplot2)

out_dir <- "experiment/推薦システム/exp049_音響主成分からの印象推定による評点なし推薦"
pic_dir <- file.path(out_dir, "pictures")
dir.create(pic_dir, showWarnings = FALSE, recursive = TRUE)

metrics <- read.csv(file.path(out_dir, "recommendation_metrics.csv"), stringsAsFactors = FALSE)

jp_font <- "Hiragino Sans"

save_jp_png <- function(plot_obj, dest_path, width, height, res = 180) {
  tmp <- tempfile(fileext = ".png")
  png(tmp, width = width, height = height, units = "in", res = res, type = "quartz", bg = "white")
  print(plot_obj)
  dev.off()
  ok <- file.copy(tmp, dest_path, overwrite = TRUE)
  unlink(tmp)
  if (!ok) stop(paste("Failed to copy plot to", dest_path))
}

# 図1: 音響PCA圧縮率別のNDCG@5比較（コサイン距離版＋比較基準）
show_models <- c(
  "ランダム基準(理論値)",
  "音響PCA(80%)のみ→曲全体",
  "生音響(41次元)→曲全体",
  "PCAなし(41次元)→8印象(cos)",
  "音響PCA(95%)→8印象(cos)",
  "音響PCA(90%)→8印象(cos)",
  "音響PCA(80%)→8印象(cos)"
)
cond_order <- c("単曲(今聴いた1曲)", "初期3曲", "初期5曲", "初期10曲")

sub <- metrics[metrics$model %in% show_models, ]
sub$model <- factor(sub$model, levels = rev(show_models))
sub$cond <- factor(sub$cond, levels = cond_order)
sub$group <- ifelse(
  sub$model == "音響PCA(80%)→8印象(cos)", "音響PCA(80%・5成分)→8印象",
  ifelse(grepl("音響PCA\\((90|95)", sub$model), "音響PCA(90%/95%)→8印象",
  ifelse(grepl("PCAなし", sub$model), "PCAなし(41次元)→8印象", "印象推定なし・ランダム"))
)

nopca_lines <- sub[sub$model == "PCAなし(41次元)→8印象(cos)", c("cond", "ndcg")]

p1 <- ggplot(sub, aes(x = ndcg, y = model, color = group)) +
  geom_vline(data = nopca_lines, aes(xintercept = ndcg), linetype = "dashed", color = "gray45", linewidth = 0.5) +
  geom_point(size = 3) +
  geom_text(aes(label = sprintf("%.4f", ndcg)), hjust = -0.18, size = 2.65, family = jp_font, show.legend = FALSE) +
  facet_wrap(~ cond, ncol = 4) +
  coord_cartesian(xlim = c(0.71, 0.845)) +
  scale_color_manual(
    values = c(
      "音響PCA(80%・5成分)→8印象" = "#1B9E77",
      "音響PCA(90%/95%)→8印象" = "#66A61E",
      "PCAなし(41次元)→8印象" = "#333333",
      "印象推定なし・ランダム" = "#D95F02"
    )
  ) +
  labs(
    title = "音響特徴量にPCAを適用した場合の評点なし推薦性能（NDCG@5）",
    subtitle = "破線はPCAなし(41次元)→8印象(cos)の基準値。音響PCA(80%)＝5主成分で初期3・5・10曲すべて向上",
    x = "NDCG@5（高いほど良い）",
    y = NULL,
    color = "手法区分",
    caption = "注：参加者単位5分割CV。PCAなしとの対応Wilcoxon検定は24比較のHolm法補正後p≧0.271（探索的傾向）。"
  ) +
  theme_minimal(base_family = jp_font, base_size = 10.5) +
  theme(
    legend.position = "bottom",
    panel.grid.minor = element_blank(),
    strip.text = element_text(face = "bold", size = 10.5),
    plot.caption = element_text(size = 8.2, color = "gray30")
  ) +
  guides(color = guide_legend(nrow = 2))

save_jp_png(p1, file.path(pic_dir, "ndcg_pca_comparison.png"), width = 13.2, height = 5.2)

# 図2: 初期曲数別のNDCG@5推移（PCA(80%)→8印象 vs PCAなし→8印象 vs 音響PCA(80%)のみ）
line_models <- c(
  "ランダム基準(理論値)",
  "音響PCA(80%)のみ→曲全体",
  "生音響(41次元)→曲全体",
  "PCAなし(41次元)→8印象(cos)",
  "音響PCA(80%)→8印象(cos)"
)
lsub <- metrics[metrics$model %in% line_models, ]
lsub$model <- factor(lsub$model, levels = line_models)
lsub$cond <- factor(lsub$cond, levels = cond_order)

p2 <- ggplot(lsub, aes(x = cond, y = ndcg, color = model, group = model)) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 3) +
  geom_text(aes(label = sprintf("%.4f", ndcg)), vjust = -0.8, size = 2.65, family = jp_font, show.legend = FALSE) +
  coord_cartesian(ylim = c(0.71, 0.83)) +
  scale_color_manual(
    values = c(
      "ランダム基準(理論値)" = "#999999",
      "音響PCA(80%)のみ→曲全体" = "#E7298A",
      "生音響(41次元)→曲全体" = "#D95F02",
      "PCAなし(41次元)→8印象(cos)" = "#333333",
      "音響PCA(80%)→8印象(cos)" = "#1B9E77"
    )
  ) +
  labs(
    title = "音響PCA(80%・5主成分)は「印象推定と組み合わせたとき」に大きく効く",
    subtitle = "音響PCAのみでは生音響を下回るが、PCA(80%)→8印象推定では初期3・5・10曲すべてで最高性能",
    x = "入力条件（ボタン押下あり曲の好み区間のみを使用・評点ゼロ）",
    y = "NDCG@5（高いほど良い）",
    color = "手法",
    caption = "注：条件ごとに評価候補集合が異なるため、各条件内での手法間比較として解釈する。"
  ) +
  theme_minimal(base_family = jp_font, base_size = 11) +
  theme(
    legend.position = "bottom",
    panel.grid.minor = element_blank(),
    plot.caption = element_text(size = 8.5, color = "gray30")
  ) +
  guides(color = guide_legend(nrow = 2))

save_jp_png(p2, file.path(pic_dir, "ndcg_pca_trajectory.png"), width = 10.5, height = 5.2)

cat("exp049 plots generated successfully.\n")
