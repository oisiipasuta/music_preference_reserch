library(ggplot2)

out_dir <- "experiment/推薦システム/exp050_未知曲に対する音響PCA印象推薦の汎化評価"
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

model_order <- c(
  "ランダム基準(理論値)",
  "生音響(41次元)→未知曲",
  "未知曲: 音響PCA(80%)→8印象(euc)",
  "未知曲: PCAなし(41次元)→8印象(cos)",
  "参考(既知曲): 音響PCA(80%)→8印象(cos)",
  "未知曲: 音響PCA(80%)→8印象(cos)"
)
cond_order <- c("単曲(今聴いた1曲)", "初期3曲", "初期5曲", "初期10曲")

metrics$model <- factor(metrics$model, levels = rev(model_order))
metrics$cond <- factor(metrics$cond, levels = cond_order)
metrics$group <- ifelse(
  metrics$model == "未知曲: 音響PCA(80%)→8印象(cos)", "提案：未知曲・音響PCA(80%)→8印象(cos)",
  ifelse(grepl("参考\\(既知曲\\)", metrics$model), "参考：既知曲条件（汎化ギャップ比較）",
  ifelse(grepl("未知曲:", metrics$model), "未知曲・他の印象推薦条件", "ランダム・生音響基準"))
)

raw_lines <- metrics[metrics$model == "生音響(41次元)→未知曲", c("cond", "ndcg")]

p1 <- ggplot(metrics, aes(x = ndcg, y = model, color = group)) +
  geom_vline(data = raw_lines, aes(xintercept = ndcg), linetype = "dashed", color = "#D95F02", linewidth = 0.5) +
  geom_point(size = 3) +
  geom_text(aes(label = sprintf("%.4f", ndcg)), hjust = -0.18, size = 2.65, family = jp_font, show.legend = FALSE) +
  facet_wrap(~ cond, ncol = 4) +
  coord_cartesian(xlim = c(0.765, 0.892)) +
  scale_color_manual(
    values = c(
      "提案：未知曲・音響PCA(80%)→8印象(cos)" = "#1B9E77",
      "参考：既知曲条件（汎化ギャップ比較）" = "#377EB8",
      "未知曲・他の印象推薦条件" = "#66A61E",
      "ランダム・生音響基準" = "#D95F02"
    )
  ) +
  labs(
    title = "完全未知曲（非共通15曲）に対する評点なし推薦の汎化性能（NDCG@5）",
    subtitle = "橙破線＝生音響(41次元)。未知曲でも音響PCA(80%)→8印象(cos)が生音響を全4条件で有意に上回る",
    x = "NDCG@5（高いほど良い）",
    y = NULL,
    color = "手法区分",
    caption = "注：未知参加者×未知候補曲（5分割CV）。生音響に対する対応Wilcoxon検定は全4条件でHolm法16比較補正後 p<0.01（p=0.0090 / 0.0025 / 0.0020 / 0.00085）。"
  ) +
  theme_minimal(base_family = jp_font, base_size = 10.5) +
  theme(
    legend.position = "bottom",
    panel.grid.minor = element_blank(),
    strip.text = element_text(face = "bold", size = 10.5),
    plot.caption = element_text(size = 8.0, color = "gray30")
  ) +
  guides(color = guide_legend(nrow = 2))

save_jp_png(p1, file.path(pic_dir, "unseen_ndcg_comparison.png"), width = 13.5, height = 5.2)

# 図2: 上位5曲平均実評点の比較（未知曲 vs 既知曲 vs 生音響 vs ランダム）
key_models <- c(
  "ランダム基準(理論値)",
  "生音響(41次元)→未知曲",
  "参考(既知曲): 音響PCA(80%)→8印象(cos)",
  "未知曲: 音響PCA(80%)→8印象(cos)"
)
sub2 <- metrics[metrics$model %in% key_models, ]
sub2$model <- factor(sub2$model, levels = key_models)

p2 <- ggplot(sub2, aes(x = cond, y = top5, color = model, group = model)) +
  geom_line(linewidth = 0.95) +
  geom_point(size = 3) +
  geom_text(aes(label = sprintf("%.3f", top5)), vjust = -0.8, size = 2.75, family = jp_font, show.legend = FALSE) +
  scale_y_reverse(limits = c(3.60, 3.12)) +
  scale_color_manual(
    values = c(
      "ランダム基準(理論値)" = "#999999",
      "生音響(41次元)→未知曲" = "#D95F02",
      "参考(既知曲): 音響PCA(80%)→8印象(cos)" = "#377EB8",
      "未知曲: 音響PCA(80%)→8印象(cos)" = "#1B9E77"
    )
  ) +
  labs(
    title = "完全未知曲における推薦上位5曲の平均実評点（1が好き・7が嫌い、上ほど高評価）",
    subtitle = "未知曲条件（緑）は既知曲条件（青）に対して性能劣化がなく、生音響（橙）を大きく上回る",
    x = "入力条件（共通曲のボタン押下のみ・評点ゼロ）",
    y = "上位5曲の平均実評点（低いほど好き）",
    color = "手法",
    caption = "注：候補集合は全条件で各参加者の非共通15曲（学習時に印象・評点を未使用）。"
  ) +
  theme_minimal(base_family = jp_font, base_size = 11) +
  theme(
    legend.position = "bottom",
    panel.grid.minor = element_blank(),
    plot.caption = element_text(size = 8.5, color = "gray30")
  ) +
  guides(color = guide_legend(nrow = 2))

save_jp_png(p2, file.path(pic_dir, "unseen_top5_rating.png"), width = 10.5, height = 5.1)

cat("exp050 plots generated successfully.\n")
