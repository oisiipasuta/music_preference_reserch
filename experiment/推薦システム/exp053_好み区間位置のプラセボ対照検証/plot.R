library(ggplot2)

out_dir <- "experiment/推薦システム/exp053_好み区間位置のプラセボ対照検証"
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

m_order <- c(
  "プラセボ: 同曲最遠4秒(非押下端)",
  "プラセボ: 同曲ランダム4秒(10回平均)",
  "プラセボ: 同曲中央4秒(14-18秒)",
  "条件統一: 32秒曲全体(82変数,同試行学習)",
  "条件統一: 32秒曲全体(41PCA,同試行学習)",
  "本人の4秒好み区間"
)
cond_order <- c("単曲(今聴いた1曲)", "初期3曲", "初期5曲", "初期10曲")
metrics$model <- factor(metrics$model, levels = m_order)
metrics$cond <- factor(metrics$cond, levels = cond_order)
metrics$group <- ifelse(
  metrics$model == "本人の4秒好み区間", "本人の4秒好み区間",
  ifelse(grepl("プラセボ", metrics$model), "プラセボ対照（同曲の別4秒）", "学習条件統一の32秒曲全体")
)

true_lines <- metrics[metrics$model == "本人の4秒好み区間", c("cond", "ndcg")]

p1 <- ggplot(metrics, aes(x = ndcg, y = model, color = group)) +
  geom_vline(data = true_lines, aes(xintercept = ndcg), linetype = "dashed", color = "#1B9E77", linewidth = 0.5) +
  geom_point(size = 3) +
  geom_text(aes(label = sprintf("%.4f", ndcg)), hjust = -0.18, size = 2.65, family = jp_font, show.legend = FALSE) +
  facet_wrap(~ cond, ncol = 4) +
  coord_cartesian(xlim = c(0.80, 0.895)) +
  scale_color_manual(
    values = c(
      "本人の4秒好み区間" = "#1B9E77",
      "プラセボ対照（同曲の別4秒）" = "#D95F02",
      "学習条件統一の32秒曲全体" = "#377EB8"
    )
  ) +
  labs(
    title = "好み区間位置のプラセボ対照検証（完全未知候補15曲・NDCG@5）",
    subtitle = "学習条件（共通15曲の同一押下試行）を統一すると、本人の4秒・同曲ランダム4秒・32秒曲全体はほぼ同等",
    x = "NDCG@5（高いほど良い）",
    y = NULL,
    color = "条件区分",
    caption = "注：参加者単位5分割CV×非共通45曲5分割OOF。全20比較の対応Wilcoxon検定はHolm法補正後すべて有意差なし（p≧0.339）。"
  ) +
  theme_minimal(base_family = jp_font, base_size = 10.5) +
  theme(
    legend.position = "bottom",
    panel.grid.minor = element_blank(),
    strip.text = element_text(face = "bold", size = 10.5),
    plot.caption = element_text(size = 8.0, color = "gray30")
  )

save_jp_png(p1, file.path(pic_dir, "placebo_control_ndcg.png"), width = 13.5, height = 5.1)
cat("exp053 plot generated.\n")
