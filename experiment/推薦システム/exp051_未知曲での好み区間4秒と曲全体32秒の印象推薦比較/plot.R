library(ggplot2)

out_dir <- "experiment/推薦システム/exp051_未知曲での好み区間4秒と曲全体32秒の印象推薦比較"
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
  "32秒曲全体(41PCA)→8印象(cos)",
  "32秒曲全体(82変数)→8印象(cos)",
  "4秒好み区間(PCA)→8印象(cos)",
  "4秒好み区間＋32秒全体(統合,cos)"
)
cond_order <- c("単曲(今聴いた1曲)", "初期3曲", "初期5曲", "初期10曲")

metrics$model <- factor(metrics$model, levels = rev(model_order))
metrics$cond <- factor(metrics$cond, levels = cond_order)
metrics$group <- ifelse(
  grepl("4秒好み区間", metrics$model), "提案：4秒好み区間（単独・統合）",
  ifelse(grepl("32秒曲全体", metrics$model), "比較：32秒曲全体の印象推定", "ランダム・生音響基準")
)

whole_lines <- metrics[metrics$model == "32秒曲全体(82変数)→8印象(cos)", c("cond", "ndcg")]

p1 <- ggplot(metrics, aes(x = ndcg, y = model, color = group)) +
  geom_vline(data = whole_lines, aes(xintercept = ndcg), linetype = "dashed", color = "#377EB8", linewidth = 0.5) +
  geom_point(size = 3) +
  geom_text(aes(label = sprintf("%.4f", ndcg)), hjust = -0.18, size = 2.65, family = jp_font, show.legend = FALSE) +
  facet_wrap(~ cond, ncol = 4) +
  coord_cartesian(xlim = c(0.765, 0.892)) +
  scale_color_manual(
    values = c(
      "提案：4秒好み区間（単独・統合）" = "#1B9E77",
      "比較：32秒曲全体の印象推定" = "#377EB8",
      "ランダム・生音響基準" = "#D95F02"
    )
  ) +
  labs(
    title = "完全未知曲における「4秒好み区間」vs「32秒曲全体」の印象推薦比較（NDCG@5）",
    subtitle = "青破線＝32秒曲全体(82変数)→8印象(cos)。初期3曲では4秒好み区間が32秒曲全体を有意に上回る（+0.044）",
    x = "NDCG@5（高いほど良い）",
    y = NULL,
    color = "手法区分",
    caption = "注：未知参加者×完全未知候補15曲（5分割CV）。32秒曲全体(82変数)比の対応Wilcoxon検定（Holm法12比較補正）：4秒単独は3曲p=0.0011、統合は単曲p=0.028・3曲p=0.00089・5曲p=0.028。"
  ) +
  theme_minimal(base_family = jp_font, base_size = 10.5) +
  theme(
    legend.position = "bottom",
    panel.grid.minor = element_blank(),
    strip.text = element_text(face = "bold", size = 10.5),
    plot.caption = element_text(size = 7.9, color = "gray30")
  )

save_jp_png(p1, file.path(pic_dir, "segment_vs_whole_ndcg.png"), width = 13.5, height = 5.1)
cat("exp051 plot generated.\n")
