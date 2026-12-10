library(ggplot2)

out_dir <- "experiment/推薦システム/exp055_印象因子分析2軸による未知曲推薦の比較"
pic_dir <- file.path(out_dir, "pictures")
dir.create(pic_dir, showWarnings = FALSE, recursive = TRUE)

load2 <- read.csv(file.path(out_dir, "factor_loadings_2.csv"), stringsAsFactors = FALSE)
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

# 図1: 2因子（バリマックス回転）の因子負荷量プロット
load2$label <- paste0(load2$item, "\n(", load2$item_jp, ")")
p1 <- ggplot(load2, aes(x = Factor1, y = Factor2)) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "gray55") +
  geom_vline(xintercept = 0, linetype = "dashed", color = "gray55") +
  geom_segment(aes(x = 0, y = 0, xend = Factor1, yend = Factor2), color = "#1B9E77", linewidth = 0.9, arrow = arrow(length = unit(0.18, "cm"))) +
  geom_point(size = 3, color = "#006837") +
  geom_text(aes(label = label), vjust = -0.35, size = 3.0, family = jp_font) +
  coord_cartesian(xlim = c(-0.85, 0.95), ylim = c(-0.55, 1.05)) +
  labs(
    title = "8印象評定の因子分析（2因子・バリマックス回転）の因子負荷量",
    subtitle = "第1因子＝滑らか・柔らか・澄み vs 激しさ（穏やかさ軸）、第2因子＝明るさ・豊かさ（快・明るさ軸）",
    x = "第1因子負荷量（smooth_rough / soft_hard / clear_muddy / -intense_calm）",
    y = "第2因子負荷量（bright_dark / rich_thin / -heavy_light）",
    caption = "注：本番92名・2,760試行の標準化8印象評定に対する最尤因子分析（バリマックス回転）。"
  ) +
  theme_minimal(base_family = jp_font, base_size = 10.5) +
  theme(
    panel.grid.minor = element_blank(),
    plot.caption = element_text(size = 8.5, color = "gray30")
  )

save_jp_png(p1, file.path(pic_dir, "factor2_loadings.png"), width = 9.0, height = 6.2)

# 図2: 因子分析2軸・3軸 vs 8印象そのまま vs 生音響（完全未知候補15曲・NDCG@5）
show_models <- c(
  "ランダム基準",
  "生音響(41次元,cos)",
  "因子分析2軸(FA2)(euc)",
  "印象PCA2軸(cos)",
  "因子分析2軸(FA2)(cos)",
  "因子分析3軸(FA3)(cos)",
  "8印象そのまま(cos)"
)
cond_order <- c("単曲(1曲)", "初期3曲", "初期5曲", "初期10曲")
sub <- metrics[metrics$model %in% show_models, ]
sub$model <- factor(sub$model, levels = rev(show_models))
sub$cond <- factor(sub$cond, levels = cond_order)
sub$group <- ifelse(
  grepl("因子分析2軸\\(FA2\\)\\(cos\\)", sub$model), "因子分析2軸（FA2・cos）",
  ifelse(grepl("因子分析3軸", sub$model), "因子分析3軸（FA3・cos）",
  ifelse(grepl("8印象そのまま", sub$model), "8印象そのまま（cos）",
  ifelse(grepl("生音響|ランダム", sub$model), "生音響・ランダム基準", "その他（euc / 印象PCA）")))
)

raw_lines <- sub[sub$model == "生音響(41次元,cos)", c("cond", "ndcg")]
imp8_lines <- sub[sub$model == "8印象そのまま(cos)", c("cond", "ndcg")]

p2 <- ggplot(sub, aes(x = ndcg, y = model, color = group)) +
  geom_vline(data = raw_lines, aes(xintercept = ndcg), linetype = "dashed", color = "#D95F02", linewidth = 0.5) +
  geom_vline(data = imp8_lines, aes(xintercept = ndcg), linetype = "dotted", color = "#377EB8", linewidth = 0.5) +
  geom_point(size = 3) +
  geom_text(aes(label = sprintf("%.4f", ndcg)), hjust = -0.18, size = 2.65, family = jp_font, show.legend = FALSE) +
  facet_wrap(~ cond, ncol = 4) +
  coord_cartesian(xlim = c(0.765, 0.892)) +
  scale_color_manual(
    values = c(
      "因子分析2軸（FA2・cos）" = "#1B9E77",
      "因子分析3軸（FA3・cos）" = "#006837",
      "8印象そのまま（cos）" = "#377EB8",
      "その他（euc / 印象PCA）" = "#7570B3",
      "生音響・ランダム基準" = "#D95F02"
    )
  ) +
  labs(
    title = "印象の因子分析（2軸・3軸）による完全未知曲推薦の精度比較（NDCG@5）",
    subtitle = "橙破線＝生音響(cos)、青点線＝8印象そのまま(cos)。FA2(cos)は全4条件で生音響を有意に上回り、FA3(cos)は8印象と同等以上",
    x = "NDCG@5（高いほど良い）",
    y = NULL,
    color = "手法区分",
    caption = "注：未知参加者×完全未知候補15曲（5分割CV）。FA2(cos) vs 生音響(cos)は対応Wilcoxon検定・Holm法20比較補正後 p=0.021〜0.026（全条件有意）。"
  ) +
  theme_minimal(base_family = jp_font, base_size = 10.5) +
  theme(
    legend.position = "bottom",
    panel.grid.minor = element_blank(),
    strip.text = element_text(face = "bold", size = 10.5),
    plot.caption = element_text(size = 8.0, color = "gray30")
  ) +
  guides(color = guide_legend(nrow = 2))

save_jp_png(p2, file.path(pic_dir, "factor_ndcg_comparison.png"), width = 13.5, height = 5.3)
cat("exp055 plots generated.\n")
