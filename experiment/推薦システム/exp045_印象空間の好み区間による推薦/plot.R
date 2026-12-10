library(ggplot2)
library(ragg)

out_dir <- "experiment/推薦システム/exp045_印象空間の好み区間による推薦"
pic_dir <- file.path(out_dir, "pictures")
dir.create(pic_dir, showWarnings = FALSE, recursive = TRUE)

metrics <- read.csv(file.path(out_dir, "recommendation_metrics.csv"), stringsAsFactors = FALSE)
folds <- read.csv(file.path(out_dir, "fold_scores.csv"), stringsAsFactors = FALSE)
pw <- read.csv(file.path(out_dir, "personal_weight_summary.csv"), stringsAsFactors = FALSE)

jp_font <- "Hiragino Sans"

model_order <- c(
  "曲平均",
  "階層回帰",
  "階層回帰＋生音響(固定,k=1)",
  "階層回帰＋印象距離(固定,k=1)",
  "階層回帰＋印象距離(固定,k=3)",
  "階層回帰＋印象距離(固定,k=5)",
  "階層回帰＋印象距離(重み学習,k=1)",
  "階層回帰＋印象距離(重み学習,k=3)",
  "階層回帰＋印象距離(重み学習,k=5)"
)

metrics$model <- factor(metrics$model, levels = rev(model_order))
metrics$m_label <- factor(paste0("初期", metrics$m, "曲"), levels = c("初期3曲", "初期5曲", "初期10曲"))
metrics$group <- ifelse(
  grepl("重み学習", metrics$model), "印象距離（重み学習）",
  ifelse(grepl("印象距離\\(固定", metrics$model), "印象距離（固定重み0.25）",
  ifelse(grepl("生音響", metrics$model), "生音響距離（固定重み0.25）", "基準モデル"))
)

base_lines <- metrics[metrics$model == "階層回帰", c("m_label", "ndcg")]

p1 <- ggplot(metrics, aes(x = ndcg, y = model, color = group)) +
  geom_vline(data = base_lines, aes(xintercept = ndcg), linetype = "dashed", color = "gray45", linewidth = 0.5) +
  geom_point(size = 3) +
  geom_text(aes(label = sprintf("%.4f", ndcg)), hjust = -0.2, size = 2.8, family = jp_font, show.legend = FALSE) +
  facet_wrap(~ m_label, ncol = 3) +
  coord_cartesian(xlim = c(0.775, 0.858)) +
  scale_color_manual(
    values = c(
      "基準モデル" = "#4D4D4D",
      "生音響距離（固定重み0.25）" = "#D95F02",
      "印象距離（固定重み0.25）" = "#7570B3",
      "印象距離（重み学習）" = "#1B9E77"
    )
  ) +
  labs(
    title = "印象空間の好み区間と個人別重み学習による楽曲推薦性能（NDCG@5）",
    subtitle = "破線は階層回帰（曲全体のみ）の基準値。初期押下あり参加者（3曲:87名、5曲:91名、10曲:91名）で共通比較",
    x = "NDCG@5（高いほど良い）",
    y = NULL,
    color = "手法区分",
    caption = "注：参加者単位5分割CVの平均。階層回帰との参加者内差に対する両側Wilcoxon検定は21比較すべてHolm法補正後p=1.000。"
  ) +
  theme_minimal(base_family = jp_font, base_size = 11) +
  theme(
    legend.position = "bottom",
    panel.grid.minor = element_blank(),
    strip.text = element_text(face = "bold", size = 11),
    plot.caption = element_text(size = 8.5, color = "gray30")
  )

save_agg_png <- function(plot_obj, dest_path, width, height, res = 180) {
  tmp <- tempfile(fileext = ".png")
  png(tmp, width = width, height = height, units = "in", res = res, type = "quartz", bg = "white")
  print(plot_obj)
  dev.off()
  ok <- file.copy(tmp, dest_path, overwrite = TRUE)
  unlink(tmp)
  if (!ok) stop(paste("Failed to copy plot to", dest_path))
}

save_agg_png(p1, file.path(pic_dir, "ndcg_comparison.png"), width = 12, height = 5.4)

# 図2: 主要5手法の分割別NDCG@5
key_models <- c(
  "曲平均",
  "階層回帰",
  "階層回帰＋生音響(固定,k=1)",
  "階層回帰＋印象距離(固定,k=1)",
  "階層回帰＋印象距離(重み学習,k=5)"
)
f_sub <- folds[folds$model %in% key_models, ]
f_sub$model <- factor(f_sub$model, levels = key_models)
f_sub$m_label <- factor(paste0("初期", f_sub$m, "曲"), levels = c("初期3曲", "初期5曲", "初期10曲"))

p2 <- ggplot(f_sub, aes(x = fold, y = ndcg, color = model, group = model)) +
  geom_line(linewidth = 0.85) +
  geom_point(size = 2.4) +
  facet_wrap(~ m_label, ncol = 3) +
  scale_x_continuous(breaks = 1:5) +
  scale_color_manual(
    values = c(
      "曲平均" = "#999999",
      "階層回帰" = "#222222",
      "階層回帰＋生音響(固定,k=1)" = "#D95F02",
      "階層回帰＋印象距離(固定,k=1)" = "#7570B3",
      "階層回帰＋印象距離(重み学習,k=5)" = "#1B9E77"
    )
  ) +
  labs(
    title = "主要手法の参加者評価分割ごとの推薦性能（NDCG@5）",
    x = "参加者の評価分割（5分割CV）",
    y = "NDCG@5",
    color = "手法",
    caption = "注：各分割内で初期押下あり参加者のみを等重み平均。初期曲数ごとに評価対象候補集合が異なるため曲数間の直接比較は不可。"
  ) +
  theme_minimal(base_family = jp_font, base_size = 11) +
  theme(
    legend.position = "bottom",
    panel.grid.minor = element_blank(),
    strip.text = element_text(face = "bold", size = 11),
    plot.caption = element_text(size = 8.5, color = "gray30")
  ) +
  guides(color = guide_legend(nrow = 2))

save_agg_png(p2, file.path(pic_dir, "ndcg_folds.png"), width = 11.5, height = 4.8)

# 図3: 統合階層回帰で事後推定された個人別「区間印象距離」重みの要約
pw$m_label <- factor(paste0("初期", pw$m, "曲"), levels = c("初期3曲", "初期5曲", "初期10曲"))
pw$topk_label <- factor(paste0("上位", pw$topk, "窓"), levels = c("上位1窓", "上位3窓", "上位5窓"))

p3 <- ggplot(pw, aes(x = topk_label, y = w_mean)) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "gray50") +
  geom_linerange(aes(ymin = w_min, ymax = w_max), color = "#A6CEE3", linewidth = 1.6) +
  geom_errorbar(aes(ymin = w_mean - w_sd, ymax = w_mean + w_sd), width = 0.16, color = "#1F78B4", linewidth = 0.9) +
  geom_point(size = 3, color = "#08306B") +
  facet_wrap(~ m_label, ncol = 3) +
  labs(
    title = "統合階層回帰で推定された好み区間距離の個人別重み分布",
    subtitle = "点＝平均、太線＝平均±1SD、薄青線＝最小〜最大（正の値は距離が近い曲を好む方向）",
    x = "候補曲内の集約窓数（非重複）",
    y = "区間印象距離の個人別事後重み",
    caption = "注：初期曲内でのLeave-One-Out区間距離を用いて経験ベイズ事後更新。全体平均は0付近だが個人差が大きい。"
  ) +
  theme_minimal(base_family = jp_font, base_size = 11) +
  theme(
    panel.grid.minor = element_blank(),
    strip.text = element_text(face = "bold", size = 11),
    plot.caption = element_text(size = 8.5, color = "gray30")
  )

save_agg_png(p3, file.path(pic_dir, "personal_weight_summary.png"), width = 10.5, height = 4.4)

cat("Plots generated successfully.\n")
