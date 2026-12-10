library(ggplot2)

out_dir <- "experiment/推薦システム/exp048_好み区間の印象推定による評点なし推薦"
pic_dir <- file.path(out_dir, "pictures")
dir.create(pic_dir, showWarnings = FALSE, recursive = TRUE)

metrics <- read.csv(file.path(out_dir, "recommendation_metrics.csv"), stringsAsFactors = FALSE)
folds <- read.csv(file.path(out_dir, "fold_scores.csv"), stringsAsFactors = FALSE)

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

# 図1: 全9手法のNDCG@5比較（単曲・初期3・5・10曲）
model_order <- c(
  "ランダム基準(理論値)",
  "生音響(41次元)→候補4秒窓",
  "生音響(41次元)→曲全体",
  "区間→8印象(song写像)→候補4秒窓",
  "区間→8印象(song写像)→曲全体",
  "区間→印象主成分(3軸)→曲全体",
  "区間→8印象(seg学習)→曲全体",
  "区間→8印象(seg学習)→曲全体(cos)",
  "曲平均(他者評点・参考)"
)
cond_order <- c("単曲(今聴いた1曲)", "初期3曲", "初期5曲", "初期10曲")

metrics$model <- factor(metrics$model, levels = rev(model_order))
metrics$cond <- factor(metrics$cond, levels = cond_order)
metrics$group <- ifelse(
  metrics$model %in% c("区間→8印象(seg学習)→曲全体", "区間→8印象(seg学習)→曲全体(cos)", "区間→印象主成分(3軸)→曲全体"),
  "提案：好み区間→印象推定（seg直接学習）",
  ifelse(grepl("song写像", metrics$model), "比較：曲全体モデルの流用（song写像）",
  ifelse(grepl("生音響", metrics$model), "比較：生音響41次元（印象推定なし）", "基準（ランダム・他者評点）"))
)

rand_lines <- metrics[metrics$model == "ランダム基準(理論値)", c("cond", "ndcg")]
raw_lines <- metrics[metrics$model == "生音響(41次元)→曲全体", c("cond", "ndcg")]

p1 <- ggplot(metrics, aes(x = ndcg, y = model, color = group)) +
  geom_vline(data = rand_lines, aes(xintercept = ndcg), linetype = "dotted", color = "gray55", linewidth = 0.5) +
  geom_vline(data = raw_lines, aes(xintercept = ndcg), linetype = "dashed", color = "#D95F02", linewidth = 0.5) +
  geom_point(size = 2.9) +
  geom_text(aes(label = sprintf("%.4f", ndcg)), hjust = -0.18, size = 2.6, family = jp_font, show.legend = FALSE) +
  facet_wrap(~ cond, ncol = 4) +
  coord_cartesian(xlim = c(0.71, 0.845)) +
  scale_color_manual(
    values = c(
      "提案：好み区間→印象推定（seg直接学習）" = "#1B9E77",
      "比較：曲全体モデルの流用（song写像）" = "#7570B3",
      "比較：生音響41次元（印象推定なし）" = "#D95F02",
      "基準（ランダム・他者評点）" = "#444444"
    )
  ) +
  labs(
    title = "評点なし・ボタン押下のみ推薦の性能比較（NDCG@5）",
    subtitle = "点線＝ランダム基準、橙破線＝生音響(41次元)→曲全体。評価人数：単曲91名、初期3曲87名、5曲91名、10曲91名",
    x = "NDCG@5（高いほど良い）",
    y = NULL,
    color = "手法区分",
    caption = "注：参加者単位5分割CV。単曲条件では区間→8印象(seg学習)が生音響(41次元)を有意に上回った（対応Wilcoxon検定・Holm法24比較補正後 p=0.030）。"
  ) +
  theme_minimal(base_family = jp_font, base_size = 10.5) +
  theme(
    legend.position = "bottom",
    panel.grid.minor = element_blank(),
    strip.text = element_text(face = "bold", size = 10.5),
    plot.caption = element_text(size = 8.2, color = "gray30")
  ) +
  guides(color = guide_legend(nrow = 2))

save_jp_png(p1, file.path(pic_dir, "ndcg_comparison.png"), width = 13.5, height = 5.5)

# 図2: 主要5手法の曲数（1, 3, 5, 10曲）による上位5曲平均評点（低いほど好き）の推移
key_models <- c(
  "ランダム基準(理論値)",
  "生音響(41次元)→曲全体",
  "区間→8印象(seg学習)→曲全体",
  "区間→8印象(seg学習)→曲全体(cos)",
  "曲平均(他者評点・参考)"
)
m_sub <- metrics[metrics$model %in% key_models, ]
m_sub$model <- factor(m_sub$model, levels = key_models)

p2 <- ggplot(m_sub, aes(x = cond, y = top5, color = model, group = model)) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 3) +
  geom_text(aes(label = sprintf("%.3f", top5)), vjust = -0.8, size = 2.7, family = jp_font, show.legend = FALSE) +
  scale_y_reverse(limits = c(3.62, 3.22)) +
  scale_color_manual(
    values = c(
      "ランダム基準(理論値)" = "#999999",
      "生音響(41次元)→曲全体" = "#D95F02",
      "区間→8印象(seg学習)→曲全体" = "#66A61E",
      "区間→8印象(seg学習)→曲全体(cos)" = "#1B9E77",
      "曲平均(他者評点・参考)" = "#333333"
    )
  ) +
  labs(
    title = "推薦上位5曲の平均実評点（1が好き・7が嫌い、上にあるほど高評価）",
    subtitle = "ボタン押下のみ（評点ゼロ）でも、初期5・10曲で「他参加者の曲平均（人気順）」を上回る評点に到達",
    x = "入力条件（ボタン押下あり曲の好み区間のみを使用）",
    y = "上位5曲の平均実評点（低いほど好き）",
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

save_jp_png(p2, file.path(pic_dir, "top5_rating_comparison.png"), width = 10.5, height = 5.2)

cat("exp048 plots generated successfully.\n")
