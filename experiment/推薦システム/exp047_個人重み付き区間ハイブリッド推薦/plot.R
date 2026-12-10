library(ggplot2)

out_dir <- "experiment/推薦システム/exp047_個人重み付き区間ハイブリッド推薦"
pic_dir <- file.path(out_dir, "pictures")
dir.create(pic_dir, showWarnings = FALSE, recursive = TRUE)

metrics <- read.csv(file.path(out_dir, "recommendation_metrics.csv"), stringsAsFactors = FALSE)
folds <- read.csv(file.path(out_dir, "fold_scores.csv"), stringsAsFactors = FALSE)
wsum <- read.csv(file.path(out_dir, "user_element_weights_summary.csv"), stringsAsFactors = FALSE)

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

# 図1: 全10手法のNDCG@5比較
model_order <- c(
  "楽曲全体CB(32秒平均)",
  "案A: 等重み区間CB",
  "個人重み付き区間CB",
  "区間ベースCF",
  "設計条件ベースCF",
  "案B: 2段階ハイブリッド",
  "案B: 設計条件CF＋個人重みCB",
  "案B: 区間CF＋個人重みCB",
  "階層回帰(exp029)",
  "案B＋階層回帰(統合)"
)
metrics$model <- factor(metrics$model, levels = rev(model_order))
metrics$m_label <- factor(paste0("初期", metrics$m, "曲"), levels = c("初期3曲", "初期5曲", "初期10曲"))
metrics$group <- ifelse(
  metrics$model %in% c("楽曲全体CB(32秒平均)", "案A: 等重み区間CB", "個人重み付き区間CB"), "CB単体（比較・案A）",
  ifelse(metrics$model %in% c("区間ベースCF", "設計条件ベースCF"), "CF単体",
  ifelse(grepl("^案B:", metrics$model), "案B（区間ハイブリッド）", "既存階層回帰・統合"))
)

base_lines <- metrics[metrics$model == "階層回帰(exp029)", c("m_label", "ndcg")]

p1 <- ggplot(metrics, aes(x = ndcg, y = model, color = group)) +
  geom_vline(data = base_lines, aes(xintercept = ndcg), linetype = "dashed", color = "gray45", linewidth = 0.5) +
  geom_point(size = 3) +
  geom_text(aes(label = sprintf("%.4f", ndcg)), hjust = -0.18, size = 2.75, family = jp_font, show.legend = FALSE) +
  facet_wrap(~ m_label, ncol = 3) +
  coord_cartesian(xlim = c(0.725, 0.870)) +
  scale_color_manual(
    values = c(
      "CB単体（比較・案A）" = "#D95F02",
      "CF単体" = "#7570B3",
      "案B（区間ハイブリッド）" = "#1B9E77",
      "既存階層回帰・統合" = "#222222"
    )
  ) +
  labs(
    title = "案B（個人重み付き区間ハイブリッド推薦）の性能比較（NDCG@5）",
    subtitle = "破線は階層回帰（exp029）の基準値。初期押下あり参加者（3曲:87名、5曲:91名、10曲:91名）で共通比較",
    x = "NDCG@5（高いほど良い）",
    y = NULL,
    color = "手法区分",
    caption = "注：参加者単位5分割CV。案B(区間CF＋個人重みCB)はCB単体に対し全条件で有意に改善（対応Wilcoxon検定・Holm法21比較補正後 p=0.029 / 0.026 / 0.003）。"
  ) +
  theme_minimal(base_family = jp_font, base_size = 11) +
  theme(
    legend.position = "bottom",
    panel.grid.minor = element_blank(),
    strip.text = element_text(face = "bold", size = 11),
    plot.caption = element_text(size = 8.2, color = "gray30")
  )

save_jp_png(p1, file.path(pic_dir, "ndcg_comparison.png"), width = 12.4, height = 5.6)

# 図2: 主要6手法の分割別NDCG@5推移
key_models <- c(
  "楽曲全体CB(32秒平均)",
  "個人重み付き区間CB",
  "区間ベースCF",
  "案B: 区間CF＋個人重みCB",
  "階層回帰(exp029)",
  "案B＋階層回帰(統合)"
)
f_sub <- folds[folds$model %in% key_models, ]
f_sub$model <- factor(f_sub$model, levels = key_models)
f_sub$m_label <- factor(paste0("初期", f_sub$m, "曲"), levels = c("初期3曲", "初期5曲", "初期10曲"))

p2 <- ggplot(f_sub, aes(x = fold, y = ndcg, color = model, group = model)) +
  geom_line(linewidth = 0.85) +
  geom_point(size = 2.3) +
  facet_wrap(~ m_label, ncol = 3) +
  scale_x_continuous(breaks = 1:5) +
  scale_color_manual(
    values = c(
      "楽曲全体CB(32秒平均)" = "#BBBBBB",
      "個人重み付き区間CB" = "#D95F02",
      "区間ベースCF" = "#7570B3",
      "案B: 区間CF＋個人重みCB" = "#1B9E77",
      "階層回帰(exp029)" = "#333333",
      "案B＋階層回帰(統合)" = "#E7298A"
    )
  ) +
  labs(
    title = "主要手法の参加者評価分割ごとの推薦性能（NDCG@5）",
    x = "参加者の評価分割（5分割CV）",
    y = "NDCG@5",
    color = "手法",
    caption = "注：初期曲数ごとに評価対象候補集合が異なるため、曲数間の直接比較は行わない。"
  ) +
  theme_minimal(base_family = jp_font, base_size = 11) +
  theme(
    legend.position = "bottom",
    panel.grid.minor = element_blank(),
    strip.text = element_text(face = "bold", size = 11),
    plot.caption = element_text(size = 8.5, color = "gray30")
  ) +
  guides(color = guide_legend(nrow = 2))

save_jp_png(p2, file.path(pic_dir, "ndcg_folds.png"), width = 11.8, height = 5.0)

# 図3: 選択理由から算出された3要素の個人重み分布（平均±SD）
w_long <- rbind(
  data.frame(m = wsum$m, element = "リズム", mean = wsum$w_rhythm_mean, sd = wsum$w_rhythm_std),
  data.frame(m = wsum$m, element = "和声・メロディ", mean = wsum$w_hm_mean, sd = wsum$w_hm_std),
  data.frame(m = wsum$m, element = "音色", mean = wsum$w_timbre_mean, sd = wsum$w_timbre_std)
)
w_long$m_label <- factor(paste0("初期", w_long$m, "曲"), levels = c("初期3曲", "初期5曲", "初期10曲"))
w_long$element <- factor(w_long$element, levels = c("リズム", "和声・メロディ", "音色"))

p3 <- ggplot(w_long, aes(x = element, y = mean, fill = element)) +
  geom_col(width = 0.6, show.legend = FALSE) +
  geom_errorbar(aes(ymin = mean - sd, ymax = mean + sd), width = 0.18, linewidth = 0.7) +
  geom_hline(yintercept = 1/3, linetype = "dashed", color = "gray40") +
  geom_text(aes(label = sprintf("%.3f", mean)), vjust = -1.6, size = 3.1, family = jp_font) +
  facet_wrap(~ m_label, ncol = 3) +
  coord_cartesian(ylim = c(0, 0.62)) +
  scale_fill_manual(values = c("リズム" = "#1B9E77", "和声・メロディ" = "#7570B3", "音色" = "#D95F02")) +
  labs(
    title = "選択理由チェックボックスから算出された個人別要素重み（平均±1SD）",
    subtitle = "破線は等重み（1/3 = 0.333）。平滑化係数 1.0 を加えて正規化",
    x = "音響特徴量グループ",
    y = "個人別重み（合計1.0）",
    caption = "注：テスト参加者の初期押下曲における選択理由の頻度から算出。リズム・和声メロディの重みが高く、個人差も大きい。"
  ) +
  theme_minimal(base_family = jp_font, base_size = 11) +
  theme(
    panel.grid.minor = element_blank(),
    strip.text = element_text(face = "bold", size = 11),
    plot.caption = element_text(size = 8.5, color = "gray30")
  )

save_jp_png(p3, file.path(pic_dir, "user_element_weights.png"), width = 10.5, height = 4.6)

cat("exp047 plots generated successfully.\n")
