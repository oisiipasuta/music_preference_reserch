library(ggplot2)

out_dir <- "experiment/推薦システム/exp046_印象空間の区間差分と試聴区間提示の評価"
pic_dir <- file.path(out_dir, "pictures")
dir.create(pic_dir, showWarnings = FALSE, recursive = TRUE)

rec <- read.csv(file.path(out_dir, "recommendation_metrics.csv"), stringsAsFactors = FALSE)
prev <- read.csv(file.path(out_dir, "preview_metrics.csv"), stringsAsFactors = FALSE)
prev <- prev[prev$subset == "全押下試行", ]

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

# 図1: 曲推薦 NDCG@5 比較
rec_order <- c(
  "階層回帰",
  "階層回帰＋最高スコア窓(k=5,ブレンド)",
  "最寄り窓印象評価(ブレンド,k=1)",
  "最寄り窓印象評価(ブレンド,k=3)",
  "最寄り窓印象評価(ブレンド,k=5)",
  "階層回帰＋区間差分距離(重み学習,k=1)",
  "階層回帰＋区間差分距離(重み学習,k=3)",
  "階層回帰＋区間差分距離(重み学習,k=5)"
)
rec$model <- factor(rec$model, levels = rev(rec_order))
rec$m_label <- factor(paste0("初期", rec$m, "曲"), levels = c("初期3曲", "初期5曲", "初期10曲"))
rec$group <- ifelse(
  grepl("区間差分", rec$model), "区間差分印象距離（重み学習）",
  ifelse(grepl("最寄り窓", rec$model), "最寄り窓印象評価（ブレンド）",
  ifelse(grepl("最高スコア窓", rec$model), "最高スコア窓（押下不要）", "基準モデル"))
)
base_lines <- rec[rec$model == "階層回帰", c("m_label", "ndcg")]

p1 <- ggplot(rec, aes(x = ndcg, y = model, color = group)) +
  geom_vline(data = base_lines, aes(xintercept = ndcg), linetype = "dashed", color = "gray45", linewidth = 0.5) +
  geom_point(size = 3) +
  geom_text(aes(label = sprintf("%.4f", ndcg)), hjust = -0.2, size = 2.8, family = jp_font, show.legend = FALSE) +
  facet_wrap(~ m_label, ncol = 3) +
  coord_cartesian(xlim = c(0.795, 0.855)) +
  scale_color_manual(
    values = c(
      "基準モデル" = "#333333",
      "最高スコア窓（押下不要）" = "#E6AB02",
      "最寄り窓印象評価（ブレンド）" = "#7570B3",
      "区間差分印象距離（重み学習）" = "#1B9E77"
    )
  ) +
  labs(
    title = "区間差分印象と最寄り窓印象評価による楽曲推薦性能（NDCG@5）",
    subtitle = "破線は階層回帰（曲全体のみ）の基準値。初期押下あり参加者（3曲:87名、5曲:91名、10曲:91名）で比較",
    x = "NDCG@5（高いほど良い）",
    y = NULL,
    color = "手法区分",
    caption = "注：参加者単位5分割CVの平均。階層回帰との対応Wilcoxon検定は21比較すべてHolm法補正後p≧0.861。"
  ) +
  theme_minimal(base_family = jp_font, base_size = 11) +
  theme(
    legend.position = "bottom",
    panel.grid.minor = element_blank(),
    strip.text = element_text(face = "bold", size = 11),
    plot.caption = element_text(size = 8.5, color = "gray30")
  )

save_jp_png(p1, file.path(pic_dir, "ndcg_comparison.png"), width = 12, height = 5.2)

# 図2: 試聴区間提示（最上位1窓の平均重複秒数）
pm_order <- c(
  "固定等間隔(中央基準)",
  "個人階層回帰の最高スコア窓",
  "区間差分印象距離(exp046)",
  "生音響距離(exp035)",
  "印象空間距離(exp045)"
)
prev$method <- factor(prev$method, levels = pm_order)
prev$m_label <- factor(paste0("初期", prev$m, "曲"), levels = c("初期3曲", "初期5曲", "初期10曲"))

p2 <- ggplot(prev, aes(x = method, y = overlap1, fill = method)) +
  geom_col(width = 0.65, show.legend = FALSE) +
  geom_text(aes(label = sprintf("%.3f秒", overlap1)), vjust = -0.35, size = 3.0, family = jp_font) +
  facet_wrap(~ m_label, ncol = 3) +
  coord_cartesian(ylim = c(0, 0.68)) +
  scale_fill_manual(
    values = c(
      "固定等間隔(中央基準)" = "#999999",
      "個人階層回帰の最高スコア窓" = "#E41A1C",
      "区間差分印象距離(exp046)" = "#377EB8",
      "生音響距離(exp035)" = "#FF7F00",
      "印象空間距離(exp045)" = "#1B9E77"
    )
  ) +
  labs(
    title = "推薦候補曲における「おすすめ試聴区間（最上位1窓）」の平均重複秒数",
    subtitle = "テスト参加者が候補曲で実際に選択した好み区間との重なり（初期10曲は1,302押下試行）",
    x = NULL,
    y = "最上位1窓と実際の好み区間の平均重複（秒）",
    caption = "注：初期10曲での固定等間隔との差（試行単位Wilcoxon検定・Holm法4比較補正）は印象空間距離p=0.091、最高スコア窓p=0.000083（悪化）。"
  ) +
  theme_minimal(base_family = jp_font, base_size = 10.5) +
  theme(
    axis.text.x = element_text(angle = 25, hjust = 1),
    panel.grid.minor = element_blank(),
    strip.text = element_text(face = "bold", size = 11),
    plot.caption = element_text(size = 8.2, color = "gray30")
  )

save_jp_png(p2, file.path(pic_dir, "preview_overlap.png"), width = 12, height = 5.0)

# 図3: 初期10曲における上位1・3・5窓の正解付近カバー率
p10 <- prev[prev$m == 10, ]
near_long <- rbind(
  data.frame(method = p10$method, k = "最上位1窓", rate = p10$near1 * 100),
  data.frame(method = p10$method, k = "上位3窓（非重複）", rate = p10$near3 * 100),
  data.frame(method = p10$method, k = "上位5窓（非重複）", rate = p10$near5 * 100)
)
near_long$k <- factor(near_long$k, levels = c("最上位1窓", "上位3窓（非重複）", "上位5窓（非重複）"))

p3 <- ggplot(near_long, aes(x = k, y = rate, fill = method)) +
  geom_col(position = position_dodge(width = 0.78), width = 0.7) +
  geom_text(
    aes(label = sprintf("%.1f%%", rate)),
    position = position_dodge(width = 0.78), vjust = -0.35, size = 2.7, family = jp_font
  ) +
  coord_cartesian(ylim = c(0, 86)) +
  scale_fill_manual(
    values = c(
      "固定等間隔(中央基準)" = "#999999",
      "個人階層回帰の最高スコア窓" = "#E41A1C",
      "区間差分印象距離(exp046)" = "#377EB8",
      "生音響距離(exp035)" = "#FF7F00",
      "印象空間距離(exp045)" = "#1B9E77"
    )
  ) +
  labs(
    title = "おすすめ試聴区間（上位1・3・5窓）に実際の好み区間付近が含まれる割合（初期10曲）",
    subtitle = "正解付近＝窓の終了時刻が実際の選択区間終了時刻から2秒以内（互いに4秒以上離れた非重複窓）",
    x = "提示する試聴区間候補数",
    y = "正解付近を含む試行の割合（%）",
    fill = "試聴区間の選定手法",
    caption = "注：上位5窓は曲（32秒）の広い範囲を覆うため、固定等間隔（74.1%）との相対比較として解釈する。"
  ) +
  theme_minimal(base_family = jp_font, base_size = 11) +
  theme(
    legend.position = "bottom",
    panel.grid.minor = element_blank(),
    plot.caption = element_text(size = 8.5, color = "gray30")
  ) +
  guides(fill = guide_legend(nrow = 2))

save_jp_png(p3, file.path(pic_dir, "preview_near_rates.png"), width = 10.5, height = 5.2)

cat("exp046 plots generated successfully.\n")
