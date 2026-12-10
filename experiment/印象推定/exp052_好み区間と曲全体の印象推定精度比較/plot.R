library(ggplot2)

out_dir <- "experiment/印象推定/exp052_好み区間と曲全体の印象推定精度比較"
pic_dir <- file.path(out_dir, "pictures")
dir.create(pic_dir, showWarnings = FALSE, recursive = TRUE)

sum_df <- read.csv(file.path(out_dir, "summary_metrics.csv"), stringsAsFactors = FALSE)
item_df <- read.csv(file.path(out_dir, "item_metrics.csv"), stringsAsFactors = FALSE)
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

# 図1: 設定A（未知参加者）と設定B2（未知参加者×未知曲）の個人試行 MAE 比較
sub_ab <- sum_df[sum_df$setting %in% c("A_未知参加者(全60曲)", "B2_未知参加者×未知曲(個人試行)"), ]
sub_ab$setting_label <- ifelse(
  sub_ab$setting == "A_未知参加者(全60曲)",
  "設定A：未知参加者（全60曲・1,947試行）",
  "設定B2：未知参加者 × 完全未知曲（非共通45曲）"
)
m_order <- c(
  "平均予測(基準)",
  "4秒好み区間(song写像流用)",
  "4秒好み区間(PCA80%・5成分)",
  "4秒好み区間(41次元)",
  "32秒曲全体(41PCA)",
  "32秒曲全体(41平均)",
  "32秒曲全体(82変数)",
  "32秒全体(82)＋4秒区間(PCA)"
)
sub_ab$model <- factor(sub_ab$model, levels = rev(m_order))
sub_ab$group <- ifelse(
  sub_ab$model == "4秒好み区間(PCA80%・5成分)", "提案：4秒好み区間(PCA 5成分)",
  ifelse(grepl("4秒好み区間", sub_ab$model), "4秒好み区間（他条件）",
  ifelse(grepl("32秒", sub_ab$model), "32秒曲全体・統合", "平均予測（基準）"))
)

p1 <- ggplot(sub_ab, aes(x = mae, y = model, color = group)) +
  geom_point(size = 3.2) +
  geom_text(aes(label = sprintf("%.4f", mae)), hjust = -0.2, size = 2.8, family = jp_font, show.legend = FALSE) +
  facet_wrap(~ setting_label, ncol = 2, scales = "free_y") +
  coord_cartesian(xlim = c(0.825, 0.965)) +
  scale_color_manual(
    values = c(
      "提案：4秒好み区間(PCA 5成分)" = "#1B9E77",
      "4秒好み区間（他条件）" = "#66A61E",
      "32秒曲全体・統合" = "#377EB8",
      "平均予測（基準）" = "#999999"
    )
  ) +
  labs(
    title = "個人試行レベルの8印象推定精度比較（MAE：小さいほど良い）",
    subtitle = "未知曲（設定B2）では、たった4秒・5主成分の好み区間モデルが32秒曲全体(82変数)と同等以上の精度",
    x = "8印象平均 MAE（評定尺度1〜7）",
    y = NULL,
    color = "モデル区分",
    caption = "注：参加者単位対応Wilcoxon検定（Holm法8比較補正）：平均予測比 p<10^-11、song写像流用比 p=3.0×10^-6。"
  ) +
  theme_minimal(base_family = jp_font, base_size = 10.5) +
  theme(
    legend.position = "bottom",
    panel.grid.minor = element_blank(),
    strip.text = element_text(face = "bold", size = 10.5),
    plot.caption = element_text(size = 8.2, color = "gray30")
  )

save_jp_png(p1, file.path(pic_dir, "impression_mae_comparison.png"), width = 12.2, height = 5.0)

# 図2: 設定B2（未知参加者×未知曲）の8印象項目別 Spearman 相関
b2 <- item_df[item_df$setting == "B2_未知参加者×未知曲(個人試行)" & item_df$model != "平均予測(基準)", ]
b2$model <- factor(b2$model, levels = c("4秒好み区間(PCA80%・5成分)", "4秒好み区間(41次元)", "32秒曲全体(82変数)"))
b2$item_label <- paste0(b2$item, "\n(", b2$item_jp, ")")

p2 <- ggplot(b2, aes(x = reorder(item_label, spearman), y = spearman, fill = model)) +
  geom_col(position = position_dodge(width = 0.78), width = 0.7) +
  geom_hline(yintercept = 0, color = "gray40", linewidth = 0.4) +
  coord_flip(ylim = c(-0.08, 0.72)) +
  scale_fill_manual(
    values = c(
      "4秒好み区間(PCA80%・5成分)" = "#1B9E77",
      "4秒好み区間(41次元)" = "#66A61E",
      "32秒曲全体(82変数)" = "#377EB8"
    )
  ) +
  labs(
    title = "未知参加者 × 完全未知曲における8印象項目別の予測相関（Spearman相関）",
    subtitle = "激しい／穏やか（intense_calm）・明るい／暗い（bright_dark）等で高く、全体平均は4秒PCAが最良（0.251）",
    x = NULL,
    y = "Spearman 順位相関（高いほど良い）",
    fill = "印象推定モデル",
    caption = "注：非共通45曲の個人押下試行に対する5分割OOF予測値と実測評定の順位相関。"
  ) +
  theme_minimal(base_family = jp_font, base_size = 10.5) +
  theme(
    legend.position = "bottom",
    panel.grid.minor = element_blank(),
    plot.caption = element_text(size = 8.5, color = "gray30")
  )

save_jp_png(p2, file.path(pic_dir, "unseen_item_spearman.png"), width = 10.5, height = 5.6)

cat("exp052 plots generated.\n")
