library(ggplot2)

out_dir <- "experiment/推薦システム/exp054_推薦モデルの厳密対照検証"
pic_dir <- file.path(out_dir, "pictures")
dir.create(pic_dir, showWarnings = FALSE, recursive = TRUE)

dist_df <- read.csv(file.path(out_dir, "distance_fair_metrics.csv"), stringsAsFactors = FALSE)
hyb_df <- read.csv(file.path(out_dir, "hybrid_lt4_metrics.csv"), stringsAsFactors = FALSE)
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

# 図1: 距離尺度の完全公平比較（cos vs cos, euc vs euc, 無押下負例）
m_ord1 <- c(
  "ランダム基準",
  "生音響(41次元,cos)",
  "生音響(41次元,euc)",
  "音響PCA→8印象(euc)",
  "音響PCA→8印象(cos)",
  "音響PCA→8印象(cos＋無押下負例)"
)
cond_ord1 <- c("単曲(1曲)", "初期3曲", "初期5曲", "初期10曲")
dist_df$model <- factor(dist_df$model, levels = rev(m_ord1))
dist_df$cond <- factor(dist_df$cond, levels = cond_ord1)
dist_df$group <- ifelse(
  grepl("無押下負例", dist_df$model), "印象推定(cos＋無押下負例)",
  ifelse(grepl("音響PCA→8印象", dist_df$model), "印象推定（cos / euc）", "生音響41次元・ランダム")
)

p1 <- ggplot(dist_df, aes(x = ndcg, y = model, color = group)) +
  geom_point(size = 3) +
  geom_text(aes(label = sprintf("%.4f", ndcg)), hjust = -0.18, size = 2.65, family = jp_font, show.legend = FALSE) +
  facet_wrap(~ cond, ncol = 4) +
  coord_cartesian(xlim = c(0.765, 0.895)) +
  scale_color_manual(
    values = c(
      "印象推定(cos＋無押下負例)" = "#006837",
      "印象推定（cos / euc）" = "#1B9E77",
      "生音響41次元・ランダム" = "#D95F02"
    )
  ) +
  labs(
    title = "距離尺度を揃えた完全公平比較（完全未知候補15曲・NDCG@5）",
    subtitle = "生音響をcos距離にしても、音響PCA→8印象(cos)が全4条件で有意に上回る（Holm補正後 p=0.0014〜0.0119）",
    x = "NDCG@5（高いほど良い）",
    y = NULL,
    color = "手法区分",
    caption = "注：未知参加者×完全未知候補15曲（5分割CV）。無押下曲を負例に加えるとさらに全条件でわずかに向上。"
  ) +
  theme_minimal(base_family = jp_font, base_size = 10.5) +
  theme(
    legend.position = "bottom",
    panel.grid.minor = element_blank(),
    strip.text = element_text(face = "bold", size = 10.5),
    plot.caption = element_text(size = 8.2, color = "gray30")
  )

save_jp_png(p1, file.path(pic_dir, "distance_fair_comparison.png"), width = 13.5, height = 5.0)

# 図2: 4秒未満押下の処理別（固定4秒 / 最大4秒 / 4秒未満除外）の案Bハイブリッド効果
hyb_df$cond_label <- factor(
  hyb_df$condition,
  levels = c("A_固定4秒(全押下)", "B_最大4秒窓(全押下)", "C_4秒未満除外(>=4秒)"),
  labels = c("A：固定4秒窓（全押下）", "B：最大4秒窓（押下後の音なし）", "C：4秒未満押下を除外（>=4秒）")
)
hyb_df$model <- factor(hyb_df$model, levels = c("個人重み付き区間CB", "区間ベースCF", "案B: ハイブリッド"))
hyb_df$m_label <- factor(paste0("初期", hyb_df$m, "曲"), levels = c("初期3曲", "初期5曲", "初期10曲"))

p2 <- ggplot(hyb_df, aes(x = m_label, y = ndcg, fill = model)) +
  geom_col(position = position_dodge(width = 0.78), width = 0.7) +
  geom_text(
    aes(label = sprintf("%.3f", ndcg)),
    position = position_dodge(width = 0.78), vjust = -0.35, size = 2.6, family = jp_font
  ) +
  facet_wrap(~ cond_label, ncol = 3) +
  coord_cartesian(ylim = c(0.70, 0.855)) +
  scale_fill_manual(
    values = c("個人重み付き区間CB" = "#D95F02", "区間ベースCF" = "#7570B3", "案B: ハイブリッド" = "#1B9E77")
  ) +
  labs(
    title = "4秒未満押下の処理条件を変えた案Bハイブリッド効果の再検証（NDCG@5）",
    subtitle = "4秒未満押下（全193件）を完全に除外しても、案BハイブリッドはCB単体を初期3・5・10曲すべてで有意に上回る",
    x = "初期曲数",
    y = "NDCG@5（高いほど良い）",
    fill = "手法",
    caption = "注：4秒未満除外条件（C）の案B vs CB単体（対応Wilcoxon検定・Holm法21比較補正）：3曲 p=0.045、5曲 p=0.040、10曲 p=0.0021。"
  ) +
  theme_minimal(base_family = jp_font, base_size = 10.5) +
  theme(
    legend.position = "bottom",
    panel.grid.minor = element_blank(),
    strip.text = element_text(face = "bold", size = 10.5),
    plot.caption = element_text(size = 8.2, color = "gray30")
  )

save_jp_png(p2, file.path(pic_dir, "hybrid_lt4_robustness.png"), width = 12.2, height = 4.9)
cat("exp054 plots generated.\n")
