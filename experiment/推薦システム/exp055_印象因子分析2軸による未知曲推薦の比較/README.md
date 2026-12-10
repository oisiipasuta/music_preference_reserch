# 印象因子分析2軸による未知曲推薦の比較

## 目的

[exp050](../exp050_未知曲に対する音響PCA印象推薦の汎化評価/result.md)・[exp054](../exp054_推薦モデルの厳密対照検証/result.md) では8印象をそのまま用いて完全未知曲を推薦していた。本研究では、**8印象を因子分析（Factor Analysis・バリマックス回転）で2軸（および3軸、参考として印象PCA 2・3軸）に集約した後に推定・推薦した場合**に、印象推定精度と推薦性能（NDCG@5・上位5曲平均評点）がどう変化するかを比較する。

## 入力・前処理・方法

- 本実験データ（92名・60曲・2,760試行）と固定4秒窓60曲抽出版 CSV を使用（[segment_recommender_base.py](../../../src/segment_recommender_base.py) 経由）。
- 選択区間の照合：固定4秒窓（0.1秒刻み・各曲281窓）の `window_end_sec` に最近傍照合（両端誤差最大 0.049995 秒）。比較対象は完全未知候補15曲（非共通45曲から各参加者が聴取した15曲）の OOF 予測因子スコア／8印象であり、他の押下区間は除外しない。
- **リーク防止**：参加者5分割CV × 非共通45曲の楽曲5分割OOF。因子分析（`FactorAnalysis(rotation='varimax')`）および好み区間→因子スコア推定モデル（`StandardScaler → PCA(80%) → Ridge(alpha=100)`）は、各分割の **学習参加者の共通15曲のみ** で学習し、テスト参加者・非共通45曲の印象ラベルは一切使用しない。
- **検定**：4条件（単曲・初期3・5・10曲）× 5ペア＝20比較について参加者内対応 Wilcoxon 検定を実施し、Holm 法で多重比較補正する。

## 実行手順

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python experiment/推薦システム/exp055_印象因子分析2軸による未知曲推薦の比較/analyze.py
LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 Rscript experiment/推薦システム/exp055_印象因子分析2軸による未知曲推薦の比較/plot.R
```

[結果](result.md)・[統計検定CSV](statistics.csv)・[推薦性能CSV](recommendation_metrics.csv)・[因子推定精度CSV](factor_estimation_summary.csv)・[2因子負荷量CSV](factor_loadings_2.csv)・[3因子負荷量CSV](factor_loadings_3.csv)。
