# 平均・分散特徴量の変数増減法

## 目的・入力・前処理

exp025のRidgeと、AICによる変数増減法で選択したOLS線形回帰を比較する。
[データ台帳](../../../docs/datasets.md)の本実験XLSX（除外後データ・楽曲名の対応表）と2026-11-19固定4秒窓60曲CSVを用いる。
[exp025のload_data](../exp025_音源特徴量による楽曲印象予測/analyze.py)を再利用し、入力検証・特徴量計算を揃える。

本番60曲、押下なしを含む2,760試行、練習除外。参加者×曲の重複なし、32秒の提示完了、評点1〜7・欠測なし、修正後IDと特徴量の対応を検証する。元の除外手順は台帳上未確認。各曲の0–4、4–8、…、28–32秒の重複しない8窓から、41音響特徴量の平均と母分散（ddof=0）を計算する。82列で、曲を1行とする。目的変数は9項目の曲別平均評点。好み区間を使用せず、他の押下区間も除外しない。列名は元名+__meanまたは__var。

## 選択方法・モデル

切片のみから始め、毎段階で未選択の各変数1個の追加と選択済み各変数1個の削除をすべて比較する。正規誤差OLSのAICが最も下がる操作を採用し、1e-4以上の改善がなくなるまで繰り返す。AICのパラメータ数には切片・残差分散を含む。完全にランク落ちする候補は除外する。同等の候補は列順で決定。曲数に比べ候補が多いため、事前に最大10説明変数に制限する（評価性能で上限を調整しない）。局所探索であり全組合せの最適性を保証しない。

曲単位KFold、5分割、shuffle=True、seed=42。各48学習曲内だけでStandardScalerと変数選択・係数推定を行い、12評価曲を予測する。AIC基準・上限は固定で、検証スコアを使った設定選択がないため内側CVは設けない。exp025と同じ分割でMAE・Spearman相関・平均予測を比較する。曲は等重み。全曲モデルは別途選択・学習して保存する。

## 係数と検定

statistics.csvには全60曲で選択したモデルの係数、標準誤差、t値、自由度、未調整p値、95%信頼区間を記録する。入力標準化後の係数なので、特徴量が1標準偏差増えた場合の平均評点差を表す。切片を除く9項目全体の選択済み係数にBenjamini–Hochberg法のFDR補正を適用する。

通常OLSの検定は独立・等分散の誤差などを仮定し、変数選択を既知として扱う。同じデータで選択した不確実性を含まず、p値や区間は楽観的になり得る。FDR補正でも選択の問題は解消しない。BH法の依存条件も未確認であり、探索値として扱う。exp025の係数置換検定と直接同じ解釈をしない。like_dislikeは好みの項目として区別し、尺度端点は未確認のため数値方向で解釈する。

## 実行と出力

Python依存はexp025と同じ。先にexp025を実行し比較用metrics.csvを生成する。リポジトリルートで次を実行する。

```sh
PYTHONPATH=/private/tmp/music-exp025-deps MPLCONFIGDIR=/private/tmp/music-exp025-mpl .venv/bin/python experiment/印象推定/exp026_平均分散特徴量の変数増減法/analyze.py
```

一時依存フォルダがない環境ではnumpy、pandas、scipy、scikit-learn、joblib、openpyxl、matplotlibを利用環境に用意する。

- result.md：結果・解釈
- statistics.csv：全曲モデル係数と検定・FDR補正値
- selection_path.csv：全曲・各分割の追加削除経路
- metrics.csv / fold_scores.csv / oof_predictions.csv：楽曲単位の外側評価
- pictures/mae_scores.png：各分割のMAEと平均・標準偏差
- pictures/feature_importance.png：外側5モデルの係数絶対値の平均、未選択項は0
- models/：全曲モデルの標準化器・列順・選択列・係数を保存
- song_summary.csv：曲単位集計。個票・参加者IDは出力しない

モデルを読み込んだ辞書をmとすると、`z=m['scaler'].transform(X[m['features']])`、`np.column_stack([np.ones(len(z)),z[:,m['selected_indices']]]) @ m['coef']`で予測できる。信頼できるjoblibファイルのみ読み込む。

一時情報はoutputs/exp026/実行ID/に保存する。再実行では実験フォルダ内の成果物を更新する。元データの追加・変更はない。CSVは既存.gitignoreで除外される。

[結果](result.md) · [係数・p値CSV](statistics.csv)
