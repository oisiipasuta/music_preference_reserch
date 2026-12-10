# 推薦モデルの厳密対照検証

## 目的

これまでの実験に残っていた3つの主要な疑念点を、同一プロトコル上で厳密に検証する。

1. **距離尺度の公平比較と無押下曲（押さなかった曲）の扱い**：完全未知候補15曲において、生音響（41次元）にもコサイン距離を適用し、同一距離尺度同士（`cos` vs `cos`、`euc` vs `euc`）で印象推定と比較する。また、押下なしの曲（無押下）を負例として遠ざけた場合、および押下なし参加者を含む全92名での性能を確認する。
2. **4秒未満押下（`selected_audio_time_sec < 4.0`：全193件・9.9%）の処理と案Bハイブリッド効果の再検証**：(A) 固定4秒窓・全押下、(B) 最大4秒窓（押下後の音を混ぜない）・全押下、(C) 4秒未満押下を完全除外、の3条件で案B（区間CF＋個人重みCB）のハイブリッド効果が維持されるかを確認する。
3. **ボタン押下（`has_press`）と好評価（`like_dislike`）の関連の定量化**：押下あり曲と押下なし曲の評点差を参加者単位で検定する。

## 入力・方法

- 本実験データ（92名・60曲・2,760試行）、固定4秒窓60曲抽出版 CSV、および最大4秒窓 CSV（`datas/acoustic_features_sliding_max4sec_step0_1sec.csv`）を使用。
- 検証1は `exp050` と同一の未知参加者5分割CV × 非共通45曲5分割OOF。検証2は `exp047` と同一の参加者5分割CV（60曲）。
- 全21比較について参加者内対応 Wilcoxon 検定を実施し、Holm 法で多重比較補正する。

## 実行手順

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python experiment/推薦システム/exp054_推薦モデルの厳密対照検証/analyze.py
LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 Rscript experiment/推薦システム/exp054_推薦モデルの厳密対照検証/plot.R
```

[結果](result.md)・[統計検定CSV](statistics.csv)・[距離尺度公平比較CSV](distance_fair_metrics.csv)・[全92名評価CSV](distance_all92_metrics.csv)・[4秒未満処理ハイブリッドCSV](hybrid_lt4_metrics.csv)。
