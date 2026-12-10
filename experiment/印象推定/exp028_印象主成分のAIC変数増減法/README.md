# 印象主成分のAIC変数増減法

## 目的・入力

9項目の印象評点を主成分分析（PCA）でまとめ、各主成分得点を音響特徴量から推定する。既存のexp027と同じ、正則化なし・任意の変数数上限なしのAIC変数増減法を適用する。機械学習実験の作成スキルに従い、再実行可能なPythonと評価図を保存する。

[台帳](../../../docs/datasets.md)の`datas/本実験データ_92名 (1).xlsx`（除外後データ・楽曲名の対応表）と`datas/acoustic_features_fixed4sec_step0_1sec_experiment60_2026-11-19.csv`を使う。exp025のload_dataを再利用し、元入力から再集計・検証する。60曲・2,760試行、練習除外、押下なしも含む。曲IDの修正後名とfilenameを照合し、重複・欠測・提示完了・評点範囲を検証する。元除外基準・作成手順は台帳上未確認。

## 特徴量・PCA

各曲の0–4、4–8、…、28–32秒の8窓から、41音響特徴量の平均・母分散（ddof=0）を計算し82変数とする。好み区間の選択・他の押下区間の除外は行わない。目的側は9項目の曲別平均評点。曲は等重み。

9評点をStandardScalerで標準化しPCA（SVD、whiten=False）を実施する。相関行列のPCAと同じ軸となる。累積寄与率80％以上に達する最小の成分数を採用する。80％は今回の初期設定で、予測性能を見て選択・調整していない。最大絶対重みの評定が正になるよう、軸の符号だけを固定する。9項目の連続性のためlike_dislikeも含むが、これは印象というより平均的好みであり、主成分の解釈で区別する。尺度端点が未確認のため、重みの正負は記録値方向として読む。

pca_weights.csvは単位長の固有ベクトルであり、評定との相関として定義する主成分負荷量とは区別する。全曲と各分割の9成分の重み・寄与率・採用フラグを記録する。

## モデル・評価・検定

exp027のselectを再利用。切片のみから、全追加候補と全削除候補のうちAICが最も小さくなる操作を反復する。改善閾値1e-4。任意上限なし、ランク落ちと残差自由度0以下は除外。正則化なし、局所探索であり大域的最小は保証しない。

楽曲単位5分割（shuffle=True、seed=42）。各学習48曲で評定の標準化・PCA・採用成分数決定・音響特徴量標準化・変数選択を行う。評価12曲への予測得点を、学習PCAの重みで標準化評点へ復元し、学習用評定スケーラーで元評点単位へ戻す。捨てた成分は0とする。評価曲の評点はPCAや選択のfitに使わない。固定した80％基準とAIC選択で、評価スコアによるハイパーパラメータ選択をしないため、内側CVは不要。

分割ごとのPC軸は同一ではない。主成分のMAEは分割ごとにcomponent_fold_scores.csvへ記録し、異なる軸を混ぜた全曲のPC相関などは計算しない。共通の元9項目の復元予測でMAE・Spearman相関・平均予測・exp027を比較する。重要度は各分割のPC回帰係数を元評点への係数に写し、絶対値を外側5分割で平均した値。正負をまたいで平均しない。

全60曲でもPCAと回帰を再推定し、採用主成分の選択係数に通常OLSのt検定と95%信頼区間を記録する。全採用成分の選択係数全体（切片除外）にBH法のFDR補正を適用する。PCAと変数選択の不確実性を含まない探索的なp値・区間であり、選択後のFDR制御や独立した効果を保証しない。独立・等分散誤差も未検証。同じ参加者の複数曲評定、評定人数・参加者構成の差に注意する。

## 実行

先にexp027を実行し比較用metrics.csvを作成する。Python依存はexp025と共通。今回不足ライブラリを置いた一時フォルダを使う実行例は以下。

```sh
PYTHONPATH=/private/tmp/music-exp025-deps MPLCONFIGDIR=/private/tmp/music-exp025-mpl .venv/bin/python experiment/印象推定/exp028_印象主成分のAIC変数増減法/analyze.py
```

numpy、pandas、scipy、scikit-learn、joblib、openpyxl、matplotlibが必要。再実行は実験フォルダ内の成果物を更新する。中間manifestはoutputs/exp028/実行ID/に保存。原データの変更やdatas/への追加は行わず、台帳の新規データ追記は不要。曲単位の集計のみ保存し、個票・参加者IDは出力しない。CSVは既存.gitignoreで除外される。

## 主な成果物

- result.md：結果・解釈・制約
- statistics.csv：採用主成分のOLS係数・t値・p値・FDR補正値
- pca_weights.csv / pca_explained_variance.csv：全曲・各分割のPCA重みと寄与率
- song_pc_scores.csv：全曲PCAでの採用主成分得点
- metrics.csv / fold_scores.csv / oof_predictions.csv：元9項目に復元した予測性能
- component_fold_scores.csv / component_oof_predictions.csv：各分割固有のPC軸の予測
- selection_path.csv：追加・削除経路
- pictures/pca_summary.png：寄与率と重み
- pictures/mae_scores.png / pictures/feature_importance.png：分割別MAEと重要度
- models/pca_stepwise.joblib：全曲の入力・評定スケーラー、PCA、回帰係数

保存モデル辞書mの使用例：`z=m['x_scaler'].transform(X[m['feature_names']])`、`pc=z@m['coefficients'].T+m['intercepts']`で採用PC得点を推定する。`m['y_scaler'].inverse_transform(pc@m['pca'].components_[:m['n_components']]+m['pca'].mean_)`で元評点へ復元する。信頼できるjoblibファイルのみ読み込む。

[結果](result.md) · [係数CSV](statistics.csv) · [PCA図](pictures/pca_summary.png)

## 主成分予測図の再生成

```sh
PYTHONPATH=/private/tmp/music-exp025-deps MPLCONFIGDIR=/private/tmp/music-exp025-mpl .venv/bin/python experiment/印象推定/exp028_印象主成分のAIC変数増減法/plot_components.py
```

component_oof_predictions.csvとcomponent_fold_scores.csvから、分割別の実測・予測図とMAE比較をpictures/component_predictions.png、pictures/component_mae.pngに保存する。図示前に各パネルのMAEを保存予測から照合する。analyze.py再実行後はこの図示コマンドも実行する。
