# 音源特徴量による楽曲印象予測

## 目的と入力

音源から計算できる特徴量によって、未知の楽曲の平均印象評点を推定する。
[データ台帳](../../../docs/datasets.md) に記載の次の入力を読み取る。原本は変更しない。

- `datas/本実験データ_92名 (1).xlsx`：「除外後データ」「楽曲名の対応表」
- `datas/acoustic_features_fixed4sec_step0_1sec_experiment60_2026-11-19.csv`

## 前処理と除外

本番の共通15曲・学習30曲・テスト15曲を使い、練習を除外する。押下なしも使用する。参加者×楽曲の重複、32秒の提示完了、対応表との一致、9項目が欠測なく1〜7であることを確認し、不適合なら停止する。元データの除外基準・作成手順は台帳上未確認。

`修正後`のsong_idの最後の`__`以降とCSVのfilenameで結合する。各曲について0–4、4–8、…、28–32秒の重複しない8窓を抽出し、41特徴量の平均と母分散（ddof=0）を算出する。列名は元名に`__mean`、`__var`を付けた計82列。好み区間の照合や他押下区間の除外は行わない。分散は窓間の変動であり、元音響波形の分散ではない。

9項目それぞれの評点を曲ごとに平均する。like_dislikeは平均的な好みの項目として区別する。曲ごとの人数も記録するが、学習・評価は曲を等重みとする。曲別集計のみ保存し、参加者個票・識別情報は出力しない。

## モデルと評価

項目ごとにStandardScalerとRidge回帰をPipelineで学習。1行1曲のKFold外側5分割（shuffle=True、seed=42）により同一曲が学習・評価に混ざらないようにする。内側4分割（seed=43）のMAEでalphaを選ぶ。候補は10の-3乗〜5乗の対数等間隔17点。標準化は各学習分割の中でfitする。欠測補完・特徴量選択は行わない。

比較対象は外側学習曲の平均評点を常に返す予測。外側予測を結合したMAEとSpearman順位相関、分割別MAEを記録する。順位相関は記述指標として使用し、p値による検定は行わない。statistics.csvは各外側モデルの標準化係数を1行1係数で記録する。外側モデルの検定統計量・p値は未検定のため空欄。全曲再学習モデルの係数の置換検定は下記を参照。重要度は外側5モデルの係数絶対値の平均である。

全60曲でも内側CVでalphaを選び再学習し、前処理込みモデルをmodels/に保存する。このモデル自体を外側評価に使うことはない。入力はsong_summary.csvと同じ82列・同じ順序。保存モデルは`joblib.load`で読み込み、辞書の`pipeline.predict(X[features])`で推定可能。信頼できるモデルファイルのみ読み込む。

## 実行

リポジトリルートでPython 3.9以上とnumpy、pandas、scipy、scikit-learn、joblib、openpyxl、matplotlibを使う。

```sh
.venv/bin/python experiment/印象推定/exp025_音源特徴量による楽曲印象予測/analyze.py
```

今回不足していた描画・Excel読取ライブラリは一時フォルダへ導入したため、今回と同じ環境では次で再実行する。

```sh
PYTHONPATH=/private/tmp/music-exp025-deps MPLCONFIGDIR=/private/tmp/music-exp025-mpl .venv/bin/python experiment/印象推定/exp025_音源特徴量による楽曲印象予測/analyze.py
```

依存版はrun_manifest.jsonを参照。再実行は実験フォルダ内の成果物を更新し、実行ごとのmanifestをoutputs/exp025/にも保存する。図は日本語、特徴量名は集計データの列名をそのまま使用する。スコア図はMAEのためmae_scores.pngという名前にした。

[結果](result.md) · [係数CSV](statistics.csv) · [特徴量重要度](pictures/feature_importance.png) · [分割別MAE](pictures/mae_scores.png)

CSVは既存の.gitignoreで除外されるため、コードのGit追跡とは別に保管が必要。入力データの追加はなく、台帳の新規データ追記は不要。

## 係数のp値

`coefficient_pvalues.py`で全60曲のモデルの係数に置換p値を付ける。元入力の再読込と検証後、共通・学習・テスト各群内で9項目の曲別平均評点を同じ並びで置換する。毎回、元と同じ4分割CVのMAEでalphaを選び直し、全曲モデルの標準化係数を計算する。標準化は分割の学習曲内で実施。行列作用素による一括計算を用い、観測9項目と置換1件についてGridSearchCVとの係数・alphaの一致を検証する。

既定19,999回、乱数種20261127。係数の絶対値を検定統計量とする両側p値は(観測以上の回数+1)/(置換回数+1)。9項目×82係数の738検定を一つのfamilyとしてBenjamini–Hochberg法によるFDR補正を行う。`p_adjusted`と`p_fdr_bh`がFDR補正値、`p_holm`に従来のHolm補正値を残す。p値の最小値は0.00005。statistics.csvのmodel=Ridge_coefficient_permutation、fold=fullに738行を追記する。外側モデルと異なり、この係数は全60曲への当てはまりを表す。

帰無仮説は曲群内の評点ベクトルの交換可能性。他の特徴量の関連を維持した個別係数の条件付き検定ではない。曲群内にも評定人数・参加者構成の相違があり、交換可能性は保証されない。探索的な関連として解釈し、独立効果・因果効果の証拠としない。通常のOLSのt検定ではない。

```sh
PYTHONPATH=/private/tmp/music-exp025-deps MPLCONFIGDIR=/private/tmp/music-exp025-mpl .venv/bin/python experiment/印象推定/exp025_音源特徴量による楽曲印象予測/coefficient_pvalues.py
```

analyze.pyを再実行するとstatistics.csvとresult.mdが再生成されるため、その後に上記コマンドを再実行する。置換回数は`--permutations`、乱数種は`--seed`で変更可能。使用設定はcoefficient_permutation_manifest.jsonに保存する。

FDR補正は9項目全体をまとめて行い、項目別に別々の補正は行わない。Benjamini–Hochberg法のFDR制御は独立性または一定の正の依存条件を前提とする。今回の相関する特徴量・評定でその条件は確認していないため、探索的な結果として扱う。
