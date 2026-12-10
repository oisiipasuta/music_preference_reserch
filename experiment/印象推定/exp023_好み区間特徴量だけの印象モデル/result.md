# 好み区間の特徴量だけを固定効果に使った印象評点モデル

共通15曲・91名の押下あり964試行について、提示された楽曲全体への1〜7の評点を目的変数とし、選択された4秒窓の特徴量41個を候補にAICによる変数増減法を適用した。参加者と楽曲のランダム切片を全モデルに指定した。

## 最終モデル

| 印象評点 | 選択された好み区間の特徴量 | 項数 | 選択モデルのAIC | AICの低下 |
| --- | --- | ---: | ---: | ---: |
| 明るい／暗い | `mfcc_5`, `mfcc_15`, `mfcc_18`, `low_peaks`, `middle_peaks`, `chroma_mean_D`, `chroma_mean_G` | 7 | 2708.21 | 40.56 |
| 滑らか／粗い | `low_peaks` | 1 | 2703.49 | 34.56 |
| 豊か／貧弱 | `spectral_centroids`, `mfcc_1`, `mfcc_8`, `chroma_mean_E`, `chroma_mean_G_sharp` | 5 | 2567.74 | 13.57 |
| 澄んだ／濁った | `spectral_centroids`, `spectral_bandwidth`, `mfcc_2`, `mfcc_5`, `mfcc_8`, `mfcc_14`, `middle_peaks`, `chroma_mean_D`, `chroma_mean_D_sharp`, `chroma_mean_A` | 10 | 2566.90 | 26.55 |
| 激しい／穏やか | `mfcc_3`, `mfcc_5`, `mfcc_6`, `mfcc_10`, `middle_peaks`, `chroma_mean_C`, `chroma_mean_C_sharp`, `chroma_mean_F`, `chroma_mean_A`, `chroma_mean_A_sharp`, `chroma_mean_B` | 11 | 2821.13 | 56.11 |
| 重い／軽い | `mfcc_5`, `mfcc_18`, `low_peaks`, `middle_peaks` | 4 | 2801.49 | 12.13 |
| 柔らかい／硬い | `mfcc_8`, `mfcc_12`, `middle_peaks`, `chroma_mean_D`, `chroma_mean_G_sharp`, `chroma_mean_B` | 6 | 2691.99 | 25.81 |
| 厚い／薄い | `mfcc_10`, `mfcc_16`, `chroma_mean_C_sharp`, `chroma_mean_F`, `chroma_mean_B` | 5 | 2623.22 | 10.20 |
| 好き／嫌い | `chroma_mean_C`, `chroma_mean_G`, `chroma_mean_A_sharp` | 3 | 2456.23 | 7.59 |

AICの低下は、同じ評点のランダム切片のみのモデルのAICから、選択モデルのAICを引いた値。9評定すべてで1項以上が選ばれ、AICの低下が最大だったのは「激しい／穏やか」の56.11だった。「滑らか／粗い」は `low_peaks` の1項で34.56下がった。

「好き／嫌い」の最終モデルでは、ほかの2特徴量が一定のとき、各クロマ特徴量が1標準偏差増えるごとのオッズ比は `chroma_mean_C` が0.80、`chroma_mean_G` が0.76、`chroma_mean_A_sharp` が1.59だった。オッズ比の向きは、記録された評点1〜7の高低を表す。

## 解釈

今回のモデルは、選ばれた4秒窓の情報と楽曲全体の評点との関連を示す。元の特徴量には曲ごとの音響特性も反映されるので、同じ曲で選ぶ区間が違うことによる関連を調べる場合は、曲全体を基準にした [exp022](../exp022_全印象評定の変数増減法/result.md) のモデルが対応する。

6評定で楽曲ランダム切片の標準偏差が0.001未満だった。5評定では選択された説明変数の最大VIFが10を超え、最も高い「澄んだ／濁った」では53.02だった。相関する説明変数の個別係数には注意が要る。変数選択と当てはまりの比較に同じ試行を使った探索結果であり、未使用の楽曲での予測性能は未評価。

- [評定ごとのAICの低下](pictures/aic_improvement.png)
- [係数・オッズ比・未調整p値CSV](statistics.csv)
- [変数の追加・削除経路CSV](selection_path.csv)
- [モデルと実行手順](README.md)
