# 本番60曲の好み区間と楽曲全体の印象

本番60曲の押下あり1,947試行（91名）について、選ばれた4秒窓の音響特徴量だけを固定効果の候補とし、全9評点の順序ロジスティック混合モデルを作った。押下あり試行は共通15曲で964、学習30曲で654、テスト15曲で329。全試行で窓の照合ができ、両端の最大誤差は0.049995秒だった。9評点に欠測はなかった。

## 最終モデル

| 印象評点 | 15曲版の項数 | 60曲版の項数 | 60曲版で選択した好み区間の特徴量 | 60曲版のAIC低下 |
| --- | ---: | ---: | --- | ---: |
| 明るい／暗い | 7 | 6 | `zcr`, `mfcc_5`, `low_peaks`, `high_peaks`, `chroma_mean_D`, `chroma_mean_D_sharp` | 124.83 |
| 滑らか／粗い | 1 | 2 | `mfcc_1`, `low_peaks` | 103.05 |
| 豊か／貧弱 | 5 | 6 | `zcr`, `mfcc_4`, `mfcc_9`, `mfcc_15`, `chroma_mean_E`, `chroma_mean_G` | 40.59 |
| 澄んだ／濁った | 10 | 5 | `zcr`, `mfcc_4`, `middle_peaks`, `chroma_mean_E`, `chroma_mean_A_sharp` | 43.02 |
| 激しい／穏やか | 11 | 10 | `mfcc_1`, `mfcc_5`, `mfcc_6`, `mfcc_8`, `low_peaks`, `middle_peaks`, `high_peaks`, `chroma_mean_C_sharp`, `chroma_mean_G`, `chroma_mean_A` | 153.20 |
| 重い／軽い | 4 | 3 | `mfcc_5`, `high_peaks`, `chroma_mean_C` | 47.42 |
| 柔らかい／硬い | 6 | 7 | `spectral_rolloff`, `mfcc_3`, `mfcc_6`, `mfcc_8`, `mfcc_12`, `middle_peaks`, `chroma_mean_E` | 84.64 |
| 厚い／薄い | 5 | 4 | `mfcc_6`, `mfcc_7`, `mfcc_8`, `chroma_mean_D` | 11.44 |
| 好き／嫌い | 3 | 7 | `zcr`, `mfcc_9`, `mfcc_16`, `chroma_mean_C_sharp`, `chroma_mean_E`, `chroma_mean_F_sharp`, `chroma_mean_A` | 23.20 |

AICの低下は、60曲データでランダム切片のみのモデルのAICから選択モデルのAICを引いた値。15曲版の項数は [exp023](../exp023_好み区間特徴量だけの印象モデル/result.md) による。60曲版では4評点で項数が増え、5評点で減った。「好き／嫌い」は3項から7項、「澄んだ／濁った」は10項から5項だった。

## 特徴量候補を増やす場合

15曲版から楽曲数は4倍、使用試行数は約2倍になった。既存41個の候補の中には依然として強く相関する項があり、60曲の対象窓で `spectral_centroids` と `spectral_rolloff` のPearson相関は0.995だった。4秒内の音量変動など別の情報を表す指標を候補に加え、標準化と変数選択を学習側だけで行う楽曲単位の交差検証で、予測への寄与を評価できる。

同じ試行で変数を選びAICを比較した探索結果で、未使用の楽曲での予測性能は未評価。4評点で楽曲ランダム切片の標準偏差が0.001未満だった。「激しい／穏やか」と「柔らかい／硬い」では選択項の最大VIFが10を超え、個々の係数の解釈には注意が要る。

- [60曲版のAICの低下](pictures/aic_improvement.png)
- [最終モデルの係数・オッズ比・未調整p値CSV](statistics.csv)
- [追加・削除の経路CSV](selection_path.csv)
- [モデルと再実行手順](README.md)
