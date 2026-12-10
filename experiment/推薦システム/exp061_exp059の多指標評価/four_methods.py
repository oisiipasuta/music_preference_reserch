# -*- coding: utf-8 -*-
"""既存の同一条件評価から発表用4手法比較を作る。新しいモデル学習は行わない。"""
from pathlib import Path
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent
names={'直接全体のみ':'① 全体・印象なし','直接結合':'② 区間追加・印象なし','全体のみ':'③ 全体・印象あり','結合':'④ 区間追加・印象あり'}
x=pd.read_csv(P/'recommendation_metrics.csv'); s=pd.read_csv(P/'statistics.csv')
x=x[x.model.isin(names)&x.metric.isin(['ndcg','top5_rating'])].copy(); x['method']=x.model.map(names); x.to_csv(P/'four_method_metrics.csv',index=False)
rows=[]
for metric in ['ndcg','top5_rating']:
 for m in [3,5,10]:
  for a,b,label in [('直接全体のみ','直接結合','②−①：印象なしでの区間追加'),('全体のみ','結合','④−③：印象ありでの区間追加'),('直接全体のみ','全体のみ','③−①：全体での印象経由'),('直接結合','結合','④−②：区間追加での印象経由')]:
   r=s[(s.m==m)&(s.metric==metric)&(((s.method_a==a)&(s.method_b==b))|((s.method_a==b)&(s.method_b==a)))].iloc[0]
   rows.append(dict(model='対応Wilcoxon',comparison=label,m=m,metric=metric,coefficient=r.coefficient if r.method_a==b else -r.coefficient,statistic=r.statistic,p_value=r.p_value,n=r.n))
t=pd.DataFrame(rows)
# 主評価12比較、副次評価12比較をそれぞれBH補正。探索後に比較集合を絞った整理である。
for metric,g in t.groupby('metric'):
 order=np.argsort(g.p_value.to_numpy()); pv=g.p_value.to_numpy()[order]; adj=np.minimum.accumulate((pv*len(pv)/np.arange(1,len(pv)+1))[::-1])[::-1]; vals=np.empty(len(g)); vals[order]=np.minimum(adj,1); t.loc[g.index,'p_fdr_12']=vals
t['adjustment_method']='参考：指標ごと12比較のBH法FDR補正（探索後の再整理）'; t.to_csv(P/'four_method_statistics.csv',index=False)
def table(df):
 return '| '+' | '.join(df.columns)+' |\n|'+ '|'.join(['---']*len(df.columns))+'|\n'+'\n'.join('| '+' | '.join(str(v) for v in row)+' |' for row in df.itertuples(index=False,name=None))
text='# 発表用：2軸・4手法の推薦比較\n\n既存のexp059を再評価したexp061から4手法を抽出。好み評点の予測ではなく、コサイン類似度による順位付け。全手法で初期曲・対象者・分割・候補集合は同一。\n\n'
for metric,label in [('ndcg','NDCG@5（主評価）'),('top5_rating','上位5曲平均評点（副次評価）')]:
 text+='## '+label+'\n\n'; z=x[x.metric==metric].pivot(index='m',columns='method',values='mean').round(4).reset_index(); text+=table(z)+'\n\n'
 z=t[t.metric==metric][['m','comparison','coefficient','p_value','p_fdr_12']].round(6); text+=table(z)+'\n\n'
text+='## 解釈と発表表現\n\n印象なしの区間追加は初期3・5曲で微増、10曲で微減し、未補正でも有意でない。印象ありの区間追加は初期3曲で+0.0081、未補正p=0.0016。印象経由対直接推薦は初期5曲で全体・区間追加とも改善するが、3曲では有意でなく10曲では微減。印象経由が常に優れるとは言えない。\n\n印象なしは候補曲窓の最大類似度、印象ありは候補曲全体の推定印象との類似度。したがって比較は推薦パイプラインの比較で、印象推定だけの因果的な効果の分離ではない。全体のみのベクトルは窓間同一。好み区間に含まれる帯域ピーク数4列は平均ではなく区間カウントなので、41列全体は「好み区間の音響特徴量」と呼ぶ。\n\n「少ないほど有効」は未検証。初期曲数で対象参加者・候補押下集合が異なり、ある条件だけ有意でも条件間の差を証明しない。同一参加者で効果差を検定する追加分析が必要。提示するp値の補正方法を明記する。従来のp=0.0339は21比較FDRで、今回の12比較の値と混在させない。12比較FDRは結果確認後に絞った探索的再整理であり、事前設定の確認分析ではない。\n\n## 7枚の構成案\n\n1. 目的：区間情報の追加と印象空間への変換という2軸。\n2. 方法：4手法の2×2配置。82列／123列→PCA、印象経由は8印象回帰を追加。末尾は類似度による未知候補曲の順位付け。\n3. 区間追加の結果：①②、③④を同時に比較。初期3曲の④−③の改善を限定して説明。\n4. 印象経由の考え方：印象8軸への変換。先行研究の引用は実際の採用文献を別途確認して追加。\n5. 評価条件：初期3/5/10曲、対応人数88/90/91、未知参加者5分割、本人の非共通15候補、NDCG@5主評価、対応Wilcoxon。元音源の加工違いは分離していない。\n6. 4手法結果：区間追加は青、なしは灰、印象ありは実線、なしは破線。初期曲数間の直接比較はしない。\n7. まとめ：初期3曲の印象経由で区間追加が改善。印象経由は初期5曲で改善。一般化・機序・少数曲ほど有効という主張は追加検証。\n\n![4手法の比較](pictures/four_methods.png)\n\n[集約CSV](four_method_metrics.csv)・[検定CSV](four_method_statistics.csv)\n'
(P/'four_method_summary.md').write_text(text)
print(t[t.metric=='ndcg'].to_string(index=False))
