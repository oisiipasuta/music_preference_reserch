"""主成分得点を目的変数とした外側交差検証の予測結果を描画する。
分割ごとの主成分軸を混ぜず、評価分割別に表示する。
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT=Path(__file__).resolve().parent
for font in ['Hiragino Sans','Hiragino Kaku Gothic ProN','Noto Sans CJK JP']:
    if font in {f.name for f in font_manager.fontManager.ttflist}:
        plt.rcParams['font.family']=font; break
plt.rcParams['axes.unicode_minus']=False
pred=pd.read_csv(OUT/'component_oof_predictions.csv')
scores=pd.read_csv(OUT/'component_fold_scores.csv')
components=sorted(pred.component.unique(),key=lambda c:int(c[2:]))
folds=sorted(pred.fold.unique())
fig,axes=plt.subplots(len(components),len(folds),figsize=(19,11),squeeze=False)
colors=['#2671b8','#e18428','#36845b']
for row,component in enumerate(components):
    for col,fold in enumerate(folds):
        ax=axes[row,col]; d=pred[(pred.component==component)&(pred.fold==fold)]
        if d.empty:
            ax.set_visible(False); continue
        score=scores[(scores.component==component)&(scores.fold==fold)].iloc[0]
        np.testing.assert_allclose(np.abs(d.observed-d.predicted).mean(),score.mae)
        lo=min(d.observed.min(),d.predicted.min()); hi=max(d.observed.max(),d.predicted.max()); margin=max((hi-lo)*.12,.1)
        ax.scatter(d.observed,d.predicted,s=35,alpha=.85,color=colors[row%3])
        ax.plot([lo-margin,hi+margin],[lo-margin,hi+margin],'--',color='gray',lw=1,label='完全一致')
        ax.set(xlim=(lo-margin,hi+margin),ylim=(lo-margin,hi+margin),title=f'第{row+1}主成分・評価分割{fold}\nMAE={score.mae:.3f}／選択{int(score.n_selected)}変数',xlabel='実測主成分得点',ylabel='予測主成分得点')
        ax.set_aspect('equal',adjustable='box'); ax.grid(alpha=.15)
fig.suptitle('主成分得点の予測結果（学習に使っていない楽曲）',fontsize=18)
fig.text(.5,.012,'各パネルは評価12曲。破線は実測値と予測値の一致。主成分軸は各学習分割で計算しているため、分割間で同じ軸とは限らない。',ha='center',fontsize=12)
fig.tight_layout(rect=(0,.035,1,.95)); fig.savefig(OUT/'pictures/component_predictions.png',dpi=160); plt.close(fig)
fig,axes=plt.subplots(1,len(components),figsize=(16,5),squeeze=False)
for j,component in enumerate(components):
    ax=axes[0,j]; d=scores[scores.component==component].sort_values('fold'); positions=np.arange(len(d))
    ax.bar(positions-.18,d.mae,width=.36,label='音響特徴量からの予測',color=colors[j%3])
    ax.bar(positions+.18,d.baseline_mae,width=.36,label='学習曲の平均予測（得点0）',color='#b9bec6')
    ax.set(xticks=positions,xticklabels=d.fold,xlabel='評価分割',ylabel='平均絶対誤差（主成分得点）',title=f'第{j+1}主成分'); ax.legend(fontsize=9)
fig.suptitle('主成分ごとの予測誤差と平均予測の比較')
fig.text(.5,.01,'小さいほど良い。分割ごとに主成分軸が異なるため、同じ軸として分割をまとめた平均は示さない。',ha='center')
fig.tight_layout(rect=(0,.05,1,.94)); fig.savefig(OUT/'pictures/component_mae.png',dpi=160); plt.close(fig)
print('Created component_predictions.png and component_mae.png; MAE verified against saved predictions.')
