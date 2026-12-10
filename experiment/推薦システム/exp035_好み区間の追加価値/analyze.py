"""実験ID: exp035 / 実験名: 好み区間の追加価値
目的・仮説: 初期押下区間の追加で推薦が改善するか、区間が楽曲印象の予測に役立つかを試す。
特徴量・前処理: 台帳の92名XLSXと60曲固定4秒窓、0.1秒刻みで記録両端に最も近い窓。全曲82変数と選択窓41変数。
モデル・評価: 参加者5分割 seed=20261127、印象Ridge alpha=100、個人Ridge alpha=10、階層回帰はexp029。区間距離重み0.25固定。印象評定はRidge alpha=100固定。
出力: result.md、statistics.csv、fold_scores.csv、pictures、outputs/exp035/<実行ID>。個票は保存しない。
実行結果: 5分割完了。区間利用可能87/91/91名（初期3/5/10曲）。
  階層回帰NDCG=0.8101/0.8081/0.8343、区間追加=0.8130/0.8077/0.8378。
  印象MAEの差は−0.00546〜+0.00772、heavy_lightはHolm調整p=0.000403で悪化。
  既存曲・評価参加者の開発評価であり、独立した検証ではない。
"""
from pathlib import Path
from datetime import datetime
import importlib.util
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parents[3]; OUT=Path(__file__).resolve().parent

def loadmod(name,path):
 s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 exp=loadmod('exp029','experiment/推薦システム/exp029_新規利用者の印象による推薦/analyze.py')
 src=loadmod('exp025','experiment/印象推定/exp025_音源特徴量による楽曲印象予測/analyze.py')
 acoustic,_,_,_=src.load_data()
 d=pd.read_excel(ROOT/'datas/本実験データ_92名 (1).xlsx',sheet_name='除外後データ')
 d=d[d.is_practice.astype(str).str.upper().eq('FALSE') & d.song_type.isin(['common','random_train','random_test'])].copy()
 d['filename']=d.song_id.str.rsplit('__',n=1).str[-1]
 d['press']=d.has_press.astype(str).str.upper().eq('TRUE')
 w=pd.read_csv(ROOT/'datas/acoustic_features_fixed4sec_step0_1sec_experiment60_2026-11-19.csv')
 cols=[c for c in w.columns if c not in ['filename','window_start_sec','window_end_sec','window_sec']]
 assert len(cols)==41 and not d.duplicated(['participant_id','filename']).any()
 assert not w.duplicated(['filename','window_start_sec','window_end_sec']).any()
 windows={name:g.sort_values('window_end_sec').reset_index(drop=True) for name,g in w.groupby('filename')}
 selected={}; errors=[]
 for ix,row in d[d.press].iterrows():
  win=windows[row.filename]; j=np.abs(win.window_end_sec.to_numpy()-row.selected_segment_end_sec).argmin(); r=win.iloc[j]
  err=max(abs(r.window_start_sec-row.selected_segment_start_sec),abs(r.window_end_sec-row.selected_segment_end_sec)); errors.append(err)
  assert err<=.050001
  selected[ix]=r[cols].to_numpy(dtype=float)
 assert np.isfinite(np.array(list(selected.values()))).all()
 users=np.array(sorted(d.participant_id.unique())); common=sorted(d.loc[d.song_type.eq('common'),'filename'].unique())
 rec=[]; impressions=[]; weights=[]; manifest=[]
 targets=exp.IMP+['like_dislike']; splits=KFold(5,shuffle=True,random_state=20261127)
 for fold,(tr,te) in enumerate(splits.split(users),1):
  train=d[d.participant_id.isin(users[tr])]; test=d[d.participant_id.isin(users[te])]
  means=train.groupby('filename')[exp.IMP].mean().loc[acoustic.index]
  imp=make_pipeline(StandardScaler(),Ridge(alpha=100)).fit(acoustic,means)
  pred=pd.DataFrame(imp.predict(acoustic),index=acoustic.index,columns=exp.IMP)
  x=pd.DataFrame(StandardScaler().fit_transform(pred),index=pred.index,columns=pred.columns)
  z=pd.DataFrame(np.c_[np.ones(len(x)),x],index=x.index,columns=['intercept']+exp.IMP)
  groups=[(z.loc[g.filename].to_numpy(),g.like_dislike.to_numpy(float)) for _,g in train.groupby('participant_id')]
  beta,dv,noise,_=exp.fit_hierarchy(groups); pop=train.groupby('filename').like_dislike.mean(); sequence=exp.order_songs(x,common)
  # This scaler uses the available, fixed candidate catalogue, not evaluation responses.
  ws=StandardScaler().fit(w[cols].to_numpy()); winz={n:ws.transform(v[cols].to_numpy()) for n,v in windows.items()}
  for _,g in test.groupby('participant_id'):
   by=g.set_index('filename',drop=False)
   for k in (3,5,10):
    support=sequence[:k]; cand=by.index[~by.index.isin(support)]; ys=by.loc[support,'like_dislike'].to_numpy(float); yt=by.loc[cand,'like_dislike'].to_numpy(float)
    base=z.loc[cand].to_numpy()@exp.adapt(z.loc[support].to_numpy(),ys,beta,dv,noise)
    ridge=Ridge(alpha=10).fit(x.loc[support],ys).predict(x.loc[cand]); popular=pop.loc[cand].to_numpy()
    pressed=by.loc[support]; pressed=pressed[pressed.press]
    scores={'階層回帰':base,'個人別Ridge':ridge,'曲平均':popular}
    if len(pressed):
     # Mean of user-selected windows; candidate is best-matching of its available windows.
     ids=g.index[g.filename.isin(pressed.filename)]; profile=ws.transform(np.vstack([selected[i] for i in ids])).mean(axis=0)
     dist=np.array([np.mean((winz[n]-profile)**2,axis=1).min() for n in cand])
     scale=lambda a:(a-a.mean())/(a.std() if a.std()>1e-12 else 1.)
     scores['階層回帰＋区間']=scale(base)+.25*scale(dist)
    for model,score in scores.items():
     v=exp.evaluate(yt,score);rec.append(dict(fold=fold,k=k,model=model,available=bool(len(pressed)),ndcg=v['ndcg'],top5=v['top5_rating']))
  # Whole-song and same-trial chosen-window features; held-out participants.
  a=train[train.press]; b=test[test.press]
  xtr=acoustic.loc[a.filename].to_numpy(); xte=acoustic.loc[b.filename].to_numpy()
  strn=np.vstack([selected[i] for i in a.index]); stst=np.vstack([selected[i] for i in b.index])
  for target in targets:
   for name,xt,xv in [('楽曲全体',xtr,xte),('全体＋選択区間',np.c_[xtr,strn],np.c_[xte,stst])]:
    model=make_pipeline(StandardScaler(),Ridge(alpha=100)).fit(xt,a[target].to_numpy(float)); pr=model.predict(xv)
    for uid,inds in b.groupby('participant_id').indices.items():
     impressions.append(dict(fold=fold,target=target,model=name,mae=np.mean(np.abs(b.iloc[inds][target].to_numpy(float)-pr[inds]))))
    if name=='全体＋選択区間':
     for feature,co in zip(list(acoustic.columns)+['区間:'+c for c in cols],model.named_steps['ridge'].coef_):weights.append(dict(fold=fold,target=target,term=feature,coefficient=co))
  manifest.append(dict(fold=fold,train_users=len(tr),test_users=len(te),train_press=len(a),test_press=len(b)))
  print('fold',fold,'completed',flush=True)
 rec=pd.DataFrame(rec); impressions=pd.DataFrame(impressions); weights=pd.DataFrame(weights)
 # Each model's records preserve the same participant order within fold; no identifiers leave memory.
 tests=[]
 for k in (3,5,10):
  sub=rec[(rec.k==k)&rec.available]; aa=sub[sub.model.eq('階層回帰')].ndcg.to_numpy(); bb=sub[sub.model.eq('階層回帰＋区間')].ndcg.to_numpy(); mask=np.isfinite(aa)&np.isfinite(bb); diff=bb[mask]-aa[mask]
  stat,p=wilcoxon(diff) if np.any(diff!=0) else (0.,1.)
  tests.append(dict(model='対応Wilcoxon',comparison=f'{k}曲: 階層回帰＋区間 − 階層回帰',coefficient=diff.mean(),statistic=stat,p_value=p,n=len(diff)))
 for target in targets:
  sub=impressions[impressions.target.eq(target)]; a=sub[sub.model.eq('楽曲全体')].mae.to_numpy(); b=sub[sub.model.eq('全体＋選択区間')].mae.to_numpy(); diff=b-a
  stat,p=wilcoxon(diff) if np.any(diff!=0) else (0.,1.)
  tests.append(dict(model='対応Wilcoxon',comparison=f'{target}: 全体＋選択区間 − 全体 MAE',coefficient=diff.mean(),statistic=stat,p_value=p,n=len(diff)))
 ix=np.argsort([t['p_value'] for t in tests]); prev=0
 for rank,i in enumerate(ix):
  prev=max(prev,min(1.,tests[i]['p_value']*(len(ix)-rank)));tests[i]['p_adjusted']=prev
 pd.DataFrame(tests).to_csv(OUT/'statistics.csv',index=False)
 rf=rec[rec.available].groupby(['fold','k','model'])[['ndcg','top5']].mean().reset_index(); rf['task']='推薦'; rf.to_csv(OUT/'fold_scores.csv',index=False)
 im=impressions.groupby(['fold','target','model']).mae.mean().reset_index();im.to_csv(OUT/'impression_fold_scores.csv',index=False)
 metrics=rec[rec.available].groupby(['k','model'])[['ndcg','top5']].mean().reset_index(); metrics.to_csv(OUT/'recommendation_metrics.csv',index=False)
 immet=impressions.groupby(['target','model']).mae.mean().unstack(); immet.to_csv(OUT/'impression_metrics.csv')
 fonts={f.name for f in font_manager.fontManager.ttflist}
 for font in ['Hiragino Sans','Hiragino Kaku Gothic ProN','Noto Sans CJK JP']:
  if font in fonts:plt.rcParams['font.family']=font;break
 plt.rcParams['axes.unicode_minus']=False
 fig,axes=plt.subplots(1,3,figsize=(15,4))
 for ax,k in zip(axes,(3,5,10)):
  for name in ['階層回帰','階層回帰＋区間','個人別Ridge','曲平均']:
   q=rf[(rf.k==k)&rf.model.eq(name)]; ax.plot(q.fold,q.ndcg,'o-',label=name)
  ax.set(title=f'初期{k}曲',xlabel='参加者の評価分割',ylabel='NDCG@5',xticks=range(1,6),ylim=(0,1))
 axes[-1].legend(fontsize=8);fig.suptitle('押下区間を使える参加者の推薦');fig.tight_layout();fig.savefig(OUT/'pictures/ndcg_scores.png',dpi=150);plt.close(fig)
 fig,axes=plt.subplots(3,3,figsize=(13,10))
 for ax,target in zip(axes.flat,targets):
  for model in ['楽曲全体','全体＋選択区間']:
   q=im[(im.target==target)&im.model.eq(model)];ax.plot(q.fold,q.mae,'o-',label=model)
  ax.set(title=target,xlabel='参加者の評価分割',ylabel='平均絶対誤差',xticks=range(1,6))
 axes[0,0].legend(fontsize=8);fig.suptitle('押下試行の印象評定：参加者単位の評価');fig.tight_layout();fig.savefig(OUT/'pictures/impression_mae.png',dpi=150);plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,7));impw=weights.assign(value=weights.coefficient.abs()).groupby('term').value.mean().nlargest(15).sort_values();ax.barh(impw.index,impw.values);ax.set(title='印象予測の標準化係数の大きさ',xlabel='絶対値（9評定・5分割の平均）',ylabel='特徴量');fig.tight_layout();fig.savefig(OUT/'pictures/feature_importance.png',dpi=150);plt.close(fig)
 available=rec[rec.model.eq('階層回帰')].groupby('k').available.agg(['sum','count'])
 lines=['# 好み区間の追加価値','','92名・60曲の本番試行を参加者単位で5分割。固定4秒窓の最終選択区間を照合し、候補となる既存曲を推薦した。初期押下がある参加者内で同じ候補曲を比較する。','','| 初期曲数 | 押下利用可能人数 / 評価人数 | 方法 | NDCG@5 | 上位5曲の平均評点 |','|---:|---:|---|---:|---:|']
 for _,r in metrics.iterrows():lines.append(f'| {r.k} | {int(available.loc[r.k,"sum"])} / {int(available.loc[r.k,"count"])} | {r.model} | {r.ndcg:.3f} | {r.top5:.3f} |')
 lines+=['', '今回の固定設定では、区間追加による推薦の差は小さく、12検定のHolm調整後に改善は確認できなかった。詳細は統計CSVを参照。', '', '区間を加えた方法は、初期の選択窓を平均した特徴と各候補曲の最も近い窓との距離を、階層回帰の評点予測に固定重み0.25で加える探索的な方法。距離と評点予測は候補曲内でそれぞれ標準化した。押下がない場合は階層回帰を使う。初期曲数ごとに対象者・候補集合が変わるため、曲数間の直接比較はできない。','','## 印象評定の追加予測','','押下あり試行だけで、楽曲全体の音響特徴量にその試行の選択区間を追加した場合の参加者平均MAEを比較。試行の実際の選択区間を使うため、推薦前に利用できる予測性能ではない。','','| 評定項目 | 楽曲全体 | 全体＋選択区間 | 差（追加後−追加前） |','|---|---:|---:|---:|']
 for target in targets:
  a=immet.loc[target,'楽曲全体']; b=immet.loc[target,'全体＋選択区間'];lines.append(f'| {target} | {a:.3f} | {b:.3f} | {b-a:+.3f} |')
 lines+=['', '印象予測の追加効果も小さく、改善方向の差はHolm調整後に有意ではなかった。heavy_lightは追加後のMAEが増加した。詳細は統計CSVを参照。', '', '検定は参加者内の対応差についてWilcoxon検定を行い、推薦3件と印象9件の計12件をHolm法で補正した。分割内で学習が共有されるため探索的に解釈する。正則化と距離重みは固定した試行設定で、優劣を最適化した比較ではない。','','既存曲・新規参加者の開発評価であり、未知曲や独立データに対する検証ではない。固定窓への照合のため冒頭の短い選択区間に押下後の音が含まれ得る。候補窓は互いに重なり、他の押下区間は除外していない。元データの除外条件は未確認。','','[方法](README.md)・[統計検定](statistics.csv)・[推薦性能](recommendation_metrics.csv)・[印象性能](impression_metrics.csv)・[分割別推薦](pictures/ndcg_scores.png)・[分割別印象](pictures/impression_mae.png)・[係数](pictures/feature_importance.png)']
 (OUT/'result.md').write_text('\n'.join(lines)+'\n')
 run=ROOT/'outputs/exp035'/datetime.now().strftime('%Y%m%dT%H%M%S');run.mkdir(parents=True);(run/'manifest.json').write_text(json.dumps(dict(folds=manifest,n_trials=len(d),press_trials=int(d.press.sum()),max_match_error=max(errors),seed=20261127),ensure_ascii=False,indent=2))
 print(metrics.to_string(index=False));print(immet.to_string());print(pd.DataFrame(tests).to_string(index=False));print('availability',available.to_string())
if __name__=='__main__': main()
