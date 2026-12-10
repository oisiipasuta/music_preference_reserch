# -*- coding: utf-8 -*-
"""実験ID: exp065 / 実験名: 印象推定を介した好み評点予測
目的・仮説: 初期押下曲の全体嗜好に曲内相対区間嗜好を加えると好み評点予測が改善するか。
特徴量・前処理: 台帳の本番XLSXと固定4秒60曲・最大4秒窓CSV。全体平均分散82、区間41。
  区間は各曲全320窓で曲内標準化。記録両端最近傍照合、最大誤差0.05秒。
モデル・評価: 未知参加者5分割×非共通45曲5分割。seed=20261127。共通曲でPCA80%。
  全体PCA・区間PCAは別々。押下曲の単位長ベクトル平均を嗜好とする。
  候補曲PCAと嗜好の全交互作用をRidge(alpha=100固定)で回帰。設定選択なし。
  初期3/5/10曲の押下あり同一参加者、本人の非共通15候補でMAE/RMSE/NDCG@5/上位評点。
出力: 本フォルダの集約CSV・統計CSV・日本語図・README/result。中間出力outputs/exp065/。
実行結果: 実行済。全体印象NDCG=0.8159/0.8305/0.8338、結合印象=0.8125/0.8329/0.8439。
  NDCGの結合対全体の未補正p=0.500661/0.963514/0.185635。
  分割別スコアと標準偏差はfold_scores.csv/fold_score_summary.csv。
"""
from pathlib import Path
from datetime import datetime
import json,sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
ROOT=Path(__file__).resolve().parents[3]; OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
import segment_recommender_base as b
SEED=20261127; MS=[3,5,10]

def transform_fit(x):
 sc=StandardScaler().fit(x); pc=PCA(n_components=.8,svd_solver='full').fit(sc.transform(x)); return sc,pc

def apply(x,fit): return fit[1].transform(fit[0].transform(x))

def inputs(candidate,p,q,mode):
 n=len(candidate); blocks=[candidate]; labels=['候補_'+name for name in b.IMP_COLS]
 for prefix,profile in ([('結合嗜好',q)] if mode=='結合印象嗜好' else [('全体印象嗜好',p),('区間嗜好',q)]):
  if mode=='候補全体のみ' or (prefix=='区間嗜好' and mode not in ['全体＋区間印象嗜好','結合印象嗜好']): continue
  tiled=np.broadcast_to(profile,(n,len(profile)))
  blocks.extend([tiled,(tiled[:,:,None]*candidate[:,None,:]).reshape(n,-1)])
  labels.extend([f'{prefix}_{b.IMP_COLS[i]}' for i in range(len(profile))])
  labels.extend([f'{prefix}_{b.IMP_COLS[i]}×候補_{b.IMP_COLS[j]}' for i in range(len(profile)) for j in range(candidate.shape[1])])
 return np.concatenate(blocks,axis=1),labels

def main():
 z=b.load_experiment60_bundle(ROOT); d=z['trials']; names=z['song_names']; cols=z['cols']; pos={n:i for i,n in enumerate(names)}
 common=sorted(d[d.song_type.eq('common')].filename.unique()); cp=[pos[n] for n in common]; nc=np.array(sorted(set(names)-set(common)))
 full=z['acoustic82'].to_numpy(float); users=np.array(sorted(d.participant_id.unique()))
 w=pd.read_csv(ROOT/'datas/acoustic_features_sliding_max4sec_step0_1sec.csv'); w['stem']=w.filename.astype(str).str.replace(r'\.wav$','',regex=True)
 wins=[w[w.stem.eq(n)].sort_values('window_end_sec').reset_index(drop=True) for n in names]
 raw=np.stack([g[cols].to_numpy(float) for g in wins]); assert np.isfinite(raw).all()
 sd=raw.std(1,keepdims=True); rel=(raw-raw.mean(1,keepdims=True))/np.where(sd>1e-12,sd,1)
 selected={}; errors=[]
 for r in d[d.press].itertuples():
  g=wins[pos[r.filename]]; err=np.maximum(abs(g.window_start_sec-r.selected_segment_start_sec),abs(g.window_end_sec-r.selected_segment_end_sec)).to_numpy(); j=int(err.argmin()); errors.append(float(err[j])); selected[(r.participant_id,r.filename)]=j
 assert max(errors)<=.050001
 sequence=b.order_songs(pd.DataFrame(StandardScaler().fit_transform(full[cp]),index=common),common)
 groups={uid:g.set_index('filename') for uid,g in d.groupby('participant_id')}
 records=[]; foldmeta=[]; coefrows=[]
 for uf,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=SEED).split(users),1):
  trainusers=set(users[tr]); testusers=set(users[te]); assert not trainusers&testusers
  ft=transform_fit(full[cp]); c=apply(full,ft); fn=b.normalize_rows(c)
  presses=d[d.participant_id.isin(trainusers)&d.song_type.eq('common')&d.press]
  xs=np.stack([rel[pos[r.filename],selected[(r.participant_id,r.filename)]] for r in presses.itertuples()]); qt=transform_fit(xs)
  qr=apply(rel.reshape(-1,41),qt).reshape(len(names),raw.shape[1],-1); qn=b.normalize_rows(qr)
  # 既存の123列直接類似度方式も同一評価集合に追加。
  fs=StandardScaler().fit(full[cp]); f=fs.transform(full); joint=np.concatenate([np.repeat(f[:,None,:],raw.shape[1],axis=1),rel],axis=2)
  jtrain=np.stack([joint[pos[r.filename],selected[(r.participant_id,r.filename)]] for r in presses.itertuples()]); jt=transform_fit(jtrain); jn=b.normalize_rows(apply(joint.reshape(-1,123),jt).reshape(len(names),raw.shape[1],-1))
  # 共通曲の同じ学習押下試行から8印象を推定。非共通曲印象は使わない。
  si=np.array([pos[r.filename] for r in presses.itertuples()]); wi=np.array([selected[(r.participant_id,r.filename)] for r in presses.itertuples()])
  yimp=presses[b.IMP_COLS].to_numpy(float); iscale=StandardScaler().fit(yimp)
  def fit_impression(xtrain,xall):
   scaler=StandardScaler().fit(xtrain)
   reg=Ridge(alpha=100.).fit(scaler.transform(xtrain),yimp)
   return iscale.transform(reg.predict(scaler.transform(xall)))
  # 全体PCAも他のモデルと同じ押下試行で学習し直して学習形式を統一。
  ft=transform_fit(full[si]); acoustic_c=apply(full,ft)
  c=fit_impression(acoustic_c[si],acoustic_c); fn=b.normalize_rows(c)
  seg_train=apply(xs,qt); seg_all=apply(rel.reshape(-1,41),qt)
  qr=fit_impression(seg_train,seg_all).reshape(len(names),raw.shape[1],8); qn=b.normalize_rows(qr)
  joint_train_pc=apply(jtrain,jt); joint_all_pc=apply(joint.reshape(-1,123),jt)
  joint_imp=fit_impression(joint_train_pc,joint_all_pc).reshape(len(names),raw.shape[1],8); jn=b.normalize_rows(joint_imp)
  profiles={}
  for uid,by in groups.items():
   for m in MS:
    support=by.loc[sequence[:m]]; support=support[support.press]
    if not len(support): continue
    ii=[pos[n] for n in support.index]; jj=[selected[(uid,n)] for n in support.index]
    profiles[(uid,m)]=(fn[ii].mean(0),qn[ii,jj].mean(0),jn[ii,jj].mean(0))
  # メモリ内のみで各人15曲のOOF予測を結合し、その後ランキング評価。
  predictions={}
  for sf,(stri,stei) in enumerate(KFold(5,shuffle=True,random_state=SEED+1).split(nc),1):
   trainsongs=set(nc[stri]); testsongs=set(nc[stei]); assert not trainsongs&testsongs
   for m in MS:
    trainpairs=[]
    for uid in users[tr]:
     if (uid,m) not in profiles: continue
     by=groups[uid]; ns=sorted(set(by.index)&trainsongs)
     if ns: trainpairs.append((uid,ns))
    if not trainpairs: raise RuntimeError('学習試行なし')
    for mode in ['候補全体のみ','全体印象嗜好','全体＋区間印象嗜好','結合印象嗜好']:
     X=[]; Y=[]
     for uid,ns in trainpairs:
      p,q,j=profiles[(uid,m)]; q=j if mode=='結合印象嗜好' else q; xx,labels=inputs(c[[pos[n] for n in ns]],p,q,mode); X.append(xx); Y.extend(groups[uid].loc[ns,'like_dislike'].to_numpy(float))
     X=np.concatenate(X); Y=np.array(Y); scaler=StandardScaler().fit(X); model=Ridge(alpha=100.).fit(scaler.transform(X),Y)
     for name,value in zip(labels,model.coef_): coefrows.append(dict(user_fold=uf,song_fold=sf,m=m,model=mode,feature=name,importance=abs(float(value))))
     for uid in users[te]:
      if (uid,m) not in profiles: continue
      by=groups[uid]; ns=sorted(set(by.index)&testsongs)
      if not ns: continue
      p,q,j=profiles[(uid,m)]; q=j if mode=='結合印象嗜好' else q; xx,_=inputs(c[[pos[n] for n in ns]],p,q,mode); pred=np.clip(model.predict(scaler.transform(xx)),1,7)
      predictions.setdefault((uid,m,mode),{}).update(zip(ns,pred))
    foldmeta.append(dict(user_fold=uf,song_fold=sf,m=m,train_users=len(tr),test_users=len(te),train_songs=len(trainsongs),test_songs=len(testsongs),train_trials=len(Y),whole_pcs=c.shape[1],segment_pcs=qr.shape[2],joint_pcs=jn.shape[2]))
  for uid in users[te]:
   by=groups[uid]; ns=sorted(by.index[by.song_type.ne('common')]); ii=[pos[n] for n in ns]; y=by.loc[ns,'like_dislike'].to_numpy(float)
   for m in MS:
    if (uid,m) not in profiles: continue
    for mode in ['候補全体のみ','全体印象嗜好','全体＋区間印象嗜好','結合印象嗜好']:
     pred=predictions[(uid,m,mode)]; assert set(pred)==set(ns)
     yy=np.array([pred[n] for n in ns]); ev=b.evaluate_ranking(y,yy)
     records.append(dict(fold=uf,m=m,model=mode,mae=np.abs(y-yy).mean(),rmse=np.sqrt(np.mean((y-yy)**2)),ndcg=ev['ndcg'],top5=ev['top5_rating']))
    p,q,j=profiles[(uid,m)]
    for mode,score in [('全体印象類似度',-(fn[ii]@(p/(np.linalg.norm(p)+1e-12)))),('結合印象類似度',-np.max(jn[ii]@(j/(np.linalg.norm(j)+1e-12)),axis=1))]:
     ev=b.evaluate_ranking(y,score); records.append(dict(fold=uf,m=m,model=mode,mae=np.nan,rmse=np.nan,ndcg=ev['ndcg'],top5=ev['top5_rating']))
  print(f'参加者分割{uf}/5 完了',flush=True)
 r=pd.DataFrame(records); keys=['mae','rmse','ndcg','top5']; long=r.melt(id_vars=['fold','m','model'],value_vars=keys,var_name='metric',value_name='value')
 metrics=long.groupby(['m','model','metric']).agg(mean=('value','mean'),sd=('value','std'),n=('value','count')).reset_index(); folds=long.groupby(['fold','m','model','metric']).value.mean().reset_index()
 tests=[]
 for m in MS:
  for a,other in [('結合印象嗜好','全体印象嗜好'),('結合印象嗜好','全体＋区間印象嗜好'),('結合印象嗜好','結合印象類似度'),('全体＋区間印象嗜好','全体印象嗜好'),('全体印象嗜好','候補全体のみ'),('全体＋区間印象嗜好','候補全体のみ'),('全体印象嗜好','全体印象類似度'),('全体＋区間印象嗜好','結合印象類似度')]:
   for key in keys:
    av=r[(r.m==m)&r.model.eq(a)][key].to_numpy(); bv=r[(r.m==m)&r.model.eq(other)][key].to_numpy(); mask=np.isfinite(av)&np.isfinite(bv)
    if not mask.any(): continue
    diff=av[mask]-bv[mask]; stat,p=wilcoxon(diff) if np.any(diff) else (0.,1.)
    tests.append(dict(model='対応Wilcoxon',comparison=f'{a}−{other}',m=m,metric=key,coefficient=diff.mean(),statistic=stat,p_value=p,n=len(diff),adjustment_method='補正なし（探索的）'))
 for name,df in [('recommendation_metrics',metrics),('fold_scores',folds),('statistics',pd.DataFrame(tests)),('fold_manifest',pd.DataFrame(foldmeta))]:df.to_csv(OUT/f'{name}.csv',index=False)
 coef=pd.DataFrame(coefrows); importance=coef.groupby(['m','model','feature']).importance.mean().reset_index(); importance.to_csv(OUT/'coefficient_importance.csv',index=False)
 run=ROOT/'outputs/exp065'/datetime.now().strftime('%Y%m%dT%H%M%S'); run.mkdir(parents=True)
 summary=dict(seed=SEED,max_endpoint_error=max(errors),sequence=sequence,folds=foldmeta); (run/'manifest.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
 print(metrics.to_string(index=False)); print(pd.DataFrame(tests).to_string(index=False))
if __name__=='__main__':main()
