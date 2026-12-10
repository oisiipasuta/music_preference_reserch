"""時刻の説明変数なしで音響特徴量とPCAによる区間予測を比較する。"""
from pathlib import Path
import importlib.util
import io
import subprocess
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.optimize import minimize
from scipy.special import logsumexp

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
path=ROOT/'experiment/推薦システム/exp042_4秒以降の聴取者群別予測/analyze.py'
spec=importlib.util.spec_from_file_location('exp042',path)
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
base=prev.base


def fit_predict(train_features, counts, test_features):
    flat=train_features.reshape(-1,train_features.shape[-1])
    center=flat.mean(axis=0); scale=flat.std(axis=0); scale[scale==0]=1
    train=(train_features-center)/scale; test=(test_features-center)/scale
    totals=counts.sum(axis=1,keepdims=True); n=totals.sum()
    def objective(beta):
        logits=train@beta
        lp=logits-logsumexp(logits,axis=1,keepdims=True)
        grad=((np.exp(lp)*totals-counts)[:,:,None]*train).sum(axis=(0,1))/n+base.RIDGE*beta
        return -(counts*lp).sum()/n+.5*base.RIDGE*(beta@beta),grad
    fitted=minimize(objective,np.zeros(train.shape[-1]),method='L-BFGS-B',jac=True,options={'gtol':1e-8,'ftol':1e-12})
    if not fitted.success: raise RuntimeError(fitted.message)
    logits=test@fitted.x
    return logits-logsumexp(logits,axis=1,keepdims=True),fitted.x


def main():
    query='''source("src/common_song_trials.R")
d <- read_song_trials(c("common", "random_train", "random_test"))
d <- subset(d, has_press == "TRUE", select=c(participant_id,song,selected_audio_time_sec))
write.csv(d, stdout(), row.names=FALSE, na="")'''
    timings=pd.read_csv(io.StringIO(subprocess.check_output(['Rscript','-e',query],cwd=ROOT,text=True)))
    assert not timings.duplicated(['participant_id','song']).any() and timings.selected_audio_time_sec.notna().all()
    profiles=pd.read_csv(ROOT/'outputs/exp037/run_20261129/features.csv').merge(timings,on=['participant_id','song'],validate='one_to_one',how='left')
    assert profiles.selected_audio_time_sec.notna().all()
    profiles=profiles[profiles.selected_audio_time_sec.ge(4)].drop(columns='selected_audio_time_sec')
    trials=pd.read_csv(ROOT/'outputs/exp037/run_20261129/trials.csv',usecols=['participant_id','song','song_type','selected_segment_start_sec','selected_segment_end_sec'])
    trials=trials[trials.song_type.eq('common')].merge(timings,on=['participant_id','song'],validate='one_to_one',how='left')
    assert trials.selected_audio_time_sec.notna().all()
    trials=trials[trials.selected_audio_time_sec.ge(4)].copy()
    assert len(trials)==689 and trials.participant_id.nunique()==59
    ticks=np.rint(trials.selected_segment_end_sec*10).astype(int)
    assert np.all(abs(ticks/10-trials.selected_segment_end_sec)<=.050001)
    assert np.all(abs(ticks/10-4-trials.selected_segment_start_sec)<=.050001)
    trials['tick']=ticks
    songs,features,windows=base.read_levels()
    level=windows[features].to_numpy().reshape(len(songs),len(base.TICKS),len(features))
    songidx={s:i for i,s in enumerate(songs)}
    rows=[]; pca_details=[]; loadings=[]; metadata=[]
    for fold,song in enumerate(songs,1):
        mask=np.array([s!=song for s in songs]); tr=trials[trials.song.ne(song)]; te=trials[trials.song.eq(song)]
        # 各学習曲の全281窓を等重みとし、評価音源の窓は尺度とPCAに使わない。
        train=level[mask].reshape(-1,len(features)); center=train.mean(axis=0); scale=train.std(axis=0)
        scale[scale==0]=1
        z=(train-center)/scale
        _, singular, vt=np.linalg.svd(z,full_matrices=False)
        explained=singular**2/np.sum(singular**2)
        ncomp=int(np.searchsorted(np.cumsum(explained),.8)+1)
        transformed=((level-center)/scale)@vt[:ncomp].T
        designs={'元特徴量':level,'主成分':transformed}
        for j in range(len(explained)):
            pca_details.append(dict(fold=fold,component=j+1,ratio=explained[j],cumulative=explained[:j+1].sum(),selected=j<ncomp))
        for j in range(ncomp):
            for name,value in zip(features,vt[j]): loadings.append(dict(fold=fold,component=j+1,feature=name,loading=value))
        def counts(frame):
            a=np.zeros((len(songs),len(base.TICKS)),dtype=int)
            for s,t in frame[['song','tick']].itertuples(index=False,name=None): a[songidx[s],t-40]+=1
            return a
        ct=counts(tr)
        preds={name:fit_predict(x[mask],ct[mask],x[~mask])[0][0] for name,x in designs.items()}
        groups={}
        for k in (4,):
            group,_=prev.cluster(profiles,song,k); groups[k]=group
            assert set(te.participant_id).issubset(group.index)
            for feature_kind in ('元特徴量','主成分'):
                fallback=0
                for g in range(k):
                    c=counts(tr[tr.participant_id.isin(group.index[group.eq(g)])])
                    if c.sum()==0: preds[f'{feature_kind}_{k}群_{g}']=preds[feature_kind];fallback+=1
                    else: preds[f'{feature_kind}_{k}群_{g}']=fit_predict(designs[feature_kind][mask],c[mask],designs[feature_kind][~mask])[0][0]
                metadata.append(dict(fold=fold,model=feature_kind,groups=k,n_components=ncomp,fallback_groups=fallback))
        for t in te.itertuples(index=False):
            ti=t.tick-40
            selections=[('元特徴量','元特徴量'),('主成分','主成分')]
            selections += [(f'{kind}・{k}群',f'{kind}_{k}群_{groups[k][t.participant_id]}') for kind in ('元特徴量','主成分') for k in (4,)]
            for model,key in selections:
                p=preds[key];cand=prev.top5(p);start=base.TICKS[cand[0]]/10-4
                overlap=max(0.,min(start+4,t.selected_segment_end_sec)-max(start,t.selected_segment_start_sec))
                delta=abs(base.TICKS[cand[0]]/10-t.selected_segment_end_sec)
                rows.append(dict(fold=fold,person=t.participant_id,model=model,loss=-p[ti],rank=1-(rankdata(-p,method='average')[ti]-1)/280,overlap=overlap,overlap2=overlap>=2-1e-9,overlap0=overlap<=1e-9,near5=np.any(abs(base.TICKS[cand]/10-t.selected_segment_end_sec)<=2+1e-9)))
        print(f'fold {fold}/15 complete, PCs {ncomp}',flush=True)
    d=pd.DataFrame(rows); assert len(d)==689*4
    def summary(frame,cols):
        return frame.groupby(cols,sort=False).agg(n_trials=('loss','size'),n_people=('person','nunique'),mean_overlap=('overlap','mean'),median_overlap=('overlap','median'),overlap2=('overlap2','mean'),overlap0=('overlap0','mean'),loss=('loss','mean'),rank=('rank','mean'),near5=('near5','mean')).reset_index()
    total=summary(d,['model']); folds=summary(d,['fold','model'])
    total.to_csv(HERE/'summary.csv',index=False,encoding='utf-8-sig')
    folds.to_csv(HERE/'folds.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(pca_details).to_csv(HERE/'pca_variance.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(loadings).to_csv(HERE/'pca_loadings.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(metadata).to_csv(HERE/'model_details.csv',index=False,encoding='utf-8-sig')
    person=d.groupby(['person','model'],sort=False)['overlap'].mean().unstack()
    comparisons=[]
    for reference,model in [('元特徴量','主成分'),('元特徴量・4群','主成分・4群')]:
        diff=person[model]-person[reference]
        comparisons.append(dict(baseline=reference,model=model,participants=len(diff),improved=int((diff>1e-9).sum()),worsened=int((diff< -1e-9).sum()),equal=int((abs(diff)<=1e-9).sum()),participant_mean_gain=diff.mean()))
    pd.DataFrame(comparisons).to_csv(HERE/'participant_summary.csv',index=False,encoding='utf-8-sig')
    stats=[]
    for _,r in total.iterrows():
        for metric in ('mean_overlap','median_overlap','overlap2','overlap0','loss','rank','near5'):
            stats.append(dict(model=r.model,comparison_or_term=metric,estimate=r[metric],statistic=np.nan,p_value=np.nan,n_trials=r.n_trials,note='記述的集計・検定なし'))
    pd.DataFrame(stats).to_csv(HERE/'statistics.csv',index=False,encoding='utf-8-sig')
    print(total.to_string(index=False));print(pd.DataFrame(comparisons).to_string(index=False))

if __name__=='__main__': main()
