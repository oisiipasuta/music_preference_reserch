"""4秒以降押下を使い提示音源単位で群別選択窓予測を比較する。"""
from pathlib import Path
import importlib.util
import io
import subprocess
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.spatial.distance import pdist
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
prev=ROOT/'experiment/推薦システム/exp041_聴取者クラスタによる好み区間予測'
spec=importlib.util.spec_from_file_location('exp013',ROOT/'experiment/推薦システム/exp013_音響特徴量の変化による好み区間予測/analyze.py')
base=importlib.util.module_from_spec(spec); spec.loader.exec_module(base)


def cluster(profiles, holdout, k):
    d=profiles[profiles.song.ne(holdout)]
    cols=[x for x in d.columns if x.endswith('__mean') or x.endswith('__var')]
    avg=d.groupby('participant_id',sort=True)[cols].mean()
    x=avg.to_numpy(); sd=x.std(axis=0,ddof=1)
    assert np.isfinite(x).all() and (sd>0).all()
    x=(x-x.mean(axis=0))/sd
    u,s,_=np.linalg.svd(x,full_matrices=False)
    n=np.searchsorted(np.cumsum(s*s)/np.sum(s*s),.8)+1
    labels=cut_tree(linkage(pdist(u[:,:n]*s[:n]),method='ward'),n_clusters=k).ravel()
    return pd.Series(labels,index=avg.index),n


def top5(p):
    selected=[]
    for i in np.argsort(-p,kind='stable'):
        if all(abs(int(i)-j)>=40 for j in selected):
            selected.append(int(i))
            if len(selected)==5: break
    assert len(selected)==5
    return np.array(selected)


def main():
    sql='''source("src/common_song_trials.R")
d <- read_song_trials(c("common", "random_train", "random_test"))
d <- subset(d, has_press == "TRUE", select=c(participant_id,song,selected_audio_time_sec))
write.csv(d, stdout(), row.names=FALSE, na="")'''
    timings=pd.read_csv(io.StringIO(subprocess.check_output(['Rscript','-e',sql],cwd=ROOT,text=True)))
    assert not timings.duplicated(['participant_id','song']).any()
    assert timings.selected_audio_time_sec.notna().all()
    profiles=pd.read_csv(ROOT/'outputs/exp037/run_20261129/features.csv')
    profiles=profiles.merge(timings,on=['participant_id','song'],validate='one_to_one',how='left')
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
    time=np.tile(base.time_features()[None,:,:],(len(songs),1,1))
    level=windows[features].to_numpy().reshape(len(songs),len(base.TICKS),len(features))
    designs={'時刻のみ':time,'全員共通':np.concatenate([time,level],axis=2)}
    songidx={s:i for i,s in enumerate(songs)}
    rows=[]; meta=[]
    for fold,song in enumerate(songs,1):
        mask=np.array([s!=song for s in songs]); tr=trials[trials.song.ne(song)]; te=trials[trials.song.eq(song)]
        assert len(te)>0
        def counts(frame):
            a=np.zeros((len(songs),len(base.TICKS)),dtype=int)
            for name,tick in frame[['song','tick']].itertuples(index=False,name=None): a[songidx[name],tick-40]+=1
            return a
        preds={name:base.fit_predict(x[mask],counts(tr)[mask],x[~mask])[0][0] for name,x in designs.items()}
        groups={}
        for k in (2,4):
            group,n=cluster(profiles,song,k); groups[k]=group
            assert set(te.participant_id).issubset(group.index)
            fallback=0
            for g in range(k):
                c=counts(tr[tr.participant_id.isin(group.index[group.eq(g)])])
                if c.sum()==0:
                    preds[f'{k}群_{g}']=preds['全員共通']; fallback+=1
                else:
                    preds[f'{k}群_{g}']=base.fit_predict(designs['全員共通'][mask],c[mask],designs['全員共通'][~mask])[0][0]
            meta.append({'fold':fold,'groups':k,'n_components':n,'n_people':len(group),'group_counts':'/'.join(map(str,sorted(group.value_counts().tolist()))),'fallback_groups':fallback})
        for t in te.itertuples(index=False):
            ti=t.tick-40
            for model,key in [('時刻のみ','時刻のみ'),('全員共通','全員共通'),('2群',f'2群_{groups[2][t.participant_id]}'),('4群',f'4群_{groups[4][t.participant_id]}')]:
                p=preds[key]; cand=top5(p); start=base.TICKS[cand[0]]/10-4
                overlap=max(0.,min(start+4,t.selected_segment_end_sec)-max(start,t.selected_segment_start_sec))
                delta=abs(base.TICKS[cand[0]]/10-t.selected_segment_end_sec)
                rows.append(dict(fold=fold,person=t.participant_id,model=model,loss=-p[ti],rank=1-(rankdata(-p,method='average')[ti]-1)/280,overlap=overlap,near1=delta<=2+1e-9,near5=np.any(abs(base.TICKS[cand]/10-t.selected_segment_end_sec)<=2+1e-9),first=cand[0]==0))
        print(f'fold {fold}/15 complete, trials {len(te)}',flush=True)
    d=pd.DataFrame(rows); assert len(d)==689*4
    def summary(df, cols):
        return df.groupby(cols,sort=False).agg(n_trials=('loss','size'),n_people=('person','nunique'),log_loss=('loss','mean'),rank_percentile=('rank','mean'),overlap=('overlap','mean'),near1=('near1','mean'),near5=('near5','mean'),first=('first','mean')).reset_index()
    overall=summary(d,['model']); folds=summary(d,['fold','model'])
    overall.to_csv(HERE/'summary.csv',index=False,encoding='utf-8-sig')
    folds.to_csv(HERE/'folds.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(meta).to_csv(HERE/'group_summary.csv',index=False,encoding='utf-8-sig')
    # 同一聴取者の平均対数損失を比較し集計値のみ保存。
    p=d.groupby(['person','model'],sort=False)['loss'].mean().unstack()
    comparisons=[]
    for name in ('2群','4群'):
        delta=p['全員共通']-p[name]
        comparisons.append({'baseline':'全員共通','model':name,'participants':len(delta),'improved':int((delta>1e-9).sum()),'worsened':int((delta< -1e-9).sum()),'equal':int((abs(delta)<=1e-9).sum()),'mean_loss_gain':delta.mean()})
    pd.DataFrame(comparisons).to_csv(HERE/'participant_summary.csv',index=False,encoding='utf-8-sig')
    rows_stats=[]
    for _,r in overall.iterrows():
        for metric in ['log_loss','rank_percentile','overlap','near1','near5','first']:
            rows_stats.append({'model':r.model,'comparison_or_term':metric,'estimate':r[metric],'statistic':np.nan,'p_value':np.nan,'n_trials':r.n_trials,'note':'記述的集計・検定なし'})
    pd.DataFrame(rows_stats).to_csv(HERE/'statistics.csv',index=False,encoding='utf-8-sig')
    print(overall.to_string(index=False));print(pd.DataFrame(comparisons).to_string(index=False))

if __name__=='__main__': main()
