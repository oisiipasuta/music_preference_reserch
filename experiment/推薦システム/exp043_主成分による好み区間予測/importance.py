"""評価音源内で各特徴量を置換し、予測依存度を探索的に集約する。"""
from pathlib import Path
import importlib.util
import io, subprocess
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
spec=importlib.util.spec_from_file_location('exp043',HERE/'analyze.py')
exp=importlib.util.module_from_spec(spec);spec.loader.exec_module(exp)
base=exp.base; prev=exp.prev
REPEATS=5


def fit(train, counts):
    x=train.reshape(-1,train.shape[-1]);center=x.mean(axis=0); scale=x.std(axis=0);scale[scale==0]=1
    tr=(train-center)/scale; totals=counts.sum(axis=1,keepdims=True);n=totals.sum()
    offset=np.zeros(len(base.TICKS));offset[-1]=np.log(.5)
    def obj(b):
        logit=tr@b+offset; lp=logit-logsumexp(logit,axis=1,keepdims=True)
        return -(counts*lp).sum()/n+.5*base.RIDGE*(b@b), (((np.exp(lp)*totals-counts)[:,:,None]*tr).sum(axis=(0,1))/n+base.RIDGE*b)
    result=minimize(obj,np.zeros(tr.shape[-1]),method='L-BFGS-B',jac=True,options={'gtol':1e-8,'ftol':1e-12})
    if not result.success: raise RuntimeError(result.message)
    return center,scale,result.x


def predict(x,model):
    center,scale,b=model;offset=np.zeros(len(base.TICKS));offset[-1]=np.log(.5)
    logit=(x-center)/scale@b+offset
    return logit-logsumexp(logit)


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
    trials=trials[trials.selected_audio_time_sec.ge(4)].copy(); assert len(trials)==689
    ticks=np.rint(trials.selected_segment_end_sec*10).astype(int)
    assert np.all(abs(ticks/10-trials.selected_segment_end_sec)<=.050001) and np.all(abs(ticks/10-4-trials.selected_segment_start_sec)<=.050001)
    trials['tick']=ticks
    songs,features,windows=base.read_levels();idx={s:i for i,s in enumerate(songs)}
    time=np.tile(base.time_features()[None,:,:],(len(songs),1,1))
    level=windows[features].to_numpy().reshape(len(songs),len(base.TICKS),len(features))
    rng=np.random.default_rng(20261205); accum=[]; validation=[]
    for fold,song in enumerate(songs,1):
        mask=np.array([s!=song for s in songs]); tr=trials[trials.song.ne(song)];te=trials[trials.song.eq(song)]
        train=level[mask].reshape(-1,len(features));center=train.mean(axis=0);scale=train.std(axis=0);scale[scale==0]=1
        _,s,vt=np.linalg.svd((train-center)/scale,full_matrices=False); ratio=s*s/np.sum(s*s);ncomp=np.searchsorted(np.cumsum(ratio),.8)+1
        transform=lambda raw: ((raw-center)/scale)@vt[:ncomp].T
        rawdesign=np.concatenate([time,level],axis=2); pcdesign=np.concatenate([time,transform(level)],axis=2)
        def counts(frame):
            a=np.zeros((len(songs),len(base.TICKS)),dtype=int)
            for s,t in frame[['song','tick']].itertuples(index=False,name=None): a[idx[s],t-40]+=1
            return a
        raw_model=fit(rawdesign[mask],counts(tr)[mask]); common_pc=fit(pcdesign[mask],counts(tr)[mask])
        group,_=prev.cluster(profiles,song,4); assert set(te.participant_id).issubset(group.index)
        pcs={}
        for g in range(4):
            c=counts(tr[tr.participant_id.isin(group.index[group.eq(g)])])
            pcs[g]=fit(pcdesign[mask],c[mask]) if c.sum() else common_pc
        tick=(te.tick-40).to_numpy(); starts=te.selected_segment_start_sec.to_numpy(); ends=te.selected_segment_end_sec.to_numpy()
        groups=group.loc[te.participant_id].to_numpy(); n=len(te)
        def score(raw):
            x=np.column_stack([time[~mask][0],raw]); pc=np.column_stack([time[~mask][0],transform(raw)])
            lp1=predict(x,raw_model); pred1=np.full(n,int(np.argmax(lp1)))
            losses1=-lp1[tick]; start1=base.TICKS[pred1]/10-4
            overlap1=np.maximum(0,np.minimum(start1+4,ends)-np.maximum(start1,starts))
            ls2=np.empty(n); pred2=np.empty(n,dtype=int)
            for g in range(4):
                sel=groups==g
                if np.any(sel):
                    p=predict(pc,pcs[g]); ls2[sel]=-p[tick[sel]];pred2[sel]=np.argmax(p)
            start2=base.TICKS[pred2]/10-4
            overlap2=np.maximum(0,np.minimum(start2+4,ends)-np.maximum(start2,starts))
            return np.array([losses1.mean(),overlap1.mean(),ls2.mean(),overlap2.mean()])
        raw=level[~mask][0]; baseline=score(raw)
        validation.append(dict(fold=fold,n=n,raw_loss=baseline[0],raw_overlap=baseline[1],pc_loss=baseline[2],pc_overlap=baseline[3]))
        for j,name in enumerate(features):
            for repeat in range(REPEATS):
                altered=raw.copy();altered[:,j]=raw[rng.permutation(len(raw)),j]
                v=score(altered)
                for model,loss,overlap in [('元特徴量・全員共通',v[0]-baseline[0],baseline[1]-v[1]),('主成分・4群',v[2]-baseline[2],baseline[3]-v[3])]:
                    accum.append(dict(fold=fold,n=n,feature=name,model=model,repeat=repeat,loss_increase=loss,overlap_decrease=overlap))
        print(f'fold {fold}/15 complete',flush=True)
    d=pd.DataFrame(accum); checks=pd.DataFrame(validation)
    old=pd.read_csv(HERE/'folds.csv').set_index(['fold','model'])
    for x in validation:
        for model,loss,ov in [('元特徴量',x['raw_loss'],x['raw_overlap']),('主成分・4群',x['pc_loss'],x['pc_overlap'])]:
            assert np.isclose(loss,old.loc[(x['fold'],model),'loss']) and np.isclose(ov,old.loc[(x['fold'],model),'mean_overlap'])
    # 各反復・曲の試行数で重み付け。置換は評価情報を使った学習ではない。
    summaries=[]
    for (model,feature),a in d.groupby(['model','feature'],sort=False):
        summaries.append(dict(model=model,feature=feature,loss_increase=np.average(a.loss_increase,weights=a.n),overlap_decrease=np.average(a.overlap_decrease,weights=a.n),folds_positive_loss=int((a.groupby('fold').loss_increase.mean()>0).sum()),folds_positive_overlap=int((a.groupby('fold').overlap_decrease.mean()>0).sum()),repeats=REPEATS,n_trials=int(a.groupby('fold').n.first().sum())))
    summary=pd.DataFrame(summaries).sort_values(['model','overlap_decrease'],ascending=[True,False])
    summary.to_csv(HERE/'permutation_importance.csv',index=False,encoding='utf-8-sig')
    d.to_csv(HERE/'permutation_importance_folds.csv',index=False,encoding='utf-8-sig')
    stats=pd.read_csv(HERE/'statistics.csv')
    stats=stats[~stats.comparison_or_term.astype(str).str.startswith('置換重要度:')]
    add=[dict(model=r.model,comparison_or_term='置換重要度:'+r.feature,estimate=r.overlap_decrease,statistic=np.nan,p_value=np.nan,n_trials=r.n_trials,note='重複秒数減少・5回置換平均・探索的') for r in summary.itertuples(index=False)]
    pd.concat([stats,pd.DataFrame(add)],ignore_index=True).to_csv(HERE/'statistics.csv',index=False,encoding='utf-8-sig')
    print(summary.groupby('model',sort=False).head(8).to_string(index=False))

if __name__=='__main__': main()
