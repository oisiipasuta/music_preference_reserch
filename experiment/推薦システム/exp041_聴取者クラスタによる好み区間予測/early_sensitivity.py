"""押下時刻による事後層別と分類基準窓の感度分析。個票は出力しない。"""
from pathlib import Path
import io
import subprocess
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from analyze import base, clusters
from diagnostics import top_separated

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def ari(a,b):
    table=pd.crosstab(a,b).to_numpy()
    choose=lambda x: np.sum(x*(x-1)/2)
    total=choose(table); row=choose(table.sum(axis=1)); col=choose(table.sum(axis=0)); pairs=len(a)*(len(a)-1)/2
    expected=row*col/pairs; den=(row+col)/2-expected
    return (total-expected)/den if den else 1.


def main():
    profiles={
        '最大4秒':pd.read_csv(ROOT/'outputs/exp037/run_20261129/features.csv'),
        '固定4秒':pd.read_csv(ROOT/'outputs/exp036/run_20261129/features.csv')}
    for p in profiles.values():
        assert not p.duplicated(['participant_id','song']).any()
    keys=['participant_id','song']
    assert set(map(tuple,profiles['最大4秒'][keys].to_numpy()))==set(map(tuple,profiles['固定4秒'][keys].to_numpy()))
    query='''source("src/common_song_trials.R")
d <- read_common_song_trials()
d <- subset(d, has_press == "TRUE", select = c(participant_id, song, selected_audio_time_sec))
write.csv(d, stdout(), row.names=FALSE, na="")'''
    raw=subprocess.check_output(['Rscript','-e',query],cwd=ROOT,text=True)
    press=pd.read_csv(io.StringIO(raw))
    trials=pd.read_csv(ROOT/'outputs/exp037/run_20261129/trials.csv',usecols=['participant_id','song','song_type','selected_segment_start_sec','selected_segment_end_sec'])
    trials=trials[trials.song_type.eq('common')].merge(press,on=keys,how='left',validate='one_to_one')
    assert len(trials)==768 and trials.selected_audio_time_sec.notna().all()
    assert (trials.selected_audio_time_sec>=0).all()
    trials['category']=np.where(trials.selected_audio_time_sec<4,'4秒未満','4秒以上')
    trials['tick']=np.rint(trials.selected_segment_end_sec*10).astype(int)
    assert np.all(abs(trials.tick/10-trials.selected_segment_end_sec)<=.050001)
    assert np.all(abs(trials.tick/10-4-trials.selected_segment_start_sec)<=.050001)
    trials['source']=trials.song.str[:4]
    songs,features,windows=base.read_levels()
    time=np.tile(base.time_features()[None,:,:],(len(songs),1,1))
    level=windows[features].to_numpy().reshape(len(songs),len(base.TICKS),len(features))
    designs={'時刻のみ':time,'全員共通':np.concatenate([time,level],axis=2)}
    songidx={s:i for i,s in enumerate(songs)}
    records=[]; stability=[]
    for fold,source in enumerate(sorted({s[:4] for s in songs}),1):
        tr=trials[trials.source.ne(source)]; te=trials[trials.source.eq(source)]
        mask=np.array([s[:4]!=source for s in songs])
        def counts(frame):
            a=np.zeros((len(songs),len(base.TICKS)),dtype=int)
            for song,tick in frame[['song','tick']].itertuples(index=False,name=None): a[songidx[song],tick-40]+=1
            return a
        pred={(name,'共通'):base.fit_predict(x[mask],counts(tr)[mask],x[~mask])[0] for name,x in designs.items()}
        labels={}
        for basis,p in profiles.items():
            for k in (2,4):
                group,_=clusters(p,source,k); labels[basis,k]=group
                for g in range(k):
                    c=counts(tr[tr.participant_id.isin(group.index[group.eq(g)])])
                    assert c.sum()>0
                    pred[(f'{k}群_{g}',basis)]=base.fit_predict(designs['全員共通'][mask],c[mask],designs['全員共通'][~mask])[0]
        for k in (2,4):
            a=labels['最大4秒',k]; b=labels['固定4秒',k].reindex(a.index)
            assert b.notna().all()
            stability.append({'fold':fold,'groups':k,'participants':len(a),'ari':ari(a.to_numpy(),b.to_numpy())})
        test_songs=np.array(songs)[~mask].tolist()
        for t in te.itertuples(index=False):
            si=test_songs.index(t.song); ti=t.tick-40
            selections=[('時刻のみ','共通','時刻のみ'),('全員共通','共通','全員共通')]
            selections += [(f'{k}群',basis,f'{k}群_{labels[basis,k][t.participant_id]}') for basis in profiles for k in (2,4)]
            for model,basis,key in selections:
                p=pred[(key,basis)][si]; cand=top_separated(p); start=base.TICKS[cand[0]]/10-4
                overlap=max(0.,min(start+4,t.selected_segment_end_sec)-max(start,t.selected_segment_start_sec))
                dist=abs(base.TICKS[cand[0]]/10-t.selected_segment_end_sec)
                rank=rankdata(-p,method='average')[ti]
                records.append(dict(fold=fold,category=t.category,person=t.participant_id,model=model,basis=basis,loss=-p[ti],rank=1-(rank-1)/280,overlap=overlap,near1=dist<=2+1e-9,near5=np.any(abs(base.TICKS[cand]/10-t.selected_segment_end_sec)<=2+1e-9),first=cand[0]==0))
        print(f'fold {fold} complete',flush=True)
    d=pd.DataFrame(records)
    assert len(d)==len(trials)*6
    def aggregate(data,group):
        return data.groupby(group,sort=False).agg(n_trials=('loss','size'),n_people=('person','nunique'),log_loss=('loss','mean'),rank_percentile=('rank','mean'),overlap=('overlap','mean'),near1=('near1','mean'),near5=('near5','mean'),first=('first','mean')).reset_index()
    summary=aggregate(d,['category','basis','model'])
    byfold=aggregate(d,['fold','category','basis','model'])
    overall=aggregate(d,['basis','model'])
    previous=pd.read_csv(HERE/'diagnostic_summary.csv').set_index('model')
    for model in previous.index:
        basis='共通' if model in ('時刻のみ','全員共通') else '最大4秒'
        row=overall[(overall.model==model)&(overall.basis==basis)].iloc[0]
        assert np.isclose(row.log_loss,previous.loc[model,'loss'])
    summary.to_csv(HERE/'early_subgroup_summary.csv',index=False,encoding='utf-8-sig')
    byfold.to_csv(HERE/'early_subgroup_folds.csv',index=False,encoding='utf-8-sig')
    overall.to_csv(HERE/'window_basis_summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(stability).to_csv(HERE/'window_basis_ari.csv',index=False,encoding='utf-8-sig')
    print(summary.to_string(index=False));print(overall.to_string(index=False));print(pd.DataFrame(stability).to_string(index=False))

if __name__=='__main__': main()
