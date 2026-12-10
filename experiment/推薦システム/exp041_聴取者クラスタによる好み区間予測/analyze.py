"""聴取者クラスタの有無による未知元音源の選択窓予測。詳細はREADME参照。"""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.spatial.distance import pdist
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
spec = importlib.util.spec_from_file_location('exp013', ROOT / 'experiment/推薦システム/exp013_音響特徴量の変化による好み区間予測/analyze.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


def clusters(data, holdout, k):
    # 対象元音源の全加工版をプロフィールから除外する。
    data = data[~data.song.str.startswith(holdout)]
    cols = [x for x in data.columns if x.endswith('__mean') or x.endswith('__var')]
    profiles = data.groupby('participant_id', sort=True)[cols].mean()
    x = profiles.to_numpy()
    sd = x.std(axis=0, ddof=1)
    if not (np.isfinite(x).all() and (sd > 0).all()):
        raise ValueError('分類用プロフィールに欠損または分散ゼロがあります')
    x = (x - x.mean(axis=0)) / sd
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    ncomp = np.searchsorted(np.cumsum(s*s) / np.sum(s*s), .8) + 1
    scores = u[:, :ncomp] * s[:ncomp]
    labels = cut_tree(linkage(pdist(scores), method='ward'), n_clusters=k).ravel()
    return pd.Series(labels, index=profiles.index), ncomp


def main():
    profiles = pd.read_csv(ROOT / 'outputs/exp037/run_20261129/features.csv')
    trials = pd.read_csv(ROOT / 'outputs/exp037/run_20261129/trials.csv', usecols=['participant_id','song','song_type','selected_segment_start_sec','selected_segment_end_sec'])
    trials = trials[trials.song_type.eq('common')].copy()
    songs, features, windows = base.read_levels()
    time = np.tile(base.time_features()[None,:,:], (len(songs), 1, 1))
    level = windows[features].to_numpy().reshape(len(songs), len(base.TICKS), len(features))
    designs = {'時刻のみ': time, '全員共通': np.concatenate([time, level], axis=2)}
    ticks = np.rint(trials.selected_segment_end_sec * 10).astype(int)
    assert np.all(np.abs(ticks/10-trials.selected_segment_end_sec) <= .050001)
    assert np.all(np.abs(ticks/10-4-trials.selected_segment_start_sec) <= .050001)
    trials['tick'] = ticks
    trials['source'] = trials.song.str[:4]
    assert set(trials.song).issubset(songs) and not trials.duplicated(['participant_id','song']).any()
    songidx = {s:i for i,s in enumerate(songs)}
    records=[]
    for fold, source in enumerate(sorted({s[:4] for s in songs}),1):
        tr = trials[trials.source.ne(source)]
        te = trials[trials.source.eq(source)]
        mask = np.array([s[:4] != source for s in songs])
        def counts(frame):
            a = np.zeros((len(songs), len(base.TICKS)), dtype=int)
            for song,tick in frame[['song','tick']].itertuples(index=False,name=None):
                a[songidx[song], tick-40] += 1
            return a
        train_counts = counts(tr)
        predictions = {}
        for name, x in designs.items():
            predictions[name] = base.fit_predict(x[mask], train_counts[mask], x[~mask])[0]
        test_songs = np.array(songs)[~mask].tolist()
        for k in (2,4):
            group, ncomp = clusters(profiles, source, k)
            assert set(trials.participant_id).issubset(group.index)
            for g in range(k):
                members = group.index[group.eq(g)]
                count = counts(tr[tr.participant_id.isin(members)])
                assert count.sum() > 0
                predictions[f'{k}群_{g}'] = base.fit_predict(designs['全員共通'][mask], count[mask], designs['全員共通'][~mask])[0]
            if k == 2: group2 = group
            else: group4 = group
        rows=[]
        for t in te.itertuples(index=False):
            si = test_songs.index(t.song); ti=t.tick-40
            for name, key in [('時刻のみ','時刻のみ'), ('全員共通','全員共通'), ('2群', f'2群_{group2[t.participant_id]}'), ('4群', f'4群_{group4[t.participant_id]}')]:
                p=predictions[key][si]; rank=rankdata(-p,method='average')[ti]
                rows.append((name, -p[ti], 1-(rank-1)/280))
        frame=pd.DataFrame(rows,columns=['model','loss','rank'])
        for model, d in frame.groupby('model',sort=False):
            records.append(dict(fold=fold, source_group=source, model=model, n_trials=len(d), n_people=te.participant_id.nunique(), log_loss=d.loss.mean(), rank_percentile=d['rank'].mean(), n_components=ncomp))
        print(f'fold {fold}: {len(te)} trials, complete',flush=True)
    result=pd.DataFrame(records)
    allrows=[]
    for model,d in result.groupby('model',sort=False):
        allrows.append(dict(fold='全体',source_group='',model=model,n_trials=d.n_trials.sum(),n_people=trials.participant_id.nunique(),log_loss=np.average(d.log_loss,weights=d.n_trials),rank_percentile=np.average(d.rank_percentile,weights=d.n_trials),n_components=np.nan))
    result=pd.concat([result,pd.DataFrame(allrows)],ignore_index=True)
    result['検定・モデル名'] = 'L2正則化付き条件付きソフトマックス'
    result['比較対象または項'] = result['model']
    result['係数・効果量'] = np.nan
    result['検定統計量'] = np.nan
    result['p値'] = np.nan  # 推論検定は実施しない
    result.to_csv(HERE/'statistics.csv',index=False,encoding='utf-8-sig')
    print(result[result.fold.eq('全体')].to_string(index=False))

if __name__=='__main__': main()
