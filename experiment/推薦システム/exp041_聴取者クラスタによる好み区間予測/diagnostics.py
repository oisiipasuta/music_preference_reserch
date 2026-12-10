"""exp041の学習・評価条件を再現し、区間重複と個人別比較を集約する。"""
from pathlib import Path
import numpy as np
import pandas as pd
from analyze import base, clusters

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def top_separated(logprob, n=5):
    # 同点は早い窓。候補同士が4秒以上離れるよう貪欲に選ぶ。
    order = np.argsort(-logprob, kind='stable')
    chosen = []
    for i in order:
        if all(abs(int(i) - j) >= 40 for j in chosen):
            chosen.append(int(i))
            if len(chosen) == n:
                break
    return np.array(chosen)


def main():
    profiles = pd.read_csv(ROOT / 'outputs/exp037/run_20261129/features.csv')
    trials = pd.read_csv(ROOT / 'outputs/exp037/run_20261129/trials.csv', usecols=['participant_id','song','song_type','selected_segment_start_sec','selected_segment_end_sec'])
    trials = trials[trials.song_type.eq('common')].copy()
    songs, features, windows = base.read_levels()
    time = np.tile(base.time_features()[None, :, :], (len(songs), 1, 1))
    level = windows[features].to_numpy().reshape(len(songs), len(base.TICKS), len(features))
    designs = {'時刻のみ': time, '全員共通': np.concatenate([time, level], axis=2)}
    ticks = np.rint(trials.selected_segment_end_sec * 10).astype(int)
    assert np.all(np.abs(ticks/10-trials.selected_segment_end_sec) <= .050001)
    assert np.all(np.abs(ticks/10-4-trials.selected_segment_start_sec) <= .050001)
    trials['tick'] = ticks
    trials['source'] = trials.song.str[:4]
    songidx = {s:i for i,s in enumerate(songs)}
    rows = []
    for fold, source in enumerate(sorted({s[:4] for s in songs}), 1):
        tr, te = trials[trials.source.ne(source)], trials[trials.source.eq(source)]
        mask = np.array([s[:4] != source for s in songs])
        def counts(frame):
            a = np.zeros((len(songs), len(base.TICKS)), dtype=int)
            for song, tick in frame[['song','tick']].itertuples(index=False,name=None):
                a[songidx[song], tick-40] += 1
            return a
        pred = {name: base.fit_predict(x[mask], counts(tr)[mask], x[~mask])[0] for name,x in designs.items()}
        groups = {}
        for k in (2,4):
            group, _ = clusters(profiles, source, k)
            groups[k] = group
            for g in range(k):
                c = counts(tr[tr.participant_id.isin(group.index[group.eq(g)])])
                pred[f'{k}群_{g}'] = base.fit_predict(designs['全員共通'][mask], c[mask], designs['全員共通'][~mask])[0]
        test_songs = np.array(songs)[~mask].tolist()
        for t in te.itertuples(index=False):
            si, ti = test_songs.index(t.song), t.tick-40
            for name, key in [('時刻のみ','時刻のみ'), ('全員共通','全員共通'), ('2群',f'2群_{groups[2][t.participant_id]}'), ('4群',f'4群_{groups[4][t.participant_id]}')]:
                p = pred[key][si]
                candidates = top_separated(p)
                assert len(candidates) == 5 and np.all(np.diff(np.sort(candidates)) >= 40)
                # 記録された区間と重複時間を直接計算。
                start = base.TICKS[candidates[0]]/10 - 4
                overlap = max(0., min(start+4, t.selected_segment_end_sec)-max(start,t.selected_segment_start_sec))
                delta = abs((base.TICKS[candidates[0]]/10) - t.selected_segment_end_sec)
                near5 = np.any(np.abs(base.TICKS[candidates]/10 - t.selected_segment_end_sec) <= 2 + 1e-9)
                rows.append(dict(person=t.participant_id, fold=fold, model=name, loss=-p[ti], overlap=overlap, error=delta, near1=delta <= 2+1e-9, near5=near5, first=(candidates[0]==0)))
        print(f'fold {fold} complete',flush=True)
    d=pd.DataFrame(rows)
    assert len(d)==len(trials)*4
    # 母数は押下あり試行。個人差は参加者ごとの全試行の平均を比較。
    s=d.groupby('model',sort=False).agg(n_trials=('loss','size'), overlap_mean=('overlap','mean'), overlap_median=('overlap','median'), error_mean=('error','mean'), error_median=('error','median'), near1=('near1','mean'), near5=('near5','mean'), first=('first','mean'), loss=('loss','mean')).reset_index()
    previous = pd.read_csv(HERE/'statistics.csv')
    previous = previous[previous['fold'].eq('全体')].set_index('model')
    assert np.allclose(s.set_index('model')['loss'].sort_index(), previous['log_loss'].sort_index())
    s.to_csv(HERE/'diagnostic_summary.csv',index=False,encoding='utf-8-sig')
    p=d.groupby(['person','model'],sort=False)[['loss','overlap','error','near1','near5']].mean().reset_index()
    out=[]
    for reference in ('時刻のみ','全員共通'):
        ref=p[p.model.eq(reference)].set_index('person')
        for model in ('全員共通','2群','4群'):
            if model==reference: continue
            cmp=p[p.model.eq(model)].set_index('person')
            x=ref['loss']-cmp['loss']
            y=cmp.overlap-ref.overlap
            out.append(dict(baseline=reference,model=model,n_people=len(x),loss_improved=int((x>1e-9).sum()),loss_worsened=int((x< -1e-9).sum()),loss_equal=int((abs(x)<=1e-9).sum()),loss_diff_mean=x.mean(),overlap_improved=int((y>1e-9).sum()),overlap_worsened=int((y< -1e-9).sum()),overlap_equal=int((abs(y)<=1e-9).sum()),overlap_diff_mean=y.mean()))
    pd.DataFrame(out).to_csv(HERE/'participant_summary.csv',index=False,encoding='utf-8-sig')
    print(s.to_string(index=False));print(pd.DataFrame(out).to_string(index=False))

if __name__=='__main__': main()
