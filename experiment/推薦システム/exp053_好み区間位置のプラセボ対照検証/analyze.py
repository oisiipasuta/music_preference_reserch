"""実験ID: exp053 / 実験名: 好み区間位置のプラセボ対照検証
目的・仮説:
  exp050・exp051で確認された「4秒好み区間(PCA)→8印象(cos)」の高い未知曲推薦性能が、
  (1) 本人が選んだ特定の4秒位置そのものの情報によるものか、
  (2) 同じ曲のどの4秒窓でも得られる曲間差（プラセボ）や、学習サンプル数（約770試行 vs 15曲平均）の違いによるものか、
  を完全に同一の学習条件・同一モデル下で白黒はっきり検証する。
"""
from pathlib import Path
from datetime import datetime
import json
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))

import segment_recommender_base as base  # noqa: E402

SEED = 20261127
SUPPORT_KS = (3, 5, 10)
N_RAND_REPS = 10


def cos_dist_to_songs(prof, song_mat):
    p_norm = prof / (np.linalg.norm(prof) + 1e-12)
    c_norm = base.normalize_rows(song_mat)
    return -(c_norm @ p_norm)


def main():
    bundle = base.load_experiment60_bundle(ROOT)
    d = bundle['trials']
    song_names = bundle['song_names']
    acoustic41 = bundle['acoustic41']
    acoustic82 = bundle['acoustic82']
    win_raw_tensor = bundle['win_raw_tensor']  # (60, 281, 41)
    starts_tensor = bundle['starts_tensor']
    selected_idx = bundle['selected_idx']

    song_to_pos = {name: i for i, name in enumerate(song_names)}
    users = np.array(sorted(d.participant_id.unique()))
    common = sorted(d.loc[d.song_type.eq('common'), 'filename'].unique())
    non_common = sorted([s for s in song_names if s not in common])

    n_songs, n_win, _ = win_raw_tensor.shape
    X82 = acoustic82.to_numpy(dtype=float)
    X41 = acoustic41.to_numpy(dtype=float)

    # 各曲の中央窓（14〜18秒）のインデックス
    mid_win_idx = [int(np.argmin(np.abs(starts_tensor[i] - 14.0))) for i in range(n_songs)]

    rec_rows = []
    manifest_folds = []

    user_splits = KFold(5, shuffle=True, random_state=SEED)
    song_splits = KFold(5, shuffle=True, random_state=SEED + 1)
    rng = np.random.default_rng(SEED + 99)

    for u_fold, (tr_u, te_u) in enumerate(user_splits.split(users), 1):
        train = d[d.participant_id.isin(users[tr_u])]
        test = d[d.participant_id.isin(users[te_u])]
        means_df = train.groupby('filename')[base.IMP_COLS].mean().loc[song_names]
        means_all = means_df.to_numpy(dtype=float)

        comm_pos = [song_to_pos[s] for s in common]
        imp82_common_only = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(
            X82[comm_pos], means_all[comm_pos]
        )
        comm_pred_raw = imp82_common_only.predict(X82[comm_pos])
        comm_pred = pd.DataFrame(
            StandardScaler().fit_transform(comm_pred_raw), index=common, columns=base.IMP_COLS
        )
        sequence = base.order_songs(comm_pred, common)

        # 完全未知候補曲（非共通45曲）のOOF8印象予測
        song_imp_unseen_raw = np.zeros_like(means_all)
        song_imp_unseen_raw[comm_pos] = comm_pred_raw
        non_common_arr = np.array(non_common)
        for s_tr_idx, s_te_idx in song_splits.split(non_common_arr):
            tr_songs = common + list(non_common_arr[s_tr_idx])
            te_songs = list(non_common_arr[s_te_idx])
            tr_pos = [song_to_pos[s] for s in tr_songs]
            te_pos = [song_to_pos[s] for s in te_songs]
            m_s = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X82[tr_pos], means_all[tr_pos])
            song_imp_unseen_raw[te_pos] = m_s.predict(X82[te_pos])

        unseen_scaler = StandardScaler().fit(means_all[comm_pos])
        song_imp_unseen_z = unseen_scaler.transform(song_imp_unseen_raw)

        # 全モデルを「完全に同じ学習試行集合（tr_press_common: 共通15曲の押下試行）」で学習！
        tr_press_common = train[train.press & train.song_type.eq('common')]
        X_seg_tr = np.stack([
            win_raw_tensor[song_to_pos[r.filename], selected_idx[(r.participant_id, r.filename)]]
            for _, r in tr_press_common.iterrows()
        ], axis=0)
        X_w41_tr = np.stack([X41[song_to_pos[r.filename]] for _, r in tr_press_common.iterrows()], axis=0)
        X_w82_tr = np.stack([X82[song_to_pos[r.filename]] for _, r in tr_press_common.iterrows()], axis=0)
        Y_tr = tr_press_common[base.IMP_COLS].to_numpy(dtype=float)

        # 1. 好み区間専用モデル（PCA 80% → 8印象）
        seg_model = make_pipeline(
            StandardScaler(), PCA(n_components=0.80, svd_solver='full'), Ridge(alpha=100.0)
        ).fit(X_seg_tr, Y_tr)
        win_imp_z = unseen_scaler.transform(
            seg_model.predict(win_raw_tensor.reshape(-1, 41))
        ).reshape(n_songs, n_win, len(base.IMP_COLS))

        # 2. 学習条件を完全統一した「32秒曲全体(41平均PCA)」モデル（同じ約770試行で学習）
        w41_trial_model = make_pipeline(
            StandardScaler(), PCA(n_components=0.80, svd_solver='full'), Ridge(alpha=100.0)
        ).fit(X_w41_tr, Y_tr)
        w41_trial_imp_z = unseen_scaler.transform(w41_trial_model.predict(X41))

        # 3. 学習条件を完全統一した「32秒曲全体(82変数)」モデル（同じ約770試行で学習）
        w82_trial_model = make_pipeline(
            StandardScaler(), Ridge(alpha=100.0)
        ).fit(X_w82_tr, Y_tr)
        w82_trial_imp_z = unseen_scaler.transform(w82_trial_model.predict(X82))

        def eval_placebo(p_spos, p_widx, cand_pos, yt):
            cand_arr = np.asarray(cand_pos, dtype=int)
            cand_mat = song_imp_unseen_z[cand_arr]

            # (1) 本人の4秒好み区間
            prof_true = np.mean([win_imp_z[s, w] for s, w in zip(p_spos, p_widx)], axis=0)
            ev_true = base.evaluate_ranking(yt, cos_dist_to_songs(prof_true, cand_mat))

            # (2) プラセボ1: 同じ曲の中央4秒（14〜18秒）
            prof_mid = np.mean([win_imp_z[s, mid_win_idx[s]] for s in p_spos], axis=0)
            ev_mid = base.evaluate_ranking(yt, cos_dist_to_songs(prof_mid, cand_mat))

            # (3) プラセボ2: 同じ曲で本人押下窓から時刻が最も遠い4秒窓
            far_widx = [int(np.argmax(np.abs(starts_tensor[s] - starts_tensor[s, w]))) for s, w in zip(p_spos, p_widx)]
            prof_far = np.mean([win_imp_z[s, fw] for s, fw in zip(p_spos, far_widx)], axis=0)
            ev_far = base.evaluate_ranking(yt, cos_dist_to_songs(prof_far, cand_mat))

            # (4) プラセボ3: 同じ曲のランダム4秒（10回平均）
            rand_ndcgs, rand_top5s = [], []
            for _ in range(N_RAND_REPS):
                rw = rng.integers(0, n_win, size=len(p_spos))
                prof_r = np.mean([win_imp_z[s, w] for s, w in zip(p_spos, rw)], axis=0)
                ev_r = base.evaluate_ranking(yt, cos_dist_to_songs(prof_r, cand_mat))
                rand_ndcgs.append(ev_r['ndcg'])
                rand_top5s.append(ev_r['top5_rating'])
            ev_rand = dict(ndcg=float(np.mean(rand_ndcgs)), top5_rating=float(np.mean(rand_top5s)))

            # (5)-(6) 学習条件統一（同じ770試行）の32秒曲全体モデル
            prof_w41 = np.mean([w41_trial_imp_z[s] for s in p_spos], axis=0)
            ev_w41 = base.evaluate_ranking(yt, cos_dist_to_songs(prof_w41, cand_mat))

            prof_w82 = np.mean([w82_trial_imp_z[s] for s in p_spos], axis=0)
            ev_w82 = base.evaluate_ranking(yt, cos_dist_to_songs(prof_w82, cand_mat))

            return {
                '本人の4秒好み区間': ev_true,
                'プラセボ: 同曲ランダム4秒(10回平均)': ev_rand,
                'プラセボ: 同曲中央4秒(14-18秒)': ev_mid,
                'プラセボ: 同曲最遠4秒(非押下端)': ev_far,
                '条件統一: 32秒曲全体(41PCA,同試行学習)': ev_w41,
                '条件統一: 32秒曲全体(82変数,同試行学習)': ev_w82,
            }

        for _, g in test.groupby('participant_id'):
            by = g.set_index('filename', drop=False)
            cand = list(by.index[by.song_type.isin(['random_train', 'random_test'])])
            cand_pos = [song_to_pos[f] for f in cand]
            yt = by.loc[cand, 'like_dislike'].to_numpy(float)

            # 単曲条件
            common_pressed = by.loc[by.song_type.eq('common') & by.press]
            if len(common_pressed) > 0:
                acc = {}
                for fname, prow in common_pressed.iterrows():
                    res = eval_placebo(
                        [song_to_pos[fname]], [selected_idx[(prow.participant_id, fname)]], cand_pos, yt
                    )
                    for mname, ev in res.items():
                        acc.setdefault(mname, []).append((ev['ndcg'], ev['top5_rating']))
                for mname, vals in acc.items():
                    arr = np.asarray(vals, dtype=float)
                    rec_rows.append(
                        dict(fold=u_fold, m=1, cond='単曲(今聴いた1曲)', model=mname, ndcg=float(np.nanmean(arr[:, 0])), top5=float(np.nanmean(arr[:, 1])))
                    )

            # 初期3・5・10曲条件
            for m in SUPPORT_KS:
                support = sequence[:m]
                pressed = by.loc[support]
                pressed = pressed[pressed.press]
                if len(pressed) == 0:
                    continue
                p_spos = [song_to_pos[r.filename] for _, r in pressed.iterrows()]
                p_widx = [selected_idx[(r.participant_id, r.filename)] for _, r in pressed.iterrows()]
                res = eval_placebo(p_spos, p_widx, cand_pos, yt)
                for mname, ev in res.items():
                    rec_rows.append(
                        dict(fold=u_fold, m=m, cond=f'初期{m}曲', model=mname, ndcg=ev['ndcg'], top5=ev['top5_rating'])
                    )

        manifest_folds.append(dict(fold=u_fold, train_press_common=len(tr_press_common)))
        print(f'[exp053] fold {u_fold} completed', flush=True)

    rec_df = pd.DataFrame(rec_rows)
    metrics = rec_df.groupby(['m', 'cond', 'model'])[['ndcg', 'top5']].mean().reset_index()

    test_pairs = [
        ('本人の4秒好み区間', 'プラセボ: 同曲ランダム4秒(10回平均)'),
        ('本人の4秒好み区間', 'プラセボ: 同曲中央4秒(14-18秒)'),
        ('本人の4秒好み区間', 'プラセボ: 同曲最遠4秒(非押下端)'),
        ('本人の4秒好み区間', '条件統一: 32秒曲全体(41PCA,同試行学習)'),
        ('本人の4秒好み区間', '条件統一: 32秒曲全体(82変数,同試行学習)'),
    ]
    tests = []
    for m, cond in [(1, '単曲(今聴いた1曲)'), (3, '初期3曲'), (5, '初期5曲'), (10, '初期10曲')]:
        sub = rec_df[rec_df.m == m]
        for ma, mb in test_pairs:
            va = sub[sub.model == ma].ndcg.to_numpy()
            vb = sub[sub.model == mb].ndcg.to_numpy()
            mask = np.isfinite(va) & np.isfinite(vb)
            diff = va[mask] - vb[mask]
            stat, p = wilcoxon(diff) if np.any(diff != 0) else (0.0, 1.0)
            tests.append(
                dict(
                    model='対応Wilcoxon',
                    comparison=f'{cond}: {ma} − {mb}',
                    m=m,
                    coefficient=float(diff.mean()),
                    statistic=float(stat),
                    p_value=float(p),
                    n=int(mask.sum()),
                )
            )
    tests_df = pd.DataFrame(tests)
    tests_df['p_adjusted'] = base.holm_adjust(tests_df['p_value'].to_numpy())
    tests_df['adjustment_method'] = f'Holm法（{len(tests_df)}比較）'

    metrics.to_csv(OUT / 'recommendation_metrics.csv', index=False)
    tests_df.to_csv(OUT / 'statistics.csv', index=False)

    run_dir = ROOT / 'outputs/exp053' / datetime.now().strftime('%Y%m%dT%H%M%S')
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'manifest.json').write_text(json.dumps(dict(seed=SEED, n_rand_reps=N_RAND_REPS, folds=manifest_folds), ensure_ascii=False, indent=2))

    print('\n=== exp053 Placebo Control Summary ===')
    print(metrics[['cond', 'model', 'ndcg', 'top5']].to_string(index=False))
    print('\n=== Wilcoxon Tests (Holm adjusted) ===')
    print(tests_df[['comparison', 'coefficient', 'p_value', 'p_adjusted', 'n']].to_string(index=False))


if __name__ == '__main__':
    main()
