"""実験ID: exp051 / 実験名: 未知曲での好み区間4秒と曲全体32秒の印象推薦比較
目的・仮説:
  exp050の厳密な「未知参加者 × 完全未知候補15曲・評点なし」条件において、
  「押した4秒の好み区間 → 音響PCA(80%) → 8印象推定（cos）」と、
  「聴いた曲の32秒全体 → 8印象推定（cos）」（および32秒全体の41平均→PCA→8印象）を
  直接比較し、好み区間（4秒）を用いることの意義と差異を定量的に確認する。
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


def random_expected_metrics(y):
    rel = 7.0 - y
    k = min(5, len(y))
    discount = 1.0 / np.log2(np.arange(2, k + 2))
    ideal = float(np.sort(rel)[::-1][:k] @ discount)
    mean_rel = float(np.mean(rel))
    exp_ndcg = float(mean_rel * np.sum(discount) / ideal) if ideal > 0 else np.nan
    return dict(ndcg=exp_ndcg, top5_rating=float(np.mean(y)))


def cos_dist_to_songs(prof, song_mat):
    p_norm = prof / (np.linalg.norm(prof) + 1e-12)
    c_norm = base.normalize_rows(song_mat)
    return -(c_norm @ p_norm)


def euc_dist_to_songs(prof, song_mat):
    return np.mean((song_mat - prof[None, :]) ** 2, axis=1)


def main():
    bundle = base.load_experiment60_bundle(ROOT)
    d = bundle['trials']
    song_names = bundle['song_names']
    acoustic41 = bundle['acoustic41']
    acoustic82 = bundle['acoustic82']
    win_raw_tensor = bundle['win_raw_tensor']  # (60, 281, 41)
    selected_idx = bundle['selected_idx']

    song_to_pos = {name: i for i, name in enumerate(song_names)}
    users = np.array(sorted(d.participant_id.unique()))
    common = sorted(d.loc[d.song_type.eq('common'), 'filename'].unique())
    non_common = sorted([s for s in song_names if s not in common])

    n_songs, n_win, _ = win_raw_tensor.shape
    X82 = acoustic82.to_numpy(dtype=float)
    X41 = acoustic41.to_numpy(dtype=float)

    raw_scaler = StandardScaler().fit(win_raw_tensor.reshape(-1, 41))
    win_raw_z = raw_scaler.transform(win_raw_tensor.reshape(-1, 41)).reshape(n_songs, n_win, 41)
    song41_z = raw_scaler.transform(X41)

    rec_rows = []
    manifest_folds = []

    user_splits = KFold(5, shuffle=True, random_state=SEED)
    song_splits = KFold(5, shuffle=True, random_state=SEED + 1)

    for u_fold, (tr_u, te_u) in enumerate(user_splits.split(users), 1):
        train = d[d.participant_id.isin(users[tr_u])]
        test = d[d.participant_id.isin(users[te_u])]
        means_df = train.groupby('filename')[base.IMP_COLS].mean().loc[song_names]
        means_all = means_df.to_numpy(dtype=float)

        # 初期共通曲の順序（exp050同一）
        comm_pos = [song_to_pos[s] for s in common]
        imp82_common_only = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(
            X82[comm_pos], means_all[comm_pos]
        )
        comm_pred_raw = imp82_common_only.predict(X82[comm_pos])
        comm_pred = pd.DataFrame(
            StandardScaler().fit_transform(comm_pred_raw), index=common, columns=base.IMP_COLS
        )
        sequence = base.order_songs(comm_pred, common)

        # 完全未知候補曲（非共通45曲）の8印象を楽曲5分割OOFで予測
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

        # 標準化尺度（学習参加者の共通15曲の8印象分布：非共通45曲ラベル不使用）
        unseen_scaler = StandardScaler().fit(means_all[comm_pos])
        song_imp_unseen_z = unseen_scaler.transform(song_imp_unseen_raw)

        # 共通15曲の「32秒曲全体 → 8印象」モデル（41平均PCA版と82変数版の両方を用意）
        # ① 32秒曲全体（82変数）→ 8印象（共通15曲の学習参加者平均）
        whole82_imp_z = unseen_scaler.transform(imp82_common_only.predict(X82))
        # ② 32秒曲全体（41平均 → PCA 80% → 8印象、好み区間と同じ41次元系で公平比較）
        whole41_pca_model = make_pipeline(
            StandardScaler(), PCA(n_components=0.80, svd_solver='full'), Ridge(alpha=100.0)
        ).fit(X41[comm_pos], means_all[comm_pos])
        whole41_pca_imp_z = unseen_scaler.transform(whole41_pca_model.predict(X41))

        # ③ 好み区間（4秒窓）→ PCA 80% → 8印象（学習参加者の共通15曲の押下試行のみ）
        tr_press_common = train[train.press & train.song_type.eq('common')]
        X_seg_c = np.stack([
            win_raw_tensor[song_to_pos[r.filename], selected_idx[(r.participant_id, r.filename)]]
            for _, r in tr_press_common.iterrows()
        ], axis=0)
        Y_seg_c = tr_press_common[base.IMP_COLS].to_numpy(dtype=float)

        seg_pca80_model = make_pipeline(
            StandardScaler(), PCA(n_components=0.80, svd_solver='full'), Ridge(alpha=100.0)
        ).fit(X_seg_c, Y_seg_c)
        win_pca80_imp_z = unseen_scaler.transform(
            seg_pca80_model.predict(win_raw_tensor.reshape(-1, 41))
        ).reshape(n_songs, n_win, len(base.IMP_COLS))

        def eval_compare(p_spos, p_widx, cand_pos, yt):
            cand_arr = np.asarray(cand_pos, dtype=int)
            raw_prof = np.mean([win_raw_z[s, w] for s, w in zip(p_spos, p_widx)], axis=0)
            seg_prof = np.mean([win_pca80_imp_z[s, w] for s, w in zip(p_spos, p_widx)], axis=0)
            whole82_prof = np.mean([whole82_imp_z[s] for s in p_spos], axis=0)
            whole41_prof = np.mean([whole41_pca_imp_z[s] for s in p_spos], axis=0)
            blend_prof = 0.5 * seg_prof + 0.5 * whole82_prof

            sc = {
                '生音響(41次元)→未知曲': euc_dist_to_songs(raw_prof, song41_z[cand_arr]),
                '32秒曲全体(41PCA)→8印象(cos)': cos_dist_to_songs(whole41_prof, song_imp_unseen_z[cand_arr]),
                '32秒曲全体(82変数)→8印象(cos)': cos_dist_to_songs(whole82_prof, song_imp_unseen_z[cand_arr]),
                '4秒好み区間(PCA)→8印象(cos)': cos_dist_to_songs(seg_prof, song_imp_unseen_z[cand_arr]),
                '4秒好み区間＋32秒全体(統合,cos)': cos_dist_to_songs(blend_prof, song_imp_unseen_z[cand_arr]),
            }
            out = {'ランダム基準(理論値)': random_expected_metrics(yt)}
            for mname, scores in sc.items():
                out[mname] = base.evaluate_ranking(yt, scores)
            return out

        for _, g in test.groupby('participant_id'):
            by = g.set_index('filename', drop=False)
            cand = list(by.index[by.song_type.isin(['random_train', 'random_test'])])
            cand_pos = [song_to_pos[f] for f in cand]
            yt = by.loc[cand, 'like_dislike'].to_numpy(float)

            # 単曲（今聴いた1曲）
            common_pressed = by.loc[by.song_type.eq('common') & by.press]
            if len(common_pressed) > 0:
                acc = {}
                for fname, prow in common_pressed.iterrows():
                    res = eval_compare(
                        [song_to_pos[fname]], [selected_idx[(prow.participant_id, fname)]], cand_pos, yt
                    )
                    for mname, ev in res.items():
                        acc.setdefault(mname, []).append((ev['ndcg'], ev['top5_rating']))
                for mname, vals in acc.items():
                    arr = np.asarray(vals, dtype=float)
                    rec_rows.append(
                        dict(fold=u_fold, m=1, cond='単曲(今聴いた1曲)', model=mname, ndcg=float(np.nanmean(arr[:, 0])), top5=float(np.nanmean(arr[:, 1])))
                    )

            # 初期3・5・10曲（押下があった曲のみを対象に4秒 vs 32秒を同一曲集合で公平比較）
            for m in SUPPORT_KS:
                support = sequence[:m]
                pressed = by.loc[support]
                pressed = pressed[pressed.press]
                if len(pressed) == 0:
                    continue
                p_spos = [song_to_pos[r.filename] for _, r in pressed.iterrows()]
                p_widx = [selected_idx[(r.participant_id, r.filename)] for _, r in pressed.iterrows()]
                res = eval_compare(p_spos, p_widx, cand_pos, yt)
                for mname, ev in res.items():
                    rec_rows.append(
                        dict(fold=u_fold, m=m, cond=f'初期{m}曲', model=mname, ndcg=ev['ndcg'], top5=ev['top5_rating'])
                    )

        manifest_folds.append(dict(fold=u_fold, train_users=len(tr_u), test_users=len(te_u)))
        print(f'[exp051] fold {u_fold} completed', flush=True)

    rec_df = pd.DataFrame(rec_rows)
    metrics = rec_df.groupby(['m', 'cond', 'model'])[['ndcg', 'top5']].mean().reset_index()
    counts = rec_df[rec_df.model == 'ランダム基準(理論値)'].groupby(['m', 'cond']).size().reset_index(name='n_users')
    metrics = metrics.merge(counts, on=['m', 'cond'], how='left')

    # 統計検定（4秒好み区間 vs 32秒曲全体(82変数 / 41PCA)、統合 vs 32秒曲全体）
    test_pairs = [
        ('4秒好み区間(PCA)→8印象(cos)', '32秒曲全体(82変数)→8印象(cos)', '4秒区間 vs 32秒全体(82)'),
        ('4秒好み区間(PCA)→8印象(cos)', '32秒曲全体(41PCA)→8印象(cos)', '4秒区間 vs 32秒全体(41PCA)'),
        ('4秒好み区間＋32秒全体(統合,cos)', '32秒曲全体(82変数)→8印象(cos)', '統合 vs 32秒全体(82)'),
    ]
    tests = []
    for m, cond in [(1, '単曲(今聴いた1曲)'), (3, '初期3曲'), (5, '初期5曲'), (10, '初期10曲')]:
        sub = rec_df[rec_df.m == m]
        for ma, mb, label in test_pairs:
            va = sub[sub.model == ma].ndcg.to_numpy()
            vb = sub[sub.model == mb].ndcg.to_numpy()
            mask = np.isfinite(va) & np.isfinite(vb)
            diff = va[mask] - vb[mask]
            stat, p = wilcoxon(diff) if np.any(diff != 0) else (0.0, 1.0)
            tests.append(
                dict(
                    model='対応Wilcoxon',
                    comparison=f'{cond}: {ma} − {mb}',
                    label=label,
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

    run_dir = ROOT / 'outputs/exp051' / datetime.now().strftime('%Y%m%dT%H%M%S')
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'manifest.json').write_text(json.dumps(dict(seed=SEED, folds=manifest_folds), ensure_ascii=False, indent=2))

    print('\n=== exp051: 4秒好み区間 vs 32秒曲全体（完全未知候補15曲） ===')
    print(metrics[['cond', 'n_users', 'model', 'ndcg', 'top5']].to_string(index=False))
    print('\n=== Wilcoxon Tests (Holm adjusted) ===')
    print(tests_df[['comparison', 'coefficient', 'p_value', 'p_adjusted', 'n']].to_string(index=False))


if __name__ == '__main__':
    main()
