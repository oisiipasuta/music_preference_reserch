"""実験ID: exp055 / 実験名: 印象因子分析2軸による未知曲推薦の比較
目的・仮説:
  exp050・exp054の「未知参加者 × 完全未知候補15曲・評点なし推薦」において、
  8印象をそのまま使う場合と、事前に因子分析（Factor Analysis, バリマックス回転）で
  2因子（および3因子、参考として印象PCA 2・3軸）へ集約した後に推定・推薦する場合の
  印象推定精度および推薦性能（NDCG@5・上位5曲平均評点）を比較する。
  あわせて2因子・3因子の因子負荷量を可視化し、心理的解釈（Valence/Arousal相当）を確認する。
"""
from pathlib import Path
from datetime import datetime
import json
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.decomposition import FactorAnalysis, PCA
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
IMP = base.IMP_COLS
IMP_JP = {
    'bright_dark': '明るい／暗い',
    'smooth_rough': '滑らか／粗い',
    'rich_thin': '豊か／貧弱',
    'clear_muddy': '澄んだ／濁った',
    'intense_calm': '激しい／穏やか',
    'heavy_light': '重い／軽い',
    'soft_hard': '柔らかい／硬い',
    'thick_thin': '厚い／薄い',
}


def cos_dist_to_songs(prof, song_mat):
    p_norm = prof / (np.linalg.norm(prof) + 1e-12)
    c_norm = base.normalize_rows(song_mat)
    return -(c_norm @ p_norm)


def euc_dist_to_songs(prof, song_mat):
    return np.mean((song_mat - prof[None, :]) ** 2, axis=1)


def random_expected_metrics(y):
    rel = 7.0 - y
    k = min(5, len(y))
    discount = 1.0 / np.log2(np.arange(2, k + 2))
    ideal = float(np.sort(rel)[::-1][:k] @ discount)
    mean_rel = float(np.mean(rel))
    exp_ndcg = float(mean_rel * np.sum(discount) / ideal) if ideal > 0 else np.nan
    return dict(ndcg=exp_ndcg, top5_rating=float(np.mean(y)))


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

    # 全92名・全2,760試行での記述的因子分析（バリマックス回転：構造解釈の参考表用）
    Y_full_std = StandardScaler().fit_transform(d[IMP].to_numpy(dtype=float))
    fa2_full = FactorAnalysis(n_components=2, rotation='varimax', random_state=SEED).fit(Y_full_std)
    fa3_full = FactorAnalysis(n_components=3, rotation='varimax', random_state=SEED).fit(Y_full_std)

    # components_ は (n_factors, n_features) なので転置して (8, n_factors)
    load2 = pd.DataFrame(fa2_full.components_.T, index=IMP, columns=['Factor1', 'Factor2'])
    load2['item_jp'] = [IMP_JP[c] for c in IMP]
    load2['communality'] = (fa2_full.components_.T ** 2).sum(axis=1)
    load2.reset_index().rename(columns={'index': 'item'}).to_csv(OUT / 'factor_loadings_2.csv', index=False)

    load3 = pd.DataFrame(fa3_full.components_.T, index=IMP, columns=['Factor1', 'Factor2', 'Factor3'])
    load3['item_jp'] = [IMP_JP[c] for c in IMP]
    load3['communality'] = (fa3_full.components_.T ** 2).sum(axis=1)
    load3.reset_index().rename(columns={'index': 'item'}).to_csv(OUT / 'factor_loadings_3.csv', index=False)

    # 未知参加者5分割 × 非共通45曲5分割OOF で厳密比較
    user_splits = KFold(5, shuffle=True, random_state=SEED)
    song_splits = KFold(5, shuffle=True, random_state=SEED + 1)

    rec_rows = []
    est_rows = []
    manifest_folds = []

    for u_fold, (tr_u, te_u) in enumerate(user_splits.split(users), 1):
        train = d[d.participant_id.isin(users[tr_u])]
        test = d[d.participant_id.isin(users[te_u])]
        means_all = train.groupby('filename')[IMP].mean().loc[song_names].to_numpy(dtype=float)

        comm_pos = [song_to_pos[s] for s in common]
        imp82_comm = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X82[comm_pos], means_all[comm_pos])
        comm_pred_raw = imp82_comm.predict(X82[comm_pos])
        comm_pred = pd.DataFrame(StandardScaler().fit_transform(comm_pred_raw), index=common, columns=IMP)
        sequence = base.order_songs(comm_pred, common)

        # 学習参加者の共通15曲＋全学習試行で因子分析（バリマックス回転）を学習（テスト参加者・非共通曲ラベルのリークなし）
        # 重要：非共通45曲の印象ラベルは使わないよう、学習参加者の「共通15曲の全試行」で因子構造を学習！
        tr_comm = train[train.song_type.eq('common')]
        imp_scaler_tr = StandardScaler().fit(tr_comm[IMP].to_numpy(dtype=float))
        Y_tr_comm_std = imp_scaler_tr.transform(tr_comm[IMP].to_numpy(dtype=float))

        fa2 = FactorAnalysis(n_components=2, rotation='varimax', random_state=SEED).fit(Y_tr_comm_std)
        fa3 = FactorAnalysis(n_components=3, rotation='varimax', random_state=SEED).fit(Y_tr_comm_std)
        ipca2 = PCA(n_components=2, random_state=SEED).fit(Y_tr_comm_std)
        ipca3 = PCA(n_components=3, random_state=SEED).fit(Y_tr_comm_std)

        # 各空間の変換器（曲平均8印象および個人試行8印象 → 低次元因子スコア）
        spaces = {
            'FA2': lambda Y: fa2.transform(imp_scaler_tr.transform(Y)),
            'FA3': lambda Y: fa3.transform(imp_scaler_tr.transform(Y)),
            'iPCA2': lambda Y: ipca2.transform(imp_scaler_tr.transform(Y)),
            'iPCA3': lambda Y: ipca3.transform(imp_scaler_tr.transform(Y)),
        }

        # 1. 8印象空間（exp050・exp054同一ベースライン）
        song_imp8_unseen = np.zeros_like(means_all)
        song_imp8_unseen[comm_pos] = comm_pred_raw
        non_common_arr = np.array(non_common)
        for s_tr_idx, s_te_idx in song_splits.split(non_common_arr):
            tr_pos = [song_to_pos[s] for s in (common + list(non_common_arr[s_tr_idx]))]
            te_pos = [song_to_pos[s] for s in non_common_arr[s_te_idx]]
            m8 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X82[tr_pos], means_all[tr_pos])
            song_imp8_unseen[te_pos] = m8.predict(X82[te_pos])

        scaler8 = StandardScaler().fit(means_all[comm_pos])
        song_imp8_z = scaler8.transform(song_imp8_unseen)

        tr_press_c = train[train.press & train.song_type.eq('common')]
        X_seg_c = np.stack([
            win_raw_tensor[song_to_pos[r.filename], selected_idx[(r.participant_id, r.filename)]]
            for _, r in tr_press_c.iterrows()
        ], axis=0)
        Y_seg_c = tr_press_c[IMP].to_numpy(dtype=float)

        seg_m8 = make_pipeline(StandardScaler(), PCA(n_components=0.80, svd_solver='full'), Ridge(alpha=100.0)).fit(X_seg_c, Y_seg_c)
        win_imp8_z = scaler8.transform(seg_m8.predict(win_raw_tensor.reshape(-1, 41))).reshape(n_songs, n_win, 8)

        # 2. 各因子空間（FA2, FA3, iPCA2, iPCA3）ごとに、
        #    (a) 未知候補曲の因子スコアを82変数RidgeでOOF予測（直接因子を予測）
        #    (b) 好み区間4秒→音響PCA(80%)→因子スコアを直接予測
        song_factor_z = {}
        win_factor_z = {}

        # 未知曲の真の因子スコア（学習参加者の曲平均から変換、診断MAE・相関用）
        for sp_name, fn in spaces.items():
            F_means_all = fn(means_all)  # (60, k_dim)
            k_dim = F_means_all.shape[1]
            F_unseen = np.zeros_like(F_means_all)
            F_unseen[comm_pos] = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(
                X82[comm_pos], F_means_all[comm_pos]
            ).predict(X82[comm_pos])

            sp_maes, sp_rhos = [], []
            for s_tr_idx, s_te_idx in song_splits.split(non_common_arr):
                tr_pos = [song_to_pos[s] for s in (common + list(non_common_arr[s_tr_idx]))]
                te_pos = [song_to_pos[s] for s in non_common_arr[s_te_idx]]
                mf = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X82[tr_pos], F_means_all[tr_pos])
                pred_f = mf.predict(X82[te_pos])
                F_unseen[te_pos] = pred_f
                sp_maes.append(float(np.mean(np.abs(pred_f - F_means_all[te_pos]))))
                sp_rhos.append(float(np.mean([spearmanr(F_means_all[te_pos, c], pred_f[:, c]).statistic for c in range(k_dim)])))

            est_rows.append(dict(fold=u_fold, space=sp_name, k_dim=k_dim, unseen_song_mae=float(np.mean(sp_maes)), unseen_song_spearman=float(np.mean(sp_rhos))))

            sc_f = StandardScaler().fit(F_means_all[comm_pos])
            song_factor_z[sp_name] = sc_f.transform(F_unseen)

            F_seg_c = fn(Y_seg_c)
            seg_mf = make_pipeline(StandardScaler(), PCA(n_components=0.80, svd_solver='full'), Ridge(alpha=100.0)).fit(X_seg_c, F_seg_c)
            win_factor_z[sp_name] = sc_f.transform(
                seg_mf.predict(win_raw_tensor.reshape(-1, 41))
            ).reshape(n_songs, n_win, k_dim)

        # 8印象自体の未知曲Spearman/MAEも記録
        nc_pos = [song_to_pos[s] for s in non_common]
        est_rows.append(
            dict(
                fold=u_fold, space='8印象(そのまま)', k_dim=8,
                unseen_song_mae=float(np.mean(np.abs(song_imp8_unseen[nc_pos] - means_all[nc_pos]))),
                unseen_song_spearman=float(np.mean([spearmanr(means_all[nc_pos, c], song_imp8_unseen[nc_pos, c]).statistic for c in range(8)])),
            )
        )

        # 3. テスト参加者での推薦評価（完全未知候補15曲）
        def eval_all(p_spos, p_widx, cand_pos, yt):
            cand_arr = np.asarray(cand_pos, dtype=int)
            rprof = np.mean([win_raw_z[s, w] for s, w in zip(p_spos, p_widx)], axis=0)
            p8 = np.mean([win_imp8_z[s, w] for s, w in zip(p_spos, p_widx)], axis=0)

            sc = {
                '生音響(41次元,cos)': cos_dist_to_songs(rprof, song41_z[cand_arr]),
                '8印象そのまま(cos)': cos_dist_to_songs(p8, song_imp8_z[cand_arr]),
                '8印象そのまま(euc)': euc_dist_to_songs(p8, song_imp8_z[cand_arr]),
            }
            for sp_name, label in [
                ('FA2', '因子分析2軸(FA2)'),
                ('FA3', '因子分析3軸(FA3)'),
                ('iPCA2', '印象PCA2軸'),
                ('iPCA3', '印象PCA3軸'),
            ]:
                pf = np.mean([win_factor_z[sp_name][s, w] for s, w in zip(p_spos, p_widx)], axis=0)
                sc[f'{label}(cos)'] = cos_dist_to_songs(pf, song_factor_z[sp_name][cand_arr])
                sc[f'{label}(euc)'] = euc_dist_to_songs(pf, song_factor_z[sp_name][cand_arr])

            out = {'ランダム基準': random_expected_metrics(yt)}
            for mn, scores in sc.items():
                out[mn] = base.evaluate_ranking(yt, scores)
            return out

        for _, g in test.groupby('participant_id'):
            by = g.set_index('filename', drop=False)
            cand = list(by.index[by.song_type.isin(['random_train', 'random_test'])])
            cand_pos = [song_to_pos[f] for f in cand]
            yt = by.loc[cand, 'like_dislike'].to_numpy(float)

            # 単曲
            comm_p = by.loc[by.song_type.eq('common') & by.press]
            if len(comm_p) > 0:
                acc = {}
                for fname, prow in comm_p.iterrows():
                    res = eval_all([song_to_pos[fname]], [selected_idx[(prow.participant_id, fname)]], cand_pos, yt)
                    for mn, ev in res.items():
                        acc.setdefault(mn, []).append((ev['ndcg'], ev['top5_rating']))
                for mn, vals in acc.items():
                    arr = np.asarray(vals, dtype=float)
                    rec_rows.append(dict(fold=u_fold, m=1, cond='単曲(1曲)', model=mn, ndcg=float(arr[:, 0].mean()), top5=float(arr[:, 1].mean())))

            # 初期3・5・10曲
            for m in SUPPORT_KS:
                support = sequence[:m]
                pressed = by.loc[support]
                pressed = pressed[pressed.press]
                if len(pressed) == 0:
                    continue
                p_spos = [song_to_pos[r.filename] for _, r in pressed.iterrows()]
                p_widx = [selected_idx[(r.participant_id, r.filename)] for _, r in pressed.iterrows()]
                res = eval_all(p_spos, p_widx, cand_pos, yt)
                for mn, ev in res.items():
                    rec_rows.append(dict(fold=u_fold, m=m, cond=f'初期{m}曲', model=mn, ndcg=ev['ndcg'], top5=ev['top5_rating']))

        manifest_folds.append(dict(fold=u_fold, train_users=len(tr_u), test_users=len(te_u)))
        print(f'[exp055] fold {u_fold} completed', flush=True)

    rec_df = pd.DataFrame(rec_rows)
    est_df = pd.DataFrame(est_rows)
    metrics = rec_df.groupby(['m', 'cond', 'model'])[['ndcg', 'top5']].mean().reset_index()
    est_sum = est_df.groupby(['space', 'k_dim'])[['unseen_song_mae', 'unseen_song_spearman']].mean().reset_index()

    # 統計検定（FA2・FA3 vs 8印象そのまま、および FA2 vs 生音響）
    test_pairs = [
        ('因子分析2軸(FA2)(cos)', '8印象そのまま(cos)'),
        ('因子分析2軸(FA2)(euc)', '8印象そのまま(cos)'),
        ('因子分析3軸(FA3)(cos)', '8印象そのまま(cos)'),
        ('因子分析2軸(FA2)(cos)', '生音響(41次元,cos)'),
        ('因子分析2軸(FA2)(euc)', '生音響(41次元,cos)'),
    ]
    tests = []
    for m, cond in [(1, '単曲(1曲)'), (3, '初期3曲'), (5, '初期5曲'), (10, '初期10曲')]:
        sub = rec_df[rec_df.m == m]
        for ma, mb in test_pairs:
            va = sub[sub.model == ma].ndcg.to_numpy()
            vb = sub[sub.model == mb].ndcg.to_numpy()
            mask = np.isfinite(va) & np.isfinite(vb)
            diff = va[mask] - vb[mask]
            stat, p = wilcoxon(diff) if np.any(diff != 0) else (0.0, 1.0)
            tests.append(dict(model='対応Wilcoxon', comparison=f'{cond}: {ma} − {mb}', m=m, coefficient=float(diff.mean()), statistic=float(stat), p_value=float(p), n=int(mask.sum())))
    tests_df = pd.DataFrame(tests)
    tests_df['p_adjusted'] = base.holm_adjust(tests_df['p_value'].to_numpy())
    tests_df['adjustment_method'] = f'Holm法（{len(tests_df)}比較）'

    metrics.to_csv(OUT / 'recommendation_metrics.csv', index=False)
    est_sum.to_csv(OUT / 'factor_estimation_summary.csv', index=False)
    tests_df.to_csv(OUT / 'statistics.csv', index=False)

    run_dir = ROOT / 'outputs/exp055' / datetime.now().strftime('%Y%m%dT%H%M%S')
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'manifest.json').write_text(json.dumps(dict(seed=SEED, folds=manifest_folds), ensure_ascii=False, indent=2))

    print('\n=== 2-Factor Loadings (Varimax, all 2760 trials) ===')
    print(load2[['item_jp', 'Factor1', 'Factor2', 'communality']].round(3).to_string())
    print('\n=== Unseen Song Factor/Impression Prediction Accuracy ===')
    print(est_sum.to_string(index=False))
    print('\n=== exp055 Recommendation Summary (Unseen 15 songs) ===')
    print(metrics[['cond', 'model', 'ndcg', 'top5']].to_string(index=False))
    print('\n=== Wilcoxon Tests (Holm adjusted) ===')
    print(tests_df[['comparison', 'coefficient', 'p_value', 'p_adjusted', 'n']].to_string(index=False))


if __name__ == '__main__':
    main()
