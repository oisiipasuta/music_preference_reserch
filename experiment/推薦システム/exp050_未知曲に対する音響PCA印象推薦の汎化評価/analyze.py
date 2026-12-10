"""実験ID: exp050 / 実験名: 未知曲に対する音響PCA印象推薦の汎化評価
目的・仮説:
  全1,728曲カタログへの拡張を見据え、評点なし・ボタン押下のみ推薦
  （好み区間 → 音響PCA(80%・5主成分) → 8印象推定 → 曲全体推定8印象マッチング）が、
  「未知参加者 × 完全未知候補曲（学習時に評点・印象ラベルを一切使わない曲）」で
  どの程度汎化するかを検証する。
  あわせて同一の非共通15候補曲上で「既知曲条件 vs 未知曲条件」の汎化ギャップを測定する。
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
    assert len(common) == 15 and len(non_common) == 45

    n_songs, n_win, _ = win_raw_tensor.shape
    X82 = acoustic82.to_numpy(dtype=float)
    X41 = acoustic41.to_numpy(dtype=float)

    # 音響特徴量の標準化（カタログ音源の音響情報のみ、ラベル不使用）
    raw_scaler = StandardScaler().fit(win_raw_tensor.reshape(-1, 41))
    win_raw_z = raw_scaler.transform(win_raw_tensor.reshape(-1, 41)).reshape(n_songs, n_win, 41)
    song41_z = raw_scaler.transform(X41)

    rec_rows = []
    imp_mae_rows = []
    manifest_folds = []

    user_splits = KFold(5, shuffle=True, random_state=SEED)
    song_splits = KFold(5, shuffle=True, random_state=SEED + 1)

    for u_fold, (tr_u, te_u) in enumerate(user_splits.split(users), 1):
        train = d[d.participant_id.isin(users[tr_u])]
        test = d[d.participant_id.isin(users[te_u])]
        means_df = train.groupby('filename')[base.IMP_COLS].mean().loc[song_names]
        means_all = means_df.to_numpy(dtype=float)

        # ------------------------------------------------------------------
        # A. 既知曲条件（参照用：全60曲の学習参加者平均印象で学習）
        # ------------------------------------------------------------------
        imp82_known = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X82, means_all)
        song_imp_known_raw = imp82_known.predict(X82)
        known_scaler = StandardScaler().fit(song_imp_known_raw)
        song_imp_known_z = known_scaler.transform(song_imp_known_raw)

        # 初期共通曲の順序（exp029同一：共通15曲の学習印象空間から決定）
        imp82_common_only = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(
            acoustic82.loc[common].to_numpy(dtype=float),
            means_df.loc[common].to_numpy(dtype=float),
        )
        comm_pred = pd.DataFrame(
            StandardScaler().fit_transform(imp82_common_only.predict(acoustic82.loc[common].to_numpy(dtype=float))),
            index=common, columns=base.IMP_COLS,
        )
        sequence = base.order_songs(comm_pred, common)

        # ------------------------------------------------------------------
        # B. 完全未知曲条件（非共通45曲を楽曲単位5分割し、各9曲を外してOOF予測）
        #    さらに好み区間→8印象モデルは「学習参加者の共通15曲のみ」で学習（非共通45曲は一切見ない）
        # ------------------------------------------------------------------
        song_imp_unseen_raw = np.zeros_like(means_all)
        # 共通15曲は共通15曲含む学習側、非共通45曲は必ず外した分割のモデルで予測
        unseen_maes = []
        non_common_arr = np.array(non_common)
        for s_tr_idx, s_te_idx in song_splits.split(non_common_arr):
            tr_songs = common + list(non_common_arr[s_tr_idx])  # 51曲
            te_songs = list(non_common_arr[s_te_idx])           # 9曲（完全未知曲）
            tr_pos = [song_to_pos[s] for s in tr_songs]
            te_pos = [song_to_pos[s] for s in te_songs]

            m_s = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X82[tr_pos], means_all[tr_pos])
            pred_te = m_s.predict(X82[te_pos])
            song_imp_unseen_raw[te_pos] = pred_te
            unseen_maes.append(float(np.mean(np.abs(pred_te - means_all[te_pos]))))

        # 未知曲空間の標準化は非共通45曲のOOF予測ではなく、共通15曲＋学習曲の予測尺度（known_scalerに近いがリークなしの共通15曲予測尺度）
        # より正確には、各楽曲フォールドではなく「非共通45曲の予測印象」を既知の共通15曲実測/予測尺度で標準化する
        unseen_scaler = StandardScaler().fit(means_df.loc[common].to_numpy(dtype=float))
        song_imp_unseen_z = unseen_scaler.transform(song_imp_unseen_raw)

        # 好み区間 → 8印象モデル（未知曲条件：学習参加者の「共通15曲のみ」の押下試行で学習！）
        tr_press_common = train[train.press & train.song_type.eq('common')]
        X_seg_c = np.stack([
            win_raw_tensor[song_to_pos[r.filename], selected_idx[(r.participant_id, r.filename)]]
            for _, r in tr_press_common.iterrows()
        ], axis=0)
        Y_seg_c = tr_press_common[base.IMP_COLS].to_numpy(dtype=float)

        seg_pca80_unseen = make_pipeline(
            StandardScaler(), PCA(n_components=0.80, svd_solver='full'), Ridge(alpha=100.0)
        ).fit(X_seg_c, Y_seg_c)
        seg_full_unseen = make_pipeline(
            StandardScaler(), Ridge(alpha=100.0)
        ).fit(X_seg_c, Y_seg_c)

        # 既知曲条件の好み区間 → 8印象モデル（比較参照用：学習参加者の全60曲押下試行で学習）
        tr_press_all = train[train.press]
        X_seg_all = np.stack([
            win_raw_tensor[song_to_pos[r.filename], selected_idx[(r.participant_id, r.filename)]]
            for _, r in tr_press_all.iterrows()
        ], axis=0)
        Y_seg_all = tr_press_all[base.IMP_COLS].to_numpy(dtype=float)
        seg_pca80_known = make_pipeline(
            StandardScaler(), PCA(n_components=0.80, svd_solver='full'), Ridge(alpha=100.0)
        ).fit(X_seg_all, Y_seg_all)

        # 全窓の予測印象（未知曲条件・既知曲条件）
        win_pca80_unseen_z = unseen_scaler.transform(
            seg_pca80_unseen.predict(win_raw_tensor.reshape(-1, 41))
        ).reshape(n_songs, n_win, len(base.IMP_COLS))
        win_full_unseen_z = unseen_scaler.transform(
            seg_full_unseen.predict(win_raw_tensor.reshape(-1, 41))
        ).reshape(n_songs, n_win, len(base.IMP_COLS))
        win_pca80_known_z = known_scaler.transform(
            seg_pca80_known.predict(win_raw_tensor.reshape(-1, 41))
        ).reshape(n_songs, n_win, len(base.IMP_COLS))

        known_mae = float(np.mean(np.abs(
            song_imp_known_raw[[song_to_pos[s] for s in non_common]] - means_all[[song_to_pos[s] for s in non_common]]
        )))
        imp_mae_rows.append(
            dict(
                fold=u_fold,
                unseen_song_imp_mae=float(np.mean(unseen_maes)),
                known_song_imp_mae=known_mae,
                pca80_unseen_n_comp=int(seg_pca80_unseen.named_steps['pca'].n_components_),
            )
        )

        # ------------------------------------------------------------------
        # C. テスト参加者での評価（候補集合は全員「完全未知の非共通15曲」に統一！）
        # ------------------------------------------------------------------
        def eval_on_unseen_candidates(p_spos, p_widx, cand_pos, yt):
            cand_arr = np.asarray(cand_pos, dtype=int)
            raw_prof = np.mean([win_raw_z[s, w] for s, w in zip(p_spos, p_widx)], axis=0)
            p_pca_unseen = np.mean([win_pca80_unseen_z[s, w] for s, w in zip(p_spos, p_widx)], axis=0)
            p_full_unseen = np.mean([win_full_unseen_z[s, w] for s, w in zip(p_spos, p_widx)], axis=0)
            p_pca_known = np.mean([win_pca80_known_z[s, w] for s, w in zip(p_spos, p_widx)], axis=0)

            sc = {
                '生音響(41次元)→未知曲': euc_dist_to_songs(raw_prof, song41_z[cand_arr]),
                '未知曲: PCAなし(41次元)→8印象(cos)': cos_dist_to_songs(p_full_unseen, song_imp_unseen_z[cand_arr]),
                '未知曲: 音響PCA(80%)→8印象(cos)': cos_dist_to_songs(p_pca_unseen, song_imp_unseen_z[cand_arr]),
                '未知曲: 音響PCA(80%)→8印象(euc)': euc_dist_to_songs(p_pca_unseen, song_imp_unseen_z[cand_arr]),
                '参考(既知曲): 音響PCA(80%)→8印象(cos)': cos_dist_to_songs(p_pca_known, song_imp_known_z[cand_arr]),
            }
            out = {'ランダム基準(理論値)': random_expected_metrics(yt)}
            for mname, scores in sc.items():
                out[mname] = base.evaluate_ranking(yt, scores)
            return out

        for _, g in test.groupby('participant_id'):
            by = g.set_index('filename', drop=False)
            cand = list(by.index[by.song_type.isin(['random_train', 'random_test'])])
            assert len(cand) == 15
            cand_pos = [song_to_pos[f] for f in cand]
            yt = by.loc[cand, 'like_dislike'].to_numpy(float)

            # 単曲条件（共通15曲で押下した各1曲 → 非共通15曲（完全未知曲）を推薦）
            common_pressed = by.loc[by.song_type.eq('common') & by.press]
            if len(common_pressed) > 0:
                acc = {}
                for fname, prow in common_pressed.iterrows():
                    res = eval_on_unseen_candidates(
                        [song_to_pos[fname]], [selected_idx[(prow.participant_id, fname)]], cand_pos, yt
                    )
                    for mname, ev in res.items():
                        acc.setdefault(mname, []).append((ev['ndcg'], ev['top5_rating']))
                for mname, vals in acc.items():
                    arr = np.asarray(vals, dtype=float)
                    rec_rows.append(
                        dict(fold=u_fold, m=1, cond='単曲(今聴いた1曲)', model=mname, ndcg=float(np.nanmean(arr[:, 0])), top5=float(np.nanmean(arr[:, 1])))
                    )

            # 初期3・5・10曲条件（共通15曲からの初期曲 → 非共通15曲（完全未知曲）を推薦）
            for m in SUPPORT_KS:
                support = sequence[:m]
                pressed = by.loc[support]
                pressed = pressed[pressed.press]
                if len(pressed) == 0:
                    continue
                p_spos = [song_to_pos[r.filename] for _, r in pressed.iterrows()]
                p_widx = [selected_idx[(r.participant_id, r.filename)] for _, r in pressed.iterrows()]
                res = eval_on_unseen_candidates(p_spos, p_widx, cand_pos, yt)
                for mname, ev in res.items():
                    rec_rows.append(
                        dict(fold=u_fold, m=m, cond=f'初期{m}曲', model=mname, ndcg=ev['ndcg'], top5=ev['top5_rating'])
                    )

        manifest_folds.append(dict(fold=u_fold, train_users=len(tr_u), test_users=len(te_u), train_common_press=len(tr_press_common)))
        print(f'[exp050] fold {u_fold} completed', flush=True)

    rec_df = pd.DataFrame(rec_rows)
    mae_df = pd.DataFrame(imp_mae_rows)
    metrics = rec_df.groupby(['m', 'cond', 'model'])[['ndcg', 'top5']].mean().reset_index()
    counts = rec_df[rec_df.model == 'ランダム基準(理論値)'].groupby(['m', 'cond']).size().reset_index(name='n_users')
    metrics = metrics.merge(counts, on=['m', 'cond'], how='left')

    # 統計検定（未知曲条件下での参加者内対応 Wilcoxon 検定 + Holm 補正）
    test_pairs = [
        ('未知曲: 音響PCA(80%)→8印象(cos)', 'ランダム基準(理論値)', '未知曲PCA印象 vs ランダム'),
        ('未知曲: 音響PCA(80%)→8印象(cos)', '生音響(41次元)→未知曲', '未知曲PCA印象 vs 生音響'),
        ('未知曲: 音響PCA(80%)→8印象(cos)', '未知曲: PCAなし(41次元)→8印象(cos)', '未知曲PCA vs 未知曲PCAなし'),
        ('未知曲: 音響PCA(80%)→8印象(cos)', '参考(既知曲): 音響PCA(80%)→8印象(cos)', '未知曲 vs 既知曲(汎化ギャップ)'),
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
    mae_df.to_csv(OUT / 'unseen_song_impression_mae.csv', index=False)
    tests_df.to_csv(OUT / 'statistics.csv', index=False)

    run_dir = ROOT / 'outputs/exp050' / datetime.now().strftime('%Y%m%dT%H%M%S')
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'manifest.json').write_text(
        json.dumps(
            dict(
                seed=SEED,
                n_common=len(common),
                n_non_common_unseen_pool=len(non_common),
                impression_mae=imp_mae_rows,
                folds=manifest_folds,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )

    print('\n=== Unseen Song Impression Prediction MAE (82-feature Ridge, 5-fold OOF) ===')
    print(mae_df.to_string(index=False))
    print('\n=== exp050 Unseen-Song Recommendation Summary (15 unseen candidates per user) ===')
    print(metrics[['cond', 'n_users', 'model', 'ndcg', 'top5']].to_string(index=False))
    print('\n=== Wilcoxon Tests (Holm adjusted) ===')
    print(tests_df[['comparison', 'coefficient', 'p_value', 'p_adjusted', 'n']].to_string(index=False))


if __name__ == '__main__':
    main()
