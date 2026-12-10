"""実験ID: exp049 / 実験名: 音響主成分からの印象推定による評点なし推薦
目的・仮説:
  exp048の「評点なし・ボタン押下のみ推薦（好み区間→8印象推定→曲全体印象マッチング）」について、
  入力の41音響特徴量に事前にPCA（累積寄与率 80% / 90% / 95%）を適用した場合、
  印象推定MAEおよび推薦性能（NDCG@5・上位5曲平均評点）がPCAなし（全41特徴量）と比べて
  どう変化するかを検証する。あわせて印象推定を介さない音響主成分マッチングとも比較する。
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
PCA_THRESHOLDS = (0.80, 0.90, 0.95)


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

    n_songs, n_win, _ = win_raw_tensor.shape
    X82 = acoustic82.to_numpy(dtype=float)
    X41 = acoustic41.to_numpy(dtype=float)

    # カタログ全体の標準化（印象推定なしの比較用）
    raw_scaler = StandardScaler().fit(win_raw_tensor.reshape(-1, 41))
    win_raw_z = raw_scaler.transform(win_raw_tensor.reshape(-1, 41)).reshape(n_songs, n_win, 41)
    song41_z = raw_scaler.transform(X41)

    # 印象推定なしの音響PCA（累積80%）
    pca_raw80 = PCA(n_components=0.80, svd_solver='full').fit(win_raw_z.reshape(-1, 41))
    win_pca80_raw = pca_raw80.transform(win_raw_z.reshape(-1, 41)).reshape(n_songs, n_win, -1)
    song_pca80_raw = pca_raw80.transform(song41_z)

    rec_rows = []
    mae_rows = []
    pca_info = []
    manifest_folds = []

    splits = KFold(5, shuffle=True, random_state=SEED)

    for fold, (tr, te) in enumerate(splits.split(users), 1):
        train = d[d.participant_id.isin(users[tr])]
        test = d[d.participant_id.isin(users[te])]

        means = train.groupby('filename')[base.IMP_COLS].mean().loc[song_names].to_numpy(dtype=float)
        imp82 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X82, means)
        song_imp_pred = imp82.predict(X82)
        song_imp_scaler = StandardScaler().fit(song_imp_pred)
        song_imp_z = song_imp_scaler.transform(song_imp_pred)

        x_df = pd.DataFrame(song_imp_z, index=song_names, columns=base.IMP_COLS)
        sequence = base.order_songs(x_df, common)

        # 学習・テスト参加者の押下あり試行の4秒窓特徴量と実測8印象
        tr_press = train[train.press]
        te_press = test[test.press]
        X_seg_tr = np.stack([
            win_raw_tensor[song_to_pos[r.filename], selected_idx[(r.participant_id, r.filename)]]
            for _, r in tr_press.iterrows()
        ], axis=0)
        Y_seg_tr = tr_press[base.IMP_COLS].to_numpy(dtype=float)
        X_seg_te = np.stack([
            win_raw_tensor[song_to_pos[r.filename], selected_idx[(r.participant_id, r.filename)]]
            for _, r in te_press.iterrows()
        ], axis=0)
        Y_seg_te = te_press[base.IMP_COLS].to_numpy(dtype=float)

        # モデル群の学習: PCAなし(全41次元) vs 音響PCA(80% / 90% / 95%) → 8印象Ridge
        win_imp_models = {}

        # (0) PCAなし（exp048再現）
        m_full = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X_seg_tr, Y_seg_tr)
        mae_full = float(np.mean(np.abs(m_full.predict(X_seg_te) - Y_seg_te)))
        win_imp_models['full'] = song_imp_scaler.transform(
            m_full.predict(win_raw_tensor.reshape(-1, 41))
        ).reshape(n_songs, n_win, len(base.IMP_COLS))
        mae_rows.append(dict(fold=fold, variant='PCAなし(全41次元)', n_components=41, cum_var=1.0, test_mae=mae_full))

        # (1)-(3) 音響PCA(80% / 90% / 95%) → 8印象Ridge
        for thr in PCA_THRESHOLDS:
            tag = int(round(thr * 100))
            pipe = make_pipeline(
                StandardScaler(),
                PCA(n_components=thr, svd_solver='full'),
                Ridge(alpha=100.0),
            ).fit(X_seg_tr, Y_seg_tr)
            pca_step = pipe.named_steps['pca']
            n_comp = int(pca_step.n_components_)
            cum_var = float(pca_step.explained_variance_ratio_.sum())
            mae_p = float(np.mean(np.abs(pipe.predict(X_seg_te) - Y_seg_te)))
            win_imp_models[f'pca{tag}'] = song_imp_scaler.transform(
                pipe.predict(win_raw_tensor.reshape(-1, 41))
            ).reshape(n_songs, n_win, len(base.IMP_COLS))
            mae_rows.append(dict(fold=fold, variant=f'音響PCA({tag}%)', n_components=n_comp, cum_var=cum_var, test_mae=mae_p))
            pca_info.append(dict(fold=fold, thr=tag, n_components=n_comp, cum_var=cum_var))

        def eval_all_models(p_spos, p_widx, cand_pos, yt):
            cand_arr = np.asarray(cand_pos, dtype=int)
            raw_prof = np.mean([win_raw_z[s, w] for s, w in zip(p_spos, p_widx)], axis=0)
            pca80_prof = np.mean([win_pca80_raw[s, w] for s, w in zip(p_spos, p_widx)], axis=0)

            sc_dict = {
                '生音響(41次元)→曲全体': euc_dist_to_songs(raw_prof, song41_z[cand_arr]),
                '音響PCA(80%)のみ→曲全体': euc_dist_to_songs(pca80_prof, song_pca80_raw[cand_arr]),
            }
            for key, label in [
                ('full', 'PCAなし(41次元)→8印象'),
                ('pca80', '音響PCA(80%)→8印象'),
                ('pca90', '音響PCA(90%)→8印象'),
                ('pca95', '音響PCA(95%)→8印象'),
            ]:
                prof = np.mean([win_imp_models[key][s, w] for s, w in zip(p_spos, p_widx)], axis=0)
                sc_dict[f'{label}(euc)'] = euc_dist_to_songs(prof, song_imp_z[cand_arr])
                sc_dict[f'{label}(cos)'] = cos_dist_to_songs(prof, song_imp_z[cand_arr])

            out = {'ランダム基準(理論値)': random_expected_metrics(yt)}
            for mname, sc in sc_dict.items():
                out[mname] = base.evaluate_ranking(yt, sc)
            return out

        # テスト参加者での評価
        for _, g in test.groupby('participant_id'):
            by = g.set_index('filename', drop=False)

            # 単曲条件（今聴いた1曲）
            common_pressed = by.loc[by.song_type.eq('common') & by.press]
            if len(common_pressed) > 0:
                acc = {}
                for fname, prow in common_pressed.iterrows():
                    cand = [f for f in by.index if f != fname]
                    cand_pos = [song_to_pos[f] for f in cand]
                    yt = by.loc[cand, 'like_dislike'].to_numpy(float)
                    res = eval_all_models([song_to_pos[fname]], [selected_idx[(prow.participant_id, fname)]], cand_pos, yt)
                    for mname, ev in res.items():
                        acc.setdefault(mname, []).append((ev['ndcg'], ev['top5_rating']))
                for mname, vals in acc.items():
                    arr = np.asarray(vals, dtype=float)
                    rec_rows.append(
                        dict(fold=fold, m=1, cond='単曲(今聴いた1曲)', model=mname, ndcg=float(np.nanmean(arr[:, 0])), top5=float(np.nanmean(arr[:, 1])))
                    )

            # 初期3・5・10曲条件
            for m in SUPPORT_KS:
                support = sequence[:m]
                sup_df = by.loc[support]
                pressed = sup_df[sup_df.press]
                if len(pressed) == 0:
                    continue
                cand = list(by.index[~by.index.isin(support)])
                cand_pos = [song_to_pos[f] for f in cand]
                yt = by.loc[cand, 'like_dislike'].to_numpy(float)
                p_spos = [song_to_pos[r.filename] for _, r in pressed.iterrows()]
                p_widx = [selected_idx[(r.participant_id, r.filename)] for _, r in pressed.iterrows()]
                res = eval_all_models(p_spos, p_widx, cand_pos, yt)
                for mname, ev in res.items():
                    rec_rows.append(
                        dict(fold=fold, m=m, cond=f'初期{m}曲', model=mname, ndcg=ev['ndcg'], top5=ev['top5_rating'])
                    )

        manifest_folds.append(dict(fold=fold, train_users=len(tr), test_users=len(te)))
        print(f'[exp049] fold {fold} completed', flush=True)

    rec_df = pd.DataFrame(rec_rows)
    mae_df = pd.DataFrame(mae_rows)
    metrics = rec_df.groupby(['m', 'cond', 'model'])[['ndcg', 'top5']].mean().reset_index()
    mae_sum = mae_df.groupby('variant').agg(
        n_comp_min=('n_components', 'min'),
        n_comp_max=('n_components', 'max'),
        cum_var_mean=('cum_var', 'mean'),
        test_mae_mean=('test_mae', 'mean'),
    ).reset_index()

    # 統計検定: PCAあり(80%/90%/95%) vs PCAなし(41次元)（cos版・euc版、各条件）
    tests = []
    for m, cond in [(1, '単曲(今聴いた1曲)'), (3, '初期3曲'), (5, '初期5曲'), (10, '初期10曲')]:
        sub = rec_df[rec_df.m == m]
        for dist_tag in ('cos', 'euc'):
            base_m = f'PCAなし(41次元)→8印象({dist_tag})'
            vb = sub[sub.model == base_m].ndcg.to_numpy()
            for tag in (80, 90, 95):
                cand_m = f'音響PCA({tag}%)→8印象({dist_tag})'
                va = sub[sub.model == cand_m].ndcg.to_numpy()
                mask = np.isfinite(va) & np.isfinite(vb)
                diff = va[mask] - vb[mask]
                stat, p = wilcoxon(diff) if np.any(diff != 0) else (0.0, 1.0)
                tests.append(
                    dict(
                        model='対応Wilcoxon',
                        comparison=f'{cond}: {cand_m} − {base_m}',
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
    mae_df.to_csv(OUT / 'impression_mae_folds.csv', index=False)
    mae_sum.to_csv(OUT / 'impression_mae_summary.csv', index=False)
    tests_df.to_csv(OUT / 'statistics.csv', index=False)

    run_dir = ROOT / 'outputs/exp049' / datetime.now().strftime('%Y%m%dT%H%M%S')
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'manifest.json').write_text(
        json.dumps(
            dict(
                seed=SEED,
                pca_thresholds=list(PCA_THRESHOLDS),
                catalogue_pca80_n_components=int(pca_raw80.n_components_),
                pca_info=pca_info,
                folds=manifest_folds,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )

    print('\n=== Impression Estimation MAE Summary (Test Users) ===')
    print(mae_sum.to_string(index=False))
    print('\n=== exp049 Recommendation Summary (cos & baselines) ===')
    show_models = [
        'ランダム基準(理論値)',
        '生音響(41次元)→曲全体',
        '音響PCA(80%)のみ→曲全体',
        'PCAなし(41次元)→8印象(cos)',
        '音響PCA(80%)→8印象(cos)',
        '音響PCA(90%)→8印象(cos)',
        '音響PCA(95%)→8印象(cos)',
        'PCAなし(41次元)→8印象(euc)',
        '音響PCA(80%)→8印象(euc)',
        '音響PCA(90%)→8印象(euc)',
        '音響PCA(95%)→8印象(euc)',
    ]
    print(metrics[metrics.model.isin(show_models)][['cond', 'model', 'ndcg', 'top5']].to_string(index=False))
    print('\n=== Wilcoxon Tests (PCA vs No-PCA, Holm adjusted) ===')
    print(tests_df[['comparison', 'coefficient', 'p_value', 'p_adjusted', 'n']].to_string(index=False))


if __name__ == '__main__':
    main()
