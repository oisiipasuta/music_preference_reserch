"""実験ID: exp048 / 実験名: 好み区間の印象推定による評点なし推薦
目的・仮説:
  選択理由も1〜7の評点も一切使わず、「聴取中にボタンを押した好み区間（4秒）」の
  音響特徴量だけから楽曲印象（8印象 / 印象主成分3軸）を推定し、
  今聴いている好みの印象に近い候補曲を推薦できるかを検証する。
  特に「今聴いた1曲だけ（単曲条件）」と「初期3・5・10曲」で、
  印象推定を介さない生音響マッチング・ランダム基準・曲平均と比較する。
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
    """候補曲を一様ランダムに並べたときの NDCG@5・上位5曲平均評点の理論期待値。"""
    rel = 7.0 - y
    k = min(5, len(y))
    discount = 1.0 / np.log2(np.arange(2, k + 2))
    ideal = float(np.sort(rel)[::-1][:k] @ discount)
    mean_rel = float(np.mean(rel))
    exp_ndcg = float(mean_rel * np.sum(discount) / ideal) if ideal > 0 else np.nan
    return dict(ndcg=exp_ndcg, top5_rating=float(np.mean(y)))


def score_zero_rating_models(
    press_song_pos,
    press_win_idx,
    cand_pos,
    win_raw_z,
    song41_z,
    win_imp_seg_z,
    song_imp_z,
    win_imp_song_z,
    win_pca_z,
    song_pca_z,
    pop_cand,
):
    """評点・選択理由ゼロ、押下窓インデックスのみから各手法の候補曲スコア（低いほど高順位）を算出。"""
    n_p = len(press_song_pos)
    cand_arr = np.asarray(cand_pos, dtype=int)

    # 1. 生音響(41次元) → 曲全体（平均プロフィールとの二乗距離）
    raw_prof = np.mean([win_raw_z[s, w] for s, w in zip(press_song_pos, press_win_idx)], axis=0)
    raw_to_song = np.mean((song41_z[cand_arr] - raw_prof[None, :]) ** 2, axis=1)

    # 2. 生音響(41次元) → 候補4秒窓（最小二乗距離）
    raw_to_win = np.min(np.mean((win_raw_z[cand_arr] - raw_prof[None, None, :]) ** 2, axis=2), axis=1)

    # 3. 好み区間→8印象(seg直接学習) → 曲全体印象（ユークリッド二乗距離）
    imp_prof_seg = np.mean([win_imp_seg_z[s, w] for s, w in zip(press_song_pos, press_win_idx)], axis=0)
    imp_seg_to_song_euc = np.mean((song_imp_z[cand_arr] - imp_prof_seg[None, :]) ** 2, axis=1)

    # 4. 好み区間→8印象(seg直接学習) → 曲全体印象（コサイン距離 = -cos）
    p_norm = imp_prof_seg / (np.linalg.norm(imp_prof_seg) + 1e-12)
    c_norm = base.normalize_rows(song_imp_z[cand_arr])
    imp_seg_to_song_cos = -(c_norm @ p_norm)

    # 5. 好み区間→8印象(song41写像) → 曲全体印象（ユークリッド二乗距離）
    imp_prof_song = np.mean([win_imp_song_z[s, w] for s, w in zip(press_song_pos, press_win_idx)], axis=0)
    imp_song_to_song_euc = np.mean((song_imp_z[cand_arr] - imp_prof_song[None, :]) ** 2, axis=1)

    # 6. 好み区間→8印象(song41写像) → 候補4秒窓印象（最小二乗距離）
    imp_to_win = np.min(np.mean((win_imp_song_z[cand_arr] - imp_prof_song[None, None, :]) ** 2, axis=2), axis=1)

    # 7. 好み区間→印象主成分(3軸) → 曲全体（ユークリッド二乗距離）
    pca_prof = np.mean([win_pca_z[s, w] for s, w in zip(press_song_pos, press_win_idx)], axis=0)
    pca_to_song = np.mean((song_pca_z[cand_arr] - pca_prof[None, :]) ** 2, axis=1)

    return {
        '曲平均(他者評点・参考)': pop_cand,
        '生音響(41次元)→曲全体': raw_to_song,
        '生音響(41次元)→候補4秒窓': raw_to_win,
        '区間→8印象(seg学習)→曲全体': imp_seg_to_song_euc,
        '区間→8印象(seg学習)→曲全体(cos)': imp_seg_to_song_cos,
        '区間→8印象(song写像)→曲全体': imp_song_to_song_euc,
        '区間→8印象(song写像)→候補4秒窓': imp_to_win,
        '区間→印象主成分(3軸)→曲全体': pca_to_song,
    }


def main():
    bundle = base.load_experiment60_bundle(ROOT)
    d = bundle['trials']
    cols = bundle['cols']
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

    # カタログ全体の音響標準化（評価回答不使用）
    raw_scaler = StandardScaler().fit(win_raw_tensor.reshape(-1, 41))
    win_raw_z = raw_scaler.transform(win_raw_tensor.reshape(-1, 41)).reshape(n_songs, n_win, 41)
    song41_z = raw_scaler.transform(X41)

    rec_rows = []
    imp_quality = []
    manifest_folds = []

    splits = KFold(5, shuffle=True, random_state=SEED)

    for fold, (tr, te) in enumerate(splits.split(users), 1):
        train = d[d.participant_id.isin(users[tr])]
        test = d[d.participant_id.isin(users[te])]

        # 学習参加者の曲別平均8印象・曲平均評点
        means = train.groupby('filename')[base.IMP_COLS].mean().loc[song_names].to_numpy(dtype=float)
        pop = train.groupby('filename').like_dislike.mean()

        # 1. 曲全体の推定8印象（82変数Ridge、exp025/029同一）
        imp82 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X82, means)
        song_imp_pred = imp82.predict(X82)  # (60, 8)
        song_imp_scaler = StandardScaler().fit(song_imp_pred)
        song_imp_z = song_imp_scaler.transform(song_imp_pred)  # (60, 8)

        x_df = pd.DataFrame(song_imp_z, index=song_names, columns=base.IMP_COLS)
        sequence = base.order_songs(x_df, common)

        # 2a. 好み区間41特徴量 → 8印象の直接学習モデル（学習参加者の押下あり試行のみ）
        tr_press = train[train.press]
        X_seg_tr = np.stack([
            win_raw_tensor[song_to_pos[r.filename], selected_idx[(r.participant_id, r.filename)]]
            for _, r in tr_press.iterrows()
        ], axis=0)
        Y_seg_tr = tr_press[base.IMP_COLS].to_numpy(dtype=float)
        imp_seg_model = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X_seg_tr, Y_seg_tr)

        # テスト参加者の押下あり試行に対する印象推定MAE（診断用）
        te_press = test[test.press]
        X_seg_te = np.stack([
            win_raw_tensor[song_to_pos[r.filename], selected_idx[(r.participant_id, r.filename)]]
            for _, r in te_press.iterrows()
        ], axis=0)
        Y_seg_te = te_press[base.IMP_COLS].to_numpy(dtype=float)
        pred_seg_te = imp_seg_model.predict(X_seg_te)

        # 2b. 曲全体41特徴量 → 8印象写像モデル（exp045同一）
        imp_song41_model = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X41, means)
        pred_song41_te = imp_song41_model.predict(X_seg_te)

        imp_quality.append(
            dict(
                fold=fold,
                seg_model_te_mae=float(np.mean(np.abs(pred_seg_te - Y_seg_te))),
                song41_model_te_mae=float(np.mean(np.abs(pred_song41_te - Y_seg_te))),
            )
        )

        # 全カタログ窓（60×281）を8印象空間へ写像（曲全体印象の標準化尺度に揃える）
        win_imp_seg_z = song_imp_scaler.transform(
            imp_seg_model.predict(win_raw_tensor.reshape(-1, 41))
        ).reshape(n_songs, n_win, len(base.IMP_COLS))

        win_imp_song_z = song_imp_scaler.transform(
            imp_song41_model.predict(win_raw_tensor.reshape(-1, 41))
        ).reshape(n_songs, n_win, len(base.IMP_COLS))

        # 3. 印象主成分（3軸）空間（学習参加者の曲平均8印象でPCA）
        pca3 = PCA(n_components=3, random_state=SEED).fit(song_imp_z)
        song_pca_raw = pca3.transform(song_imp_z)  # (60, 3)
        pca_scaler = StandardScaler().fit(song_pca_raw)
        song_pca_z = pca_scaler.transform(song_pca_raw)
        win_pca_z = pca_scaler.transform(
            pca3.transform(win_imp_seg_z.reshape(-1, len(base.IMP_COLS)))
        ).reshape(n_songs, n_win, 3)

        # 4. テスト参加者での評価
        for _, g in test.groupby('participant_id'):
            by = g.set_index('filename', drop=False)

            # (A) 単曲条件（今聴いた1曲のみ）：共通15曲で押下した各1曲から残り29曲を推薦し、参加者内で平均
            common_pressed = by.loc[by.song_type.eq('common') & by.press]
            if len(common_pressed) > 0:
                per_song_acc = {}
                for fname, prow in common_pressed.iterrows():
                    cand = [f for f in by.index if f != fname]
                    cand_pos = [song_to_pos[f] for f in cand]
                    yt = by.loc[cand, 'like_dislike'].to_numpy(float)
                    pop_c = pop.loc[cand].to_numpy(float)

                    spos = song_to_pos[fname]
                    widx = selected_idx[(prow.participant_id, fname)]

                    scores = score_zero_rating_models(
                        [spos], [widx], cand_pos,
                        win_raw_z, song41_z, win_imp_seg_z, song_imp_z,
                        win_imp_song_z, win_pca_z, song_pca_z, pop_c,
                    )
                    rand_ev = random_expected_metrics(yt)
                    per_song_acc.setdefault('ランダム基準(理論値)', []).append((rand_ev['ndcg'], rand_ev['top5_rating']))
                    for mname, sc in scores.items():
                        ev = base.evaluate_ranking(yt, sc)
                        per_song_acc.setdefault(mname, []).append((ev['ndcg'], ev['top5_rating']))

                for mname, vals in per_song_acc.items():
                    arr = np.asarray(vals, dtype=float)
                    rec_rows.append(
                        dict(
                            fold=fold, cond='単曲(今聴いた1曲)', m=1, model=mname,
                            ndcg=float(np.nanmean(arr[:, 0])),
                            top5=float(np.nanmean(arr[:, 1])),
                        )
                    )

            # (B) 初期3・5・10曲条件（exp029〜047と同一のsupport/cand、ただし評点は一切使わず押下窓のみ使用）
            for m in SUPPORT_KS:
                support = sequence[:m]
                sup_df = by.loc[support]
                pressed = sup_df[sup_df.press]
                if len(pressed) == 0:
                    continue
                cand = list(by.index[~by.index.isin(support)])
                cand_pos = [song_to_pos[f] for f in cand]
                yt = by.loc[cand, 'like_dislike'].to_numpy(float)
                pop_c = pop.loc[cand].to_numpy(float)

                p_spos = [song_to_pos[r.filename] for _, r in pressed.iterrows()]
                p_widx = [selected_idx[(r.participant_id, r.filename)] for _, r in pressed.iterrows()]

                scores = score_zero_rating_models(
                    p_spos, p_widx, cand_pos,
                    win_raw_z, song41_z, win_imp_seg_z, song_imp_z,
                    win_imp_song_z, win_pca_z, song_pca_z, pop_c,
                )
                rand_ev = random_expected_metrics(yt)
                rec_rows.append(
                    dict(fold=fold, cond=f'初期{m}曲', m=m, model='ランダム基準(理論値)', ndcg=rand_ev['ndcg'], top5=rand_ev['top5_rating'])
                )
                for mname, sc in scores.items():
                    ev = base.evaluate_ranking(yt, sc)
                    rec_rows.append(
                        dict(fold=fold, cond=f'初期{m}曲', m=m, model=mname, ndcg=ev['ndcg'], top5=ev['top5_rating'])
                    )

        manifest_folds.append(dict(fold=fold, train_users=len(tr), test_users=len(te), pca3_var=float(pca3.explained_variance_ratio_.sum())))
        print(f'[exp048] fold {fold} completed', flush=True)

    rec_df = pd.DataFrame(rec_rows)
    metrics = rec_df.groupby(['m', 'cond', 'model'])[['ndcg', 'top5']].mean().reset_index()
    counts = rec_df[rec_df.model == 'ランダム基準(理論値)'].groupby(['m', 'cond']).size().reset_index(name='n_users')
    metrics = metrics.merge(counts, on=['m', 'cond'], how='left')
    fold_scores = rec_df.groupby(['fold', 'm', 'cond', 'model'])[['ndcg', 'top5']].mean().reset_index()

    # 統計検定（参加者内対応 Wilcoxon 検定 + Holm 補正）
    test_pairs = [
        ('区間→8印象(seg学習)→曲全体', 'ランダム基準(理論値)', '印象推定(seg) vs ランダム'),
        ('区間→8印象(song写像)→曲全体', 'ランダム基準(理論値)', '印象推定(song) vs ランダム'),
        ('区間→8印象(seg学習)→曲全体', '生音響(41次元)→曲全体', '印象推定(seg) vs 生音響(曲全体)'),
        ('区間→8印象(song写像)→曲全体', '生音響(41次元)→曲全体', '印象推定(song) vs 生音響(曲全体)'),
        ('区間→8印象(song写像)→候補4秒窓', '生音響(41次元)→候補4秒窓', '印象推定(4秒窓) vs 生音響(4秒窓)'),
        ('区間→印象主成分(3軸)→曲全体', 'ランダム基準(理論値)', '印象主成分3軸 vs ランダム'),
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
    fold_scores.to_csv(OUT / 'fold_scores.csv', index=False)
    tests_df.to_csv(OUT / 'statistics.csv', index=False)
    pd.DataFrame(imp_quality).to_csv(OUT / 'impression_estimation_mae.csv', index=False)

    run_dir = ROOT / 'outputs/exp048' / datetime.now().strftime('%Y%m%dT%H%M%S')
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'manifest.json').write_text(
        json.dumps(
            dict(
                seed=SEED,
                max_match_error=bundle['max_match_error'],
                impression_mae=imp_quality,
                folds=manifest_folds,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )

    print('\n=== Impression Estimation Test MAE (from 4-sec preferred segment) ===')
    print(pd.DataFrame(imp_quality).to_string(index=False))
    print('\n=== exp048 Zero-Rating Recommendation Summary ===')
    print(metrics[['cond', 'n_users', 'model', 'ndcg', 'top5']].to_string(index=False))
    print('\n=== Wilcoxon Tests (Holm adjusted) ===')
    print(tests_df[['comparison', 'coefficient', 'p_value', 'p_adjusted', 'n']].to_string(index=False))


if __name__ == '__main__':
    main()
