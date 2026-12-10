"""実験ID: exp052 / 実験名: 好み区間と曲全体の印象推定精度比較
目的・仮説:
  exp048〜exp051で推薦に用いた印象推定モデルについて、印象推定単体の精度（MAE・RMSE・Spearman相関）を
  8印象項目別および8印象平均で体系的に比較する。
  特に以下の2設定で厳密な交差検証を行う:
    設定A（未知参加者5分割CV・押下あり1,947試行）: 4秒好み区間(PCA 80% / 41次元 / song流用) vs 32秒曲全体(41平均 / 82変数) vs 統合 vs 平均予測
    設定B（未知参加者×完全未知曲・非共通45曲5分割OOF）: 未知曲に対する個人試行レベル＆楽曲平均レベルの印象推定精度
"""
from pathlib import Path
from datetime import datetime
import json
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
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


def safe_spearman(y_true, y_pred):
    if np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return np.nan
    return float(spearmanr(y_true, y_pred).statistic)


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

    X82 = acoustic82.to_numpy(dtype=float)
    X41 = acoustic41.to_numpy(dtype=float)

    # 押下あり全試行（1,947試行）の特徴量を事前抽出
    press_df = d[d.press].copy().reset_index(drop=True)
    X_seg_all = np.stack([
        win_raw_tensor[song_to_pos[r.filename], selected_idx[(r.participant_id, r.filename)]]
        for _, r in press_df.iterrows()
    ], axis=0)
    X_song41_all = np.stack([X41[song_to_pos[f]] for f in press_df.filename], axis=0)
    X_song82_all = np.stack([X82[song_to_pos[f]] for f in press_df.filename], axis=0)
    Y_all = press_df[IMP].to_numpy(dtype=float)

    user_splits = KFold(5, shuffle=True, random_state=SEED)
    song_splits = KFold(5, shuffle=True, random_state=SEED + 1)

    # ------------------------------------------------------------------
    # 設定A: 未知参加者5分割CV（押下あり1,947試行、個人評定8印象を予測）
    # ------------------------------------------------------------------
    model_names_A = [
        '平均予測(基準)',
        '4秒好み区間(song写像流用)',
        '4秒好み区間(PCA80%・5成分)',
        '4秒好み区間(41次元)',
        '32秒曲全体(41PCA)',
        '32秒曲全体(41平均)',
        '32秒曲全体(82変数)',
        '32秒全体(82)＋4秒区間(PCA)',
    ]
    oof_preds_A = {m: np.zeros_like(Y_all) for m in model_names_A}
    pca_comp_log = []

    for fold, (tr_u, te_u) in enumerate(user_splits.split(users), 1):
        tr_set = set(users[tr_u])
        te_set = set(users[te_u])
        tr_mask = press_df.participant_id.isin(tr_set).to_numpy()
        te_mask = press_df.participant_id.isin(te_set).to_numpy()

        # 学習参加者の曲平均8印象（全60曲、song写像流用モデル用）
        tr_full = d[d.participant_id.isin(tr_set)]
        means_song = tr_full.groupby('filename')[IMP].mean().loc[song_names].to_numpy(dtype=float)

        # 1. 平均予測
        oof_preds_A['平均予測(基準)'][te_mask] = Y_all[tr_mask].mean(axis=0)

        # 2. 4秒好み区間(song写像流用): 曲全体41平均→曲平均8印象 を4秒窓に適用
        m_song_map = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X41, means_song)
        oof_preds_A['4秒好み区間(song写像流用)'][te_mask] = m_song_map.predict(X_seg_all[te_mask])

        # 3. 4秒好み区間(PCA 80%・5成分)
        m_seg_pca = make_pipeline(
            StandardScaler(), PCA(n_components=0.80, svd_solver='full'), Ridge(alpha=100.0)
        ).fit(X_seg_all[tr_mask], Y_all[tr_mask])
        oof_preds_A['4秒好み区間(PCA80%・5成分)'][te_mask] = m_seg_pca.predict(X_seg_all[te_mask])
        pca_comp_log.append(dict(setting='A', fold=fold, n_comp=int(m_seg_pca.named_steps['pca'].n_components_)))

        # 4. 4秒好み区間(41次元)
        m_seg_41 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X_seg_all[tr_mask], Y_all[tr_mask])
        oof_preds_A['4秒好み区間(41次元)'][te_mask] = m_seg_41.predict(X_seg_all[te_mask])

        # 5. 32秒曲全体(41PCA)
        m_w41_pca = make_pipeline(
            StandardScaler(), PCA(n_components=0.80, svd_solver='full'), Ridge(alpha=100.0)
        ).fit(X_song41_all[tr_mask], Y_all[tr_mask])
        oof_preds_A['32秒曲全体(41PCA)'][te_mask] = m_w41_pca.predict(X_song41_all[te_mask])

        # 6. 32秒曲全体(41平均)
        m_w41 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X_song41_all[tr_mask], Y_all[tr_mask])
        oof_preds_A['32秒曲全体(41平均)'][te_mask] = m_w41.predict(X_song41_all[te_mask])

        # 7. 32秒曲全体(82変数)
        m_w82 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X_song82_all[tr_mask], Y_all[tr_mask])
        oof_preds_A['32秒曲全体(82変数)'][te_mask] = m_w82.predict(X_song82_all[te_mask])

        # 8. 32秒全体(82)＋4秒区間(PCA 5成分)
        pca_tr = make_pipeline(StandardScaler(), PCA(n_components=0.80, svd_solver='full')).fit(X_seg_all[tr_mask])
        X_comb_tr = np.c_[X_song82_all[tr_mask], pca_tr.transform(X_seg_all[tr_mask])]
        X_comb_te = np.c_[X_song82_all[te_mask], pca_tr.transform(X_seg_all[te_mask])]
        m_comb = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X_comb_tr, Y_all[tr_mask])
        oof_preds_A['32秒全体(82)＋4秒区間(PCA)'][te_mask] = m_comb.predict(X_comb_te)

    # 設定Aの項目別・全体指標を集計
    rows_A = []
    for mname in model_names_A:
        P = oof_preds_A[mname]
        for j, col in enumerate(IMP):
            yt, yp = Y_all[:, j], P[:, j]
            rows_A.append(
                dict(
                    setting='A_未知参加者(全60曲)',
                    model=mname,
                    item=col,
                    item_jp=IMP_JP[col],
                    mae=float(np.mean(np.abs(yt - yp))),
                    rmse=float(np.sqrt(np.mean((yt - yp) ** 2))),
                    spearman=safe_spearman(yt, yp),
                )
            )
    df_A = pd.DataFrame(rows_A)
    sum_A = df_A.groupby(['setting', 'model'])[['mae', 'rmse', 'spearman']].mean().reset_index()

    # 参加者単位の8印象平均MAEで対応 Wilcoxon 検定（設定A）
    user_mae_A = {}
    for mname in model_names_A:
        abs_err = np.mean(np.abs(Y_all - oof_preds_A[mname]), axis=1)  # 試行ごと8印象平均MAE
        tmp = pd.DataFrame(dict(uid=press_df.participant_id, err=abs_err)).groupby('uid').err.mean()
        user_mae_A[mname] = tmp.sort_index().to_numpy()

    # ------------------------------------------------------------------
    # 設定B: 未知参加者 × 完全未知曲（非共通45曲・楽曲単位5分割OOF）
    #   (B1) 楽曲平均8印象の予測精度（45曲）
    #   (B2) 未知曲の個人押下試行の8印象予測精度
    # ------------------------------------------------------------------
    non_common_arr = np.array(non_common)
    nc_press_mask = press_df.filename.isin(non_common).to_numpy()
    nc_press_df = press_df[nc_press_mask].copy().reset_index(drop=True)
    X_seg_nc = X_seg_all[nc_press_mask]
    X_song82_nc = X_song82_all[nc_press_mask]
    Y_nc = Y_all[nc_press_mask]

    model_names_B_trial = [
        '平均予測(基準)',
        '4秒好み区間(PCA80%・5成分)',
        '4秒好み区間(41次元)',
        '32秒曲全体(82変数)',
    ]
    oof_preds_B_trial = {m: np.zeros_like(Y_nc) for m in model_names_B_trial}

    # 楽曲平均レベル（全92名の曲別平均8印象を、楽曲5分割OOFで予測：exp025と同じ枠組みで41PCA/41平均/82変数を比較）
    song_means_92 = d.groupby('filename')[IMP].mean().loc[song_names].to_numpy(dtype=float)
    model_names_B_song = ['平均予測(基準)', '32秒曲全体(41PCA)', '32秒曲全体(41平均)', '32秒曲全体(82変数)']
    oof_preds_B_song = {m: np.zeros((len(non_common), len(IMP)), dtype=float) for m in model_names_B_song}

    for s_tr_idx, s_te_idx in song_splits.split(non_common_arr):
        tr_songs = common + list(non_common_arr[s_tr_idx])
        te_songs = list(non_common_arr[s_te_idx])
        tr_pos = [song_to_pos[s] for s in tr_songs]
        te_pos = [song_to_pos[s] for s in te_songs]

        oof_preds_B_song['平均予測(基準)'][s_te_idx] = song_means_92[tr_pos].mean(axis=0)
        m1 = make_pipeline(StandardScaler(), PCA(n_components=0.80, svd_solver='full'), Ridge(alpha=100.0)).fit(X41[tr_pos], song_means_92[tr_pos])
        oof_preds_B_song['32秒曲全体(41PCA)'][s_te_idx] = m1.predict(X41[te_pos])
        m2 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X41[tr_pos], song_means_92[tr_pos])
        oof_preds_B_song['32秒曲全体(41平均)'][s_te_idx] = m2.predict(X41[te_pos])
        m3 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X82[tr_pos], song_means_92[tr_pos])
        oof_preds_B_song['32秒曲全体(82変数)'][s_te_idx] = m3.predict(X82[te_pos])

    # 未知参加者 × 未知曲（個人押下試行レベル）
    for u_fold, (tr_u, te_u) in enumerate(user_splits.split(users), 1):
        tr_set = set(users[tr_u])
        te_set = set(users[te_u])
        for s_tr_idx, s_te_idx in song_splits.split(non_common_arr):
            tr_songs = set(common + list(non_common_arr[s_tr_idx]))
            te_songs = set(non_common_arr[s_te_idx])

            tr_m = press_df.participant_id.isin(tr_set).to_numpy() & press_df.filename.isin(tr_songs).to_numpy()
            te_m = nc_press_df.participant_id.isin(te_set).to_numpy() & nc_press_df.filename.isin(te_songs).to_numpy()
            if not te_m.any():
                continue

            oof_preds_B_trial['平均予測(基準)'][te_m] = Y_all[tr_m].mean(axis=0)
            ms_pca = make_pipeline(
                StandardScaler(), PCA(n_components=0.80, svd_solver='full'), Ridge(alpha=100.0)
            ).fit(X_seg_all[tr_m], Y_all[tr_m])
            oof_preds_B_trial['4秒好み区間(PCA80%・5成分)'][te_m] = ms_pca.predict(X_seg_nc[te_m])

            ms_41 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X_seg_all[tr_m], Y_all[tr_m])
            oof_preds_B_trial['4秒好み区間(41次元)'][te_m] = ms_41.predict(X_seg_nc[te_m])

            mw_82 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X_song82_all[tr_m], Y_all[tr_m])
            oof_preds_B_trial['32秒曲全体(82変数)'][te_m] = mw_82.predict(X_song82_nc[te_m])

    # 設定B集計
    rows_B_song = []
    nc_true_song = song_means_92[[song_to_pos[s] for s in non_common]]
    for mname in model_names_B_song:
        P = oof_preds_B_song[mname]
        for j, col in enumerate(IMP):
            rows_B_song.append(
                dict(
                    setting='B1_未知曲(曲平均45曲)',
                    model=mname,
                    item=col,
                    item_jp=IMP_JP[col],
                    mae=float(np.mean(np.abs(nc_true_song[:, j] - P[:, j]))),
                    rmse=float(np.sqrt(np.mean((nc_true_song[:, j] - P[:, j]) ** 2))),
                    spearman=safe_spearman(nc_true_song[:, j], P[:, j]),
                )
            )
    df_B_song = pd.DataFrame(rows_B_song)
    sum_B_song = df_B_song.groupby(['setting', 'model'])[['mae', 'rmse', 'spearman']].mean().reset_index()

    rows_B_trial = []
    for mname in model_names_B_trial:
        P = oof_preds_B_trial[mname]
        for j, col in enumerate(IMP):
            rows_B_trial.append(
                dict(
                    setting='B2_未知参加者×未知曲(個人試行)',
                    model=mname,
                    item=col,
                    item_jp=IMP_JP[col],
                    mae=float(np.mean(np.abs(Y_nc[:, j] - P[:, j]))),
                    rmse=float(np.sqrt(np.mean((Y_nc[:, j] - P[:, j]) ** 2))),
                    spearman=safe_spearman(Y_nc[:, j], P[:, j]),
                )
            )
    df_B_trial = pd.DataFrame(rows_B_trial)
    sum_B_trial = df_B_trial.groupby(['setting', 'model'])[['mae', 'rmse', 'spearman']].mean().reset_index()

    # 未知参加者×未知曲の参加者単位MAE（対応Wilcoxon検定用）
    user_mae_B = {}
    for mname in model_names_B_trial:
        abs_err = np.mean(np.abs(Y_nc - oof_preds_B_trial[mname]), axis=1)
        tmp = pd.DataFrame(dict(uid=nc_press_df.participant_id, err=abs_err)).groupby('uid').err.mean()
        user_mae_B[mname] = tmp.sort_index().to_numpy()

    # 統計検定（MAE差：負の値が改善）
    tests = []
    pairs_A = [
        ('4秒好み区間(PCA80%・5成分)', '平均予測(基準)'),
        ('4秒好み区間(PCA80%・5成分)', '4秒好み区間(song写像流用)'),
        ('4秒好み区間(PCA80%・5成分)', '4秒好み区間(41次元)'),
        ('4秒好み区間(PCA80%・5成分)', '32秒曲全体(82変数)'),
        ('32秒全体(82)＋4秒区間(PCA)', '32秒曲全体(82変数)'),
    ]
    for ma, mb in pairs_A:
        diff = user_mae_A[ma] - user_mae_A[mb]
        stat, p = wilcoxon(diff) if np.any(diff != 0) else (0.0, 1.0)
        tests.append(
            dict(
                setting='A_未知参加者',
                model='対応Wilcoxon(参加者単位MAE)',
                comparison=f'設定A: {ma} − {mb}',
                coefficient=float(diff.mean()),
                statistic=float(stat),
                p_value=float(p),
                n=int(len(diff)),
            )
        )
    pairs_B = [
        ('4秒好み区間(PCA80%・5成分)', '平均予測(基準)'),
        ('4秒好み区間(PCA80%・5成分)', '4秒好み区間(41次元)'),
        ('4秒好み区間(PCA80%・5成分)', '32秒曲全体(82変数)'),
    ]
    for ma, mb in pairs_B:
        diff = user_mae_B[ma] - user_mae_B[mb]
        stat, p = wilcoxon(diff) if np.any(diff != 0) else (0.0, 1.0)
        tests.append(
            dict(
                setting='B2_未知参加者×未知曲',
                model='対応Wilcoxon(参加者単位MAE)',
                comparison=f'設定B2: {ma} − {mb}',
                coefficient=float(diff.mean()),
                statistic=float(stat),
                p_value=float(p),
                n=int(len(diff)),
            )
        )
    tests_df = pd.DataFrame(tests)
    tests_df['p_adjusted'] = base.holm_adjust(tests_df['p_value'].to_numpy())
    tests_df['adjustment_method'] = f'Holm法（{len(tests_df)}比較）'

    # CSV 保存
    all_items = pd.concat([df_A, df_B_song, df_B_trial], ignore_index=True)
    all_sum = pd.concat([sum_A, sum_B_song, sum_B_trial], ignore_index=True)
    all_items.to_csv(OUT / 'item_metrics.csv', index=False)
    all_sum.to_csv(OUT / 'summary_metrics.csv', index=False)
    tests_df.to_csv(OUT / 'statistics.csv', index=False)

    run_dir = ROOT / 'outputs/exp052' / datetime.now().strftime('%Y%m%dT%H%M%S')
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'manifest.json').write_text(
        json.dumps(
            dict(
                seed=SEED,
                n_press_all=len(press_df),
                n_press_non_common=len(nc_press_df),
                pca_components=pca_comp_log,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )

    print('\n=== Summary Metrics (8-impression average) ===')
    print(all_sum.to_string(index=False))
    print('\n=== Setting B2 (未知参加者×未知曲・個人試行) Item-wise Spearman & MAE ===')
    piv = df_B_trial.pivot(index='item', columns='model', values='spearman')[['4秒好み区間(PCA80%・5成分)', '4秒好み区間(41次元)', '32秒曲全体(82変数)']]
    print(piv.round(3).to_string())
    print('\n=== Wilcoxon Tests (MAE diff: negative = better, Holm adjusted) ===')
    print(tests_df[['comparison', 'coefficient', 'p_value', 'p_adjusted', 'n']].to_string(index=False))


if __name__ == '__main__':
    main()
