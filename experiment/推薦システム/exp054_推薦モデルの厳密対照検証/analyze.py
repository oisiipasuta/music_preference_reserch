"""実験ID: exp054 / 実験名: 推薦モデルの厳密対照検証
目的・仮説:
  これまでの結果に残る主要な疑念点を3つの軸で厳密に検証する。
  1. 距離尺度の完全公平比較（完全未知候補15曲・全92名および押下あり参加者）:
     生音響(41次元)もコサイン距離・ユークリッド距離の両方で評価し、
     「音響PCA(80%)→8印象」と同一距離尺度同士で比較する。
     あわせて「押下なし曲（無押下）」を負例（回避印象）として使った場合の効果も確認する。
  2. 4秒未満押下（0〜4秒集中）の扱いとハイブリッド効果（案B）の再検証:
     (A) 固定4秒窓・全押下、(B) 最大4秒窓（4秒未満に押下後の音を混ぜない）・全押下、
     (C) 4秒未満押下を除外（selected_segment_end_sec >= 4.0 のみ）の3条件で、
     案B（区間CF＋個人重みCB）のハイブリッド効果が維持されるかを確認する。
  3. ボタン押下（has_press）と好評価（like_dislike）の関連の定量化:
     押下あり試行 vs 押下なし試行の評点差を参加者単位で検証する。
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


def overlap_sec(s1, e1, s2, e2):
    return max(0.0, min(e1, e2) - max(s1, s2))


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


def load_max4sec_selected(d, song_names, cols):
    """最大4秒窓CSV（冒頭4秒未満は押下後の音を含まない）から各押下試行の窓特徴量を照合する。"""
    wmax = pd.read_csv(ROOT / 'datas/acoustic_features_sliding_max4sec_step0_1sec.csv')
    # filename は拡張子付き(.wav)の場合があるので stem に揃える
    wmax['stem'] = wmax['filename'].astype(str).str.replace(r'\.wav$', '', regex=True)
    wmax = wmax[wmax['stem'].isin(song_names)].copy()
    assert set(wmax['stem'].unique()) == set(song_names)
    # 0.1秒刻みの全窓のうち、有限値のみ保持
    win_by_song = {
        name: g.sort_values('window_end_sec').reset_index(drop=True)
        for name, g in wmax.groupby('stem')
    }
    sel_max4 = {}
    max_err = 0.0
    for _, row in d[d.press].iterrows():
        g = win_by_song[row.filename]
        # 4秒未満押下は押下時刻 selected_audio_time_sec までの最大4秒窓（押下後の音を混ぜない）に照合
        target_end = min(float(row.selected_audio_time_sec), float(row.selected_segment_end_sec))
        j = int(np.abs(g['window_end_sec'].to_numpy() - target_end).argmin())
        r = g.iloc[j]
        err = abs(float(r['window_end_sec']) - target_end)
        max_err = max(max_err, err)
        vec = r[cols].to_numpy(dtype=float)
        if not np.isfinite(vec).all():
            # 稀に極短窓でNaNがあれば最寄りの有限窓へフォールバック
            finite_mask = np.isfinite(g[cols].to_numpy(dtype=float)).all(axis=1)
            g_fin = g[finite_mask]
            jf = int(np.abs(g_fin['window_end_sec'].to_numpy() - float(row.selected_segment_end_sec)).argmin())
            vec = g_fin.iloc[jf][cols].to_numpy(dtype=float)
        sel_max4[(row.participant_id, row.filename)] = vec
    return sel_max4, max_err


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
    non_common = sorted([s for s in song_names if s not in common])
    n_songs, n_win, _ = win_raw_tensor.shape
    X82 = acoustic82.to_numpy(dtype=float)
    X41 = acoustic41.to_numpy(dtype=float)

    # ------------------------------------------------------------------
    # 検証3: ボタン押下（has_press）と好評価（like_dislike）の関連
    # ------------------------------------------------------------------
    press_rating_rows = []
    for uid, ug in d.groupby('participant_id'):
        p_yes = ug[ug.press].like_dislike.to_numpy(float)
        p_no = ug[~ug.press].like_dislike.to_numpy(float)
        if len(p_yes) > 0 and len(p_no) > 0:
            press_rating_rows.append(
                dict(
                    n_yes=len(p_yes), n_no=len(p_no),
                    mean_yes=float(p_yes.mean()), mean_no=float(p_no.mean()),
                    diff=float(p_yes.mean() - p_no.mean()),
                )
            )
    pr_df = pd.DataFrame(press_rating_rows)
    pr_stat, pr_p = wilcoxon(pr_df['diff'].to_numpy())
    n_lt4_all = int((d[d.press].selected_audio_time_sec < 4.0).sum())
    n_lt4_comm = int((d[d.press & d.song_type.eq('common')].selected_audio_time_sec < 4.0).sum())
    print(f'=== Check 3: Press vs No-Press Rating (n={len(pr_df)} users with both) ===')
    print(f'  Press TRUE mean={pr_df.mean_yes.mean():.3f}, Press FALSE mean={pr_df.mean_no.mean():.3f}, '
          f"diff={pr_df['diff'].mean():+.3f} (Wilcoxon p={pr_p:.3e})")
    print(f'  <4sec presses: all={n_lt4_all}/{int(d.press.sum())} ({100*n_lt4_all/d.press.sum():.1f}%), '
          f'common={n_lt4_comm}/{int((d.press & d.song_type.eq("common")).sum())}')

    # ------------------------------------------------------------------
    # 検証1: 距離尺度の完全公平比較（未知参加者×完全未知候補15曲）＋ 無押下負例活用
    # ------------------------------------------------------------------
    raw_scaler = StandardScaler().fit(win_raw_tensor.reshape(-1, 41))
    win_raw_z = raw_scaler.transform(win_raw_tensor.reshape(-1, 41)).reshape(n_songs, n_win, 41)
    song41_z = raw_scaler.transform(X41)

    user_splits = KFold(5, shuffle=True, random_state=SEED)
    song_splits = KFold(5, shuffle=True, random_state=SEED + 1)

    dist_rows = []
    dist_rows_all92 = []

    for u_fold, (tr_u, te_u) in enumerate(user_splits.split(users), 1):
        train = d[d.participant_id.isin(users[tr_u])]
        test = d[d.participant_id.isin(users[te_u])]
        means_all = train.groupby('filename')[base.IMP_COLS].mean().loc[song_names].to_numpy(dtype=float)

        comm_pos = [song_to_pos[s] for s in common]
        imp82_comm = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X82[comm_pos], means_all[comm_pos])
        comm_pred_raw = imp82_comm.predict(X82[comm_pos])
        comm_pred = pd.DataFrame(StandardScaler().fit_transform(comm_pred_raw), index=common, columns=base.IMP_COLS)
        sequence = base.order_songs(comm_pred, common)

        # 完全未知候補曲（非共通45曲）のOOF8印象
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

        # 好み区間→8印象モデル（共通15曲押下試行のみ）
        tr_press_c = train[train.press & train.song_type.eq('common')]
        X_seg_c = np.stack([
            win_raw_tensor[song_to_pos[r.filename], selected_idx[(r.participant_id, r.filename)]]
            for _, r in tr_press_c.iterrows()
        ], axis=0)
        Y_seg_c = tr_press_c[base.IMP_COLS].to_numpy(dtype=float)
        seg_pca80 = make_pipeline(StandardScaler(), PCA(n_components=0.80, svd_solver='full'), Ridge(alpha=100.0)).fit(X_seg_c, Y_seg_c)
        win_pca80_z = unseen_scaler.transform(seg_pca80.predict(win_raw_tensor.reshape(-1, 41))).reshape(n_songs, n_win, 8)

        for _, g in test.groupby('participant_id'):
            by = g.set_index('filename', drop=False)
            cand = list(by.index[by.song_type.isin(['random_train', 'random_test'])])
            cand_pos = np.array([song_to_pos[f] for f in cand], dtype=int)
            yt = by.loc[cand, 'like_dislike'].to_numpy(float)
            rand_ev = random_expected_metrics(yt)

            # 単曲条件
            comm_pressed = by.loc[by.song_type.eq('common') & by.press]
            if len(comm_pressed) > 0:
                acc = {}
                for fname, prow in comm_pressed.iterrows():
                    spos = song_to_pos[fname]
                    widx = selected_idx[(prow.participant_id, fname)]
                    rprof = win_raw_z[spos, widx]
                    iprof = win_pca80_z[spos, widx]
                    scs = {
                        '生音響(41次元,euc)': euc_dist_to_songs(rprof, song41_z[cand_pos]),
                        '生音響(41次元,cos)': cos_dist_to_songs(rprof, song41_z[cand_pos]),
                        '音響PCA→8印象(euc)': euc_dist_to_songs(iprof, song_imp_unseen_z[cand_pos]),
                        '音響PCA→8印象(cos)': cos_dist_to_songs(iprof, song_imp_unseen_z[cand_pos]),
                    }
                    acc.setdefault('ランダム基準', []).append((rand_ev['ndcg'], rand_ev['top5_rating']))
                    for mn, sc in scs.items():
                        ev = base.evaluate_ranking(yt, sc)
                        acc.setdefault(mn, []).append((ev['ndcg'], ev['top5_rating']))
                for mn, vals in acc.items():
                    arr = np.asarray(vals, dtype=float)
                    dist_rows.append(dict(fold=u_fold, m=1, cond='単曲(1曲)', model=mn, ndcg=float(arr[:, 0].mean()), top5=float(arr[:, 1].mean())))

            # 初期3・5・10曲（押下あり参加者比較 ＋ 無押下曲の負例活用 ＋ 全92名フォールバック評価）
            for m in SUPPORT_KS:
                support = sequence[:m]
                sup_df = by.loc[support]
                pressed = sup_df[sup_df.press]
                unpressed = sup_df[~sup_df.press]
                avail = len(pressed) > 0

                if avail:
                    p_spos = [song_to_pos[r.filename] for _, r in pressed.iterrows()]
                    p_widx = [selected_idx[(r.participant_id, r.filename)] for _, r in pressed.iterrows()]
                    rprof = np.mean([win_raw_z[s, w] for s, w in zip(p_spos, p_widx)], axis=0)
                    iprof = np.mean([win_pca80_z[s, w] for s, w in zip(p_spos, p_widx)], axis=0)

                    # 無押下曲（負例）の32秒推定印象を遠ざける（FocusMusicRecommender式: pos_cos - 0.5*neg_cos）
                    pos_cos_dist = cos_dist_to_songs(iprof, song_imp_unseen_z[cand_pos])
                    if len(unpressed) > 0:
                        neg_spos = [song_to_pos[fn] for fn in unpressed.filename]
                        neg_prof = np.mean([song_imp_unseen_z[s] for s in neg_spos], axis=0)
                        neg_cos_dist = cos_dist_to_songs(neg_prof, song_imp_unseen_z[cand_pos])
                        # dist は -cos なので、正例に近く(-cos小)負例から遠い(-cos大) => pos_dist - 0.5 * neg_dist
                        pos_neg_score = pos_cos_dist - 0.5 * neg_cos_dist
                    else:
                        pos_neg_score = pos_cos_dist

                    scs = {
                        '生音響(41次元,euc)': euc_dist_to_songs(rprof, song41_z[cand_pos]),
                        '生音響(41次元,cos)': cos_dist_to_songs(rprof, song41_z[cand_pos]),
                        '音響PCA→8印象(euc)': euc_dist_to_songs(iprof, song_imp_unseen_z[cand_pos]),
                        '音響PCA→8印象(cos)': pos_cos_dist,
                        '音響PCA→8印象(cos＋無押下負例)': pos_neg_score,
                    }
                    dist_rows.append(dict(fold=u_fold, m=m, cond=f'初期{m}曲', model='ランダム基準', ndcg=rand_ev['ndcg'], top5=rand_ev['top5_rating']))
                    dist_rows_all92.append(dict(fold=u_fold, m=m, cond=f'初期{m}曲(全92名)', model='ランダム基準', ndcg=rand_ev['ndcg'], top5=rand_ev['top5_rating']))
                    for mn, sc in scs.items():
                        ev = base.evaluate_ranking(yt, sc)
                        dist_rows.append(dict(fold=u_fold, m=m, cond=f'初期{m}曲', model=mn, ndcg=ev['ndcg'], top5=ev['top5_rating']))
                        dist_rows_all92.append(dict(fold=u_fold, m=m, cond=f'初期{m}曲(全92名)', model=mn, ndcg=ev['ndcg'], top5=ev['top5_rating']))
                else:
                    # 押下なし参加者（全92名評価）：無押下負例のみ使える場合は負例から遠い曲を推薦、それ以外はランダム期待値
                    dist_rows_all92.append(dict(fold=u_fold, m=m, cond=f'初期{m}曲(全92名)', model='ランダム基準', ndcg=rand_ev['ndcg'], top5=rand_ev['top5_rating']))
                    for mn in ['生音響(41次元,euc)', '生音響(41次元,cos)', '音響PCA→8印象(euc)', '音響PCA→8印象(cos)']:
                        dist_rows_all92.append(dict(fold=u_fold, m=m, cond=f'初期{m}曲(全92名)', model=mn, ndcg=rand_ev['ndcg'], top5=rand_ev['top5_rating']))
                    neg_spos = [song_to_pos[fn] for fn in unpressed.filename]
                    neg_prof = np.mean([song_imp_unseen_z[s] for s in neg_spos], axis=0)
                    neg_only_sc = -cos_dist_to_songs(neg_prof, song_imp_unseen_z[cand_pos])
                    ev_neg = base.evaluate_ranking(yt, neg_only_sc)
                    dist_rows_all92.append(dict(fold=u_fold, m=m, cond=f'初期{m}曲(全92名)', model='音響PCA→8印象(cos＋無押下負例)', ndcg=ev_neg['ndcg'], top5=ev_neg['top5_rating']))

    # ------------------------------------------------------------------
    # 検証2: 4秒未満押下の扱い（固定4秒 / 最大4秒 / 4秒未満除外）と案Bハイブリッド効果の再検証
    # ------------------------------------------------------------------
    sel_max4, max4_err = load_max4sec_selected(d, song_names, cols)
    group_idx = base.get_feature_group_indices(cols)
    win_grp_norm = {
        g: base.normalize_rows(win_raw_z[:, :, idxs])
        for g, idxs in group_idx.items()
    }
    # 最大4秒窓の選択ベクトルも同一 raw_scaler + グループ正規化で変換
    sel_max4_grp = {}
    for key, vec in sel_max4.items():
        vz = raw_scaler.transform(vec[None, :])[0]
        sel_max4_grp[key] = {
            g: vz[idxs] / (np.linalg.norm(vz[idxs]) + 1e-12)
            for g, idxs in group_idx.items()
        }

    hyb_rows = []
    hyb_conditions = [
        ('A_固定4秒(全押下)', False, False),
        ('B_最大4秒窓(全押下)', True, False),
        ('C_4秒未満除外(>=4秒)', False, True),
    ]

    for cond_name, use_max4, excl_lt4 in hyb_conditions:
        for fold, (tr_u, te_u) in enumerate(user_splits.split(users), 1):
            train = d[d.participant_id.isin(users[tr_u])].copy()
            test = d[d.participant_id.isin(users[te_u])].copy()
            if excl_lt4:
                train['press_eff'] = train.press & (train.selected_audio_time_sec >= 4.0)
                test['press_eff'] = test.press & (test.selected_audio_time_sec >= 4.0)
            else:
                train['press_eff'] = train.press
                test['press_eff'] = test.press

            means = train.groupby('filename')[base.IMP_COLS].mean().loc[song_names].to_numpy(dtype=float)
            imp82 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X82, means)
            pred82 = pd.DataFrame(imp82.predict(X82), index=song_names, columns=base.IMP_COLS)
            x = pd.DataFrame(StandardScaler().fit_transform(pred82), index=song_names, columns=base.IMP_COLS)
            sequence = base.order_songs(x, common)

            # 学習ユーザのCF構造
            tr_users_list = sorted(train.participant_id.unique())
            n_tr = len(tr_users_list)
            tr_centered_mat = np.full((n_tr, n_songs), np.nan, dtype=float)
            tr_press_seg = {}
            for u_i, uid in enumerate(tr_users_list):
                ug = train[train.participant_id == uid]
                umean = float(ug.like_dislike.mean())
                for _, row in ug.iterrows():
                    spos = song_to_pos[row.filename]
                    tr_centered_mat[u_i, spos] = float(row.like_dislike) - umean
                    if row.press_eff:
                        if use_max4:
                            te_t = float(row.selected_audio_time_sec)
                            tr_press_seg[(u_i, spos)] = (max(0.0, te_t - 4.0), te_t)
                        else:
                            tr_press_seg[(u_i, spos)] = (
                                float(row.selected_segment_start_sec),
                                float(row.selected_segment_end_sec),
                            )
            pop_centered_song = np.nanmean(tr_centered_mat, axis=0)

            for _, g in test.groupby('participant_id'):
                by = g.set_index('filename', drop=False)
                for m in SUPPORT_KS:
                    support = sequence[:m]
                    sup_df = by.loc[support]
                    pressed = sup_df[sup_df.press_eff]
                    if len(pressed) == 0:
                        continue
                    cand = list(by.index[~by.index.isin(support)])
                    cand_pos = np.array([song_to_pos[n] for n in cand], dtype=int)
                    ys = by.loc[support, 'like_dislike'].to_numpy(float)
                    yt = by.loc[cand, 'like_dislike'].to_numpy(float)
                    u_sup_mean = float(np.mean(ys))

                    # 個人重み付き区間CB
                    w_elem = base.compute_user_element_weights(pressed, smooth=1.0)
                    grp_sims = {}
                    for gname in base.GROUP_NAMES:
                        if use_max4:
                            p_vecs = np.stack([sel_max4_grp[(r.participant_id, r.filename)][gname] for _, r in pressed.iterrows()], axis=0)
                        else:
                            p_vecs = np.stack([
                                win_grp_norm[gname][song_to_pos[r.filename], selected_idx[(r.participant_id, r.filename)]]
                                for _, r in pressed.iterrows()
                            ], axis=0)
                        grp_sims[gname] = np.tensordot(win_grp_norm[gname][cand_pos], p_vecs, axes=([2], [1]))
                    pers_sim = (
                        w_elem[0] * grp_sims['rhythm']
                        + w_elem[1] * grp_sims['harmony_melody']
                        + w_elem[2] * grp_sims['timbre']
                    )
                    cb_pers = -pers_sim.max(axis=2).max(axis=1)

                    # 区間ベースCF（重複秒数 / 4.0）
                    sim_seg_u = np.zeros(n_tr, dtype=float)
                    for _, prow in pressed.iterrows():
                        spos = song_to_pos[prow.filename]
                        if use_max4:
                            ue = float(prow.selected_audio_time_sec)
                            us = max(0.0, ue - 4.0)
                        else:
                            us = float(prow.selected_segment_start_sec)
                            ue = float(prow.selected_segment_end_sec)
                        for u_i in range(n_tr):
                            seg_v = tr_press_seg.get((u_i, spos))
                            if seg_v is not None:
                                sim_seg_u[u_i] += overlap_sec(us, ue, seg_v[0], seg_v[1]) / 4.0
                    sim_seg_u /= max(1, len(pressed))

                    seg_cf = np.empty(len(cand_pos), dtype=float)
                    for ci, spos in enumerate(cand_pos):
                        rm = np.isfinite(tr_centered_mat[:, spos]) & (sim_seg_u > 0)
                        if rm.any():
                            ws = sim_seg_u[rm]
                            vals = tr_centered_mat[rm, spos]
                            seg_cf[ci] = u_sup_mean + (float(np.dot(ws, vals)) + 0.5 * pop_centered_song[spos]) / (float(ws.sum()) + 0.5)
                        else:
                            seg_cf[ci] = u_sup_mean + pop_centered_song[spos]

                    hyb = 0.5 * base.zscore(seg_cf) + 0.5 * base.zscore(cb_pers)

                    for mname, sc in [('個人重み付き区間CB', cb_pers), ('区間ベースCF', seg_cf), ('案B: ハイブリッド', hyb)]:
                        ev = base.evaluate_ranking(yt, sc)
                        hyb_rows.append(dict(condition=cond_name, fold=fold, m=m, model=mname, ndcg=ev['ndcg'], top5=ev['top5_rating']))

    # 集計＆統計検定
    dist_df = pd.DataFrame(dist_rows)
    dist_all92_df = pd.DataFrame(dist_rows_all92)
    hyb_df = pd.DataFrame(hyb_rows)

    dist_sum = dist_df.groupby(['m', 'cond', 'model'])[['ndcg', 'top5']].mean().reset_index()
    dist_all92_sum = dist_all92_df.groupby(['m', 'cond', 'model'])[['ndcg', 'top5']].mean().reset_index()
    hyb_sum = hyb_df.groupby(['condition', 'm', 'model'])[['ndcg', 'top5']].mean().reset_index()
    hyb_n = hyb_df[hyb_df.model == '案B: ハイブリッド'].groupby(['condition', 'm']).size().reset_index(name='n_users')
    hyb_sum = hyb_sum.merge(hyb_n, on=['condition', 'm'], how='left')

    tests = []
    # (1) 距離尺度公平比較: 音響PCA→8印象(cos) vs 生音響(41次元,cos) および euc同士、さらに無押下負例 vs cosのみ
    for m, cond in [(1, '単曲(1曲)'), (3, '初期3曲'), (5, '初期5曲'), (10, '初期10曲')]:
        sub = dist_df[dist_df.m == m]
        pairs = [
            ('音響PCA→8印象(cos)', '生音響(41次元,cos)'),
            ('音響PCA→8印象(euc)', '生音響(41次元,euc)'),
        ]
        if m >= 3:
            pairs.append(('音響PCA→8印象(cos＋無押下負例)', '音響PCA→8印象(cos)'))
        for ma, mb in pairs:
            va = sub[sub.model == ma].ndcg.to_numpy()
            vb = sub[sub.model == mb].ndcg.to_numpy()
            mask = np.isfinite(va) & np.isfinite(vb)
            diff = va[mask] - vb[mask]
            stat, p = wilcoxon(diff) if np.any(diff != 0) else (0.0, 1.0)
            tests.append(dict(group='距離尺度・無押下負例', model='対応Wilcoxon', comparison=f'{cond}: {ma} − {mb}', coefficient=float(diff.mean()), statistic=float(stat), p_value=float(p), n=int(mask.sum())))

    # (2) 案Bハイブリッド効果（3条件 × 3初期曲数: ハイブリッド vs CB単体）
    for cond_name, _, _ in hyb_conditions:
        for m in SUPPORT_KS:
            sub = hyb_df[(hyb_df.condition == cond_name) & (hyb_df.m == m)]
            va = sub[sub.model == '案B: ハイブリッド'].ndcg.to_numpy()
            vb = sub[sub.model == '個人重み付き区間CB'].ndcg.to_numpy()
            mask = np.isfinite(va) & np.isfinite(vb)
            diff = va[mask] - vb[mask]
            stat, p = wilcoxon(diff) if np.any(diff != 0) else (0.0, 1.0)
            tests.append(dict(group='4秒未満処理と案Bハイブリッド', model='対応Wilcoxon', comparison=f'{cond_name} 初期{m}曲: 案B − CB単体', coefficient=float(diff.mean()), statistic=float(stat), p_value=float(p), n=int(mask.sum())))

    # (3) 押下あり vs 押下なし評点差
    tests.append(dict(group='押下と評点の関連', model='対応Wilcoxon', comparison='押下あり − 押下なし like_dislike平均(低いほど好き)', coefficient=float(pr_df['diff'].mean()), statistic=float(pr_stat), p_value=float(pr_p), n=int(len(pr_df))))

    tests_df = pd.DataFrame(tests)
    tests_df['p_adjusted'] = base.holm_adjust(tests_df['p_value'].to_numpy())
    tests_df['adjustment_method'] = f'Holm法（{len(tests_df)}比較）'

    dist_sum.to_csv(OUT / 'distance_fair_metrics.csv', index=False)
    dist_all92_sum.to_csv(OUT / 'distance_all92_metrics.csv', index=False)
    hyb_sum.to_csv(OUT / 'hybrid_lt4_metrics.csv', index=False)
    tests_df.to_csv(OUT / 'statistics.csv', index=False)

    run_dir = ROOT / 'outputs/exp054' / datetime.now().strftime('%Y%m%dT%H%M%S')
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'manifest.json').write_text(json.dumps(dict(seed=SEED, max4_err=max4_err, n_lt4_all=n_lt4_all, n_lt4_comm=n_lt4_comm), ensure_ascii=False, indent=2))

    print('\n=== Check 1: Fair Distance Metric Comparison (Unseen 15 songs) ===')
    print(dist_sum[['cond', 'model', 'ndcg', 'top5']].to_string(index=False))
    print('\n=== Check 1b: All 92 Users (including no-press fallback) ===')
    print(dist_all92_sum[['cond', 'model', 'ndcg', 'top5']].to_string(index=False))
    print('\n=== Check 2: Hybrid Effect under Fixed4s vs Max4s vs Exclude<4s ===')
    print(hyb_sum[['condition', 'm', 'n_users', 'model', 'ndcg', 'top5']].to_string(index=False))
    print('\n=== Wilcoxon Tests (Holm adjusted) ===')
    print(tests_df[['group', 'comparison', 'coefficient', 'p_value', 'p_adjusted', 'n']].to_string(index=False))


if __name__ == '__main__':
    main()
