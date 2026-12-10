"""実験ID: exp047 / 実験名: 個人重み付き区間ハイブリッド推薦
目的・仮説:
  案B（個人重み付き区間CB ＋ 区間ベースCF / 設計条件ベースCF のハイブリッド推薦）を
  92名・60曲・参加者単位5分割CVで検証し、楽曲全体平均CB・案A（等重み区間CB）・CF単体・
  既存ベースライン（exp029階層回帰）との性能を比較する。
  あわせて、Max-Poolingが選んだ時刻 t* の試聴区間一致度（説明可能性）も評価する。
"""
from pathlib import Path
from datetime import datetime
import json
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))

import segment_recommender_base as base  # noqa: E402

SEED = 20261127
SUPPORT_KS = (3, 5, 10)
COND_COLS = ('cond_harmony', 'cond_melody', 'cond_rhythm')


def overlap_sec(s1, e1, s2, e2):
    return max(0.0, min(e1, e2) - max(s1, s2))


def main():
    bundle = base.load_experiment60_bundle(ROOT)
    d = bundle['trials']
    cols = bundle['cols']
    song_names = bundle['song_names']
    cond_df = bundle['cond_df']
    acoustic41 = bundle['acoustic41']
    acoustic82 = bundle['acoustic82']
    win_raw_tensor = bundle['win_raw_tensor']  # (60, 281, 41)
    starts_tensor = bundle['starts_tensor']
    ends_tensor = bundle['ends_tensor']
    selected_idx = bundle['selected_idx']

    song_to_pos = {name: i for i, name in enumerate(song_names)}
    users = np.array(sorted(d.participant_id.unique()))
    common = sorted(d.loc[d.song_type.eq('common'), 'filename'].unique())
    group_idx = base.get_feature_group_indices(cols)

    # 全36設計条件の語彙リストを構築
    cond_vocab = []
    for cc in COND_COLS:
        for val in sorted(cond_df[cc].unique()):
            cond_vocab.append((cc, val))
    cond_to_id = {pair: i for i, pair in enumerate(cond_vocab)}
    n_cond = len(cond_vocab)
    song_cond_ids = np.array(
        [[cond_to_id[(cc, cond_df.loc[name, cc])] for cc in COND_COLS] for name in song_names],
        dtype=int,
    )  # (60, 3)

    # カタログ全体の標準化（全60曲の音響特徴量のみ使用、評価回答不使用）
    n_songs, n_win, _ = win_raw_tensor.shape
    win_scaler = StandardScaler().fit(win_raw_tensor.reshape(-1, 41))
    win_z = win_scaler.transform(win_raw_tensor.reshape(-1, 41)).reshape(n_songs, n_win, 41)

    song41_scaler = StandardScaler().fit(acoustic41.to_numpy(dtype=float))
    song41_z_norm = base.normalize_rows(song41_scaler.transform(acoustic41.to_numpy(dtype=float)))  # (60, 41)

    # 3要素グループごとに L2 正規化した窓テンソルを事前計算（コサイン類似度を内積で高速計算）
    win_grp_norm = {
        g: base.normalize_rows(win_z[:, :, idxs])
        for g, idxs in group_idx.items()
    }  # each: (60, 281, dim_g)

    X82 = acoustic82.to_numpy(dtype=float)

    rec_rows = []
    expl_rows = []
    weight_rows = []
    manifest_folds = []

    splits = KFold(5, shuffle=True, random_state=SEED)

    for fold, (tr, te) in enumerate(splits.split(users), 1):
        train_users = users[tr]
        test_users = users[te]
        train = d[d.participant_id.isin(train_users)]
        test = d[d.participant_id.isin(test_users)]

        # 1. exp029 ベースライン（印象8軸の階層回帰＋初期曲順序）
        means = train.groupby('filename')[base.IMP_COLS].mean().loc[song_names].to_numpy(dtype=float)
        imp82 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X82, means)
        pred82 = pd.DataFrame(imp82.predict(X82), index=song_names, columns=base.IMP_COLS)
        x = pd.DataFrame(StandardScaler().fit_transform(pred82), index=song_names, columns=base.IMP_COLS)
        z = pd.DataFrame(np.c_[np.ones(len(x)), x], index=song_names, columns=['intercept'] + base.IMP_COLS)
        base_groups = [
            (z.loc[g.filename].to_numpy(), g.like_dislike.to_numpy(float))
            for _, g in train.groupby('participant_id')
        ]
        beta_base, dv_base, noise_base, _ = base.fit_hierarchy(base_groups)
        sequence = base.order_songs(x, common)

        # 2. CF用の学習ユーザ構造を構築
        train_user_list = sorted(train.participant_id.unique())
        n_tr = len(train_user_list)
        tr_rating_mat = np.full((n_tr, n_songs), np.nan, dtype=float)
        tr_centered_mat = np.full((n_tr, n_songs), np.nan, dtype=float)
        tr_press_seg = {}  # (tr_idx, song_pos) -> (start, end)
        tr_cond_centered = np.zeros((n_tr, n_cond), dtype=float)
        tr_cond_mask = np.zeros((n_tr, n_cond), dtype=bool)

        for u_i, uid in enumerate(train_user_list):
            ug = train[train.participant_id == uid]
            umean = float(ug.like_dislike.mean())
            cond_vals = [[] for _ in range(n_cond)]
            for _, row in ug.iterrows():
                spos = song_to_pos[row.filename]
                val = float(row.like_dislike)
                cval = val - umean
                tr_rating_mat[u_i, spos] = val
                tr_centered_mat[u_i, spos] = cval
                if row.press:
                    tr_press_seg[(u_i, spos)] = (
                        float(row.selected_segment_start_sec),
                        float(row.selected_segment_end_sec),
                    )
                for cid in song_cond_ids[spos]:
                    cond_vals[cid].append(cval)
            for cid in range(n_cond):
                if cond_vals[cid]:
                    tr_cond_centered[u_i, cid] = float(np.mean(cond_vals[cid]))
                    tr_cond_mask[u_i, cid] = True

        pop_centered_song = np.nanmean(tr_centered_mat, axis=0)
        pop_centered_cond = np.array([
            float(tr_cond_centered[tr_cond_mask[:, cid], cid].mean()) if tr_cond_mask[:, cid].any() else 0.0
            for cid in range(n_cond)
        ])
        tr_cond_norm = base.normalize_rows(tr_cond_centered)

        # 3. テスト参加者での評価
        for _, g in test.groupby('participant_id'):
            by = g.set_index('filename', drop=False)
            for m in SUPPORT_KS:
                support = sequence[:m]
                cand = list(by.index[~by.index.isin(support)])
                cand_pos = [song_to_pos[n] for n in cand]
                ys = by.loc[support, 'like_dislike'].to_numpy(float)
                yt = by.loc[cand, 'like_dislike'].to_numpy(float)
                u_sup_mean = float(np.mean(ys))

                # 基準: exp029 階層回帰
                base_score = z.loc[cand].to_numpy() @ base.adapt(
                    z.loc[support].to_numpy(), ys, beta_base, dv_base, noise_base
                )

                sup_df = by.loc[support]
                pressed = sup_df[sup_df.press]
                avail = len(pressed) > 0

                scores = {'階層回帰(exp029)': base_score}

                if avail:
                    # ユーザの選択理由重み (rhythm, harmony_melody, timbre)
                    w_elem = base.compute_user_element_weights(pressed, smooth=1.0)
                    weight_rows.append(dict(fold=fold, m=m, w_rhythm=w_elem[0], w_hm=w_elem[1], w_timbre=w_elem[2]))

                    # ① 楽曲全体CB（32秒平均、Max-Pooling）
                    p_song_pos = [song_to_pos[fn] for fn in pressed.filename]
                    whole_sim = song41_z_norm[cand_pos] @ song41_z_norm[p_song_pos].T  # (n_cand, n_press)
                    whole_cb_score = -whole_sim.max(axis=1)

                    # ② 案A（等重み区間CB） & ③ 個人重み付き区間CB（Max-Pooling）
                    n_p = len(pressed)
                    cand_pos_arr = np.array(cand_pos, dtype=int)
                    # 各グループごとに (n_cand, n_win, n_press) の類似度を算出
                    grp_sims = {}
                    for gname in base.GROUP_NAMES:
                        p_vecs = np.stack([
                            win_grp_norm[gname][song_to_pos[r.filename], selected_idx[(r.participant_id, r.filename)]]
                            for _, r in pressed.iterrows()
                        ], axis=0)  # (n_p, dim_g)
                        # (n_cand, 281, dim_g) @ (dim_g, n_p) -> (n_cand, 281, n_p)
                        grp_sims[gname] = np.tensordot(win_grp_norm[gname][cand_pos_arr], p_vecs, axes=([2], [1]))

                    eq_sim_tensor = (
                        grp_sims['rhythm'] + grp_sims['harmony_melody'] + grp_sims['timbre']
                    ) / 3.0
                    pers_sim_tensor = (
                        w_elem[0] * grp_sims['rhythm']
                        + w_elem[1] * grp_sims['harmony_melody']
                        + w_elem[2] * grp_sims['timbre']
                    )

                    # 各候補曲での (window, press) 最大値と最良窓インデックス
                    eq_win_max = eq_sim_tensor.max(axis=2)      # (n_cand, 281)
                    pers_win_max = pers_sim_tensor.max(axis=2)  # (n_cand, 281)
                    eq_best_w = eq_win_max.argmax(axis=1)
                    pers_best_w = pers_win_max.argmax(axis=1)

                    cb_eq_score = -eq_win_max.max(axis=1)
                    cb_pers_score = -pers_win_max.max(axis=1)

                    # ④ 区間ベースCF（初期曲での好み区間重複に基づくユーザ類似度）
                    sim_seg_u = np.zeros(n_tr, dtype=float)
                    for _, prow in pressed.iterrows():
                        spos = song_to_pos[prow.filename]
                        us = float(prow.selected_segment_start_sec)
                        ue = float(prow.selected_segment_end_sec)
                        for u_i in range(n_tr):
                            seg_v = tr_press_seg.get((u_i, spos))
                            if seg_v is not None:
                                sim_seg_u[u_i] += overlap_sec(us, ue, seg_v[0], seg_v[1]) / 4.0
                    sim_seg_u /= max(1, n_p)

                    seg_cf_score = np.empty(len(cand_pos), dtype=float)
                    for ci, spos in enumerate(cand_pos):
                        rated_mask = np.isfinite(tr_centered_mat[:, spos]) & (sim_seg_u > 0)
                        if rated_mask.any():
                            ws = sim_seg_u[rated_mask]
                            vals = tr_centered_mat[rated_mask, spos]
                            # スパース時は曲平均へ緩やかに縮小
                            seg_cf_score[ci] = u_sup_mean + (
                                float(np.dot(ws, vals)) + 0.5 * pop_centered_song[spos]
                            ) / (float(ws.sum()) + 0.5)
                        else:
                            seg_cf_score[ci] = u_sup_mean + pop_centered_song[spos]

                    # ⑤ 設計条件ベースCF（和声・メロディ・リズム36条件をアイテムとみなす）
                    u_cond_vec = np.zeros(n_cond, dtype=float)
                    u_cond_vals = [[] for _ in range(n_cond)]
                    for fname, yval in zip(support, ys):
                        spos = song_to_pos[fname]
                        for cid in song_cond_ids[spos]:
                            u_cond_vals[cid].append(float(yval) - u_sup_mean)
                    for cid in range(n_cond):
                        if u_cond_vals[cid]:
                            u_cond_vec[cid] = float(np.mean(u_cond_vals[cid]))
                    u_cond_norm = base.normalize_rows(u_cond_vec)
                    sim_cond_u = np.maximum(0.0, tr_cond_norm @ u_cond_norm)

                    cond_cf_score = np.empty(len(cand_pos), dtype=float)
                    for ci, spos in enumerate(cand_pos):
                        cids = song_cond_ids[spos]
                        preds_3 = []
                        for cid in cids:
                            rm = tr_cond_mask[:, cid] & (sim_cond_u > 0)
                            if rm.any():
                                ws = sim_cond_u[rm]
                                vals = tr_cond_centered[rm, cid]
                                preds_3.append((float(np.dot(ws, vals)) + 0.5 * pop_centered_cond[cid]) / (float(ws.sum()) + 0.5))
                            else:
                                preds_3.append(pop_centered_cond[cid])
                        cond_cf_score[ci] = u_sup_mean + float(np.mean(preds_3))

                    # ⑥ 案B：ハイブリッド（線形結合）
                    hyb_seg = 0.5 * base.zscore(seg_cf_score) + 0.5 * base.zscore(cb_pers_score)
                    hyb_cond = 0.5 * base.zscore(cond_cf_score) + 0.5 * base.zscore(cb_pers_score)

                    # ⑦ 案B：2段階ハイブリッド（小野・藤田方式：区間CFで上位50%に絞り込み → 個人重み区間CBで順位付け）
                    n_c = len(cand_pos)
                    half = max(5, n_c // 2)
                    cf_rank = np.argsort(np.argsort(seg_cf_score, kind='stable'))
                    in_top_half = cf_rank < half
                    cb_z = base.zscore(cb_pers_score)
                    # 上位半分は cb_z、下位半分は cb_z + 10.0 として必ず上位半分の後に並べる
                    two_stage = np.where(in_top_half, cb_z, cb_z + 10.0)

                    # ⑧ 案B＋階層回帰（既存最強ベースラインとの統合）
                    hyb_plus_hier = (
                        0.5 * base.zscore(base_score)
                        + 0.25 * base.zscore(seg_cf_score)
                        + 0.25 * base.zscore(cb_pers_score)
                    )

                    scores.update({
                        '楽曲全体CB(32秒平均)': whole_cb_score,
                        '案A: 等重み区間CB': cb_eq_score,
                        '個人重み付き区間CB': cb_pers_score,
                        '区間ベースCF': seg_cf_score,
                        '設計条件ベースCF': cond_cf_score,
                        '案B: 区間CF＋個人重みCB': hyb_seg,
                        '案B: 設計条件CF＋個人重みCB': hyb_cond,
                        '案B: 2段階ハイブリッド': two_stage,
                        '案B＋階層回帰(統合)': hyb_plus_hier,
                    })

                    # 説明用時刻 t* の試聴区間一致度（候補曲のうち実際に押下された曲）
                    for ci, fname in enumerate(cand):
                        crow = by.loc[fname]
                        if not crow.press:
                            continue
                        spos = song_to_pos[fname]
                        ts = float(crow.selected_segment_start_sec)
                        te_sec = float(crow.selected_segment_end_sec)
                        for label, bw in [('案A: 等重み区間CB', eq_best_w[ci]), ('個人重み付き区間CB', pers_best_w[ci])]:
                            ov = overlap_sec(starts_tensor[spos, bw], ends_tensor[spos, bw], ts, te_sec)
                            near = float(abs(ends_tensor[spos, bw] - te_sec) <= 2.0)
                            expl_rows.append(dict(fold=fold, m=m, method=label, overlap1=ov, ge2=float(ov >= 2.0), near1=near))

                for model_name, sc in scores.items():
                    ev = base.evaluate_ranking(yt, sc)
                    rec_rows.append(
                        dict(fold=fold, m=m, model=model_name, available=avail, ndcg=ev['ndcg'], top5=ev['top5_rating'])
                    )

        manifest_folds.append(dict(fold=fold, train_users=len(tr), test_users=len(te)))
        print(f'[exp047] fold {fold} completed', flush=True)

    rec_df = pd.DataFrame(rec_rows)
    avail_df = rec_df[rec_df.available].copy()
    metrics = avail_df.groupby(['m', 'model'])[['ndcg', 'top5']].mean().reset_index()
    fold_scores = avail_df.groupby(['fold', 'm', 'model'])[['ndcg', 'top5']].mean().reset_index()
    expl_df = pd.DataFrame(expl_rows).groupby(['m', 'method'])[['overlap1', 'ge2', 'near1']].mean().reset_index()
    w_df = pd.DataFrame(weight_rows).groupby('m')[['w_rhythm', 'w_hm', 'w_timbre']].agg(['mean', 'std'])
    w_df.columns = [f'{a}_{b}' for a, b in w_df.columns]
    w_df = w_df.reset_index()

    # 統計検定（主要比較ペア：各初期曲数 m について対応 Wilcoxon + Holm 補正）
    test_pairs = [
        ('案A: 等重み区間CB', '楽曲全体CB(32秒平均)', '好み区間 vs 楽曲全体'),
        ('個人重み付き区間CB', '案A: 等重み区間CB', '個人重み vs 等重み'),
        ('案B: 区間CF＋個人重みCB', '個人重み付き区間CB', '案B(区間CF統合) vs CB単体'),
        ('案B: 区間CF＋個人重みCB', '区間ベースCF', '案B(区間CF統合) vs 区間CF単体'),
        ('案B: 設計条件CF＋個人重みCB', '設計条件ベースCF', '案B(条件CF統合) vs 条件CF単体'),
        ('案B: 区間CF＋個人重みCB', '階層回帰(exp029)', '案B vs 階層回帰'),
        ('案B＋階層回帰(統合)', '階層回帰(exp029)', '案B＋階層回帰 vs 階層回帰'),
    ]
    tests = []
    for m in SUPPORT_KS:
        sub = avail_df[avail_df.m == m]
        for m_a, m_b, label in test_pairs:
            va = sub[sub.model == m_a].ndcg.to_numpy()
            vb = sub[sub.model == m_b].ndcg.to_numpy()
            mask = np.isfinite(va) & np.isfinite(vb)
            diff = va[mask] - vb[mask]
            stat, p = wilcoxon(diff) if np.any(diff != 0) else (0.0, 1.0)
            tests.append(
                dict(
                    model='対応Wilcoxon',
                    comparison=f'初期{m}曲: {m_a} − {m_b}',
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

    # CSV 保存
    metrics.to_csv(OUT / 'recommendation_metrics.csv', index=False)
    fold_scores.to_csv(OUT / 'fold_scores.csv', index=False)
    tests_df.to_csv(OUT / 'statistics.csv', index=False)
    expl_df.to_csv(OUT / 'explainability_overlap.csv', index=False)
    w_df.to_csv(OUT / 'user_element_weights_summary.csv', index=False)

    run_dir = ROOT / 'outputs/exp047' / datetime.now().strftime('%Y%m%dT%H%M%S')
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'manifest.json').write_text(
        json.dumps(
            dict(
                seed=SEED,
                support_ks=list(SUPPORT_KS),
                max_match_error=bundle['max_match_error'],
                n_design_conditions=n_cond,
                folds=manifest_folds,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )

    print('\n=== exp047 Recommendation Summary (available users) ===')
    print(metrics.to_string(index=False))
    print('\n=== Explainability (Max-Pooling t* overlap) ===')
    print(expl_df.to_string(index=False))
    print('\n=== User Element Weights Summary ===')
    print(w_df.to_string(index=False))
    print('\n=== Wilcoxon Tests (Holm adjusted) ===')
    print(tests_df[['comparison', 'coefficient', 'p_value', 'p_adjusted', 'n']].to_string(index=False))


if __name__ == '__main__':
    main()
