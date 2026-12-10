"""実験ID: exp045 / 実験名: 印象空間の好み区間による推薦
目的・仮説: 好み区間を41音響特徴量の生距離ではなく、8印象空間へ写像した上で
  非重複の上位k窓集約および階層ベイズによる個人別重み学習を行うと、
  新規利用者への楽曲推薦精度（NDCG@5）が改善するかを段階的に検証する。
"""
from pathlib import Path
from datetime import datetime
import argparse
import json
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import wilcoxon
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
IMP = [
    'bright_dark', 'smooth_rough', 'rich_thin', 'clear_muddy',
    'intense_calm', 'heavy_light', 'soft_hard', 'thick_thin',
]
TARGETS = IMP + ['like_dislike']
SEED = 20261127
SUPPORT_KS = (3, 5, 10)
TOPK_LIST = (1, 3, 5)
MIN_GAP_SEC = 4.0
FIXED_SEG_WEIGHT = 0.25


def fit_hierarchy(groups):
    """exp029と同一のGaussian経験ベイズ階層回帰（切片＋印象8軸）。"""
    p = groups[0][0].shape[1]

    def solve(theta, details=False):
        noise, inter, slope = np.exp(theta)
        dv = np.r_[inter, np.repeat(slope, p - 1)]
        A = np.zeros((p, p))
        b = np.zeros(p)
        logdet = 0.0
        cache = []
        for z, y in groups:
            c = cho_factor(noise * np.eye(len(y)) + (z * dv) @ z.T, lower=True)
            iz = cho_solve(c, z)
            iy = cho_solve(c, y)
            A += z.T @ iz
            b += z.T @ iy
            logdet += 2.0 * np.log(np.diag(c[0])).sum()
            cache.append((z, y, c))
        beta = np.linalg.solve(A + np.eye(p) * 1e-9, b)
        val = logdet + sum((y - z @ beta) @ cho_solve(c, y - z @ beta) for z, y, c in cache)
        return (beta, dv, noise) if details else val / 2.0

    opt = minimize(solve, np.log([1.0, 0.5, 0.1]), method='L-BFGS-B', bounds=[(-9, 5)] * 3)
    if not opt.success:
        raise RuntimeError('階層回帰が未収束: ' + opt.message)
    return (*solve(opt.x, True), float(opt.fun))


def fit_hierarchy_joint(groups):
    """切片＋印象8軸＋好み区間距離1軸の統合Gaussian経験ベイズ階層回帰。
    印象8軸の傾き分散と好み区間距離の傾き分散を別々に推定する。
    """
    p = groups[0][0].shape[1]
    assert p == 10

    def solve(theta, details=False):
        noise, inter, imp_slope, seg_slope = np.exp(theta)
        dv = np.r_[inter, np.repeat(imp_slope, p - 2), seg_slope]
        A = np.zeros((p, p))
        b = np.zeros(p)
        logdet = 0.0
        cache = []
        for z, y in groups:
            c = cho_factor(noise * np.eye(len(y)) + (z * dv) @ z.T, lower=True)
            iz = cho_solve(c, z)
            iy = cho_solve(c, y)
            A += z.T @ iz
            b += z.T @ iy
            logdet += 2.0 * np.log(np.diag(c[0])).sum()
            cache.append((z, y, c))
        beta = np.linalg.solve(A + np.eye(p) * 1e-9, b)
        val = logdet + sum((y - z @ beta) @ cho_solve(c, y - z @ beta) for z, y, c in cache)
        return (beta, dv, noise) if details else val / 2.0

    opt = minimize(solve, np.log([1.0, 0.5, 0.1, 0.05]), method='L-BFGS-B', bounds=[(-12, 5)] * 4)
    if not opt.success:
        raise RuntimeError('統合階層回帰が未収束: ' + opt.message)
    return (*solve(opt.x, True), float(opt.fun))


def adapt(z, y, beta, dv, noise):
    c = cho_factor(noise * np.eye(len(y)) + (z * dv) @ z.T, lower=True)
    return beta + dv * (z.T @ cho_solve(c, y - z @ beta))


def order_songs(x, common):
    """exp029と同一の最遠点法による初期共通曲の順序決定。"""
    a = x.loc[common].to_numpy()
    selected = [int(np.argmin(np.sum((a - a.mean(axis=0)) ** 2, axis=1)))]
    while len(selected) < 10:
        distance = np.min(np.sum((a[:, None, :] - a[selected][None, :, :]) ** 2, axis=2), axis=1)
        distance[selected] = -np.inf
        selected.append(int(np.argmax(distance)))
    return [common[i] for i in selected]


def evaluate(y, score):
    """exp029と同一の評価（1が好き、利得=7-評点、同点は正確平均）。"""
    rel = 7.0 - y
    discount = 1.0 / np.log2(np.arange(2, min(5, len(y)) + 2))
    rank = np.argsort(score, kind='stable')
    ordered = score[rank]
    gain = []
    ratings = []
    for val in np.unique(ordered):
        ids = np.flatnonzero(score == val)
        gain.extend([float(rel[ids].mean())] * len(ids))
        ratings.extend([float(y[ids].mean())] * len(ids))
    ideal = float(np.sort(rel)[::-1][:5] @ discount)
    ndcg = float(np.dot(np.asarray(gain)[:5], discount) / ideal) if ideal > 0 else np.nan
    return dict(ndcg=ndcg, top5_rating=float(np.mean(ratings[:5])))


def topk_nonoverlap_mean_dist(dists, starts, k, min_gap=MIN_GAP_SEC):
    """距離が小さい順に、開始時刻が min_gap 秒以上離れた上位 k 窓の平均距離を返す。"""
    order = np.argsort(dists, kind='stable')
    chosen_d = []
    chosen_s = []
    for idx in order:
        st = starts[idx]
        if all(abs(st - s0) >= min_gap - 1e-9 for s0 in chosen_s):
            chosen_d.append(dists[idx])
            chosen_s.append(st)
            if len(chosen_d) == k:
                break
    return float(np.mean(chosen_d))


def compute_catalogue_distances_tensor(profile, win_tensor, starts_tensor, k):
    """win_tensor: (n_songs, n_win, dim), starts_tensor: (n_songs, n_win) -> (n_songs,)"""
    dists = np.mean((win_tensor - profile[None, None, :]) ** 2, axis=2)
    if k == 1:
        return dists.min(axis=1)
    n_songs = dists.shape[0]
    out = np.empty(n_songs, dtype=float)
    for i in range(n_songs):
        out[i] = topk_nonoverlap_mean_dist(dists[i], starts_tensor[i], k)
    return out


def zscore(a):
    sd = float(np.std(a))
    return (a - float(np.mean(a))) / (sd if sd > 1e-12 else 1.0)


def read_xlsx_sheet(xlsx_path, sheet_name):
    """openpyxlなしでXLSXシートを読み込む標準ライブラリ実装。"""
    ns_main = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    ns_rel = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
    with zipfile.ZipFile(xlsx_path, 'r') as zf:
        wb = ET.fromstring(zf.read('xl/workbook.xml'))
        rels = ET.fromstring(zf.read('xl/_rels/workbook.xml.rels'))
        rel_map = {el.attrib['Id']: el.attrib['Target'] for el in rels}
        target = None
        for sh in wb.iter(f'{ns_main}sheet'):
            if sh.attrib.get('name') == sheet_name:
                rid = sh.attrib[f'{ns_rel}id']
                rel_t = rel_map[rid].lstrip('/')
                target = rel_t if rel_t.startswith('xl/') else 'xl/' + rel_t
                break
        if target is None:
            raise ValueError(f'シートが見つかりません: {sheet_name}')

        shared = []
        if 'xl/sharedStrings.xml' in zf.namelist():
            sst = ET.fromstring(zf.read('xl/sharedStrings.xml'))
            for si in sst.iter(f'{ns_main}si'):
                shared.append(''.join(t.text or '' for t in si.iter(f'{ns_main}t')))

        def col_idx(cell_ref):
            idx = 0
            for ch in cell_ref:
                if ch.isalpha():
                    idx = idx * 26 + (ord(ch.upper()) - ord('A') + 1)
                else:
                    break
            return idx - 1

        sheet_root = ET.fromstring(zf.read(target))
        rows_raw = []
        max_col = 0
        for row in sheet_root.iter(f'{ns_main}row'):
            rdict = {}
            for c in row.iter(f'{ns_main}c'):
                ci = col_idx(c.attrib['r'])
                ctype = c.attrib.get('t')
                v_el = c.find(f'{ns_main}v')
                if ctype == 's' and v_el is not None:
                    val = shared[int(v_el.text)]
                elif ctype == 'b' and v_el is not None:
                    val = 'TRUE' if v_el.text == '1' else 'FALSE'
                elif ctype == 'inlineStr':
                    val = ''.join(t.text or '' for t in c.iter(f'{ns_main}t'))
                elif v_el is not None:
                    txt = v_el.text
                    try:
                        fval = float(txt)
                        val = int(fval) if fval.is_integer() and '.' not in txt and 'e' not in txt.lower() else fval
                    except ValueError:
                        val = txt
                else:
                    val = np.nan
                rdict[ci] = val
                if ci + 1 > max_col:
                    max_col = ci + 1
            rows_raw.append(rdict)

    header = [rows_raw[0].get(i, f'col_{i}') for i in range(max_col)]
    data = [[r.get(i, np.nan) for i in range(max_col)] for r in rows_raw[1:]]
    return pd.DataFrame(data, columns=header)


def load_experiment_inputs():
    book = ROOT / 'datas/本実験データ_92名 (1).xlsx'
    d = read_xlsx_sheet(book, '除外後データ')
    mapping = read_xlsx_sheet(book, '楽曲名の対応表')
    flag = d.is_practice.astype(str).str.upper().eq('FALSE')
    d = d[flag & d.song_type.isin(['common', 'random_train', 'random_test'])].copy()
    assert not d.duplicated(['participant_id', 'song_id']).any()
    assert d.song_id.isin(mapping['修正後']).all()
    assert d.audio_duration_sec.eq(32).all() and d.playback_completion_ratio.eq(1).all()
    d['filename'] = d.song_id.str.rsplit('__', n=1).str[-1]
    d['press'] = d.has_press.astype(str).str.upper().eq('TRUE')
    assert d.filename.nunique() == 60
    d[TARGETS] = d[TARGETS].apply(pd.to_numeric, errors='raise')
    assert d[TARGETS].isin(range(1, 8)).all().all()

    w = pd.read_csv(ROOT / 'datas/acoustic_features_fixed4sec_step0_1sec_experiment60_2026-11-19.csv')
    cols = [c for c in w.columns if c not in ['filename', 'window_start_sec', 'window_end_sec', 'window_sec']]
    assert len(cols) == 41 and set(w.filename) == set(d.filename)
    assert not w.duplicated(['filename', 'window_start_sec', 'window_end_sec']).any()
    assert np.isfinite(w[cols].to_numpy()).all()
    assert np.allclose(w.window_sec, 4.0)

    tiles = w.loc[np.isclose(w.window_start_sec.to_numpy()[:, None], np.arange(0, 32, 4)).any(axis=1)].copy()
    assert tiles.groupby('filename').size().eq(8).all()
    song_names = sorted(d.filename.unique())
    mean41 = tiles.groupby('filename')[cols].mean().loc[song_names]
    var41 = tiles.groupby('filename')[cols].var(ddof=0).loc[song_names]
    acoustic82 = pd.concat([mean41.add_suffix('__mean'), var41.add_suffix('__var')], axis=1)
    acoustic41 = mean41.copy()

    windows = {
        name: g.sort_values('window_end_sec').reset_index(drop=True)
        for name, g in w.groupby('filename')
    }
    win_raw_tensor = np.stack([windows[name][cols].to_numpy(dtype=float) for name in song_names], axis=0)
    starts_tensor = np.stack([windows[name]['window_start_sec'].to_numpy(dtype=float) for name in song_names], axis=0)

    selected_idx = {}
    errors = []
    for ix, row in d[d.press].iterrows():
        win = windows[row.filename]
        j = int(np.abs(win.window_end_sec.to_numpy() - row.selected_segment_end_sec).argmin())
        r = win.iloc[j]
        err = max(
            abs(float(r.window_start_sec) - float(row.selected_segment_start_sec)),
            abs(float(r.window_end_sec) - float(row.selected_segment_end_sec)),
        )
        errors.append(err)
        assert err <= 0.050001
        selected_idx[(row.participant_id, row.filename)] = j

    return acoustic82, acoustic41, d, w, cols, song_names, win_raw_tensor, starts_tensor, selected_idx, max(errors)


def build_loo_seg_z(g, song_to_pos, win_imp_tensor, starts_tensor, selected_idx, tk):
    """1参加者の曲集合に対し、Leave-One-Outでカタログ標準化済み区間距離ベクトルを返す。"""
    press_rows = g[g.press]
    n_press = len(press_rows)
    if n_press == 0:
        return np.zeros(len(g), dtype=float)

    press_vecs = {
        row.filename: win_imp_tensor[song_to_pos[row.filename], selected_idx[(row.participant_id, row.filename)]]
        for _, row in press_rows.iterrows()
    }
    press_names = list(press_vecs.keys())
    sum_all = np.sum(list(press_vecs.values()), axis=0)

    # 非押下曲用の共通プロフィール（全押下曲平均）
    z_all = zscore(compute_catalogue_distances_tensor(sum_all / n_press, win_imp_tensor, starts_tensor, tk))

    out = np.zeros(len(g), dtype=float)
    for pos_in_g, fname in enumerate(g.filename):
        if fname not in press_vecs:
            out[pos_in_g] = z_all[song_to_pos[fname]]
        elif n_press >= 2:
            prof_loo = (sum_all - press_vecs[fname]) / (n_press - 1)
            z_loo = zscore(compute_catalogue_distances_tensor(prof_loo, win_imp_tensor, starts_tensor, tk))
            out[pos_in_g] = z_loo[song_to_pos[fname]]
        else:
            out[pos_in_g] = 0.0
    return out


def holm_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    prev = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        val = min(1.0, p[idx] * (m - rank))
        prev = max(prev, val)
        adj[idx] = prev
    return adj


def run_all():
    acoustic82, acoustic41, d, w, cols, song_names, win_raw_tensor, starts_tensor, selected_idx, max_err = load_experiment_inputs()
    song_to_pos = {name: i for i, name in enumerate(song_names)}
    users = np.array(sorted(d.participant_id.unique()))
    common = sorted(d.loc[d.song_type.eq('common'), 'filename'].unique())

    X82 = acoustic82.to_numpy(dtype=float)
    X41 = acoustic41.to_numpy(dtype=float)
    W_ALL = w[cols].to_numpy(dtype=float)

    rec = []
    imp_fit_mae = []
    joint_params = []
    personal_weights = []
    manifest_folds = []

    splits = KFold(5, shuffle=True, random_state=SEED)

    for fold, (tr, te) in enumerate(splits.split(users), 1):
        train = d[d.participant_id.isin(users[tr])]
        test = d[d.participant_id.isin(users[te])]
        means = train.groupby('filename')[IMP].mean().loc[song_names].to_numpy(dtype=float)

        # 1. 曲全体8印象予測（exp029/exp035と同一の82変数Ridge）
        imp82 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X82, means)
        pred82 = pd.DataFrame(imp82.predict(X82), index=song_names, columns=IMP)
        x = pd.DataFrame(StandardScaler().fit_transform(pred82), index=song_names, columns=IMP)
        z = pd.DataFrame(np.c_[np.ones(len(x)), x], index=song_names, columns=['intercept'] + IMP)

        # 2. 窓用の印象写像（41平均特徴量 → 8印象、学習参加者のみ）
        imp41 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X41, means)
        pred41_song = imp41.predict(X41)
        imp_fit_mae.append(
            dict(
                fold=fold,
                mae82=float(np.mean(np.abs(pred82.to_numpy() - means))),
                mae41=float(np.mean(np.abs(pred41_song - means))),
            )
        )

        # 全カタログ窓（60×281）を8印象空間へ写像し、カタログ全体で標準化
        all_win_imp = imp41.predict(W_ALL)
        imp_win_scaler = StandardScaler().fit(all_win_imp)
        n_songs, n_win, _ = win_raw_tensor.shape
        win_imp_tensor = imp_win_scaler.transform(
            imp41.predict(win_raw_tensor.reshape(-1, 41))
        ).reshape(n_songs, n_win, len(IMP))

        # 生音響41次元の標準化（exp035再現用）
        raw_scaler = StandardScaler().fit(W_ALL)
        win_rawz_tensor = raw_scaler.transform(
            win_raw_tensor.reshape(-1, 41)
        ).reshape(n_songs, n_win, 41)

        # 3. ベースライン階層回帰（exp029）
        base_groups = [
            (z.loc[g.filename].to_numpy(), g.like_dislike.to_numpy(float))
            for _, g in train.groupby('participant_id')
        ]
        beta_base, dv_base, noise_base, _ = fit_hierarchy(base_groups)
        pop = train.groupby('filename').like_dislike.mean()
        sequence = order_songs(x, common)

        # 4. 統合階層回帰（印象8軸＋好み区間距離1軸、個人別重み学習）を k=1,3,5 ごとに学習
        joint_models = {}
        for tk in TOPK_LIST:
            j_groups = []
            for _, g in train.groupby('participant_id'):
                seg_z = build_loo_seg_z(g, song_to_pos, win_imp_tensor, starts_tensor, selected_idx, tk)
                zg = np.c_[z.loc[g.filename].to_numpy(), seg_z]
                j_groups.append((zg, g.like_dislike.to_numpy(float)))
            beta_j, dv_j, noise_j, obj_j = fit_hierarchy_joint(j_groups)
            joint_models[tk] = (beta_j, dv_j, noise_j)
            joint_params.append(
                dict(
                    fold=fold,
                    topk=tk,
                    beta_seg=float(beta_j[-1]),
                    var_seg=float(dv_j[-1]),
                    sd_seg=float(np.sqrt(dv_j[-1])),
                    var_imp=float(dv_j[1]),
                    noise_var=float(noise_j),
                    objective=float(obj_j),
                )
            )

        # 5. テスト参加者での評価（初期曲数 3, 5, 10）
        for _, g in test.groupby('participant_id'):
            by = g.set_index('filename', drop=False)
            for m in SUPPORT_KS:
                support = sequence[:m]
                cand = list(by.index[~by.index.isin(support)])
                cand_pos = [song_to_pos[n] for n in cand]
                ys = by.loc[support, 'like_dislike'].to_numpy(float)
                yt = by.loc[cand, 'like_dislike'].to_numpy(float)

                z_sup = z.loc[support].to_numpy()
                z_cand = z.loc[cand].to_numpy()
                base = z_cand @ adapt(z_sup, ys, beta_base, dv_base, noise_base)
                popular = pop.loc[cand].to_numpy()

                sup_df = by.loc[support]
                pressed = sup_df[sup_df.press]
                avail = len(pressed) > 0
                avail_loo = len(pressed) >= 2

                scores = {'階層回帰': base, '曲平均': popular}
                if avail:
                    press_rows = g[g.filename.isin(pressed.filename)]
                    # exp035 再現: 生音響41次元 k=1, 固定重み0.25
                    raw_prof = np.vstack([
                        win_rawz_tensor[song_to_pos[r.filename], selected_idx[(r.participant_id, r.filename)]]
                        for _, r in press_rows.iterrows()
                    ]).mean(axis=0)
                    raw_d_cat = compute_catalogue_distances_tensor(raw_prof, win_rawz_tensor, starts_tensor, k=1)
                    scores['階層回帰＋生音響(固定,k=1)'] = zscore(base) + FIXED_SEG_WEIGHT * zscore(raw_d_cat[cand_pos])

                    # 印象空間8次元: 固定重み & 階層ベイズ個人別重み学習
                    imp_prof = np.vstack([
                        win_imp_tensor[song_to_pos[r.filename], selected_idx[(r.participant_id, r.filename)]]
                        for _, r in press_rows.iterrows()
                    ]).mean(axis=0)

                    for tk in TOPK_LIST:
                        imp_d_cat = compute_catalogue_distances_tensor(imp_prof, win_imp_tensor, starts_tensor, k=tk)
                        scores[f'階層回帰＋印象距離(固定,k={tk})'] = zscore(base) + FIXED_SEG_WEIGHT * zscore(imp_d_cat[cand_pos])

                        # 個人別重み学習（統合階層回帰）
                        seg_z_sup = build_loo_seg_z(
                            g[g.filename.isin(support)].set_index('filename', drop=False).loc[support],
                            song_to_pos, win_imp_tensor, starts_tensor, selected_idx, tk,
                        )
                        seg_z_cand = zscore(imp_d_cat)[cand_pos]
                        beta_j, dv_j, noise_j = joint_models[tk]
                        theta_u = adapt(np.c_[z_sup, seg_z_sup], ys, beta_j, dv_j, noise_j)
                        pred_j = np.c_[z_cand, seg_z_cand] @ theta_u
                        scores[f'階層回帰＋印象距離(重み学習,k={tk})'] = pred_j
                        personal_weights.append(
                            dict(fold=fold, m=m, topk=tk, n_press=len(pressed), avail_loo=avail_loo, w_seg=float(theta_u[-1]))
                        )

                for model_name, sc in scores.items():
                    ev = evaluate(yt, sc)
                    rec.append(
                        dict(
                            fold=fold, m=m, model=model_name,
                            available=avail, avail_loo=avail_loo,
                            ndcg=ev['ndcg'], top5=ev['top5_rating'],
                        )
                    )

        manifest_folds.append(dict(fold=fold, train_users=len(tr), test_users=len(te)))
        print(f'[Full] fold {fold} completed', flush=True)

    rec_df = pd.DataFrame(rec)
    jp_df = pd.DataFrame(joint_params)
    pw_df = pd.DataFrame(personal_weights)

    # 集約指標（初期押下あり参加者で共通比較）
    avail_df = rec_df[rec_df.available].copy()
    metrics = avail_df.groupby(['m', 'model'])[['ndcg', 'top5']].mean().reset_index()
    fold_scores = avail_df.groupby(['fold', 'm', 'model'])[['ndcg', 'top5']].mean().reset_index()

    # 統計検定（階層回帰ベースラインに対する各手法の参加者内対応Wilcoxon検定 + Holm補正）
    compare_models = [
        '階層回帰＋生音響(固定,k=1)',
        '階層回帰＋印象距離(固定,k=1)',
        '階層回帰＋印象距離(固定,k=3)',
        '階層回帰＋印象距離(固定,k=5)',
        '階層回帰＋印象距離(重み学習,k=1)',
        '階層回帰＋印象距離(重み学習,k=3)',
        '階層回帰＋印象距離(重み学習,k=5)',
    ]
    tests = []
    for m in SUPPORT_KS:
        sub = avail_df[avail_df.m == m]
        base_ndcg = sub[sub.model == '階層回帰'].ndcg.to_numpy()
        for cname in compare_models:
            cand_ndcg = sub[sub.model == cname].ndcg.to_numpy()
            mask = np.isfinite(base_ndcg) & np.isfinite(cand_ndcg)
            diff = cand_ndcg[mask] - base_ndcg[mask]
            stat, p = wilcoxon(diff) if np.any(diff != 0) else (0.0, 1.0)
            tests.append(
                dict(
                    model='対応Wilcoxon',
                    comparison=f'初期{m}曲: {cname} − 階層回帰',
                    m=m,
                    target_model=cname,
                    coefficient=float(diff.mean()),
                    statistic=float(stat),
                    p_value=float(p),
                    n=int(mask.sum()),
                )
            )
    tests_df = pd.DataFrame(tests)
    tests_df['p_adjusted'] = holm_adjust(tests_df['p_value'].to_numpy())
    tests_df['adjustment_method'] = 'Holm法（21比較）'

    # 統合階層回帰の固定効果・ランダム効果分散も statistics.csv に記録
    param_rows = []
    for tk in TOPK_LIST:
        sub_p = jp_df[jp_df.topk == tk]
        param_rows.append(
            dict(
                model='統合階層回帰(5分割平均)',
                comparison=f'区間印象距離の固定効果係数 (k={tk})',
                m=np.nan,
                target_model=f'階層回帰＋印象距離(重み学習,k={tk})',
                coefficient=float(sub_p.beta_seg.mean()),
                statistic=float(sub_p.sd_seg.mean()),
                p_value=np.nan,
                n=5,
                p_adjusted=np.nan,
                adjustment_method='検定対象外（statistic列は個人差SDの5分割平均）',
            )
        )
    stat_out = pd.concat([tests_df, pd.DataFrame(param_rows)], ignore_index=True)

    # CSV出力
    metrics.to_csv(OUT / 'recommendation_metrics.csv', index=False)
    fold_scores.to_csv(OUT / 'fold_scores.csv', index=False)
    stat_out.to_csv(OUT / 'statistics.csv', index=False)
    jp_df.to_csv(OUT / 'joint_hierarchy_params.csv', index=False)

    pw_summary = pw_df.groupby(['m', 'topk']).agg(
        n=('w_seg', 'count'),
        n_loo=('avail_loo', 'sum'),
        w_mean=('w_seg', 'mean'),
        w_sd=('w_seg', 'std'),
        w_min=('w_seg', 'min'),
        w_max=('w_seg', 'max'),
    ).reset_index()
    pw_summary.to_csv(OUT / 'personal_weight_summary.csv', index=False)

    # 実行記録を outputs/exp045/<実行ID>/ に保存
    run_dir = ROOT / 'outputs/exp045' / datetime.now().strftime('%Y%m%dT%H%M%S')
    run_dir.mkdir(parents=True, exist_ok=True)
    avail_counts = rec_df[rec_df.model == '階層回帰'].groupby('m').agg(
        avail=('available', 'sum'),
        avail_loo=('avail_loo', 'sum'),
        total=('available', 'count'),
    ).reset_index().to_dict(orient='records')
    (run_dir / 'manifest.json').write_text(
        json.dumps(
            dict(
                seed=SEED,
                support_ks=list(SUPPORT_KS),
                topk_list=list(TOPK_LIST),
                min_gap_sec=MIN_GAP_SEC,
                fixed_seg_weight=FIXED_SEG_WEIGHT,
                max_match_error=max_err,
                impression_fit=imp_fit_mae,
                availability=avail_counts,
                folds=manifest_folds,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )

    print('\n=== Recommendation Summary (available users) ===')
    print(metrics.to_string(index=False))
    print('\n=== Joint Hierarchy Learned Parameters ===')
    print(jp_df.groupby('topk')[['beta_seg', 'sd_seg', 'var_imp', 'noise_var']].mean().to_string())
    print('\n=== Personal Weight Summary (Test Users) ===')
    print(pw_summary.to_string(index=False))
    print('\n=== Wilcoxon Tests (vs 階層回帰) ===')
    print(tests_df[['comparison', 'coefficient', 'p_value', 'p_adjusted', 'n']].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', type=int, default=2)
    args = parser.parse_args()
    run_all()
