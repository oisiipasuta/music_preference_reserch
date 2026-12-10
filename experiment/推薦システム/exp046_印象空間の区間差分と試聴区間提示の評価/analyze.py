"""実験ID: exp046 / 実験名: 印象空間の区間差分と試聴区間提示の評価
目的・仮説:
  1. 曲推薦（NDCG@5）: 4秒窓の8印象表現について、
     (a) 曲内差分印象（窓印象 − 曲平均印象）の距離（統合階層回帰）、
     (b) 階層回帰の個人重みを候補曲の「最寄り上位k窓の印象」に適用したスコア（および曲全体とのブレンド）、
     が階層回帰（曲全体のみ）を上回るかを検証する。
  2. 試聴区間提示（2段階推薦システムのUI応用）: 推薦候補曲の中で、
     印象空間距離・区間差分距離・生音響距離・個人階層回帰の最高スコア窓から選んだ
     非重複上位k窓（k=1,3,5）が、テスト参加者の実際の押下区間とどれだけ一致するかを評価する。
"""
from pathlib import Path
from datetime import datetime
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
BLEND_ALPHA = 0.25


def fit_hierarchy(groups):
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
    a = x.loc[common].to_numpy()
    selected = [int(np.argmin(np.sum((a - a.mean(axis=0)) ** 2, axis=1)))]
    while len(selected) < 10:
        distance = np.min(np.sum((a[:, None, :] - a[selected][None, :, :]) ** 2, axis=2), axis=1)
        distance[selected] = -np.inf
        selected.append(int(np.argmax(distance)))
    return [common[i] for i in selected]


def evaluate(y, score):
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


def select_topk_nonoverlap_indices(values, starts, k, min_gap=MIN_GAP_SEC):
    """values が小さい順に、開始時刻が min_gap 秒以上離れた上位 k 窓のインデックスを返す。"""
    order = np.argsort(values, kind='stable')
    chosen_idx = []
    chosen_s = []
    for idx in order:
        st = starts[idx]
        if all(abs(st - s0) >= min_gap - 1e-9 for s0 in chosen_s):
            chosen_idx.append(int(idx))
            chosen_s.append(st)
            if len(chosen_idx) == k:
                break
    return chosen_idx


def compute_catalogue_distances_and_topidx(profile, win_tensor, starts_tensor, k):
    """全60曲に対し、非重複上位k窓の平均距離と選ばれた窓インデックスを返す。"""
    dists = np.mean((win_tensor - profile[None, None, :]) ** 2, axis=2)
    n_songs = dists.shape[0]
    out_d = np.empty(n_songs, dtype=float)
    out_idx = []
    for i in range(n_songs):
        if k == 1:
            j = int(np.argmin(dists[i]))
            out_d[i] = float(dists[i, j])
            out_idx.append([j])
        else:
            idxs = select_topk_nonoverlap_indices(dists[i], starts_tensor[i], k)
            out_d[i] = float(np.mean(dists[i, idxs]))
            out_idx.append(idxs)
    return out_d, out_idx


def zscore(a):
    sd = float(np.std(a))
    return (a - float(np.mean(a))) / (sd if sd > 1e-12 else 1.0)


def overlap_sec(s1, e1, s2, e2):
    return max(0.0, min(e1, e2) - max(s1, s2))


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


def read_xlsx_sheet(xlsx_path, sheet_name):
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


def load_inputs():
    book = ROOT / 'datas/本実験データ_92名 (1).xlsx'
    d = read_xlsx_sheet(book, '除外後データ')
    mapping = read_xlsx_sheet(book, '楽曲名の対応表')
    flag = d.is_practice.astype(str).str.upper().eq('FALSE')
    d = d[flag & d.song_type.isin(['common', 'random_train', 'random_test'])].copy()
    assert not d.duplicated(['participant_id', 'song_id']).any()
    assert d.song_id.isin(mapping['修正後']).all()
    d['filename'] = d.song_id.str.rsplit('__', n=1).str[-1]
    d['press'] = d.has_press.astype(str).str.upper().eq('TRUE')
    d[TARGETS] = d[TARGETS].apply(pd.to_numeric, errors='raise')

    w = pd.read_csv(ROOT / 'datas/acoustic_features_fixed4sec_step0_1sec_experiment60_2026-11-19.csv')
    cols = [c for c in w.columns if c not in ['filename', 'window_start_sec', 'window_end_sec', 'window_sec']]
    assert len(cols) == 41

    tiles = w.loc[np.isclose(w.window_start_sec.to_numpy()[:, None], np.arange(0, 32, 4)).any(axis=1)].copy()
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
    ends_tensor = np.stack([windows[name]['window_end_sec'].to_numpy(dtype=float) for name in song_names], axis=0)

    selected_idx = {}
    errors = []
    for _, row in d[d.press].iterrows():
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

    return acoustic82, acoustic41, d, w, cols, song_names, win_raw_tensor, starts_tensor, ends_tensor, selected_idx, max(errors)


def build_loo_seg_z(g, song_to_pos, win_tensor, starts_tensor, selected_idx, tk):
    press_rows = g[g.press]
    n_press = len(press_rows)
    if n_press == 0:
        return np.zeros(len(g), dtype=float)

    press_vecs = {
        row.filename: win_tensor[song_to_pos[row.filename], selected_idx[(row.participant_id, row.filename)]]
        for _, row in press_rows.iterrows()
    }
    sum_all = np.sum(list(press_vecs.values()), axis=0)
    d_all, _ = compute_catalogue_distances_and_topidx(sum_all / n_press, win_tensor, starts_tensor, tk)
    z_all = zscore(d_all)

    out = np.zeros(len(g), dtype=float)
    for pos_in_g, fname in enumerate(g.filename):
        if fname not in press_vecs:
            out[pos_in_g] = z_all[song_to_pos[fname]]
        elif n_press >= 2:
            prof_loo = (sum_all - press_vecs[fname]) / (n_press - 1)
            d_loo, _ = compute_catalogue_distances_and_topidx(prof_loo, win_tensor, starts_tensor, tk)
            out[pos_in_g] = zscore(d_loo)[song_to_pos[fname]]
        else:
            out[pos_in_g] = 0.0
    return out


def eval_preview_windows(idxs, starts_song, ends_song, true_s, true_e):
    """選ばれた非重複窓インデックス列（1..5窓）の試聴区間提示性能を評価する。"""
    j0 = idxs[0]
    ov1 = overlap_sec(starts_song[j0], ends_song[j0], true_s, true_e)
    near1 = float(abs(ends_song[j0] - true_e) <= 2.0)
    near3 = float(any(abs(ends_song[j] - true_e) <= 2.0 for j in idxs[:3]))
    near5 = float(any(abs(ends_song[j] - true_e) <= 2.0 for j in idxs[:5]))
    return ov1, float(ov1 >= 2.0), float(ov1 == 0.0), near1, near3, near5


def main():
    (
        acoustic82, acoustic41, d, w, cols, song_names,
        win_raw_tensor, starts_tensor, ends_tensor, selected_idx, max_err,
    ) = load_inputs()
    song_to_pos = {name: i for i, name in enumerate(song_names)}
    users = np.array(sorted(d.participant_id.unique()))
    common = sorted(d.loc[d.song_type.eq('common'), 'filename'].unique())

    X82 = acoustic82.to_numpy(dtype=float)
    X41 = acoustic41.to_numpy(dtype=float)
    W_ALL = w[cols].to_numpy(dtype=float)
    n_songs, n_win, _ = win_raw_tensor.shape

    rec_rows = []
    prev_rows = []
    delta_params = []
    manifest_folds = []

    # 一様ランダム基準（固定seedで各曲から非重複5窓を1回引くのではなく、全281窓での理論期待値＋代表5窓）
    # 再現性のある比較基準として「曲内等間隔5窓（2, 8, 14, 20, 26秒開始；最上位は中央14〜18秒）」も用意
    mid_order_starts = np.array([14.0, 8.0, 20.0, 2.0, 26.0])
    fixed_mid_idxs = [
        [int(np.argmin(np.abs(starts_tensor[i] - s))) for s in mid_order_starts]
        for i in range(n_songs)
    ]

    splits = KFold(5, shuffle=True, random_state=SEED)

    for fold, (tr, te) in enumerate(splits.split(users), 1):
        train = d[d.participant_id.isin(users[tr])]
        test = d[d.participant_id.isin(users[te])]
        means = train.groupby('filename')[IMP].mean().loc[song_names].to_numpy(dtype=float)

        # 1. 曲全体の印象モデル（exp029同一）
        imp82 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X82, means)
        pred82 = imp82.predict(X82)
        song_scaler = StandardScaler().fit(pred82)
        x = pd.DataFrame(song_scaler.transform(pred82), index=song_names, columns=IMP)
        z = pd.DataFrame(np.c_[np.ones(len(x)), x], index=song_names, columns=['intercept'] + IMP)

        # 2. 窓用の印象写像（41平均特徴量 → 8印象）
        imp41 = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X41, means)
        win_imp_raw = imp41.predict(win_raw_tensor.reshape(-1, 41)).reshape(n_songs, n_win, len(IMP))

        # 2a. カタログ標準化済み8印象テンソル（距離計算用）
        imp_win_scaler = StandardScaler().fit(win_imp_raw.reshape(-1, len(IMP)))
        win_imp_z = imp_win_scaler.transform(win_imp_raw.reshape(-1, len(IMP))).reshape(n_songs, n_win, len(IMP))

        # 2b. 曲全体の尺度に合わせた8印象テンソル（階層回帰の個人重み theta_u を直接窓に適用するため）
        win_imp_songscale = song_scaler.transform(win_imp_raw.reshape(-1, len(IMP))).reshape(n_songs, n_win, len(IMP))

        # 2c. 曲内差分印象テンソル（窓の8印象 − その曲の全窓平均8印象 → カタログ全体で標準化）
        song_win_mean = win_imp_raw.mean(axis=1, keepdims=True)
        win_delta_raw = win_imp_raw - song_win_mean
        delta_scaler = StandardScaler().fit(win_delta_raw.reshape(-1, len(IMP)))
        win_delta_z = delta_scaler.transform(win_delta_raw.reshape(-1, len(IMP))).reshape(n_songs, n_win, len(IMP))

        # 2d. 生音響41次元標準化（比較用）
        raw_scaler = StandardScaler().fit(W_ALL)
        win_raw_z = raw_scaler.transform(win_raw_tensor.reshape(-1, 41)).reshape(n_songs, n_win, 41)

        # 3. ベースライン階層回帰（exp029）
        base_groups = [
            (z.loc[g.filename].to_numpy(), g.like_dislike.to_numpy(float))
            for _, g in train.groupby('participant_id')
        ]
        beta_base, dv_base, noise_base, _ = fit_hierarchy(base_groups)
        sequence = order_songs(x, common)

        # 4. 区間差分印象距離の統合階層回帰（k=1, 3, 5）
        delta_models = {}
        for tk in TOPK_LIST:
            j_groups = []
            for _, g in train.groupby('participant_id'):
                seg_z = build_loo_seg_z(g, song_to_pos, win_delta_z, starts_tensor, selected_idx, tk)
                zg = np.c_[z.loc[g.filename].to_numpy(), seg_z]
                j_groups.append((zg, g.like_dislike.to_numpy(float)))
            beta_j, dv_j, noise_j, obj_j = fit_hierarchy_joint(j_groups)
            delta_models[tk] = (beta_j, dv_j, noise_j)
            delta_params.append(
                dict(
                    fold=fold, topk=tk,
                    beta_seg=float(beta_j[-1]),
                    sd_seg=float(np.sqrt(dv_j[-1])),
                    noise_var=float(noise_j),
                    objective=float(obj_j),
                )
            )

        # 5. テスト参加者での評価（Part 1: 曲推薦, Part 2: 試聴区間提示）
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
                theta_u = adapt(z_sup, ys, beta_base, dv_base, noise_base)
                base_score = z_cand @ theta_u

                sup_df = by.loc[support]
                pressed = sup_df[sup_df.press]
                avail = len(pressed) > 0

                # 個人階層回帰の窓スコア（押下なしでも使える！低いほど「好き」予測）
                # shape: (n_songs, n_win)
                win_pred_u = theta_u[0] + np.tensordot(win_imp_songscale, theta_u[1:], axes=([2], [0]))

                # 候補曲の「最高スコア非重複上位k窓」の平均予測（押下不要モデル）
                bestwin_scores = {}
                bestwin_top5_by_song = {}
                for pos_s in cand_pos:
                    bestwin_top5_by_song[pos_s] = select_topk_nonoverlap_indices(win_pred_u[pos_s], starts_tensor[pos_s], 5)
                for tk in TOPK_LIST:
                    sc_bw = np.array([
                        float(np.mean(win_pred_u[pos_s, bestwin_top5_by_song[pos_s][:tk]]))
                        for pos_s in cand_pos
                    ])
                    bestwin_scores[tk] = sc_bw

                scores = {
                    '階層回帰': base_score,
                    '階層回帰＋最高スコア窓(k=5,ブレンド)': (1.0 - BLEND_ALPHA) * base_score + BLEND_ALPHA * bestwin_scores[5],
                }

                if avail:
                    press_rows = g[g.filename.isin(pressed.filename)]
                    # プロフィール算出
                    imp_prof = np.vstack([
                        win_imp_z[song_to_pos[r.filename], selected_idx[(r.participant_id, r.filename)]]
                        for _, r in press_rows.iterrows()
                    ]).mean(axis=0)
                    delta_prof = np.vstack([
                        win_delta_z[song_to_pos[r.filename], selected_idx[(r.participant_id, r.filename)]]
                        for _, r in press_rows.iterrows()
                    ]).mean(axis=0)
                    raw_prof = np.vstack([
                        win_raw_z[song_to_pos[r.filename], selected_idx[(r.participant_id, r.filename)]]
                        for _, r in press_rows.iterrows()
                    ]).mean(axis=0)

                    # 印象空間の上位5窓 & 区間差分の上位5窓 & 生音響の上位5窓
                    _, imp_top5 = compute_catalogue_distances_and_topidx(imp_prof, win_imp_z, starts_tensor, 5)
                    _, raw_top5 = compute_catalogue_distances_and_topidx(raw_prof, win_raw_z, starts_tensor, 5)

                    # (b) 候補曲内の「印象プロフィールに最も近い上位k窓」の8印象を個人階層回帰 theta_u で評価＆ブレンド
                    for tk in TOPK_LIST:
                        matched_imp_score = np.array([
                            float(np.mean(win_pred_u[pos_s, imp_top5[pos_s][:tk]]))
                            for pos_s in cand_pos
                        ])
                        scores[f'最寄り窓印象評価(ブレンド,k={tk})'] = (1.0 - BLEND_ALPHA) * base_score + BLEND_ALPHA * matched_imp_score

                    # (a) 区間差分印象距離の統合階層回帰（重み学習）
                    delta_top5 = None
                    for tk in TOPK_LIST:
                        d_cat, d_idx = compute_catalogue_distances_and_topidx(delta_prof, win_delta_z, starts_tensor, tk)
                        if tk == 5:
                            delta_top5 = d_idx
                        seg_z_sup = build_loo_seg_z(
                            g[g.filename.isin(support)].set_index('filename', drop=False).loc[support],
                            song_to_pos, win_delta_z, starts_tensor, selected_idx, tk,
                        )
                        seg_z_cand = zscore(d_cat)[cand_pos]
                        beta_j, dv_j, noise_j = delta_models[tk]
                        theta_j = adapt(np.c_[z_sup, seg_z_sup], ys, beta_j, dv_j, noise_j)
                        scores[f'階層回帰＋区間差分距離(重み学習,k={tk})'] = np.c_[z_cand, seg_z_cand] @ theta_j

                    # Part 2: 候補曲のうち「実際にテスト参加者が押下した曲」で試聴区間提示を評価
                    cand_press_rows = by.loc[cand]
                    cand_press_rows = cand_press_rows[cand_press_rows.press]
                    for _, crow in cand_press_rows.iterrows():
                        pos_s = song_to_pos[crow.filename]
                        ts = float(crow.selected_segment_start_sec)
                        te_sec = float(crow.selected_segment_end_sec)
                        st_s = starts_tensor[pos_s]
                        en_s = ends_tensor[pos_s]

                        preview_methods = {
                            '固定等間隔(中央基準)': fixed_mid_idxs[pos_s],
                            '生音響距離(exp035)': raw_top5[pos_s],
                            '印象空間距離(exp045)': imp_top5[pos_s],
                            '区間差分印象距離(exp046)': delta_top5[pos_s],
                            '個人階層回帰の最高スコア窓': bestwin_top5_by_song[pos_s],
                        }
                        for pmethod, idxs in preview_methods.items():
                            ov1, ov2, ov0, n1, n3, n5 = eval_preview_windows(idxs, st_s, en_s, ts, te_sec)
                            prev_rows.append(
                                dict(
                                    fold=fold, m=m, method=pmethod,
                                    overlap1=ov1, ge2=ov2, zero=ov0,
                                    near1=n1, near3=n3, near5=n5,
                                    ge4sec=bool(te_sec >= 4.0),
                                )
                            )

                for model_name, sc in scores.items():
                    ev = evaluate(yt, sc)
                    rec_rows.append(
                        dict(fold=fold, m=m, model=model_name, available=avail, ndcg=ev['ndcg'], top5=ev['top5_rating'])
                    )

        manifest_folds.append(dict(fold=fold, train_users=len(tr), test_users=len(te)))
        print(f'[exp046] fold {fold} completed', flush=True)

    rec_df = pd.DataFrame(rec_rows)
    prev_df = pd.DataFrame(prev_rows)
    dp_df = pd.DataFrame(delta_params)

    # Part 1 集計・検定
    avail_df = rec_df[rec_df.available].copy()
    rec_metrics = avail_df.groupby(['m', 'model'])[['ndcg', 'top5']].mean().reset_index()
    rec_folds = avail_df.groupby(['fold', 'm', 'model'])[['ndcg', 'top5']].mean().reset_index()

    compare_models = [
        '階層回帰＋最高スコア窓(k=5,ブレンド)',
        '最寄り窓印象評価(ブレンド,k=1)',
        '最寄り窓印象評価(ブレンド,k=3)',
        '最寄り窓印象評価(ブレンド,k=5)',
        '階層回帰＋区間差分距離(重み学習,k=1)',
        '階層回帰＋区間差分距離(重み学習,k=3)',
        '階層回帰＋区間差分距離(重み学習,k=5)',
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
                    task='曲推薦',
                    model='対応Wilcoxon',
                    comparison=f'初期{m}曲: {cname} − 階層回帰',
                    m=m,
                    coefficient=float(diff.mean()),
                    statistic=float(stat),
                    p_value=float(p),
                    n=int(mask.sum()),
                )
            )
    tests_df = pd.DataFrame(tests)
    tests_df['p_adjusted'] = holm_adjust(tests_df['p_value'].to_numpy())
    tests_df['adjustment_method'] = 'Holm法（21比較）'

    # Part 2 試聴区間提示の集計（全押下試行 & 4秒以上押下試行）
    prev_all = prev_df.groupby(['m', 'method'])[['overlap1', 'ge2', 'zero', 'near1', 'near3', 'near5']].mean().reset_index()
    prev_all['subset'] = '全押下試行'
    prev_ge4 = prev_df[prev_df.ge4sec].groupby(['m', 'method'])[['overlap1', 'ge2', 'zero', 'near1', 'near3', 'near5']].mean().reset_index()
    prev_ge4['subset'] = '4秒以上押下'
    prev_summary = pd.concat([prev_all, prev_ge4], ignore_index=True)

    # Part 2 の検定（初期10曲・全押下試行で、固定等間隔に対する各手法の平均重複差：試行単位Wilcoxon + Holm補正）
    prev_tests = []
    sub_p10 = prev_df[prev_df.m == 10]
    base_ov = sub_p10[sub_p10.method == '固定等間隔(中央基準)'].overlap1.to_numpy()
    for pm in ['生音響距離(exp035)', '印象空間距離(exp045)', '区間差分印象距離(exp046)', '個人階層回帰の最高スコア窓']:
        cand_ov = sub_p10[sub_p10.method == pm].overlap1.to_numpy()
        diff = cand_ov - base_ov
        stat, p = wilcoxon(diff) if np.any(diff != 0) else (0.0, 1.0)
        prev_tests.append(
            dict(
                task='試聴区間提示(初期10曲)',
                model='対応Wilcoxon(試行単位・探索的)',
                comparison=f'初期10曲: {pm} − 固定等間隔(中央基準) 平均重複秒数',
                m=10,
                coefficient=float(diff.mean()),
                statistic=float(stat),
                p_value=float(p),
                n=int(len(diff)),
            )
        )
    pt_df = pd.DataFrame(prev_tests)
    pt_df['p_adjusted'] = holm_adjust(pt_df['p_value'].to_numpy())
    pt_df['adjustment_method'] = 'Holm法（4比較）'

    stat_all = pd.concat([tests_df, pt_df], ignore_index=True)

    # CSV 保存
    rec_metrics.to_csv(OUT / 'recommendation_metrics.csv', index=False)
    rec_folds.to_csv(OUT / 'fold_scores.csv', index=False)
    prev_summary.to_csv(OUT / 'preview_metrics.csv', index=False)
    dp_df.to_csv(OUT / 'delta_hierarchy_params.csv', index=False)
    stat_all.to_csv(OUT / 'statistics.csv', index=False)

    run_dir = ROOT / 'outputs/exp046' / datetime.now().strftime('%Y%m%dT%H%M%S')
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'manifest.json').write_text(
        json.dumps(
            dict(
                seed=SEED,
                support_ks=list(SUPPORT_KS),
                topk_list=list(TOPK_LIST),
                blend_alpha=BLEND_ALPHA,
                min_gap_sec=MIN_GAP_SEC,
                max_match_error=max_err,
                n_preview_trials_by_m=prev_df[prev_df.method == '固定等間隔(中央基準)'].groupby('m').size().to_dict(),
                folds=manifest_folds,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )

    print('\n=== Part 1: Recommendation Summary (available users) ===')
    print(rec_metrics.to_string(index=False))
    print('\n=== Part 1: Delta Hierarchy Params (5-fold mean) ===')
    print(dp_df.groupby('topk')[['beta_seg', 'sd_seg', 'noise_var']].mean().to_string())
    print('\n=== Part 2: Preview Segment Evaluation (全押下試行) ===')
    print(prev_all.to_string(index=False))
    print('\n=== Part 2: Preview Segment Evaluation (4秒以上押下) ===')
    print(prev_ge4.to_string(index=False))
    print('\n=== Statistical Tests ===')
    print(stat_all[['task', 'comparison', 'coefficient', 'p_value', 'p_adjusted', 'n']].to_string(index=False))


if __name__ == '__main__':
    main()
