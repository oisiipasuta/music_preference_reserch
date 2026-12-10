"""好み区間ベースの楽曲推薦システム向け共通データ・評価基盤。

複数の実験および今後の1,728曲対応プロトタイプで再利用する処理をまとめる。
- 標準ライブラリによるXLSX読み込み
- 選択理由（selection_reason）のパースと要素別個人重み算出
- 楽曲ファイル名からの3軸設計条件（和声・メロディ・リズム）のパース
- 41音響特徴量の要素グループ定義とグループ重み付きコサイン類似度
- 階層回帰・評価指標（NDCG@5・上位5曲平均評点）・Holm多重比較補正
"""
from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

IMP_COLS = [
    'bright_dark', 'smooth_rough', 'rich_thin', 'clear_muddy',
    'intense_calm', 'heavy_light', 'soft_hard', 'thick_thin',
]
TARGET_COLS = IMP_COLS + ['like_dislike']

# 選択理由チェックボックスの正規ラベルと内部キー
REASON_MAP = {
    'melody': 'メロディが心地よかった',
    'rhythm': 'リズムが心地よかった',
    'harmony': '音の重なりや響きが良かった',
    'timbre': '音色が好みだった',
    'progression': '展開が印象的だった',
    'novelty': '意外性や新鮮さがあった',
    'emotion': '感情的に強く惹かれた',
    'calm': '落ち着きや安定感があった',
}

# 41音響特徴量の3要素グループ（リズム / 和声・メロディ / 音色）
FEATURE_GROUPS = {
    'rhythm': ['rms', 'low_peaks', 'middle_peaks', 'high_peaks', 'super_high_peaks'],
    'harmony_melody': [
        'chroma_mean_C', 'chroma_mean_C_sharp', 'chroma_mean_D', 'chroma_mean_D_sharp',
        'chroma_mean_E', 'chroma_mean_F', 'chroma_mean_F_sharp', 'chroma_mean_G',
        'chroma_mean_G_sharp', 'chroma_mean_A', 'chroma_mean_A_sharp', 'chroma_mean_B',
    ],
    'timbre': [
        'spectral_centroids', 'spectral_bandwidth', 'spectral_rolloff', 'zcr',
        *[f'mfcc_{i}' for i in range(20)],
    ],
}
GROUP_NAMES = ('rhythm', 'harmony_melody', 'timbre')


def read_xlsx_sheet(xlsx_path, sheet_name):
    """openpyxlに依存せずXLSXの指定シートをDataFrameとして読み込む。"""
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


def parse_selection_reasons(series):
    """selection_reason列から8種の正規選択理由を0/1列へ展開する。"""
    out = {f'reason_{k}': np.zeros(len(series), dtype=int) for k in REASON_MAP}
    for i, val in enumerate(series):
        if pd.isna(val):
            continue
        main_part = str(val).split(' / ')[0]
        for key, jp_label in REASON_MAP.items():
            if jp_label in main_part:
                out[f'reason_{key}'][i] = 1
    return pd.DataFrame(out, index=series.index)


def compute_user_element_weights(press_df, smooth=1.0):
    """ユーザの押下試行群の選択理由頻度から3要素重み (rhythm, harmony_melody, timbre) を返す。
    - rhythm: リズムが心地よかった
    - harmony_melody: メロディが心地よかった + 音の重なりや響きが良かった（平均）
    - timbre: 音色が好みだった
    平滑化係数 smooth により、押下数が少ない場合でも極端な0重みを防ぐ。
    """
    if len(press_df) == 0:
        return np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=float)
    c_r = float(press_df['reason_rhythm'].sum())
    c_hm = 0.5 * float(press_df['reason_melody'].sum() + press_df['reason_harmony'].sum())
    c_t = float(press_df['reason_timbre'].sum())
    raw = np.array([c_r + smooth, c_hm + smooth, c_t + smooth], dtype=float)
    return raw / raw.sum()


def parse_design_conditions(filenames):
    """楽曲ファイル名（例: 4563中_山型6_shuffle大）から和声・メロディ・リズム条件を抽出する。"""
    rows = []
    for f in filenames:
        parts = str(f).split('_')
        if len(parts) != 3:
            raise ValueError(f'3要素形式でない楽曲名です: {f}')
        rows.append(dict(filename=f, cond_harmony=parts[0], cond_melody=parts[1], cond_rhythm=parts[2]))
    return pd.DataFrame(rows).set_index('filename')


def get_feature_group_indices(cols):
    """41特徴量列名リストに対する3要素グループの列インデックス辞書を返す。"""
    col_to_idx = {c: i for i, c in enumerate(cols)}
    idx_map = {g: np.array([col_to_idx[c] for c in names], dtype=int) for g, names in FEATURE_GROUPS.items()}
    total = sum(len(v) for v in idx_map.values())
    assert total == len(cols), f'特徴量グループ定義の合計({total})が列数({len(cols)})と一致しません'
    return idx_map


def normalize_rows(mat):
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.where(norms > 1e-12, norms, 1.0)


def zscore(a):
    sd = float(np.std(a))
    return (a - float(np.mean(a))) / (sd if sd > 1e-12 else 1.0)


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


def fit_hierarchy(groups):
    """exp029と同一のGaussian経験ベイズ階層回帰。"""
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


def evaluate_ranking(y, score):
    """低いスコアほど高順位（1が好き、利得=7-評点、同点は正確平均）。"""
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


def load_experiment60_bundle(root):
    """本番60曲・92名のデータ、4秒窓特徴量、選択理由、設計条件を一括ロード・検証する。"""
    root = Path(root)
    book = root / 'datas/本実験データ_92名 (1).xlsx'
    d = read_xlsx_sheet(book, '除外後データ')
    mapping = read_xlsx_sheet(book, '楽曲名の対応表')
    flag = d.is_practice.astype(str).str.upper().eq('FALSE')
    d = d[flag & d.song_type.isin(['common', 'random_train', 'random_test'])].copy()
    assert not d.duplicated(['participant_id', 'song_id']).any()
    assert d.song_id.isin(mapping['修正後']).all()
    d['filename'] = d.song_id.str.rsplit('__', n=1).str[-1]
    d['press'] = d.has_press.astype(str).str.upper().eq('TRUE')
    d[TARGET_COLS] = d[TARGET_COLS].apply(pd.to_numeric, errors='raise')
    assert d[TARGET_COLS].isin(range(1, 8)).all().all()

    reasons_df = parse_selection_reasons(d['selection_reason'])
    d = pd.concat([d, reasons_df], axis=1)

    w = pd.read_csv(root / 'datas/acoustic_features_fixed4sec_step0_1sec_experiment60_2026-11-19.csv')
    cols = [c for c in w.columns if c not in ['filename', 'window_start_sec', 'window_end_sec', 'window_sec']]
    assert len(cols) == 41 and set(w.filename) == set(d.filename)
    assert not w.duplicated(['filename', 'window_start_sec', 'window_end_sec']).any()
    assert np.isfinite(w[cols].to_numpy()).all()

    song_names = sorted(d.filename.unique())
    cond_df = parse_design_conditions(song_names)
    d = d.merge(cond_df.reset_index(), on='filename', how='left')

    tiles = w.loc[np.isclose(w.window_start_sec.to_numpy()[:, None], np.arange(0, 32, 4)).any(axis=1)].copy()
    assert tiles.groupby('filename').size().eq(8).all()
    mean41 = tiles.groupby('filename')[cols].mean().loc[song_names]
    var41 = tiles.groupby('filename')[cols].var(ddof=0).loc[song_names]
    acoustic82 = pd.concat([mean41.add_suffix('__mean'), var41.add_suffix('__var')], axis=1)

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

    return dict(
        trials=d,
        windows_df=w,
        cols=cols,
        song_names=song_names,
        cond_df=cond_df,
        acoustic41=mean41,
        acoustic82=acoustic82,
        win_raw_tensor=win_raw_tensor,
        starts_tensor=starts_tensor,
        ends_tensor=ends_tensor,
        selected_idx=selected_idx,
        max_match_error=max(errors),
    )
