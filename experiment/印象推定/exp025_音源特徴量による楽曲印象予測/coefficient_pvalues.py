"""
実験ID: exp025 / 実験名: Ridge係数の置換検定
目的・仮説: 曲群内の印象評点ベクトルの交換可能性の下で係数の大きさを評価する。
特徴量・前処理: analyze.load_dataと同じ60曲・82変数。群内で9項目を同時置換。
モデル・評価: 標準化+Ridge。各置換で4分割CV(seed=43)によるalpha選択をやり直す。
  19999回、seed=20261127。両側p=(極端な回数+1)/(B+1)、Benjamini–Hochberg法で738検定のFDR補正。Holm補正値も保存。
  条件付きの個別係数ゼロの検定ではない。交換可能性を仮定する探索的検定。
出力: statistics.csvに全曲モデルの係数とp値を追記、result.mdと置換設定を更新。
  元データ・予測性能・既存モデル・図は変更しない。外側係数は未検定のまま保持。
実行結果: 19999回完了。738係数中、未調整p<0.05は276個、Holm補正後p<0.05は0個。
  最小未調整p=0.00120、最小Holm補正後p=0.88560。FDR補正後p<0.05は0個、最小FDR補正後p=0.121982。作用素とGridSearchCVの一致を確認。
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from analyze import OUT, ROOT, TARGETS, ALPHAS, load_data, search

MARKER = '\n## 係数の置換検定\n'


def ridge_operator(x, alpha):
    # 列中心化後の特異値分解。標準化後係数をyの線形作用素として求める。
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    return (vt.T * (s / (s*s + alpha))) @ u.T


def operators(x):
    folds = []
    for train, test in KFold(4, shuffle=True, random_state=43).split(x):
        scaler = StandardScaler().fit(x[train])
        tr = scaler.transform(x[train]); te = scaler.transform(x[test])
        # alphaごとの予測作用素。yの平均を戻して切片を含める。
        matrices = []
        for a in ALPHAS:
            op = te @ ridge_operator(tr, a)
            op += (1 - op.sum(axis=1, keepdims=True)) / len(train)
            matrices.append(op)
        folds.append((train, test, matrices))
    scaled = StandardScaler().fit_transform(x)
    full = [ridge_operator(scaled, a) for a in ALPHAS]
    return folds, full


def selected_coefficients(y, folds, full):
    losses = np.zeros((len(ALPHAS), y.shape[1]))
    for train, test, matrices in folds:
        for i, op in enumerate(matrices):
            losses[i] += np.abs(op @ y[train] - y[test]).mean(axis=0) / len(folds)
    chosen = losses.argmin(axis=0)
    result = np.empty((full[0].shape[0], y.shape[1]))
    centered = y - y.mean(axis=0)
    for i, op in enumerate(full):
        mask = chosen == i
        if mask.any():
            result[:, mask] = op @ centered[:, mask]
    return result, chosen


def holm(p):
    order = np.argsort(p)
    corrected = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    out = np.empty_like(p); out[order] = corrected
    return out


def fdr_bh(p):
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    corrected = np.minimum(1, np.minimum.accumulate(ranked[::-1])[::-1])
    out = np.empty_like(p); out[order] = corrected
    return out


def run(n_permutations=19999, seed=20261127):
    x, y, _, _ = load_data()
    # 曲群の評定人数・参加者構成の相違を部分的に保つため、曲群内に限定する。
    d = pd.read_excel(ROOT / 'datas/本実験データ_92名 (1).xlsx', sheet_name='除外後データ',
                     usecols=['song_id', 'song_type'])
    d['filename'] = d.song_id.str.rsplit('__', n=1).str[-1]
    song_types = d.drop_duplicates(['filename', 'song_type']).set_index('filename').song_type
    assert song_types.index.is_unique
    groups = song_types.loc[x.index].to_numpy()
    group_indices = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    assert sorted(map(len, group_indices)) == [15, 15, 30]
    arr = y.to_numpy(); n_targets = len(TARGETS)
    rng = np.random.default_rng(seed)
    with threadpool_limits(limits=1):
        folds, full = operators(x.to_numpy())
        observed, chosen = selected_coefficients(arr, folds, full)
        # 最適化した作用素が実際のPipeline/GridSearchCVと一致することを確認。
        for j, target in enumerate(TARGETS):
            fitted = search().fit(x, y[target])
            assert fitted.best_params_['ridge__alpha'] == ALPHAS[chosen[j]]
            np.testing.assert_allclose(observed[:, j], fitted.best_estimator_.named_steps['ridge'].coef_, atol=1e-9)
        # 置換1件についても、正則化強度の再選択と係数を照合。
        check_y = arr[rng.permutation(len(arr)), :1]
        check_coef, check_alpha = selected_coefficients(check_y, folds, full)
        fit = search().fit(x, check_y[:, 0])
        assert fit.best_params_['ridge__alpha'] == ALPHAS[check_alpha[0]]
        np.testing.assert_allclose(check_coef[:, 0], fit.best_estimator_.named_steps['ridge'].coef_, atol=1e-9)
        exceed = np.zeros_like(observed, dtype=int)
        hist = np.zeros((len(ALPHAS), n_targets), dtype=int)
        done = 0
        while done < n_permutations:
            batch = min(250, n_permutations - done)
            ys = []
            for _ in range(batch):
                idx = np.arange(len(arr))
                for group in group_indices:
                    idx[group] = rng.permutation(group)
                # 9項目は同じ置換を適用し、評定項目間の関係を維持する。
                ys.append(arr[idx])
            perm, alpha_idx = selected_coefficients(np.concatenate(ys, axis=1), folds, full)
            perm = perm.reshape(x.shape[1], batch, n_targets)
            exceed += (np.abs(perm) >= np.abs(observed[:, None, :]) - 1e-12).sum(axis=1)
            alpha_idx = alpha_idx.reshape(batch, n_targets)
            for j in range(n_targets):
                hist[:, j] += np.bincount(alpha_idx[:, j], minlength=len(ALPHAS))
            done += batch
            if done % 2000 == 0 or done == n_permutations:
                print(f'置換完了: {done}/{n_permutations}', flush=True)
    p = (exceed + 1) / (n_permutations + 1)
    adjusted = fdr_bh(p.ravel()).reshape(p.shape)
    holm_adjusted = holm(p.ravel()).reshape(p.shape)
    rows = []
    for j, target in enumerate(TARGETS):
        for i, term in enumerate(x.columns):
            rows.append(dict(model='Ridge_coefficient_permutation', target=target, fold='full', term=term,
                coefficient=observed[i,j], statistic=abs(observed[i,j]), p_value=p[i,j],
                p_adjusted=adjusted[i,j], p_fdr_bh=adjusted[i,j], p_holm=holm_adjusted[i,j],
                adjustment='Benjamini–Hochberg法（82係数×9項目、738検定）',
                alpha=ALPHAS[chosen[j]], n_permutations=n_permutations,
                note='曲群内評点交換の完全帰無仮説。各回alpha再選択。条件付き個別効果の検定ではない'))
    result = pd.DataFrame(rows)
    path = OUT / 'statistics.csv'
    old = pd.read_csv(path)
    old = old.loc[old.model.ne('Ridge_coefficient_permutation')]
    pd.concat([old, result], ignore_index=True).to_csv(path, index=False)
    pd.DataFrame(hist, index=ALPHAS, columns=TARGETS).rename_axis('alpha').to_csv(OUT / 'permutation_alpha_counts.csv')
    info = dict(n_permutations=n_permutations, seed=seed, null='曲群内での9項目評点ベクトルの交換可能性',
        strata_sizes=sorted(map(len, group_indices)), alpha_reselected=True, adjustment_family=738, adjustment='Benjamini–Hochberg',
        minimum_p=1/(n_permutations+1), verification='観測9項目と置換1件でGridSearchCVと係数・alpha一致')
    (OUT / 'coefficient_permutation_manifest.json').write_text(json.dumps(info, ensure_ascii=False, indent=2))
    lines = [MARKER.strip(), '', f'全60曲の再学習モデルの標準化係数738個について、{n_permutations:,}回の置換検定を追加した。乱数種は{seed}。', '',
        '共通15曲・学習30曲・テスト15曲の各群内で、曲ごとの9項目の評点ベクトルを同じ置換で入れ替え、毎回4分割CVによるalpha選択からやり直す。検定統計量は係数の絶対値。両側p値は（観測以上の回数＋1）／（置換回数＋1）。全738検定にBenjamini–Hochberg法によるFDR補正を適用した。p_adjustedとp_fdr_bhがFDR補正値、p_holmは参考として残したHolm補正値。', '',
        'Benjamini–Hochberg法のFDR制御は検定間の独立性または一定の正の依存条件を前提とする。相関する特徴量・評定の下でその保証は確認していないため、探索として読む。', '',
        '帰無仮説は「各曲群内で評点ベクトルを楽曲間で交換できる」であり、他の特徴量の関連を残したまま特定係数だけが0という条件付き帰無仮説ではない。相関する特徴量の独立した効果や因果効果の有意性とは解釈しない。曲群内にも評定人数・構成の違いがあり、交換可能性は仮定のため探索的なp値として扱う。', '',
        '| 項目 | 未調整p < 0.05の係数数 | FDR補正後p < 0.05の係数数 |', '|---|---:|---:|']
    for target in TARGETS:
        z = result.loc[result.target.eq(target)]
        lines.append(f'| {target} | {int((z.p_value < .05).sum())} | {int((z.p_adjusted < .05).sum())} |')
    lines += ['', '[係数・p値CSV](statistics.csv) のmodel=`Ridge_coefficient_permutation`、fold=`full`の738行を参照。外側5モデルの係数行は未検定のまま残す。', '']
    report = OUT / 'result.md'
    text = report.read_text().split(MARKER)[0]
    text = text.replace('p値は算出せず、空欄は未検定を意味する。', '外側5モデルの係数のp値は空欄。全曲再学習モデルの置換p値は下記を参照。')
    report.write_text(text.rstrip() + '\n\n' + '\n'.join(lines))
    print(result.groupby('target')[['p_value','p_adjusted']].min().to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--permutations', type=int, default=19999)
    parser.add_argument('--seed', type=int, default=20261127)
    args = parser.parse_args()
    if args.permutations < 1:
        parser.error('--permutations must be positive')
    run(args.permutations, args.seed)
