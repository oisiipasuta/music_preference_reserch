"""
実験ID: exp025 / 実験名: 音源特徴量による楽曲印象予測
目的・仮説: 32秒内の音響特徴量の平均・分散から楽曲別の平均評点を予測する。
特徴量・前処理: 台帳の本実験XLSXと2026-11-19固定4秒窓CSV。
  0,4,...,28秒開始の8窓、41列の平均と母分散(ddof=0)、計82変数。
  本番60曲、練習除外、押下なしを含む。標準化は学習分割内のみ。
モデル・評価: 項目別StandardScaler+Ridge、alpha=10**(-3,...,5)の17点。
  楽曲1行の外側5分割・内側4分割の入れ子CV、乱数42/43。
  MAEでalpha選択。平均予測とMAE・Spearman相関を比較。曲は等重み。
出力: 同フォルダのresult.md/statistics.csv/pictures/models、曲別集計CSV。
  中間情報はoutputs/exp025/<実行ID>/。原データ・参加者個票は出力しない。
実行結果: 60曲・2760試行、82変数、外側45評価。9項目とも平均予測よりMAE低下。
  bright_dark: 分割MAE=0.1734, 0.1762, 0.1293, 0.1282, 0.2221; 平均=0.1658; SD=0.0390; 分割alpha=10, 31.62, 10, 10, 3.162
  smooth_rough: 分割MAE=0.1877, 0.1169, 0.1473, 0.1643, 0.1650; 平均=0.1562; SD=0.0263; 分割alpha=31.62, 31.62, 10, 31.62, 10
  rich_thin: 分割MAE=0.1325, 0.0774, 0.0876, 0.1720, 0.1343; 平均=0.1208; SD=0.0385; 分割alpha=100, 100, 100, 10, 100
  clear_muddy: 分割MAE=0.1390, 0.1187, 0.1198, 0.1347, 0.1604; 平均=0.1345; SD=0.0170; 分割alpha=31.62, 31.62, 100, 100, 100
  intense_calm: 分割MAE=0.1626, 0.2151, 0.2417, 0.2033, 0.1865; 平均=0.2018; SD=0.0298; 分割alpha=1, 1, 10, 31.62, 1
  heavy_light: 分割MAE=0.1445, 0.1631, 0.1859, 0.1113, 0.1726; 平均=0.1555; SD=0.0289; 分割alpha=100, 100, 100, 31.62, 31.62
  soft_hard: 分割MAE=0.1545, 0.1546, 0.1259, 0.2142, 0.1747; 平均=0.1648; SD=0.0326; 分割alpha=100, 31.62, 100, 31.62, 100
  thick_thin: 分割MAE=0.1037, 0.0907, 0.0906, 0.1455, 0.1065; 平均=0.1074; SD=0.0225; 分割alpha=316.2, 100, 316.2, 100, 100
  like_dislike: 分割MAE=0.1953, 0.2053, 0.2089, 0.2075, 0.1132; 平均=0.1860; SD=0.0411; 分割alpha=100, 100, 100, 31.62, 31.62
  全曲再学習alphaと集約指標はmetrics.csv。これは平均評点への開発時評価であり、未知参加者や独立データへの性能ではない。
"""
from pathlib import Path
from datetime import datetime
import json
import platform
import joblib
import numpy as np
import pandas as pd
import scipy
from scipy.stats import spearmanr
import sklearn
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
TARGETS = ['bright_dark', 'smooth_rough', 'rich_thin', 'clear_muddy',
           'intense_calm', 'heavy_light', 'soft_hard', 'thick_thin', 'like_dislike']
LABELS = dict(zip(TARGETS, ['明るい／暗い', '滑らか／粗い', '豊か／貧弱', '澄んだ／濁った', '激しい／穏やか', '重い／軽い', '柔らかい／硬い', '厚い／薄い', '好き／嫌い']))
ALPHAS = np.logspace(-3, 5, 17)


def search():
    return GridSearchCV(make_pipeline(StandardScaler(), Ridge()),
        {'ridge__alpha': ALPHAS}, scoring='neg_mean_absolute_error',
        cv=KFold(4, shuffle=True, random_state=43), n_jobs=1, error_score='raise')


def load_data():
    book = ROOT / 'datas/本実験データ_92名 (1).xlsx'
    d = pd.read_excel(book, sheet_name='除外後データ')
    mapping = pd.read_excel(book, sheet_name='楽曲名の対応表')
    flag = d.is_practice.astype(str).str.upper().eq('FALSE')
    d = d.loc[flag & d.song_type.isin(['common', 'random_train', 'random_test'])].copy()
    assert not d.duplicated(['participant_id', 'song_id']).any()
    assert d.song_id.isin(mapping['修正後']).all()
    assert d.audio_duration_sec.eq(32).all() and d.playback_completion_ratio.eq(1).all()
    d['filename'] = d.song_id.str.rsplit('__', n=1).str[-1]
    assert d.filename.nunique() == d.song_id.nunique() == 60
    d[TARGETS] = d[TARGETS].apply(pd.to_numeric, errors='raise')
    assert d[TARGETS].isin(range(1, 8)).all().all(), '評定欠測・範囲外を確認してください'
    y = d.groupby('filename')[TARGETS].mean().sort_index()
    counts = d.groupby('filename')[TARGETS].count().add_suffix('__n')
    w = pd.read_csv(ROOT / 'datas/acoustic_features_fixed4sec_step0_1sec_experiment60_2026-11-19.csv')
    features = [c for c in w if c not in ['filename', 'window_start_sec', 'window_end_sec', 'window_sec']]
    assert len(features) == 41 and set(w.filename) == set(y.index)
    assert not w.duplicated(['filename', 'window_start_sec', 'window_end_sec']).any()
    assert np.isfinite(w[features].to_numpy()).all()
    assert np.allclose(w.window_sec, 4)
    tiles = w.loc[np.isclose(w.window_start_sec.to_numpy()[:, None], np.arange(0, 32, 4)).any(axis=1)].copy()
    assert tiles.groupby('filename').size().eq(8).all()
    assert np.allclose(tiles.window_end_sec, tiles.window_start_sec + 4)
    g = tiles.groupby('filename')[features]
    x = g.mean().add_suffix('__mean').join(g.var(ddof=0).add_suffix('__var')).loc[y.index]
    assert x.shape == (60, 82) and np.isfinite(x.to_numpy()).all()
    return x, y, counts, len(d)


def main():
    (OUT / 'pictures').mkdir(exist_ok=True)
    (OUT / 'models').mkdir(exist_ok=True)
    run = ROOT / 'outputs/exp025' / datetime.now().strftime('%Y%m%dT%H%M%S')
    run.mkdir(parents=True)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    for font in ['Hiragino Sans', 'Hiragino Kaku Gothic ProN', 'Noto Sans CJK JP']:
        if font in fonts:
            plt.rcParams['font.family'] = font
            break
    plt.rcParams['axes.unicode_minus'] = False
    x, y, counts, n = load_data()
    x.join(y).join(counts).to_csv(OUT / 'song_summary.csv')
    folds = list(KFold(5, shuffle=True, random_state=42).split(x))
    scores, predictions, coefs, summaries = [], [], [], []
    importance = {}
    for target in TARGETS:
        pred = np.empty(len(x)); base = np.empty(len(x)); fold_ids = np.empty(len(x), dtype=int)
        abs_coefs = []
        for fold, (train, test) in enumerate(folds, 1):
            fit = search().fit(x.iloc[train], y[target].iloc[train])
            pred[test] = fit.predict(x.iloc[test])
            base[test] = y[target].iloc[train].mean()
            fold_ids[test] = fold
            mae = mean_absolute_error(y[target].iloc[test], pred[test])
            baseline = mean_absolute_error(y[target].iloc[test], base[test])
            scores.append(dict(target=target, fold=fold, n_train=len(train), n_test=len(test),
                mae=mae, baseline_mae=baseline, alpha=fit.best_params_['ridge__alpha']))
            coef = fit.best_estimator_.named_steps['ridge'].coef_
            abs_coefs.append(np.abs(coef))
            for name, value in zip(x.columns, coef):
                coefs.append(dict(model='Ridge', target=target, fold=fold, term=name,
                    coefficient=value, statistic=np.nan, p_value=np.nan,
                    note='標準化入力の係数。正則化・選択を含むため係数検定なし'))
        importance[target] = np.mean(abs_coefs, axis=0)
        summaries.append(dict(target=target, mae=mean_absolute_error(y[target], pred),
            baseline_mae=mean_absolute_error(y[target], base),
            spearman=spearmanr(y[target], pred).statistic,
            baseline_spearman=spearmanr(y[target], base).statistic))
        predictions.extend(dict(filename=name, target=target, fold=int(fold_ids[i]),
            observed=y[target].iloc[i], predicted=pred[i], baseline=base[i]) for i, name in enumerate(x.index))
        final = search().fit(x, y[target])
        joblib.dump(dict(pipeline=final.best_estimator_, features=list(x.columns), target=target,
            window_starts=list(range(0, 32, 4)), variance_ddof=0), OUT / 'models' / (target + '.joblib'))
        summaries[-1]['final_alpha'] = final.best_params_['ridge__alpha']
    scores = pd.DataFrame(scores); summary = pd.DataFrame(summaries)
    scores.to_csv(OUT / 'fold_scores.csv', index=False)
    summary.to_csv(OUT / 'metrics.csv', index=False)
    pd.DataFrame(predictions).to_csv(OUT / 'oof_predictions.csv', index=False)
    pd.DataFrame(coefs).to_csv(OUT / 'statistics.csv', index=False)
    pd.DataFrame(importance, index=x.columns).to_csv(OUT / 'feature_importance.csv')
    fig, axes = plt.subplots(3, 3, figsize=(16, 16))
    for ax, target in zip(axes.flat, TARGETS):
        s = scores.loc[scores.target.eq(target)]
        ax.plot(s.fold, s.mae, 'o-', label='Ridge回帰')
        ax.plot(s.fold, s.baseline_mae, 'o--', label='学習曲の平均予測')
        ax.set(title=f'{LABELS[target]}\n平均MAE={s.mae.mean():.3f}、標準偏差={s.mae.std(ddof=1):.3f}',
               xlabel='評価分割', ylabel='平均絶対誤差（評点）', xticks=range(1, 6))
        ax.legend()
    fig.suptitle('楽曲単位の外側5分割評価（小さいほど良い）')
    fig.tight_layout(rect=(0, 0, 1, .97)); fig.savefig(OUT / 'pictures/mae_scores.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(3, 3, figsize=(20, 19))
    for ax, target in zip(axes.flat, TARGETS):
        imp = pd.Series(importance[target], index=x.columns).nlargest(10).sort_values()
        ax.barh(imp.index, imp.values)
        ax.locator_params(axis='x', nbins=4)
        ax.set(title=LABELS[target], xlabel='標準化係数の絶対値（外側5モデルの平均）')
    fig.suptitle('特徴量の重要度 上位10項目（因果効果・有意性を表さない）')
    fig.tight_layout(rect=(0, 0, 1, .97)); fig.savefig(OUT / 'pictures/feature_importance.png', dpi=150); plt.close(fig)
    manifest = dict(n_songs=len(x), n_trials=n, features=list(x.columns), alphas=ALPHAS.tolist(),
        outer_seed=42, inner_seed=43, python=platform.python_version(), sklearn=sklearn.__version__,
        pandas=pd.__version__, numpy=np.__version__, scipy=scipy.__version__, matplotlib=matplotlib.__version__)
    (run / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    (OUT / 'run_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    lines = ['# 楽曲印象予測の結果', '', f'本番60曲・{n}試行を曲ごとに集計。各曲8窓の41特徴量の平均・母分散、計82変数を使用した。押下なしも含む。', '',
        '楽曲単位の外側5分割、内側4分割で正則化強度を選択。下記は外側の未学習曲への予測をまとめた値。', '',
        '| 評定項目 | MAE | 平均予測MAE | Spearman相関 | 全曲学習alpha |', '|---|---:|---:|---:|---:|']
    for r in summaries:
        lines.append(f"| {r['target']} | {r['mae']:.3f} | {r['baseline_mae']:.3f} | {r['spearman']:.3f} | {r['final_alpha']:.4g} |")
    better = int((summary.mae < summary.baseline_mae).sum())
    lines += ['', f'平均予測よりMAEが小さい項目は9項目中{better}項目。性能は項目別に判断する。', '',
        '## 解釈と限界', '',
        '- 目的は32秒への平均評定の推定。全曲音源への印象や個人の好みを直接予測した結果ではない。',
        '- like_dislikeは印象というより平均的な好みの評定として区別する。尺度の端点は未確認のため数値の高低で解釈する。',
        '- 曲ごとの評定人数・参加者構成は異なる。曲は等重みで、同じ参加者が複数の曲を評定している。未知参加者への汎化は評価していない。',
        '- 既存の学習曲・テスト曲も今回の開発用交差検証に含める。既存実験でも分析済みの60曲であり、独立した最終テストではない。',
        '- 元の順序評定を平均して連続値として扱う。予測の丸め・1〜7への切り詰めは行わない。',
        '- 係数は相関する82変数と正則化に依存する。p値は算出せず、空欄は未検定を意味する。',
        '- 全60曲で再学習した保存モデルの性能は、上記の外側交差検証値とは区別する。追加の未使用楽曲での確認が必要。', '',
        '[分割別MAE図](pictures/mae_scores.png) · [特徴量重要度図](pictures/feature_importance.png) · [係数CSV](statistics.csv)', '',
        '[性能CSV](metrics.csv) · [分割別CSV](fold_scores.csv) · [外側予測CSV](oof_predictions.csv) · [楽曲別集計](song_summary.csv)', '']
    (OUT / 'result.md').write_text('\n'.join(lines))
    print(summary.to_string(index=False))
    print(f'Validated: {len(x)} songs, {n} trials, {x.shape[1]} features; {len(scores)} outer evaluations')


if __name__ == '__main__':
    main()
