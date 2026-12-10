"""
実験ID: exp027 / 実験名: 上限なしAIC変数増減法
目的・仮説: 楽曲内の平均・母分散82候補からAIC変数増減法で印象予測を行う。
特徴量・前処理: exp025と同じ本番60曲、4秒8窓、9項目の曲別平均評点。
  元XLSX・固定4秒CSVはexp025の入力検証を再利用。学習分割内のみ標準化。
モデル・評価: 切片からOLSのAICで全追加・削除候補を比較。変数数の任意上限なし、改善閾値1e-4。
  楽曲単位5分割(seed=42)。選択は各学習分割内。評価MAEとSpearman。
  AIC基準は固定し評価スコアで調整しないため内側CVは不要。
出力: README.md/result.md/statistics.csv/pictures、学習モデル、選択経路・性能CSV。
  一時情報はoutputs/exp027/<実行ID>/。元データ・参加者個票の出力なし。
実行結果: 正則化なし・任意上限なしで完了。選択数4〜24項。全9項目でRidgeよりMAE大。
  bright_dark: 分割MAE=0.4348, 0.2857, 0.1491, 0.3476, 0.4461; 平均=0.3327; SD=0.1219
  smooth_rough: 分割MAE=0.1364, 0.2030, 0.1396, 0.1825, 0.2734; 平均=0.1870; SD=0.0560
  rich_thin: 分割MAE=0.1941, 0.1081, 0.1410, 0.3057, 0.2122; 平均=0.1922; SD=0.0758
  clear_muddy: 分割MAE=0.1738, 0.1237, 0.1761, 0.1610, 0.1978; 平均=0.1665; SD=0.0273
  intense_calm: 分割MAE=0.2590, 0.2241, 0.3273, 0.3154, 0.3503; 平均=0.2952; SD=0.0521
  heavy_light: 分割MAE=0.2176, 0.2257, 0.1802, 0.2571, 0.1865; 平均=0.2134; SD=0.0312
  soft_hard: 分割MAE=0.1478, 0.2383, 0.1498, 0.2254, 0.3067; 平均=0.2136; SD=0.0668
  thick_thin: 分割MAE=0.1002, 0.1195, 0.1095, 0.1766, 0.0979; 平均=0.1208; SD=0.0324
  like_dislike: 分割MAE=0.2497, 0.2188, 0.2526, 0.2916, 0.1617; 平均=0.2349; SD=0.0484
  選択係数112項、FDR<0.05は86項。選択後の検定は探索値。
"""
from pathlib import Path
from datetime import datetime
import sys
import json
import joblib
import numpy as np
import pandas as pd
from scipy.stats import t, spearmanr
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'experiment/印象推定/exp025_音源特徴量による楽曲印象予測'))
from analyze import load_data, TARGETS, LABELS
OUT = Path(__file__).resolve().parent
MAX_FEATURES = None


def fit_ols(x, y, selected):
    if len(selected) + 1 >= len(y):
        return None  # 残差自由度を正に保つ、飽和モデルは除外
    a = np.column_stack([np.ones(len(x)), x[:, selected]])
    coef, _, rank, _ = np.linalg.lstsq(a, y, rcond=None)
    if rank != a.shape[1]:
        return None
    residual = y - a @ coef
    rss = residual @ residual
    n = len(y); k = len(coef)
    aic = n * (np.log(2*np.pi) + 1 + np.log(max(rss/n, np.finfo(float).tiny))) + 2*(k+1)
    return dict(coef=coef, rss=rss, aic=aic, design=a, df=n-k)


def select(x, y):
    chosen = []; current = fit_ols(x, y, chosen)
    path = [dict(step=0, operation='切片のみ', feature='', aic=current['aic'], n_features=0)]
    while True:
        best = current; best_set = chosen; operation = None
        candidates = []
        if MAX_FEATURES is None or len(chosen) < MAX_FEATURES:
            candidates.extend(('追加', j, sorted(chosen+[j])) for j in range(x.shape[1]) if j not in chosen)
        candidates.extend(('削除', j, [k for k in chosen if k != j]) for j in chosen)
        for action, j, trial in candidates:
            fitted = fit_ols(x, y, trial)
            if fitted is not None and fitted['aic'] < best['aic'] - 1e-4:
                best = fitted; best_set = trial; operation = (action, j)
        if operation is None:
            return chosen, current, path
        chosen = best_set; current = best
        path.append(dict(step=len(path), operation=operation[0], feature=operation[1], aic=current['aic'], n_features=len(chosen)))


def bh(p):
    order = np.argsort(p); out = np.empty_like(p)
    out[order] = np.minimum(1, np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1])
    return out


def main():
    (OUT/'pictures').mkdir(exist_ok=True); (OUT/'models').mkdir(exist_ok=True)
    run = ROOT/'outputs/exp027'/datetime.now().strftime('%Y%m%dT%H%M%S'); run.mkdir(parents=True)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    for name in ['Hiragino Sans','Hiragino Kaku Gothic ProN','Noto Sans CJK JP']:
        if name in fonts:
            plt.rcParams['font.family'] = name; break
    plt.rcParams['axes.unicode_minus'] = False
    x, y, counts, n_trials = load_data()
    x.join(y).join(counts).to_csv(OUT/'song_summary.csv')
    folds = list(KFold(5, shuffle=True, random_state=42).split(x))
    scores=[]; predictions=[]; paths=[]; statistics=[]; importance={}; summaries=[]
    for target in TARGETS:
        pred=np.empty(len(x)); baseline=np.empty(len(x)); fold_ids=np.empty(len(x),dtype=int); magnitudes=[]
        for fold,(train,test) in enumerate(folds,1):
            scaler=StandardScaler().fit(x.iloc[train]); tr=scaler.transform(x.iloc[train]); te=scaler.transform(x.iloc[test])
            chosen,fit,path=select(tr,y[target].iloc[train].to_numpy())
            pred[test]=np.column_stack([np.ones(len(test)),te[:,chosen]])@fit['coef']
            baseline[test]=y[target].iloc[train].mean(); fold_ids[test]=fold
            imp=np.zeros(x.shape[1]); imp[chosen]=np.abs(fit['coef'][1:]); magnitudes.append(imp)
            scores.append(dict(target=target,fold=fold,mae=np.abs(pred[test]-y[target].iloc[test]).mean(),baseline_mae=np.abs(baseline[test]-y[target].iloc[test]).mean(),n_features=len(chosen)))
            for row in path:
                row.update(target=target,fold=str(fold)); row['feature']=x.columns[row['feature']] if isinstance(row['feature'],int) else row['feature']; paths.append(row)
        importance[target]=np.mean(magnitudes,axis=0)
        scaler=StandardScaler().fit(x); chosen,fit,path=select(scaler.transform(x),y[target].to_numpy())
        _, singular, vt = np.linalg.svd(fit['design'], full_matrices=False)
        se=np.sqrt(((vt.T / singular)**2).sum(axis=1)*fit['rss']/fit['df'])
        critical=t.ppf(.975,fit['df'])
        for i,term in enumerate(['(Intercept)']+[x.columns[j] for j in chosen]):
            statistic=fit['coef'][i]/se[i]
            statistics.append(dict(model='AIC_stepwise_OLS',target=target,term=term,coefficient=fit['coef'][i],standard_error=se[i],statistic=statistic,df=fit['df'],p_value=2*t.sf(abs(statistic),fit['df']),ci_lower=fit['coef'][i]-critical*se[i],ci_upper=fit['coef'][i]+critical*se[i],aic=fit['aic'],note='選択後の通常OLS検定。変数選択の不確実性を含まない探索値'))
        for row in path:
            row.update(target=target,fold='full'); row['feature']=x.columns[row['feature']] if isinstance(row['feature'],int) else row['feature']; paths.append(row)
        joblib.dump(dict(scaler=scaler,features=list(x.columns),selected_features=[x.columns[j] for j in chosen],selected_indices=chosen,coef=fit['coef'],target=target),OUT/'models'/f'{target}.joblib')
        predictions.extend(dict(filename=name,target=target,fold=int(fold_ids[i]),observed=y[target].iloc[i],predicted=pred[i],baseline=baseline[i]) for i,name in enumerate(x.index))
        summaries.append(dict(target=target,mae=np.abs(pred-y[target]).mean(),baseline_mae=np.abs(baseline-y[target]).mean(),spearman=spearmanr(pred,y[target]).statistic,n_selected=len(chosen),aic=fit['aic']))
        print(target, 'selected=',len(chosen),'MAE=',summaries[-1]['mae'],flush=True)
    stats=pd.DataFrame(statistics); mask=stats.term.ne('(Intercept)')
    stats['p_fdr_bh']=np.nan; stats.loc[mask,'p_fdr_bh']=bh(stats.loc[mask,'p_value'].to_numpy())
    stats['adjustment']='Benjamini–Hochberg法（全9項目の選択済み説明変数、切片除外）'
    stats.to_csv(OUT/'statistics.csv',index=False)
    pd.DataFrame(paths).to_csv(OUT/'selection_path.csv',index=False)
    scores=pd.DataFrame(scores); summary=pd.DataFrame(summaries)
    scores.to_csv(OUT/'fold_scores.csv',index=False); summary.to_csv(OUT/'metrics.csv',index=False)
    pd.DataFrame(predictions).to_csv(OUT/'oof_predictions.csv',index=False)
    pd.DataFrame(importance,index=x.columns).to_csv(OUT/'feature_importance.csv')
    fig,axes=plt.subplots(3,3,figsize=(16,16))
    for ax,target in zip(axes.flat,TARGETS):
        z=scores[scores.target.eq(target)]
        ax.plot(z.fold,z.mae,'o-',label='変数増減法'); ax.plot(z.fold,z.baseline_mae,'o--',label='学習曲の平均予測')
        ax.set(title=f'{LABELS[target]}\n平均MAE={z.mae.mean():.3f}、標準偏差={z.mae.std():.3f}',xlabel='評価分割',ylabel='平均絶対誤差（評点）',xticks=range(1,6)); ax.legend()
    fig.tight_layout(); fig.savefig(OUT/'pictures/mae_scores.png',dpi=150); plt.close(fig)
    fig,axes=plt.subplots(3,3,figsize=(20,19))
    for ax,target in zip(axes.flat,TARGETS):
        z=pd.Series(importance[target],index=x.columns); z=z[z>0].nlargest(10).sort_values()
        ax.barh(z.index,z.values); ax.locator_params(axis='x',nbins=4)
        ax.set(title=LABELS[target],xlabel='標準化係数の絶対値（未選択は0、外側5モデル平均）')
    fig.tight_layout(); fig.savefig(OUT/'pictures/feature_importance.png',dpi=150); plt.close(fig)
    ridge=pd.read_csv(ROOT/'experiment/印象推定/exp025_音源特徴量による楽曲印象予測/metrics.csv').set_index('target')
    summary['ridge_mae']=summary.target.map(ridge.mae); summary.to_csv(OUT/'metrics.csv',index=False)
    lines=['# 平均・分散特徴量の変数増減法', '',f'60曲・{n_trials}試行、82候補からAICで追加・削除。正則化なし・変数数の任意上限なし。予測性能は曲単位の外側5分割（各48曲で選択・学習、12曲で評価）。', '',
        '| 評定項目 | 変数増減法MAE | Ridge MAE | 平均予測MAE | 順位相関 | 全曲の選択数 |','|---|---:|---:|---:|---:|---:|']
    for r in summary.itertuples():
        lines.append(f'| {r.target} | {r.mae:.3f} | {r.ridge_mae:.3f} | {r.baseline_mae:.3f} | {r.spearman:.3f} | {r.n_selected} |')
    lines+=['',f'RidgeよりMAEが小さい項目は{int((summary.mae<summary.ridge_mae).sum())}/9項目。平均予測より小さい項目は{int((summary.mae<summary.baseline_mae).sum())}/9項目。両実験は同じ分割・入力で比較した。', '',
        '## 係数とp値', '',f'全曲の選択済み説明変数は合計{mask.sum()}項。通常OLSのt検定で未調整p<0.05は{int((stats.loc[mask,"p_value"]<.05).sum())}項、選択済み説明変数全体のBH法FDR補正後p<0.05は{int((stats.loc[mask,"p_fdr_bh"]<.05).sum())}項。', '',
        '**これらのp値・信頼区間は変数選択に同じデータを使った影響を含まない。FDR補正してもこの問題は解消せず、独立した確認的な有意性・FDR制御を保証しない。** exp025の置換検定とは帰無仮説・計算方法が異なる。', '',
        'OLSは曲を等重みとし独立・等分散の誤差を仮定する。評定人数や参加者構成が異なり同じ参加者が複数曲に含まれるため、仮定は保証されない。尺度端点は未確認。like_dislikeは平均的な好みとして区別する。', '',
        '## 解釈と制約', '',
        'AICは同じデータへの当てはまりの選択基準であり、予測性能とは分けて判断する。任意の変数数上限は設けない。ただしランク落ちと残差自由度0以下の候補は除外するため、全曲では最大58変数、各48学習曲では最大46変数となる。候補数が曲数を超えるためAICが小さくても過剰適合し得る。局所探索であり大域的最良モデルを保証しない。', '',
        '予測評価は既存60曲による開発時の評価。未知参加者や独立した新規楽曲での最終評価ではない。', '',
        '[係数・p値CSV](statistics.csv) · [選択経路](selection_path.csv) · [性能CSV](metrics.csv)', '',
        '[分割別MAE](pictures/mae_scores.png) · [特徴量重要度](pictures/feature_importance.png)', '']
    (OUT/'result.md').write_text('\n'.join(lines))
    manifest=dict(max_features=MAX_FEATURES,aic_improvement=1e-4,seed=42,n_songs=60,n_trials=n_trials,n_fdr_tests=int(mask.sum()),features=list(x.columns))
    (run/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    (OUT/'run_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print(summary.to_string(index=False))


if __name__=='__main__':
    main()
