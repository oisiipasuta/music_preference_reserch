"""
実験ID: exp028 / 実験名: 印象主成分のAIC変数増減法
目的・仮説: 9項目の曲別平均評点をPCAでまとめ、音響特徴量で主成分得点を予測する。
特徴量・前処理: exp025と同じ60曲・2760試行、4秒8窓の41列の平均・母分散82変数。
  9評定は曲間で標準化し相関行列相当のPCA、累積寄与率80%以上の最小成分数。
  like_dislikeも既存9項目に含めるため、得られる軸は印象と平均的好みの混合になり得る。
モデル・評価: 正則化なし・任意変数数上限なし、AIC追加削除はexp027のselectを再利用。
  曲単位外側5分割(seed=42)。評定標準化・PCA・成分数決定・入力標準化・選択は学習曲のみ。
  80%基準は事前固定、評価スコアによる調整なし。元評点へ逆変換してMAE/Spearmanで比較。
出力: result.md、statistics.csv、PCA係数・寄与率、学習モデル、pictures/。
  中間情報はoutputs/exp028/<実行ID>/。原本変更・個票出力なし。
実行結果: 3成分、累積寄与率90.50%。全5分割も3成分。個別exp027より7/9項目でMAE改善。
  bright_dark: 分割MAE=0.3308, 0.3298, 0.2208, 0.1558, 0.2006; 平均=0.2475; SD=0.0791
  smooth_rough: 分割MAE=0.2154, 0.2324, 0.2004, 0.1937, 0.1792; 平均=0.2042; SD=0.0204
  rich_thin: 分割MAE=0.1932, 0.0924, 0.1161, 0.2271, 0.1354; 平均=0.1528; SD=0.0558
  clear_muddy: 分割MAE=0.1425, 0.1522, 0.1472, 0.1496, 0.2008; 平均=0.1585; SD=0.0239
  intense_calm: 分割MAE=0.3631, 0.4549, 0.4539, 0.2489, 0.2097; 平均=0.3461; SD=0.1138
  heavy_light: 分割MAE=0.1884, 0.1834, 0.1307, 0.1430, 0.1492; 平均=0.1589; SD=0.0256
  soft_hard: 分割MAE=0.1874, 0.2671, 0.1680, 0.2134, 0.1747; 平均=0.2021; SD=0.0403
  thick_thin: 分割MAE=0.0955, 0.0874, 0.0834, 0.2161, 0.0906; 平均=0.1146; SD=0.0569
  like_dislike: 分割MAE=0.2583, 0.1874, 0.2218, 0.2385, 0.1419; 平均=0.2095; SD=0.0459
  選択数・係数はstatistics.csv。係数のt検定・FDR値はPCAと変数選択後の探索値。
"""
from pathlib import Path
from datetime import datetime
import importlib.util
import sys
import json
import joblib
import numpy as np
import pandas as pd
from scipy.stats import t, spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'experiment/印象推定/exp025_音源特徴量による楽曲印象予測'))
from analyze import load_data,TARGETS,LABELS
spec=importlib.util.spec_from_file_location('stepwise_exp027',ROOT/'experiment/印象推定/exp027_上限なしAIC変数増減法/analyze.py')
stepwise=importlib.util.module_from_spec(spec); spec.loader.exec_module(stepwise)
OUT=Path(__file__).resolve().parent
THRESHOLD=.8


def fit_pca(y):
    scaler=StandardScaler().fit(y)
    pca=PCA(svd_solver='full').fit(scaler.transform(y))
    # 解釈のため最大絶対重みの項目が正になるよう軸の符号だけ固定する。
    for row in pca.components_:
        if row[np.argmax(np.abs(row))]<0: row*=-1
    k=int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_),THRESHOLD)+1)
    return scaler,pca,k


def fit_axes(x,scores,k,fold,paths):
    predictions=[]; coefficients=np.zeros((k,x.shape[1])); intercepts=np.zeros(k); models=[]; stats=[]
    for j in range(k):
        selected,fit,path=stepwise.select(x,scores[:,j])
        coefficients[j,selected]=fit['coef'][1:]; intercepts[j]=fit['coef'][0]
        models.append(dict(selected_indices=selected,coefficients=fit['coef']))
        for row in path:
            row.update(fold=fold,component=f'PC{j+1}')
            if isinstance(row['feature'],int): row['feature']=FEATURE_NAMES[row['feature']]
            paths.append(row)
        if fold=='full':
            _,singular,vt=np.linalg.svd(fit['design'],full_matrices=False)
            se=np.sqrt(((vt.T/singular)**2).sum(axis=1)*fit['rss']/fit['df'])
            for h,term in enumerate(['(Intercept)']+[FEATURE_NAMES[a] for a in selected]):
                value=fit['coef'][h]; stat=value/se[h]; crit=t.ppf(.975,fit['df'])
                stats.append(dict(model='PCA_AIC_stepwise_OLS',target=f'PC{j+1}',term=term,coefficient=value,standard_error=se[h],statistic=stat,df=fit['df'],p_value=2*t.sf(abs(stat),fit['df']),ci_lower=value-crit*se[h],ci_upper=value+crit*se[h],aic=fit['aic'],n_selected=len(selected),note='評定PCA・変数選択後の通常OLS検定。いずれの推定不確実性も織り込まない探索値'))
    return coefficients,intercepts,models,stats


def main():
    global FEATURE_NAMES
    (OUT/'pictures').mkdir(exist_ok=True); (OUT/'models').mkdir(exist_ok=True)
    run=ROOT/'outputs/exp028'/datetime.now().strftime('%Y%m%dT%H%M%S'); run.mkdir(parents=True)
    for font in ['Hiragino Sans','Hiragino Kaku Gothic ProN','Noto Sans CJK JP']:
        if font in {f.name for f in font_manager.fontManager.ttflist}: plt.rcParams['font.family']=font; break
    plt.rcParams['axes.unicode_minus']=False
    x,y,counts,n_trials=load_data(); FEATURE_NAMES=list(x.columns)
    x.join(y).join(counts).to_csv(OUT/'song_summary.csv')
    pred=np.empty(y.shape); baseline=np.empty(y.shape); oracle=np.empty(y.shape); fold_ids=np.empty(len(x),dtype=int)
    paths=[]; folds=[]; pc_scores=[]; pc_predictions=[]; loadings=[]; explained=[]; importances=[]
    for fold,(train,test) in enumerate(KFold(5,shuffle=True,random_state=42).split(x),1):
        ys,pca,k=fit_pca(y.iloc[train]); xs=StandardScaler().fit(x.iloc[train])
        tr=xs.transform(x.iloc[train]); te=xs.transform(x.iloc[test])
        train_scores=pca.transform(ys.transform(y.iloc[train])); test_scores=pca.transform(ys.transform(y.iloc[test]))
        coef,inter,models,_=fit_axes(tr,train_scores,k,str(fold),paths)
        score_pred=te@coef.T+inter
        standardized_pred=score_pred@pca.components_[:k]+pca.mean_
        pred[test]=ys.inverse_transform(standardized_pred)
        baseline[test]=ys.mean_; fold_ids[test]=fold
        oracle[test]=ys.inverse_transform(test_scores[:,:k]@pca.components_[:k]+pca.mean_)
        # 各分割の異なるPC軸を、共通の元9評定の単位へ写して重要度を平均する。
        original_coef=ys.scale_[:,None]*(pca.components_[:k].T@coef)
        importances.append(np.abs(original_coef))
        folds.append(dict(fold=fold,n_components=k,cumulative_ratio=pca.explained_variance_ratio_[:k].sum(),n_train=len(train),n_test=len(test)))
        for j in range(k):
            pc_scores.append(dict(fold=fold,component=f'PC{j+1}',mae=np.abs(test_scores[:,j]-score_pred[:,j]).mean(),baseline_mae=np.abs(test_scores[:,j]).mean(),n_selected=len(models[j]['selected_indices'])))
            for i,index in enumerate(test):
                pc_predictions.append(dict(filename=x.index[index],fold=fold,component=f'PC{j+1}',observed=test_scores[i,j],predicted=score_pred[i,j]))
        for j in range(9):
            explained.append(dict(fold=str(fold),component=f'PC{j+1}',explained_ratio=pca.explained_variance_ratio_[j],retained=j<k))
            for q,target in enumerate(TARGETS): loadings.append(dict(fold=str(fold),component=f'PC{j+1}',rating=target,weight=pca.components_[j,q]))
        print(f'評価分割{fold}: 採用{k}成分、累積寄与率={folds[-1]["cumulative_ratio"]:.3f}',flush=True)
    ys,pca,k=fit_pca(y); xs=StandardScaler().fit(x)
    full_scores=pca.transform(ys.transform(y)); coef,inter,models,statistics=fit_axes(xs.transform(x),full_scores,k,'full',paths)
    joblib.dump(dict(x_scaler=xs,y_scaler=ys,pca=pca,n_components=k,feature_names=FEATURE_NAMES,rating_names=TARGETS,coefficients=coef,intercepts=inter,axis_models=models),OUT/'models/pca_stepwise.joblib')
    for j in range(9):
        explained.append(dict(fold='full',component=f'PC{j+1}',explained_ratio=pca.explained_variance_ratio_[j],retained=j<k))
        for q,target in enumerate(TARGETS): loadings.append(dict(fold='full',component=f'PC{j+1}',rating=target,weight=pca.components_[j,q]))
    pd.DataFrame(full_scores[:,:k],index=x.index,columns=[f'PC{j+1}' for j in range(k)]).to_csv(OUT/'song_pc_scores.csv')
    stats=pd.DataFrame(statistics); mask=stats.term.ne('(Intercept)'); stats['p_fdr_bh']=np.nan
    stats.loc[mask,'p_fdr_bh']=stepwise.bh(stats.loc[mask,'p_value'].to_numpy())
    stats['adjustment']='Benjamini–Hochberg法（全採用成分の選択係数、切片除外）'
    stats.to_csv(OUT/'statistics.csv',index=False)
    for name,values in [('selection_path',paths),('fold_pca',folds),('component_fold_scores',pc_scores),('component_oof_predictions',pc_predictions),('pca_weights',loadings),('pca_explained_variance',explained)]:
        pd.DataFrame(values).to_csv(OUT/f'{name}.csv',index=False)
    metrics=[]; fold_scores=[]; rows=[]
    old=pd.read_csv(ROOT/'experiment/印象推定/exp027_上限なしAIC変数増減法/metrics.csv').set_index('target')
    for j,target in enumerate(TARGETS):
        metrics.append(dict(target=target,mae=np.abs(pred[:,j]-y[target]).mean(),baseline_mae=np.abs(baseline[:,j]-y[target]).mean(),spearman=spearmanr(pred[:,j],y[target]).statistic,compression_mae=np.abs(oracle[:,j]-y[target]).mean(),exp027_mae=old.loc[target,'mae']))
        for fold in range(1,6):
            take=fold_ids==fold
            fold_scores.append(dict(target=target,fold=fold,mae=np.abs(pred[take,j]-y[target].to_numpy()[take]).mean(),baseline_mae=np.abs(baseline[take,j]-y[target].to_numpy()[take]).mean()))
        for i,name in enumerate(x.index): rows.append(dict(filename=name,target=target,fold=fold_ids[i],observed=y[target].iloc[i],predicted=pred[i,j],baseline=baseline[i,j],pca_projection=oracle[i,j]))
    metrics=pd.DataFrame(metrics); fold_scores=pd.DataFrame(fold_scores)
    metrics.to_csv(OUT/'metrics.csv',index=False); fold_scores.to_csv(OUT/'fold_scores.csv',index=False); pd.DataFrame(rows).to_csv(OUT/'oof_predictions.csv',index=False)
    importance=pd.DataFrame(np.mean(importances,axis=0).T,index=FEATURE_NAMES,columns=TARGETS); importance.to_csv(OUT/'feature_importance.csv')
    fig,axes=plt.subplots(3,3,figsize=(16,16))
    for ax,target in zip(axes.flat,TARGETS):
        z=fold_scores[fold_scores.target.eq(target)]; ax.plot(z.fold,z.mae,'o-',label='主成分予測から復元'); ax.plot(z.fold,z.baseline_mae,'o--',label='学習曲の平均予測')
        ax.set(title=f'{LABELS[target]}\n平均MAE={z.mae.mean():.3f}、標準偏差={z.mae.std():.3f}',xlabel='評価分割',ylabel='平均絶対誤差（元評点）',xticks=range(1,6)); ax.legend()
    fig.tight_layout(); fig.savefig(OUT/'pictures/mae_scores.png',dpi=150); plt.close(fig)
    fig,axes=plt.subplots(3,3,figsize=(20,19))
    for ax,target in zip(axes.flat,TARGETS):
        z=importance[target].nlargest(10).sort_values(); ax.barh(z.index,z); ax.locator_params(axis='x',nbins=4)
        ax.set(title=LABELS[target],xlabel='復元評点の係数絶対値（外側5モデル平均）')
    fig.tight_layout(); fig.savefig(OUT/'pictures/feature_importance.png',dpi=150); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(max(12,7+k*1.3),7))
    axes[0].bar(range(1,10),pca.explained_variance_ratio_,label='寄与率'); axes[0].plot(range(1,10),np.cumsum(pca.explained_variance_ratio_),'o-',label='累積寄与率'); axes[0].axhline(.8,ls='--',color='gray',label='採用基準80％'); axes[0].set(xlabel='主成分番号',ylabel='寄与率',title='印象評定の主成分分析（全60曲）',xticks=range(1,10)); axes[0].legend()
    heat=axes[1].imshow(pca.components_[:k].T,vmin=-1,vmax=1,cmap='coolwarm',aspect='auto')
    axes[1].set(xticks=range(k),xticklabels=[f'第{i+1}主成分' for i in range(k)],yticks=range(9),yticklabels=[LABELS[t] for t in TARGETS],title='主成分の重み（固有ベクトル）')
    for i in range(9):
        for j in range(k): axes[1].text(j,i,f'{pca.components_[j,i]:.2f}',ha='center',va='center')
    fig.colorbar(heat,ax=axes[1],label='標準化評点への重み'); fig.tight_layout(); fig.savefig(OUT/'pictures/pca_summary.png',dpi=150); plt.close(fig)
    lines=['# 印象主成分のAIC変数増減法','',f'本番60曲・{n_trials}試行の9評定を曲ごとに平均し、各評定を標準化してPCAを行った。累積寄与率80％以上の最小成分数を採用。like_dislikeも含む。','',f'全60曲では{k}成分に集約し、累積寄与率は{pca.explained_variance_ratio_[:k].sum():.1%}。','', '| 主成分 | 寄与率 | 選択変数数 | 重みが大きい3項目（記録値方向） |','|---|---:|---:|---|']
    for j in range(k):
        top=np.argsort(-np.abs(pca.components_[j]))[:3]; desc='、'.join(f'{TARGETS[q]} ({pca.components_[j,q]:+.3f})' for q in top)
        lines.append(f'| 第{j+1}主成分 | {pca.explained_variance_ratio_[j]:.1%} | {len(models[j]["selected_indices"])} | {desc} |')
    lines+=['','主成分の重みは固有ベクトルであり、評定との相関係数ではない。尺度の端点が未確認なので、正負を明るさ・激しさなどの意味に直結させない。','', '## 楽曲単位5分割の予測評価','','各分割の学習48曲だけで評定の標準化・PCA・成分数決定・音響特徴量標準化・変数選択を実施した。評価12曲を主成分得点として予測し、元の9評点の単位へ復元する。','', '| 項目 | 主成分モデルMAE | 個別モデルexp027 MAE | 平均予測MAE | 順位相関 |','|---|---:|---:|---:|---:|']
    for r in metrics.itertuples(): lines.append(f'| {r.target} | {r.mae:.3f} | {r.exp027_mae:.3f} | {r.baseline_mae:.3f} | {r.spearman:.3f} |')
    lines+=['',f'exp027よりMAEが小さい項目は{int((metrics.mae<metrics.exp027_mae).sum())}/9項目、平均予測より小さい項目は{int((metrics.mae<metrics.baseline_mae).sum())}/9項目。','',f'外側各分割の採用成分数は{[r["n_components"] for r in folds]}。分割ごとに軸が異なるため、PC1等の得点や誤差を分割をまたいで同じ軸として集約しない。比較は共通の元9項目の復元誤差を使う。','', '## 係数・制約','',f'全曲モデルの選択係数は合計{mask.sum()}項。BH法で全採用主成分の選択係数をまとめて補正し、FDR補正後p<0.05は{int((stats.loc[mask,"p_fdr_bh"]<.05).sum())}項。切片は補正対象外。','', '通常OLSの係数検定は、同じ曲で行ったPCAと変数選択の不確実性を含まない探索値。FDR補正も選択後の検定を確認的にするものではなく、FDR制御の保証はない。','', '正則化と任意の変数数上限は設けず、ランク落ち・残差自由度0以下のみ除外する。AICの最小化は局所探索であり、過剰適合や大域的最適性を防ぐものではない。','', '圧縮では捨てた成分の情報を失う。metrics.csvのcompression_maeは評価曲の真の主成分得点を使った圧縮復元誤差であり、音源からの予測性能ではない。','', '曲別平均での探索であり、個人の印象・推薦精度や未知参加者への性能は未評価。同一参加者の複数曲への評定と評定人数差がある。','', '[PCA寄与率・重みの図](pictures/pca_summary.png) · [係数・検定CSV](statistics.csv) · [主成分重み](pca_weights.csv) · [寄与率](pca_explained_variance.csv)','', '[分割別MAE](pictures/mae_scores.png) · [特徴量重要度](pictures/feature_importance.png) · [性能CSV](metrics.csv) · [選択経路](selection_path.csv)','']
    (OUT/'result.md').write_text('\n'.join(lines))
    manifest=dict(threshold=THRESHOLD,n_songs=60,n_trials=n_trials,full_components=k,full_cumulative_ratio=float(pca.explained_variance_ratio_[:k].sum()),fold_components=[r['n_components'] for r in folds],seed=42,max_features=None,regularization=False)
    for destination in [run/'manifest.json',OUT/'run_manifest.json']: destination.write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print(json.dumps(manifest,ensure_ascii=False)); print(metrics.to_string(index=False))


if __name__=='__main__': main()
