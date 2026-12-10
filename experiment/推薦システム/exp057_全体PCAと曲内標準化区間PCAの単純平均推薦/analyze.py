"""実験ID: exp057 / 実験名: 全体PCAと曲内標準化区間PCAの単純平均推薦
目的・仮説: 全体と相対的な好み区間の結合が単独推薦を改善するか確認。
特徴量・前処理: 台帳記載の本番60曲。全体41平均と曲内z得点41を結合。
モデル・評価: 共通15曲のみで標準化・PCA80%を学習。種20261127、参加者5分割。
  共通曲3/5/10曲から押下あり曲のみ使用、非共通15候補を評価。設定選択なし。別々のPCAのコサイン類似度を0.5ずつ単純平均。
出力: 本フォルダの集約CSV・図・result.md。個票は保存しない。
実行結果: 実行済。単純平均NDCG@5=0.774143/0.824565/0.812546（初期3/5/10曲）。
  全9比較でHolm補正後p>=0.217947。分割別得点と成分数はCSVに記録。
"""
from pathlib import Path
import sys, json
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from scipy.stats import wilcoxon
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
import segment_recommender_base as b
SEED=20261127

def main():
    z=b.load_experiment60_bundle(ROOT); d=z['trials']; names=z['song_names']; cols=z['cols']
    pos={n:i for i,n in enumerate(names)}; common=sorted(d.loc[d.song_type.eq('common'),'filename'].unique()); cp=[pos[n] for n in common]
    # 記録された両端に最も近い最大4秒窓を使用する。
    w=pd.read_csv(ROOT/'datas/acoustic_features_sliding_max4sec_step0_1sec.csv')
    w['stem']=w.filename.astype(str).str.replace(r'\.wav$','',regex=True)
    wins=[w[w.stem.eq(n)].sort_values('window_end_sec').reset_index(drop=True) for n in names]
    raw=np.stack([g[cols].to_numpy(float) for g in wins]); assert np.isfinite(raw).all()
    mu=raw.mean(1,keepdims=True); sd=raw.std(1,keepdims=True); rel=(raw-mu)/np.where(sd>1e-12,sd,1)
    selected={}; errs=[]
    for r in d[d.press].itertuples():
        g=wins[pos[r.filename]]
        error=np.maximum(abs(g.window_start_sec-r.selected_segment_start_sec),abs(g.window_end_sec-r.selected_segment_end_sec)).to_numpy()
        j=int(error.argmin()); selected[(r.participant_id,r.filename)]=j; errs.append(error[j])
    assert max(errs)<=.050001
    full=z['acoustic41'].to_numpy(float); users=np.array(sorted(d.participant_id.unique()))
    rows=[]; loads=[]; pcs=[]
    for fold,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=SEED).split(users),1):
        # 音源だけで定まる変換。未知候補曲を変換器の学習に使用しない。
        fs=StandardScaler().fit(full[cp]); f=fs.transform(full)
        features={'全体のみ':np.repeat(f[:,None,:],raw.shape[1],axis=1),'区間のみ':rel,'結合':np.concatenate([np.repeat(f[:,None,:],raw.shape[1],axis=1),rel],axis=2)}
        transformed={}
        for model,x in features.items():
            sc=StandardScaler().fit(x[cp].reshape(-1,x.shape[-1])); train=sc.transform(x[cp].reshape(-1,x.shape[-1]))
            pca=PCA(n_components=.8,svd_solver='full').fit(train)
            t=pca.transform(sc.transform(x.reshape(-1,x.shape[-1]))).reshape(len(names),raw.shape[1],-1)
            transformed[model]=b.normalize_rows(t)
            pcs.append(dict(fold=fold,model=model,n_components=pca.n_components_,explained=pca.explained_variance_ratio_.sum()))
            if model=='結合':
                imp=(pca.components_**2*pca.explained_variance_ratio_[:,None]).sum(0)
                loads.append(imp)
        seq=b.order_songs(pd.DataFrame(f,index=names),common)
        test=d[d.participant_id.isin(users[te])]
        for uid,g in test.groupby('participant_id'):
            by=g.set_index('filename'); cand=list(by.index[by.song_type.ne('common')]); ci=[pos[n] for n in cand]; y=by.loc[cand,'like_dislike'].to_numpy(float)
            for m in [3,5,10]:
                support=by.loc[seq[:m]]; support=support[support.press]
                if not len(support): continue
                scores={}
                for model,t in transformed.items():
                    profile=np.mean([t[pos[n],selected[(uid,n)]] for n in support.index],axis=0); profile=profile/(np.linalg.norm(profile)+1e-12)
                    score=-np.max(t[ci]@profile,axis=1)
                    scores[model]=score
                scores['単純平均']=(scores['全体のみ']+scores['区間のみ'])/2
                for model,score in scores.items():
                    ev=b.evaluate_ranking(y,score)
                    rows.append(dict(fold=fold,m=m,model=model,ndcg=ev['ndcg'],top5=ev['top5_rating']))
        print(f'分割{fold}完了',flush=True)
    r=pd.DataFrame(rows); metrics=r.groupby(['m','model']).agg(ndcg=('ndcg','mean'),top5=('top5','mean'),n=('ndcg','size')).reset_index(); folds=r.groupby(['fold','m','model']).ndcg.mean().reset_index()
    tests=[]
    for m in [3,5,10]:
        for other in ['全体のみ','区間のみ','結合']:
            a=r[(r.m==m)&r.model.eq('単純平均')].ndcg.to_numpy(); c=r[(r.m==m)&r.model.eq(other)].ndcg.to_numpy(); diff=a-c
            stat,p=wilcoxon(diff) if np.any(diff) else (0,1)
            tests.append(dict(model='対応Wilcoxon',comparison=f'初期{m}曲: 単純平均−{other}',coefficient=diff.mean(),statistic=stat,p_value=p,n=len(diff)))
    stats=pd.DataFrame(tests); stats['p_adjusted']=b.holm_adjust(stats.p_value); stats['adjustment_method']='Holm法（9比較）'
    for name,df in [('recommendation_metrics',metrics),('fold_scores',folds),('statistics',stats),('pca_summary',pd.DataFrame(pcs))]: df.to_csv(OUT/f'{name}.csv',index=False)
    pic=OUT/'pictures'; pic.mkdir(exist_ok=True)
    labels=['全体: '+c for c in cols]+['区間: '+c for c in cols]; importance=np.mean(loads,axis=0)
    pd.DataFrame({'feature':labels,'importance':importance}).to_csv(OUT/'pca_feature_contributions.csv',index=False)
    run=ROOT/'outputs/exp057'/datetime.now().strftime('%Y%m%dT%H%M%S'); run.mkdir(parents=True); summary=dict(seed=SEED,max_endpoint_error=float(max(errs)),participants=len(users),trials=len(d),pca_components=pd.DataFrame(pcs).groupby('model').n_components.first().to_dict()); (run/'manifest.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)); (OUT/'run_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    text='# 全体PCAと曲内標準化区間PCAの単純平均推薦の結果\n\n'+metrics.to_csv(index=False)+'\n\n'+stats.to_csv(index=False)+'\n\n単純平均と各方式の差は上表の対応差で判断する。候補曲に同じ元音源の加工違いが含まれ得るため、未知元音源への汎化は未評価。設定は固定で、最適化していない。検定は学習共有のある探索的検定。同等性検定ではない。\n\n[方法](README.md)・[統計CSV](statistics.csv)・[分割別性能](pictures/ndcg_scores.png)・[特徴量の寄与](pictures/feature_importance.png)\n'
    (OUT/'result.md').write_text(text)
    print(metrics.to_string(index=False)); print(stats.to_string(index=False))
if __name__=='__main__': main()
