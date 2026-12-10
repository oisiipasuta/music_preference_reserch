"""実験ID: exp060 / 実験名: 好み区間分散を加えた印象PCA推薦
目的・仮説: 印象評点経由にすると全体・相対区間の統合が改善するか確認。
特徴量・前処理: 台帳記載の本番60曲。全体41平均・41分散と曲内標準化区間41平均を結合（区間分散37を加え160特徴量）。
モデル・評価: 学習参加者の共通曲押下試行のみで標準化・PCA80%・Ridge(alpha=100)を学習。種20261127、参加者5分割。
  共通曲3/5/10曲から押下あり曲のみ使用、非共通15候補を評価。設定選択なし。別々のPCAのコサイン類似度を0.5ずつ単純平均。
出力: 本フォルダの集約CSV・図・result.md。個票は保存しない。
実行結果: 実行済。160列結合NDCG@5は0.800779/0.813106/0.822121。
  区間分散追加前とのFDR補正後p=0.544950/0.977278/0.544950。分割得点・成分数はCSV。
"""
from pathlib import Path
import sys, json
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from scipy.stats import wilcoxon
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
import segment_recommender_base as b
SEED=20261127

def fdr_bh(p_values):
    p=np.asarray(p_values,dtype=float)
    order=np.argsort(p); ranked=p[order]
    adjusted=np.minimum.accumulate((ranked*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]
    out=np.empty_like(p); out[order]=np.minimum(adjusted,1.0)
    return out

def main():
    z=b.load_experiment60_bundle(ROOT); d=z['trials']; names=z['song_names']; cols=z['cols']
    pos={n:i for i,n in enumerate(names)}; common=sorted(d.loc[d.song_type.eq('common'),'filename'].unique()); cp=[pos[n] for n in common]
    # 記録された両端に最も近い最大4秒窓を使用する。
    w=pd.read_csv(ROOT/'datas/acoustic_features_sliding_max4sec_step0_1sec.csv')
    w['stem']=w.filename.astype(str).str.replace(r'\.wav$','',regex=True)
    wins=[w[w.stem.eq(n)].sort_values('window_end_sec').reset_index(drop=True) for n in names]
    raw=np.stack([g[cols].to_numpy(float) for g in wins]); assert np.isfinite(raw).all()
    mu=raw.mean(1,keepdims=True); sd=raw.std(1,keepdims=True); rel=(raw-mu)/np.where(sd>1e-12,sd,1)
    # 区間内のフレーム分散を既存抽出関数と同じフレーム定義で再計算。
    import importlib.util
    cache=ROOT/'outputs/exp060/window_variances_v1.npz'
    varcols=[c for c in cols if not c.endswith('_peaks')]
    if cache.exists():
        with np.load(cache) as archive:
            assert archive['names'].tolist()==names and archive['cols'].tolist()==varcols
            variances=archive['values']
    else:
        path=ROOT/'experiment/推薦システム/exp003_移動窓音響特徴量/最大4秒窓特徴量計算.py'
        spec=importlib.util.spec_from_file_location('window_extractor',path); module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        module.safe_mean=lambda values: float(np.var(values,ddof=0)) if values.size else np.nan
        arrays=[]
        for name,g in zip(names,wins):
            audio=ROOT/str(g.iloc[0].source_path)
            if not audio.exists(): raise FileNotFoundError(audio)
            values=pd.DataFrame(module.extract_sliding_window_features(audio))
            assert np.allclose(values.window_end_sec,g.window_end_sec)
            arrays.append(values[varcols].to_numpy(float))
            print('区間分散計算',len(arrays),'/',len(names),flush=True)
        variances=np.stack(arrays); assert np.isfinite(variances).all()
        cache.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(cache,values=variances,names=np.array(names),cols=np.array(varcols))
    vmean=variances.mean(1,keepdims=True); vsd=variances.std(1,keepdims=True)
    relative_var=(variances-vmean)/np.where(vsd>1e-12,vsd,1)
    selected={}; errs=[]
    for r in d[d.press].itertuples():
        g=wins[pos[r.filename]]
        error=np.maximum(abs(g.window_start_sec-r.selected_segment_start_sec),abs(g.window_end_sec-r.selected_segment_end_sec)).to_numpy()
        j=int(error.argmin()); selected[(r.participant_id,r.filename)]=j; errs.append(error[j])
    assert max(errs)<=.050001
    full=z['acoustic82'].to_numpy(float); users=np.array(sorted(d.participant_id.unique()))
    rows=[]; loads=[]; pcs=[]
    for fold,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=SEED).split(users),1):
        # 音源だけで定まる変換。未知候補曲を変換器の学習に使用しない。
        fs=StandardScaler().fit(full[cp]); f=fs.transform(full)
        features={'全体のみ':np.repeat(f[:,None,:],raw.shape[1],axis=1),'区間のみ':rel,'結合':np.concatenate([np.repeat(f[:,None,:],raw.shape[1],axis=1),rel],axis=2)}
        train_trials=d[d.participant_id.isin(users[tr]) & d.song_type.eq('common') & d.press]
        si=np.array([pos[r.filename] for r in train_trials.itertuples()]); wi=np.array([selected[(r.participant_id,r.filename)] for r in train_trials.itertuples()])
        ytrain=train_trials[b.IMP_COLS].to_numpy(float)
        ysc=StandardScaler().fit(ytrain)
        features['平均結合']=features['結合'].copy()
        features['結合']=np.concatenate([features['結合'],relative_var],axis=2)
        transformed={}; direct={}; models={}
        for model,x in features.items():
            X=x[si,wi]
            sc=StandardScaler().fit(X); pca=PCA(n_components=.8,svd_solver='full').fit(sc.transform(X))
            ridge=Ridge(alpha=100.).fit(pca.transform(sc.transform(X)),ytrain)
            tx=pca.transform(sc.transform(x.reshape(-1,x.shape[-1])))
            transformed[model]=ysc.transform(ridge.predict(tx)).reshape(len(names),raw.shape[1],8)
            direct[model]=b.normalize_rows(tx.reshape(len(names),raw.shape[1],-1))
            pcs.append(dict(fold=fold,model=model,n_components=pca.n_components_,explained=pca.explained_variance_ratio_.sum()))
            models[model]=(sc,pca,ridge)
            if model=='結合':
                # 入力標準化空間に戻した8出力の線形係数絶対値平均
                loads.append(np.abs(ridge.coef_ @ pca.components_).mean(axis=0))
        candidates=b.normalize_rows(transformed['全体のみ'][:,0,:])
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
                    scores[model]=-(candidates[ci]@profile)
                scores['単純平均']=(scores['全体のみ']+scores['区間のみ'])/2
                # 同じ分割・PCA学習標本の直接推薦を対照にする。
                for model,t in direct.items():
                    profile=np.mean([t[pos[n],selected[(uid,n)]] for n in support.index],axis=0); profile=profile/(np.linalg.norm(profile)+1e-12)
                    scores['直接'+model]=-np.max(t[ci]@profile,axis=1)
                scores['直接単純平均']=(scores['直接全体のみ']+scores['直接区間のみ'])/2
                for model,score in scores.items():
                    ev=b.evaluate_ranking(y,score)
                    rows.append(dict(fold=fold,m=m,model=model,ndcg=ev['ndcg'],top5=ev['top5_rating']))
        print(f'分割{fold}完了',flush=True)
    r=pd.DataFrame(rows); metrics=r.groupby(['m','model']).agg(ndcg=('ndcg','mean'),top5=('top5','mean'),n=('ndcg','size')).reset_index(); folds=r.groupby(['fold','m','model']).ndcg.mean().reset_index()
    tests=[]
    for m in [3,5,10]:
        pairs=[('結合','平均結合'),('単純平均','全体のみ'),('単純平均','区間のみ'),('結合','全体のみ'),('全体のみ','直接全体のみ'),('区間のみ','直接区間のみ'),('結合','直接結合'),('単純平均','直接単純平均')]
        for ma,other in pairs:
            a=r[(r.m==m)&r.model.eq(ma)].ndcg.to_numpy(); c=r[(r.m==m)&r.model.eq(other)].ndcg.to_numpy(); diff=a-c
            stat,p=wilcoxon(diff) if np.any(diff) else (0,1)
            tests.append(dict(model='対応Wilcoxon',comparison=f'初期{m}曲: {ma}−{other}',coefficient=diff.mean(),statistic=stat,p_value=p,n=len(diff)))
    stats=pd.DataFrame(tests); stats['p_adjusted']=fdr_bh(stats.p_value); stats['adjustment_method']='Benjamini–Hochberg法によるFDR補正（24比較）'
    for name,df in [('recommendation_metrics',metrics),('fold_scores',folds),('statistics',stats),('pca_summary',pd.DataFrame(pcs))]: df.to_csv(OUT/f'{name}.csv',index=False)
    pic=OUT/'pictures'; pic.mkdir(exist_ok=True)
    labels=list(z['acoustic82'].columns)+['区間: '+c for c in cols]+[c+'__segment_var' for c in varcols]; importance=np.mean(loads,axis=0)
    pd.DataFrame({'feature':labels,'importance':importance}).to_csv(OUT/'pca_feature_contributions.csv',index=False)
    run=ROOT/'outputs/exp060'/datetime.now().strftime('%Y%m%dT%H%M%S'); run.mkdir(parents=True); summary=dict(seed=SEED,max_endpoint_error=float(max(errs)),participants=len(users),trials=len(d),pca_components=pd.DataFrame(pcs).to_dict(orient='records')); (run/'manifest.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)); (OUT/'run_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    text='# 好み区間分散を加えた印象PCA推薦の結果\n\n'+metrics.to_csv(index=False)+'\n\n'+stats.to_csv(index=False)+'\n\n単純平均と各方式の差は上表の対応差で判断する。候補曲に同じ元音源の加工違いが含まれ得るため、未知元音源への汎化は未評価。設定は固定で、最適化していない。検定は学習共有のある探索的検定。同等性検定ではない。\n\n[方法](README.md)・[統計CSV](statistics.csv)・[分割別性能](pictures/ndcg_scores.png)・[特徴量の寄与](pictures/feature_importance.png)\n'
    (OUT/'result.md').write_text(text)
    print(metrics.to_string(index=False)); print(stats.to_string(index=False))
if __name__=='__main__': main()
