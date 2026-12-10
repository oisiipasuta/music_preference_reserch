"""
実験ID: exp029 / 実験名: 新規利用者の印象による推薦
目的・仮説: 印象の個人別重みを既存参加者から部分プーリングすると少数回答の推薦が改善する。
特徴量・前処理: 本実験92名60曲、押下なし含む。exp025の82音響特徴量。
  対象参加者を除いて8印象の曲平均を再計算し、標準化+Ridge(alpha=100固定)で予測。
モデル・評価: 参加者単位5分割(seed=20261127)、共通15曲から印象空間の最遠点法で3/5/10曲。
  Gaussian経験ベイズ階層回帰（周辺尤度）、個人Ridge(alpha=10)、高評価曲中心、全体回帰、曲平均。
  1が好き。NDCG@5の関連度=7-評点（線形利得）、上位5曲平均評点、MAE。設定は今回固定。
出力: result.md, statistics.csv, metrics.csv, fold_scores.csv, pictures, models。
  個票・参加者識別情報を保存しない。実行記録はoutputs/exp029/<実行ID>。
実行結果: 92名・2760試行、5分割完了。階層回帰NDCG@5=0.804688/0.806989/0.833253（3/5/10曲）。
  個人別Ridge=0.773195/0.792725/0.834327。曲平均=0.783795/0.790743/0.798727。
  階層回帰の分割NDCG標準偏差=実行記録参照。固定alpha=100（印象）、10（個人・全体）。
  3/5曲の曲平均に対する差はHolm補正後有意でない。既存曲のみの探索的評価。
"""
from pathlib import Path
from datetime import datetime
import importlib.util
import json
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import wilcoxon
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
IMP=['bright_dark','smooth_rough','rich_thin','clear_muddy','intense_calm','heavy_light','soft_hard','thick_thin']
LABEL={'hierarchical':'階層回帰','ridge':'個人別Ridge','profile':'高評価曲の印象平均','pooled':'全体回帰','popularity':'他参加者の曲平均'}
MODELS=list(LABEL)
KS=[3,5,10]
SEED=20261127

def fit_hierarchy(groups):
    # beta: population slope/intercept; diagonal random-effect covariance D.
    p=groups[0][0].shape[1]
    def solve(theta, details=False):
        noise,inter,slope=np.exp(theta)
        dv=np.r_[inter,np.repeat(slope,p-1)]
        A=np.zeros((p,p)); b=np.zeros(p); logdet=0.; cache=[]
        for z,y in groups:
            c=cho_factor(noise*np.eye(len(y))+(z*dv)@z.T,lower=True)
            iz=cho_solve(c,z); iy=cho_solve(c,y)
            A+=z.T@iz; b+=z.T@iy
            logdet+=2*np.log(np.diag(c[0])).sum()
            cache.append((z,y,c))
        beta=np.linalg.solve(A+np.eye(p)*1e-9,b)
        val=logdet+sum((y-z@beta)@cho_solve(c,y-z@beta) for z,y,c in cache)
        return (beta,dv,noise) if details else val/2
    opt=minimize(solve,np.log([1.,.5,.1]),method='L-BFGS-B',bounds=[(-9,5)]*3)
    if not opt.success:
        raise RuntimeError('階層回帰が未収束: '+opt.message)
    return (*solve(opt.x,True),float(opt.fun))

def adapt(z,y,beta,dv,noise):
    c=cho_factor(noise*np.eye(len(y))+(z*dv)@z.T,lower=True)
    return beta+dv*(z.T@cho_solve(c,y-z@beta))

def order_songs(x,common):
    a=x.loc[common].to_numpy()
    selected=[int(np.argmin(np.sum((a-a.mean(axis=0))**2,axis=1)))]
    while len(selected)<10:
        distance=np.min(np.sum((a[:,None,:]-a[selected][None,:,:])**2,axis=2),axis=1)
        distance[selected]=-np.inf
        selected.append(int(np.argmax(distance)))
    return [common[i] for i in selected]

def evaluate(y,score):
    # Lower predicted rating is better; average equal-score permutations exactly.
    rel=7-y
    discount=1/np.log2(np.arange(2,min(5,len(y))+2))
    rank=np.argsort(score,kind='stable'); ordered=score[rank]
    gain=[]; ratings=[]
    for val in np.unique(ordered):
        ids=np.flatnonzero(score==val)
        gain.extend([rel[ids].mean()]*len(ids)); ratings.extend([y[ids].mean()]*len(ids))
    ideal=np.sort(rel)[::-1][:5]@discount
    ndcg=np.dot(np.asarray(gain)[:5],discount)/ideal if ideal>0 else np.nan
    return dict(ndcg=ndcg,top5_rating=np.mean(ratings[:5]))

def main():
    spec=importlib.util.spec_from_file_location('exp025',ROOT/'experiment/印象推定/exp025_音源特徴量による楽曲印象予測/analyze.py')
    source=importlib.util.module_from_spec(spec); spec.loader.exec_module(source)
    acoustic,_,_,_=source.load_data()
    d=pd.read_excel(ROOT/'datas/本実験データ_92名 (1).xlsx',sheet_name='除外後データ')
    d=d.loc[d.is_practice.astype(str).str.upper().eq('FALSE') & d.song_type.isin(['common','random_train','random_test']),['participant_id','song_id','song_type']+IMP+['like_dislike']].copy()
    d['filename']=d.song_id.str.rsplit('__',n=1).str[-1]
    assert not d.duplicated(['participant_id','filename']).any()
    assert d.groupby('participant_id').size().eq(30).all()
    common=sorted(d.loc[d.song_type.eq('common'),'filename'].unique())
    users=np.array(sorted(d.participant_id.unique()))
    rows=[]; coefs=[]; manifests=[]
    for fold,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=SEED).split(users),1):
        train=d[d.participant_id.isin(users[tr])]; test=d[d.participant_id.isin(users[te])]
        assert set(train.participant_id).isdisjoint(test.participant_id)
        means=train.groupby('filename')[IMP].mean().loc[acoustic.index]
        assert means.notna().all().all()
        impression=make_pipeline(StandardScaler(),Ridge(alpha=100.)).fit(acoustic,means)
        pred=pd.DataFrame(impression.predict(acoustic),index=acoustic.index,columns=IMP)
        scaler=StandardScaler().fit(pred)
        x=pd.DataFrame(scaler.transform(pred),index=pred.index,columns=IMP)
        sequence=order_songs(x,common)
        z=pd.DataFrame(np.c_[np.ones(len(x)),x],index=x.index,columns=['intercept']+IMP)
        groups=[(z.loc[g.filename].to_numpy(),g.like_dislike.to_numpy(float)) for _,g in train.groupby('participant_id')]
        beta,dv,noise,objective=fit_hierarchy(groups)
        pooled=Ridge(alpha=10.).fit(x.loc[train.filename],train.like_dislike)
        pop=train.groupby('filename').like_dislike.mean()
        for term,b,v in zip(z.columns,beta,dv):
            coefs.append(dict(model='hierarchical',fold=fold,term=term,coefficient=b,random_effect_variance=v,statistic=np.nan,p_value=np.nan,note='経験ベイズ固定効果。推定後の係数検定なし'))
        manifests.append(dict(fold=fold,n_train_users=len(tr),n_test_users=len(te),noise_variance=noise,objective=objective,support_sequence=sequence))
        for _,g in test.groupby('participant_id'):
            g=g.set_index('filename')
            for k in KS:
                support=sequence[:k]; targets=g.index[~g.index.isin(support)]
                assert len(targets)==30-k and set(targets).isdisjoint(support)
                ys=g.loc[support,'like_dislike'].to_numpy(float)
                yt=g.loc[targets,'like_dislike'].to_numpy(float)
                personal=adapt(z.loc[support].to_numpy(),ys,beta,dv,noise)
                individual=Ridge(alpha=10.).fit(x.loc[support],ys)
                liked=ys<=3
                if not liked.any(): liked=ys==ys.min()
                center=x.loc[support].to_numpy()[liked].mean(axis=0)
                predictions={'hierarchical':z.loc[targets].to_numpy()@personal,
                    'ridge':individual.predict(x.loc[targets]),
                    'pooled':pooled.predict(x.loc[targets]),
                    'popularity':pop.loc[targets].to_numpy(),
                    'profile':np.sum((x.loc[targets].to_numpy()-center)**2,axis=1)}
                for name,pr in predictions.items():
                    m=evaluate(yt,pr)
                    rows.append(dict(fold=fold,k=k,model=name,ndcg=m['ndcg'],top5_rating=m['top5_rating'],mae=np.mean(np.abs(yt-pr)) if name!='profile' else np.nan))
        print(f'fold {fold}/5 complete',flush=True)
        joblib.dump(dict(impression=impression,scaler=scaler,beta=beta,random_variance=dv,noise_variance=noise,features=list(acoustic.columns),impressions=IMP,support_sequence=sequence),OUT/'models'/f'fold_{fold}.joblib')
    scores=pd.DataFrame(rows)
    metrics=scores.groupby(['k','model'])[['ndcg','top5_rating','mae']].mean().reset_index()
    fold_scores=scores.groupby(['fold','k','model'])[['ndcg','top5_rating','mae']].mean().reset_index()
    tests=[]
    for k in KS:
        h=scores[(scores.k==k)&(scores.model=='hierarchical')].ndcg.to_numpy()
        for name in [m for m in MODELS if m!='hierarchical']:
            other=scores[(scores.k==k)&(scores.model==name)].ndcg.to_numpy()
            diff=h-other
            valid=np.isfinite(diff); delta=diff[valid]
            stat,p=wilcoxon(delta) if np.any(delta!=0) else (0.,1.)
            tests.append(dict(model='paired_Wilcoxon_NDCG',k=k,term='hierarchical - '+name,coefficient=delta.mean(),statistic=stat,p_value=p,n=len(delta),note='参加者内対応。学習分割の共有により探索的な検定'))
    # Holm across all 12 planned NDCG comparisons.
    ix=np.argsort([t['p_value'] for t in tests]); prev=0.
    for rank,i in enumerate(ix):
        prev=max(prev,min(1.,tests[i]['p_value']*(len(tests)-rank)))
        tests[i]['p_adjusted']=prev
    pd.DataFrame(coefs+tests).to_csv(OUT/'statistics.csv',index=False)
    metrics.to_csv(OUT/'metrics.csv',index=False); fold_scores.to_csv(OUT/'fold_scores.csv',index=False)
    # Participant-level values remain only in memory.
    fonts={f.name for f in font_manager.fontManager.ttflist}
    for font in ['Hiragino Sans','Hiragino Kaku Gothic ProN','Noto Sans CJK JP']:
        if font in fonts: plt.rcParams['font.family']=font; break
    plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(1,3,figsize=(18,5))
    for ax,k in zip(axes,KS):
        for name in MODELS:
            a=fold_scores[(fold_scores.k==k)&(fold_scores.model==name)]
            ax.plot(a.fold,a.ndcg,'o-',label=LABEL[name])
        ax.set(title=f'初期{k}曲',xlabel='参加者の評価分割',ylabel='NDCG@5（大きいほど良い）',xticks=range(1,6),ylim=(0,1))
    axes[-1].legend(fontsize=9)
    fig.suptitle('新規利用者への推薦：参加者単位5分割');fig.tight_layout();fig.savefig(OUT/'pictures/ndcg_scores.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,6))
    importance=pd.DataFrame(coefs).query('term != "intercept"').assign(value=lambda a:a.coefficient.abs()).groupby('term').value.mean().sort_values()
    ax.barh(importance.index,importance.values);ax.set(xlabel='全体重みの絶対値（5分割平均）',title='階層回帰の印象軸の重み（個人差・因果効果を表さない）')
    fig.tight_layout();fig.savefig(OUT/'pictures/feature_importance.png',dpi=150);plt.close(fig)
    lines=['# 新規利用者の印象による推薦','',f'92名・60曲・{len(d)}試行。参加者単位5分割で、新規利用者の共通曲3・5・10曲の好み回答から残り27・25・20曲を順位付けした。1が好き、7が嫌い（ユーザー確認済み）。','', '| 初期曲数 | 方法 | NDCG@5 ↑ | 上位5曲の平均評点 ↓ | MAE ↓ |','|---:|---|---:|---:|---:|']
    for _,r in metrics.iterrows():
        mae='対象外' if pd.isna(r.mae) else f'{r.mae:.3f}'
        lines.append(f'| {r.k} | {LABEL[r.model]} | {r.ndcg:.3f} | {r.top5_rating:.3f} | {mae} |')
    lines+=['','## 解釈','']
    for k in KS:
        a=metrics[metrics.k==k];best=a.loc[a.ndcg.idxmax()]
        h=a[a.model=='hierarchical'].iloc[0];b=a[a.model=='popularity'].iloc[0]
        lines.append(f'- 初期{k}曲：NDCG@5の最大は{LABEL[best.model]}（{best.ndcg:.3f}）。階層回帰は{h.ndcg:.3f}、他参加者の曲平均は{b.ndcg:.3f}、差は{h.ndcg-b.ndcg:+.3f}。')
    lines+=['','階層回帰は3曲・5曲で平均NDCGが最大だったが、他参加者の曲平均に対する差のHolm調整済みp値はそれぞれ0.656、0.427で、少数回答での改善は確立していない。10曲では階層回帰と個人別Ridgeがほぼ同じだった。階層回帰と曲平均の10曲条件の比較はHolm調整済みp=0.0199だが、学習の共有を含む探索的検定として解釈する。','', '初期の実装候補は階層回帰としつつ、簡単な個人別Ridgeを残す。印象の単純平均だけを採用する根拠は今回弱い。次は新しい参加者を実際に導入し、固定した候補集合で評価する。']
    lines+=['','推薦方法の優劣はNDCG@5・上位評点と個人化をしない曲平均との比較で判断する。モデルの複雑さ自体を改善の根拠にしない。','', '## 評価の範囲と限界','','- 既存曲・新規利用者の開発時評価。候補曲はその参加者が実際に評価した曲に限る。全60曲からの検索性能や新規楽曲への性能ではない。','- 初期曲は過去の提示順ではなく、各学習分割だけで選び直した仮想の導入曲。実際の逐次利用や順序効果を再現していない。初期曲数により評価候補集合が変わるため、曲数間の数値差を学習効果だけとは解釈しない。','- 対象参加者の初期回答以外は学習・印象の曲平均・標準化に使用しない。対象者の印象評定も入力しない。','- 既存曲の印象予測は学習参加者の曲平均に当てはめた予測。未知曲への外挿評価ではない。','- alpha等は今回固定、階層分散は各学習参加者だけの周辺最尤推定。入れ子CVによる最適化は実施していない。全体回帰と個人回帰の正則化も最適化していない。','- 1〜7を連続値近似。順位利得は7-評点で線形。全曲7の人はNDCGを未定義として除外する。高評価曲中心の距離は評点ではないためMAE対象外。','- Wilcoxon検定は参加者を対応単位として12比較をHolm法で補正。学習を共有するため独立性は保証されず探索的。p値だけで有効性を判断しない。','- 好み区間・本人の印象評定・能動的な初期曲更新は今回未使用。既存の除外条件は台帳の未確認事項を引き継ぐ。','', '[分析・再実行](README.md) · [集約性能](metrics.csv) · [分割別性能](fold_scores.csv) · [係数・統計検定](statistics.csv)','', '[分割別の推薦性能](pictures/ndcg_scores.png) · [印象軸の重み](pictures/feature_importance.png)']
    (OUT/'result.md').write_text('\n'.join(lines)+'\n')
    manifest=dict(seed=SEED,n_users=len(users),n_trials=len(d),folds=manifests,like_direction='1=好き、7=嫌い',metric='NDCG@5 linear gain=7-rating',impression_alpha=100,personal_ridge_alpha=10,metrics=metrics.to_dict('records'))
    text=json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=True)
    (OUT/'run_manifest.json').write_text(text)
    run=ROOT/'outputs/exp029'/datetime.now().strftime('%Y%m%dT%H%M%S');run.mkdir(parents=True)
    (run/'manifest.json').write_text(text)
    print(metrics.to_string(index=False))

if __name__=='__main__':
    (OUT/'pictures').mkdir(exist_ok=True);(OUT/'models').mkdir(exist_ok=True)
    main()
