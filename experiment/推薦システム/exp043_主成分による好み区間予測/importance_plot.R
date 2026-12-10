suppressPackageStartupMessages({library(ggplot2);library(ragg)})
out <- 'experiment/推薦システム/exp043_主成分による好み区間予測'
d <- read.csv(file.path(out,'permutation_importance.csv'))
for (model in unique(d$model)) {
  z<-d[d$model==model,];z<-z[order(z$overlap_decrease,decreasing=TRUE),][1:10,];z$feature<-factor(z$feature,levels=rev(z$feature))
  p<-ggplot(z,aes(overlap_decrease,feature))+geom_vline(xintercept=0,color='grey60')+geom_col(fill='#33778a')+labs(title=paste0(model,'：予測への特徴量の影響'),subtitle='評価音源内で各特徴量を置換したときの平均重複時間の減少',x='平均重複時間の減少（秒）',y='音響特徴量',caption='5回置換・15分割。特徴間の相関があり、因果効果ではない。')+theme_minimal(base_family='Hiragino Sans',base_size=12)
  filename<-if(model=='元特徴量・全員共通') 'importance_raw.png' else 'importance_pca.png'
  ggsave(file.path(out,'pictures',filename),p,width=9,height=6,dpi=150,device=agg_png,bg='white')
}
