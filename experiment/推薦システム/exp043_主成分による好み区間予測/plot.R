suppressPackageStartupMessages({library(ggplot2);library(ragg)})
out <- 'experiment/推薦システム/exp043_主成分による好み区間予測'
d <- read.csv(file.path(out,'summary.csv')); d$model<-factor(d$model,levels=c('時刻のみ','元特徴量','主成分','元特徴量・2群','主成分・2群','元特徴量・4群','主成分・4群'))
p<-ggplot(d,aes(model,mean_overlap,fill=model))+geom_col(show.legend=FALSE)+geom_text(aes(label=sprintf('%.2f秒',mean_overlap)),vjust=-.35,size=3.7)+scale_y_continuous(limits=c(0,1.05))+labs(title='最上位窓と好み区間の平均重複時間',subtitle='4秒以上の押下・提示音源を1曲ずつ外して評価',x='モデル',y='平均重複時間（秒）')+theme_minimal(base_family='Hiragino Sans',base_size=12)+theme(axis.text.x=element_text(angle=25,hjust=1))
ggsave(file.path(out,'pictures/overlap.png'),p,width=10,height=6,dpi=150,device=agg_png,bg='white')
v<-read.csv(file.path(out,'pca_variance.csv'));v<-v[v$component<=5,]
p<-ggplot(v,aes(factor(component),ratio*100))+geom_boxplot(fill='#8cbac8')+labs(title='音響特徴量の主成分寄与率',subtitle='各フォールドの学習曲から計算。累積80%以上の5成分を採用',x='主成分',y='分散の寄与率（%）',caption='寄与率は予測への貢献度を示すものではない。')+theme_minimal(base_family='Hiragino Sans',base_size=12)
ggsave(file.path(out,'pictures/pca_variance.png'),p,width=9,height=6,dpi=150,device=agg_png,bg='white')
