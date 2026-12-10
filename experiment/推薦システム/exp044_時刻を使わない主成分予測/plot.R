suppressPackageStartupMessages({library(ggplot2);library(ragg)})
out <- 'experiment/推薦システム/exp044_時刻を使わない主成分予測'
d <- read.csv(file.path(out,'summary.csv'));d$model<-factor(d$model,levels=c('元特徴量','主成分','元特徴量・4群','主成分・4群'))
p<-ggplot(d,aes(model,mean_overlap,fill=model))+geom_col(show.legend=FALSE)+geom_text(aes(label=sprintf('%.3f秒',mean_overlap)),vjust=-.4,size=4)+scale_y_continuous(limits=c(0,1.1))+labs(title='時刻の説明変数を使わない予測の平均重複時間',subtitle='4秒以上の押下・評価音源を1曲ずつ除外',x='モデル',y='最上位窓と選択区間の平均重複時間（秒）')+theme_minimal(base_family='Hiragino Sans',base_size=12)
ggsave(file.path(out,'pictures/overlap.png'),p,width=9,height=6,dpi=150,device=agg_png,bg='white')
z<-rbind(data.frame(model=d$model,metric='2秒以上重複',value=d$overlap2),data.frame(model=d$model,metric='重複なし',value=d$overlap0))
p<-ggplot(z,aes(model,value*100,fill=metric))+geom_col(position='dodge')+geom_text(aes(label=sprintf('%.1f%%',value*100)),position=position_dodge(.9),vjust=-.4,size=4)+scale_y_continuous(limits=c(0,90))+labs(title='最上位窓と選択区間の重複割合',x='モデル',y='試行の割合（%）',fill='重複の条件')+theme_minimal(base_family='Hiragino Sans',base_size=12)
ggsave(file.path(out,'pictures/overlap_rates.png'),p,width=9,height=6,dpi=150,device=agg_png,bg='white')
