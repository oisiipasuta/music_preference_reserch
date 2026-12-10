suppressPackageStartupMessages({library(ggplot2);library(ragg)})
out <- 'experiment/推薦システム/exp042_4秒以降の聴取者群別予測'
d <- read.csv(file.path(out,'summary.csv'))
d$model<-factor(d$model,levels=c('時刻のみ','全員共通','2群','4群'))
p<-ggplot(d,aes(model,log_loss,fill=model))+geom_col(show.legend=FALSE)+geom_text(aes(label=sprintf('%.4f',log_loss)),vjust=-.5)+coord_cartesian(ylim=c(5.4,5.7))+labs(title='4秒以降の押下：提示音源を外した予測',subtitle='対数損失の試行平均。縦軸は拡大表示',x='モデル',y='対数損失（小さいほど良い）')+theme_minimal(base_family='Hiragino Sans',base_size=12)
ggsave(file.path(out,'pictures/log_loss.png'),p,width=9,height=6,dpi=150,device=agg_png,bg='white')
z<-rbind(data.frame(model=d$model,metric='上位1窓',value=d$near1),data.frame(model=d$model,metric='重複しない上位5窓',value=d$near5))
p<-ggplot(z,aes(model,value*100,fill=metric))+geom_col(position='dodge')+geom_text(aes(label=sprintf('%.1f%%',value*100)),position=position_dodge(.9),vjust=-.4)+scale_y_continuous(limits=c(0,100))+labs(title='正解区間から2秒以内の候補が含まれた割合',subtitle='5候補は互いに重ならないよう選択',x='モデル',y='該当する試行（%）',fill='候補')+theme_minimal(base_family='Hiragino Sans',base_size=12)
ggsave(file.path(out,'pictures/near.png'),p,width=9,height=6,dpi=150,device=agg_png,bg='white')
