suppressPackageStartupMessages({library(ggplot2);library(ragg)})
out <- 'experiment/推薦システム/exp041_聴取者クラスタによる好み区間予測'
d <- read.csv(file.path(out,'diagnostic_summary.csv'))
d$model <- factor(d$model,levels=c('時刻のみ','全員共通','2群','4群'))
z <- rbind(data.frame(model=d$model,metric='上位1窓',rate=d$near1),data.frame(model=d$model,metric='重複しない上位5窓',rate=d$near5))
p <- ggplot(z,aes(model,rate*100,fill=metric))+geom_col(position='dodge')+geom_text(aes(label=sprintf('%.1f%%',rate*100)),position=position_dodge(.9),vjust=-.4,size=4)+scale_y_continuous(limits=c(0,100))+labs(title='正解区間から2秒以内の候補が含まれた割合',subtitle='5窓は候補同士の重複を避けた選出',x='モデル',y='該当する押下あり試行（%）',fill='候補')+theme_minimal(base_family='Hiragino Sans',base_size=12)
ggsave(file.path(out,'pictures/diagnostic_near.png'),p,width=9,height=6,dpi=150,device=agg_png,bg='white')
x<-read.csv(file.path(out,'participant_summary.csv'));x<-x[x$baseline=='全員共通' & x$model %in% c('2群','4群'),]
y<-rbind(data.frame(model=x$model,category='改善',count=x$loss_improved),data.frame(model=x$model,category='悪化',count=x$loss_worsened),data.frame(model=x$model,category='同じ',count=x$loss_equal))
y$category<-factor(y$category,levels=c('改善','悪化','同じ'))
p<-ggplot(y,aes(model,count,fill=category))+geom_col()+geom_text(aes(label=ifelse(count>0,count,'')),position=position_stack(vjust=.5))+labs(title='全員共通モデルと比べた聴取者ごとの変化',subtitle='各聴取者の平均対数損失で比較',x='モデル',y='聴取者数',fill='変化')+theme_minimal(base_family='Hiragino Sans',base_size=12)
ggsave(file.path(out,'pictures/diagnostic_participants.png'),p,width=8,height=6,dpi=150,device=agg_png,bg='white')
