suppressPackageStartupMessages({library(ggplot2);library(ragg)})
out <- 'experiment/推薦システム/exp041_聴取者クラスタによる好み区間予測'
d <- read.csv(file.path(out,'early_subgroup_summary.csv'))
d <- d[d$basis != '固定4秒',]
d$model <- factor(d$model,levels=c('時刻のみ','全員共通','2群','4群'))
p <- ggplot(d,aes(model,near1*100,fill=category))+geom_col(position='dodge')+geom_text(aes(label=sprintf('%.1f%%',near1*100)),position=position_dodge(.9),vjust=-.4,size=3.7)+scale_y_continuous(limits=c(0,110))+labs(title='最上位窓が正解の2秒以内にある割合',subtitle='押下時刻で事後層別。2群・4群は最大4秒基準',x='モデル',y='割合（%）',fill='最終選択の押下時刻',caption='4秒未満の正解はいずれも冒頭0〜4秒。')+theme_minimal(base_family='Hiragino Sans',base_size=12)
ggsave(file.path(out,'pictures/early_near1.png'),p,width=9,height=6,dpi=150,device=agg_png,bg='white')
x<-read.csv(file.path(out,'window_basis_ari.csv'));x$groups<-factor(x$groups,labels=c('2群','4群'))
p<-ggplot(x,aes(factor(fold),ari,group=groups,color=groups))+geom_line()+geom_point(size=3)+scale_y_continuous(limits=c(0,1))+labs(title='分類基準を変えたときの群分けの一致',subtitle='最大4秒窓と固定4秒窓で分類を再作成',x='評価フォールド',y='調整Rand指数（ARI）',color='群数')+theme_minimal(base_family='Hiragino Sans',base_size=12)
ggsave(file.path(out,'pictures/window_basis_ari.png'),p,width=9,height=6,dpi=150,device=agg_png,bg='white')
