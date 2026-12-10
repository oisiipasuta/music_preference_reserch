suppressPackageStartupMessages({library(ggplot2);library(ragg)})
out <- 'experiment/推薦システム/exp041_聴取者クラスタによる好み区間予測'
d <- read.csv(file.path(out,'statistics.csv'),check.names=FALSE)
d <- d[d$fold != '全体',]
d$model <- factor(d$model, levels=c('時刻のみ','全員共通','2群','4群'))
d$fold <- factor(d$fold)
p <- ggplot(d,aes(fold,log_loss,group=model,color=model))+geom_line()+geom_point(size=2.5)+labs(title='未知の元音源における選択窓の対数損失',subtitle='評価曲の元音源を除外してクラスタ作成・学習',x='評価フォールド',y='対数損失（小さいほど良い）',color='モデル',caption='フォールドは元音源単位。被験者・学習データを共有するため独立ではない。')+theme_minimal(base_family='Hiragino Sans',base_size=13)
ggsave(file.path(out,'pictures/log_loss.png'),p,width=9,height=6,dpi=150,device=agg_png,bg='white')
p <- ggplot(d,aes(fold,rank_percentile*100,group=model,color=model))+geom_line()+geom_point(size=2.5)+labs(title='未知の元音源における選択窓の順位',subtitle='最上位100%、最下位0%',x='評価フォールド',y='平均順位百分位（%）',color='モデル',caption='各フォールドの押下あり試行の平均。')+theme_minimal(base_family='Hiragino Sans',base_size=13)
ggsave(file.path(out,'pictures/rank.png'),p,width=9,height=6,dpi=150,device=agg_png,bg='white')
