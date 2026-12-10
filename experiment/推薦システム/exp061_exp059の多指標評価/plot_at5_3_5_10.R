args <- commandArgs(trailingOnly=TRUE)
root <- args[1]
p1 <- file.path(root,'experiment/推薦システム/exp062_exp059の初期1曲多指標評価')
p3 <- file.path(root,'experiment/推薦システム/exp061_exp059の多指標評価')
d <- rbind(read.csv(file.path(p1,'recommendation_metrics.csv')),read.csv(file.path(p3,'recommendation_metrics.csv')))
s <- rbind(read.csv(file.path(p1,'primary_comparison.csv')),read.csv(file.path(p3,'primary_comparison.csv')))
out <- file.path(p3,'pictures')
keys <- c('ndcg','top5_rating','regret_at5','precision_at5_le3','recall_at5_le3','hit_at5_le3')
labels <- c('NDCG@5 ↑','上位5曲平均評点 ↓','理想評点との差@5 ↓','適合率@5（評点3以下）↑','再現率@5（評点3以下）↑','ヒット率@5（評点3以下）↑')
ms <- c(3,5,10); cols <- c('#2878B5','#E87524')
png(file.path(out,'at5_initial_3_5_10.png'),width=2100,height=1100,res=160,type='quartz')
par(mfrow=c(2,3),family='Hiragino Sans',mar=c(4,4.4,3.7,1),oma=c(4,0,4,0))
for(j in seq_along(keys)) {
 sub <- subset(d,metric==keys[j] & model %in% c('全体のみ','結合'))
 vals <- matrix(NA,2,length(ms))
 for(i in seq_along(ms)) for(k in 1:2) vals[k,i] <- sub$mean[sub$m==ms[i]&sub$model==c('全体のみ','結合')[k]]
 ran <- range(vals); span <- max(diff(ran),.01)
 bp <- barplot(vals,beside=TRUE,col=cols,border=NA,names.arg=ms,ylim=c(max(0,ran[1]-span*.6),ran[2]+span*1.1),xpd=FALSE,ylab='評価値',xlab='初期曲数',main=labels[j],cex.main=.9)
 text(bp,vals,labels=sprintf('%.3f',vals),pos=3,cex=.65)
 for(i in seq_along(ms)) {
  pv <- s$p_value[s$m==ms[i]&s$metric==keys[j]]
  text(mean(bp[,i]),ran[2]+span*.72,sprintf('p=%.4f%s',pv,ifelse(pv<.05,' *','')),cex=.66,col=ifelse(pv<.05,'#B22222','#444444'))
 }
}
mtext('上位5曲（@5）での推薦性能：全体のみと好み区間平均の追加',outer=TRUE,side=3,line=1.7,cex=1.25)
mtext('青：全体のみ　橙：区間平均を追加　　* 未補正p < 0.05（対応Wilcoxon検定）',outer=TRUE,side=1,line=1,cex=.85)
mtext('初期曲数ごとに対象参加者が異なるため、曲数間の変化は学習効果の直接比較ではない。',outer=TRUE,side=1,line=2.3,cex=.75)
dev.off()
