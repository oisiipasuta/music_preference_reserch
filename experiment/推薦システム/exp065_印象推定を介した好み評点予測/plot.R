args <- commandArgs(trailingOnly=FALSE); folder <- dirname(sub('--file=', '', args[grepl('^--file=',args)]))
d <- read.csv(file.path(folder,'recommendation_metrics.csv')); f <- read.csv(file.path(folder,'fold_scores.csv')); out <- file.path(folder,'pictures'); dir.create(out,showWarnings=FALSE)
models <- c('全体印象嗜好','全体＋区間印象嗜好','結合印象嗜好'); colors <- c('#929CA6','#376FA5','#E28A39')
keys <- c('mae','rmse','ndcg','top5'); labels <- c('好み評点 MAE（低いほど良い）','好み評点 RMSE（低いほど良い）','NDCG@5（高いほど良い）','上位5曲平均評点（低いほど良い）')
png(file.path(out,'metric_scores.png'),width=1800,height=1200,res=150,type='quartz'); par(mfrow=c(2,2),family='Hiragino Sans',mar=c(4,4,3,1),oma=c(4,0,1,0))
for(j in 1:4) {
 s <- d[d$metric==keys[j]&d$model %in% models,]; ran <- range(s$mean); pad <- max(diff(ran)*.2,.01)
 plot(NA,xlim=c(1,3),ylim=ran+c(-pad,pad),xaxt='n',xlab='初期聴取楽曲数',ylab='評価値',main=labels[j]); axis(1,at=1:3,labels=c(3,5,10))
 for(i in 1:3) {g <- s[s$model==models[i],]; g <- g[order(g$m),]; lines(1:3,g$mean,type='b',col=colors[i],pch=15+i,lwd=2)}
}
mtext('灰：全体印象嗜好　青：別々推定で区間追加　橙：結合印象嗜好',outer=TRUE,side=1,line=1,cex=1)
mtext('参加者5分割×候補曲5分割のOOF評価。曲数間で評価参加者が異なる。',outer=TRUE,side=1,line=2.5,cex=.8); dev.off()
png(file.path(out,'fold_metric_scores.png'),width=1800,height=1200,res=150,type='quartz'); par(mfrow=c(2,3),family='Hiragino Sans',mar=c(4,4,3,1),oma=c(4,0,1,0))
for(key in c('mae','ndcg')) for(m in c(3,5,10)) {
 s <- f[f$metric==key&f$m==m&f$model %in% models,]
 plot(NA,xlim=c(1,5),ylim=range(s$value),xlab='参加者分割',ylab=ifelse(key=='mae','MAE（低いほど良い）','NDCG@5（高いほど良い）'),main=paste('初期',m,'曲'))
 for(i in 1:3) {g <- s[s$model==models[i],]; lines(g$fold,g$value,type='b',col=colors[i],pch=15+i);}
}
mtext('灰：全体印象嗜好　青：別々推定で区間追加　橙：結合印象嗜好',side=1,outer=TRUE,line=1)
mtext('分割別平均・標準偏差はfold_score_summary.csv参照。',side=1,outer=TRUE,line=2.5); dev.off()
c <- read.csv(file.path(folder,'coefficient_importance.csv')); s <- subset(c,model=='結合印象嗜好'); v <- aggregate(importance~feature,s,mean); v <- tail(v[order(v$importance),],20)
png(file.path(out,'feature_importance.png'),width=1400,height=1100,res=150,type='quartz'); par(family='Hiragino Sans',mar=c(5,16,4,1)); barplot(v$importance,names.arg=v$feature,horiz=TRUE,las=1,cex.names=.75,col='#376FA5',border=NA,xlab='標準化回帰入力の係数絶対値平均',main='結合印象嗜好：回帰係数の大きさ'); dev.off()
