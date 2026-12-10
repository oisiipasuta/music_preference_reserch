args <- commandArgs(trailingOnly=FALSE)
folder <- dirname(sub('--file=', '', args[grepl('^--file=',args)]))
d <- read.csv(file.path(folder,'fold_scores.csv'))
png(file.path(folder,'pictures','ndcg_scores.png'),width=1500,height=500,type='quartz')
par(mfrow=c(1,3),family='Hiragino Sans')
for(m in c(3,5,10)) {
 s <- subset(d,d$m==m & !grepl('直接',d$model)); models <- unique(s$model)
 plot(NA,xlim=c(1,5),ylim=range(s$ndcg),xlab='評価分割',ylab='NDCG@5',main=paste('初期',m,'曲'))
 for(i in seq_along(models)) {g <- subset(s,model==models[i]); lines(g$fold,g$ndcg,col=i,type='b')}
 labs <- sapply(models,function(n) {v <- s$ndcg[s$model==n]; sprintf('%s %.3f±%.3f',n,mean(v),sd(v))})
 legend('bottomleft',labs,col=seq_along(models),lty=1,cex=.7)
}
dev.off()
x <- read.csv(file.path(folder,'pca_feature_contributions.csv')); x <- tail(x[order(x$importance),],20)
png(file.path(folder,'pictures','feature_importance.png'),width=1300,height=1000,type='quartz')
par(mar=c(5,18,4,2),family='Hiragino Sans'); barplot(x$importance,names.arg=x$feature,horiz=TRUE,las=1,cex.names=.8,xlab='入力標準化空間の係数絶対値平均',main='結合PCA・印象回帰の係数（8出力平均）'); dev.off()
