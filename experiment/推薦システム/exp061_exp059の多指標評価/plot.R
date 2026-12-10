args <- commandArgs(trailingOnly=FALSE)
folder <- dirname(sub('--file=', '', args[grepl('^--file=',args)]))
d <- read.csv(file.path(folder,'fold_scores.csv'))
keys <- c('top5_rating','rating_at1','spearman','precision_at5_le3','recall_at5_le3','ap_le3')
titles <- c('上位5曲平均評点（低いほど良い）','上位1曲評点（低いほど良い）','順位相関（高いほど良い）','適合率@5（評点3以下）','再現率@5（評点3以下）','平均適合率（評点3以下）')
png(file.path(folder,'pictures','metric_scores.png'),width=1800,height=1000,type='quartz')
par(mfrow=c(2,3),family='Hiragino Sans')
for(j in seq_along(keys)) {
 s <- subset(d,metric==keys[j] & model %in% c('全体のみ','結合'))
 plot(NA,xlim=c(1,5),ylim=range(s$value,na.rm=TRUE),xlab='評価分割',ylab='指標値',main=titles[j])
 for(i in seq_along(c(3,5,10))) for(mod in c('全体のみ','結合')) {g <- subset(s,m==c(3,5,10)[i] & model==mod); lines(g$fold,g$value,col=i,lty=ifelse(mod=='結合',1,2),type='b')}
 legend('bottomleft',c('3曲','5曲','10曲','結合','全体のみ'),col=c(1,2,3,1,1),lty=c(1,1,1,1,2),cex=.7)
}
dev.off()
x <- read.csv(file.path(folder,'pca_feature_contributions.csv')); x <- tail(x[order(x$importance),],20)
png(file.path(folder,'pictures','feature_importance.png'),width=1300,height=1000,type='quartz')
par(mar=c(5,18,4,2),family='Hiragino Sans'); barplot(x$importance,names.arg=x$feature,horiz=TRUE,las=1,cex.names=.8,xlab='入力標準化空間の係数絶対値平均',main='結合PCA・印象回帰の係数（8出力平均）'); dev.off()
