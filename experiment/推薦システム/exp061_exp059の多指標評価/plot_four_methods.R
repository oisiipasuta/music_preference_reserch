args <- commandArgs(trailingOnly=FALSE)
folder <- dirname(sub('--file=', '', args[grepl('^--file=',args)]))
d <- read.csv(file.path(folder,'four_method_metrics.csv'))
models <- c('直接全体のみ','直接結合','全体のみ','結合')
cols <- c('#888888','#2477B5','#888888','#2477B5'); types <- c(2,2,1,1)
png(file.path(folder,'pictures','four_methods.png'),width=1800,height=850,res=150,type='quartz')
par(mfrow=c(1,2),family='Hiragino Sans',mar=c(5,5,4,1),oma=c(6,0,3,0))
for(metric in c('ndcg','top5_rating')) {
 s <- d[d$metric==metric,]; ran <- range(s$mean); pad <- diff(ran)*.25
 plot(NA,xlim=c(1,3),ylim=ran+c(-pad,pad),xaxt='n',xlab='初期聴取楽曲数',ylab=ifelse(metric=='ndcg','NDCG@5（高いほど良い）','上位5曲平均評点（低いほど良い）'),main=ifelse(metric=='ndcg','主評価：推薦順位','副次評価：推薦曲の好み評点'))
 axis(1,at=1:3,labels=c(3,5,10))
 for(i in 1:4) {g <- s[s$model==models[i],]; g <- g[order(g$m),]; lines(1:3,g$mean,col=cols[i],lty=types[i],lwd=2,type='b',pch=14+i)}
}
mtext('好み区間情報と印象推定：4手法の比較',outer=TRUE,side=3,line=1,cex=1.2)
mtext('① 灰・破線：全体／直接　② 青・破線：区間追加／直接',outer=TRUE,side=1,line=1,cex=.85)
mtext('③ 灰・実線：全体／印象経由　④ 青・実線：区間追加／印象経由',outer=TRUE,side=1,line=2.3,cex=.85)
mtext('曲数ごとに対象者が異なる。直接方式と印象経由では候補曲のスコア化も異なる。',outer=TRUE,side=1,line=3.6,cex=.7)
dev.off()
