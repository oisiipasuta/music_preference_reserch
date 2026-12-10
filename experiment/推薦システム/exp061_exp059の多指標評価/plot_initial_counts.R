args <- commandArgs(trailingOnly=TRUE)
root <- args[1]
p1 <- file.path(root,'experiment/推薦システム/exp062_exp059の初期1曲多指標評価')
p3 <- file.path(root,'experiment/推薦システム/exp061_exp059の多指標評価')
d <- rbind(read.csv(file.path(p1,'recommendation_metrics.csv')),read.csv(file.path(p3,'recommendation_metrics.csv')))
s <- rbind(read.csv(file.path(p1,'primary_comparison.csv')),read.csv(file.path(p3,'primary_comparison.csv')))
out <- file.path(p3,'pictures')
keys <- c('ndcg','top5_rating','rating_at1','spearman','precision_at5_le3','recall_at5_le3','ap_le3','rr_le3','auc_le3')
labels <- c('NDCG@5 ↑','上位5曲平均評点 ↓','上位1曲評点 ↓','Spearman順位相関 ↑','適合率@5（評点3以下）↑','再現率@5（評点3以下）↑','平均適合率 MAP（評点3以下）↑','平均逆順位 MRR（評点3以下）↑','ROC-AUC（評点3以下）↑')
ms <- c(1,3,5,10); cols <- c('#2878B5','#E87524')
png(file.path(out,'initial_1_3_5_10_metrics.png'),width=2100,height=1600,res=160,type='quartz')
par(mfrow=c(3,3),family='Hiragino Sans',mar=c(4,4.4,3.7,1),oma=c(4,0,4,0))
for(j in seq_along(keys)) {
 sub <- subset(d,metric==keys[j] & model %in% c('全体のみ','結合'))
 vals <- matrix(NA,2,4)
 for(i in 1:4) for(k in 1:2) vals[k,i] <- sub$mean[sub$m==ms[i]&sub$model==c('全体のみ','結合')[k]]
 ran <- range(vals); span <- max(diff(ran),.01)
 bp <- barplot(vals,beside=TRUE,col=cols,border=NA,names.arg=ms,ylim=c(max(0,ran[1]-span*.6),ran[2]+span*1.1),xpd=FALSE,ylab='評価値',xlab='初期曲数',main=labels[j],cex.main=.9)
 text(bp,vals,labels=sprintf('%.3f',vals),pos=3,cex=.65)
 for(i in 1:4) {
  pv <- s$p_value[s$m==ms[i]&s$metric==keys[j]]
  text(mean(bp[,i]),ran[2]+span*.72,sprintf('p=%.4f%s',pv,ifelse(pv<.05,' *','')),cex=.66,col=ifelse(pv<.05,'#B22222','#444444'))
 }
}
mtext('全体の平均・分散と、好み区間平均の追加による推薦性能',outer=TRUE,side=3,line=1.7,cex=1.25)
mtext('青：全体のみ　橙：区間平均を追加　　* 未補正p < 0.05（対応Wilcoxon検定）',outer=TRUE,side=1,line=1,cex=.85)
mtext('初期曲数ごとに対象参加者が異なるため、曲数間の変化は学習効果の直接比較ではない。',outer=TRUE,side=1,line=2.3,cex=.75)
dev.off()
# 全42指標：差の方向と未補正p値。単位の違う値を同じ色尺度に混ぜず、対応差を標準偏差で割る。
allkeys <- unique(s$metric)
mat <- matrix(NA,length(allkeys),4); pmat <- mat
for(i in seq_along(allkeys)) for(j in 1:4) {
 r <- subset(s,metric==allkeys[i]&m==ms[j]); direction <- ifelse(grepl('rating|regret|top5',allkeys[i]),-1,1)
 # coefficientは全体−結合なので符号反転
 mat[i,j] <- -r$coefficient*direction
 pmat[i,j] <- r$p_value
}
# 指標ごとの最大絶対差で色を正規化（効果量ではない）
scale <- apply(abs(mat),1,max,na.rm=TRUE); z <- mat/ifelse(scale>0,scale,1)
jp <- function(k) {
 k <- gsub('precision_at','適合率@',k); k <- gsub('recall_at','再現率@',k); k <- gsub('hit_at','ヒット率@',k)
 k <- gsub('rating_at','平均評点@',k); k <- gsub('regret_at','理想評点との差@',k)
 k <- gsub('_le2','（評点2以下）',k); k <- gsub('_le3','（評点3以下）',k)
 k <- sub('^ap','平均適合率',k); k <- sub('^rr','平均逆順位',k); k <- sub('^auc','ROC-AUC',k)
 k <- sub('^ndcg$','NDCG@5',k); k <- sub('^top5_rating$','上位5曲平均評点（同点平均）',k)
 k <- sub('^spearman$','Spearman順位相関',k); k <- sub('^kendall$','Kendall順位相関',k); k
}
png(file.path(out,'all42_metric_differences.png'),width=1500,height=2300,res=150,type='quartz')
par(family='Hiragino Sans',mar=c(5,19,6,2))
plot(NA,xlim=c(.5,4.5),ylim=c(.5,length(allkeys)+.5),axes=FALSE,xlab='初期曲数',ylab='',main='全42指標：区間平均追加による差と未補正p値')
colors <- colorRampPalette(c('#BD4B4B','#FFFFFF','#398B68'))(201)
for(i in seq_along(allkeys)) for(j in 1:4) {
 y <- length(allkeys)-i+1; value <- z[i,j]; color <- if(is.finite(value)) colors[round((value+1)*100)+1] else '#eeeeee'
 rect(j-.48,y-.48,j+.48,y+.48,col=color,border='white')
 text(j,y,sprintf('%+.4f\np=%.4f%s',mat[i,j],pmat[i,j],ifelse(pmat[i,j]<.05,' *','')),cex=.65)
}
axis(1,at=1:4,labels=ms); axis(2,at=length(allkeys):1,labels=sapply(allkeys,jp),las=2,cex.axis=.75)
mtext('値：改善方向を正とした差（区間追加−全体）。評点・regretは符号反転。',side=3,line=2.2,cex=.7)
mtext('緑：改善／赤：悪化。色の濃さは各指標内で正規化。* 未補正p < 0.05。',side=3,line=1,cex=.7)
dev.off()
