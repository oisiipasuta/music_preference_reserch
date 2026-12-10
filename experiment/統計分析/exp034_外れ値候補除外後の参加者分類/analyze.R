# 実験33の固定された候補判定と前処理を再現する。
source('experiment/統計分析/exp033_押下曲数と群の感度分析/outlier_diagnostics.R',local=TRUE)
out <- 'experiment/統計分析/exp034_外れ値候補除外後の参加者分類'
excluded <- modelv$means$participant_id[flag999]
z <- mv[!mv$participant_id %in% excluded,]
model34 <- fit(z);ks <- 2:4
assignment <- lapply(ks,function(k) cutree(model34$tree,k))
sil <- sapply(assignment,function(g) mean(silhouette(g,dist(model34$scores))[,3]))
best <- ks[which.max(sil)]
ari_original <- sapply(seq_along(ks),function(j){idx<-match(model34$means$participant_id,modelv$means$participant_id);ari(cutree(modelv$tree,ks[j])[idx],assignment[[j]])})
set.seed(20261129); stability <- matrix(NA_real_,100,length(ks));overlap <- integer(100)
for(b in seq_len(100)) {
 take <- sample(unique(z$song),10,replace=FALSE); zz <- z[z$song %in% take,];re34 <- fit(zz);idx <- match(re34$means$participant_id,model34$means$participant_id);overlap[b]<-length(idx)
 for(j in seq_along(ks)) stability[b,j] <- ari(assignment[[j]][idx],cutree(re34$tree,ks[j]))
}
result <- data.frame(model='押下前特徴量・Ward法',comparison=paste0('クラスタ数=',ks),coefficient=sil,statistic=colMeans(stability,na.rm=TRUE),p_value=NA_real_,participants=nrow(model34$means),clusters=sapply(assignment,function(g)paste(sort(as.integer(table(g)),decreasing=TRUE),collapse='/')),ari_q025=apply(stability,2,quantile,.025,na.rm=TRUE),ari_q975=apply(stability,2,quantile,.975,na.rm=TRUE),ari_before_exclusion=ari_original,note='係数は平均シルエット、統計量は曲再抽出ARI平均。未検定。')
write.csv(result,file.path(out,'statistics.csv'),row.names=FALSE,na='')
load <- sweep(model34$pca$rotation[,seq_len(model34$ncomp),drop=FALSE],2,model34$pca$sdev[seq_len(model34$ncomp)],'*')
stopifnot(max(abs(load-cor(as.matrix(model34$means[features_new]),model34$scores)))<1e-8)
write.csv(data.frame(feature=rownames(load),load,check.names=FALSE),file.path(out,'factor_loadings.csv'),row.names=FALSE)
write.csv(data.frame(feature=rownames(model34$pca$rotation),model34$pca$rotation[,seq_len(model34$ncomp),drop=FALSE],check.names=FALSE),file.path(out,'pca_loadings.csv'),row.names=FALSE)
variance <- data.frame(component=seq_along(model34$variance),proportion=model34$variance,cumulative=cumsum(model34$variance));write.csv(variance,file.path(out,'pca_variance.csv'),row.names=FALSE)
g <- assignment[[which.max(sil)]]
profile <- do.call(rbind,lapply(seq_len(best),function(group) do.call(rbind,lapply(features_new,function(f) data.frame(group=group,feature=f,mean=mean(model34$means[[f]][g==group]),sd=sd(model34$means[[f]][g==group]),n=sum(g==group))))))
write.csv(profile,file.path(out,'group_profiles.csv'),row.names=FALSE)
for(kind in c('mean','var')) {
 rows <- grep(paste0('__',kind,'$'),rownames(load)); a <- load[rows,,drop=FALSE];h <- data.frame(feature=rep(rownames(a),model34$ncomp),component=rep(colnames(a),each=nrow(a)),loading=as.vector(a));h$feature<-factor(h$feature,levels=rev(rownames(a)))
 p<-ggplot(h,aes(component,feature,fill=loading))+geom_tile(color='white',linewidth=.15)+scale_fill_gradient2(low='#285caa',mid='white',high='#be403e',limits=c(-1,1),name='相関')+labs(title=paste0('主成分と音響特徴量の相関：',if(kind=='mean') '平均' else '分散'),subtitle='外れ値候補11名を除外後の因子負荷量',x='主成分',y='音響特徴量')+theme_minimal(base_family='Hiragino Sans',base_size=10)+theme(panel.grid=element_blank())
 ggsave(file.path(out,paste0('pictures/factor_loadings_',kind,'.png')),p,width=9,height=12,dpi=180,device=agg_png,bg='white')
}
p<-ggplot(variance[1:20,],aes(component,cumulative))+geom_line(color='#276c85')+geom_point(color='#276c85')+geom_hline(yintercept=.8,linetype='dashed')+scale_y_continuous(labels=scales::label_percent(),limits=c(0,1))+labs(title='主成分の累積寄与率',subtitle=paste0('破線は80％、採用は',model34$ncomp,'成分'),x='主成分数',y='累積寄与率')+theme_minimal(base_family='Hiragino Sans')
ggsave(file.path(out,'pictures/pca_variance.png'),p,width=8,height=5,dpi=180,device=agg_png,bg='white')
agg_png(file.path(out,'pictures/dendrogram.png'),width=2400,height=1400,res=200,background='white');par(mar=c(4,5,4,2),family='Hiragino Sans');plot(model34$tree,labels=FALSE,hang=-1,main='外れ値候補除外後の参加者分類',sub=paste0('主成分',model34$ncomp,'個・Ward法、',best,'群'),xlab='参加者（個人ラベル非表示）',ylab='結合距離（Ward法）');rect.hclust(model34$tree,k=best,border='#c45132');dev.off()
plotdata <- data.frame(PC1=model34$scores[,1],PC2=model34$scores[,2],group=factor(g))
p<-ggplot(plotdata,aes(PC1,PC2,color=group))+geom_point(alpha=.8,size=2.4)+scale_color_brewer(palette='Dark2',name='群')+coord_equal()+labs(title='外れ値候補除外後の参加者分布',subtitle=paste0(model34$ncomp,'主成分で分類、最初の2成分に投影'),x=sprintf('第1主成分（%.1f%%）',100*model34$variance[1]),y=sprintf('第2主成分（%.1f%%）',100*model34$variance[2]),caption='点は参加者。2次元上の重なりだけでは群の分離を判断できない。')+theme_minimal(base_family='Hiragino Sans')
ggsave(file.path(out,'pictures/cluster_projection.png'),p,width=9,height=7,dpi=180,device=agg_png,bg='white')
cat('EXP034 RESULTS\n');print(result);cat('best',best,'trials',nrow(z),'ncomp',model34$ncomp,'variance',sum(model34$variance[1:model34$ncomp]),'overlap',range(overlap),'\n');print(head(profile[order(-abs(profile$mean)),],10))
if(best==2) {
 p1 <- profile[profile$group==1,c('feature','mean')];p2<-profile[profile$group==2,c('feature','mean')];diffs<-merge(p1,p2,by='feature',suffixes=c('_1','_2'));diffs$difference<-diffs$mean_2-diffs$mean_1
 write.csv(diffs,file.path(out,'group_differences.csv'),row.names=FALSE)
 for(kind in c('mean','var')) {
  subset <- diffs[grepl(paste0('__',kind,'$'),diffs$feature),];subset$feature<-factor(subset$feature,levels=subset$feature[order(subset$difference)])
  p<-ggplot(subset,aes(difference,feature))+geom_vline(xintercept=0,color='grey70')+geom_point(color='#276c85')+labs(title=paste0('群間の音響特徴量の差：',if(kind=='mean') '平均' else '分散'),subtitle='群2の平均 − 群1の平均。分類と同じデータの記述',x='曲内標準化した参加者平均の差',y='音響特徴量')+theme_minimal(base_family='Hiragino Sans',base_size=10)
  ggsave(file.path(out,paste0('pictures/group_differences_',kind,'.png')),p,width=9,height=12,dpi=160,device=agg_png,bg='white')
 }
 cat('largest group differences\n');print(head(diffs[order(-abs(diffs$difference)),],8))
}
# 群数3を固定し、同じ6主成分上の樹形図を3群で切る。
g3 <- assignment[[match(3,ks)]]
profile3 <- do.call(rbind,lapply(1:3,function(group) do.call(rbind,lapply(features_new,function(f) data.frame(group=group,feature=f,mean=mean(model34$means[[f]][g3==group]),sd=sd(model34$means[[f]][g3==group]),n=sum(g3==group))))))
write.csv(profile3,file.path(out,'group_profiles_3clusters.csv'),row.names=FALSE)
agg_png(file.path(out,'pictures/dendrogram_3clusters.png'),width=2400,height=1400,res=200,background='white');par(mar=c(4,5,4,2),family='Hiragino Sans');plot(model34$tree,labels=FALSE,hang=-1,main='外れ値候補除外後の参加者分類（3群）',sub=paste0('主成分',model34$ncomp,'個・Ward法'),xlab='参加者（個人ラベル非表示）',ylab='結合距離（Ward法）');rect.hclust(model34$tree,k=3,border='#c45132');dev.off()
for (axis in c(2,3)) {
 pdat <- data.frame(PC1=model34$scores[,1],axis_value=model34$scores[,axis],group=factor(g3))
 p<-ggplot(pdat,aes(PC1,axis_value,color=group,shape=group))+geom_point(alpha=.8,size=2.5)+scale_color_brewer(palette='Dark2',name='群')+scale_shape_discrete(name='群')+coord_equal()+labs(title='押下前特徴量による参加者の分布（3群）',subtitle=paste0(model34$ncomp,'主成分のWard法で分類、表示は2成分'),x=sprintf('第1主成分（%.1f%%）',100*model34$variance[1]),y=sprintf('第%d主成分（%.1f%%）',axis,100*model34$variance[axis]),caption='点は参加者。表示の2成分だけでは群の分離を判断できない。')+theme_minimal(base_family='Hiragino Sans')
 ggsave(file.path(out,paste0('pictures/cluster_3_pc1_pc',axis,'.png')),p,width=9,height=7,dpi=180,device=agg_png,bg='white')
}
cat('THREE GROUPS\n');print(table(g3));cat('variance',model34$variance[1:3],'\n')
