suppressPackageStartupMessages({library(readxl);library(ggplot2);library(cluster);library(ragg)})
base <- 'experiment/統計分析/exp032_曲内相対化した好み区間の参加者クラスタリング/analyze.R'
eval(parse(text=readLines(base,warn=FALSE)[1:35]))
out <- 'experiment/統計分析/exp033_押下曲数と群の感度分析'
fullgroups <- groups[[1]]
results <- list()
for (threshold in c(1,5,10,15)) {
 ids <- names(counts)[counts>=threshold]; sub <- m[m$participant_id %in% ids,]; ref <- fit(sub); idx <- match(ref$means$participant_id,model$means$participant_id); grp <- cutree(ref$tree,2)
 results[[length(results)+1]] <- data.frame(model='Ward法・2群',comparison=paste0('押下曲数',threshold,'曲以上'),coefficient=mean(silhouette(grp,dist(ref$scores))[,3]),statistic=ari(fullgroups[idx],grp),p_value=NA_real_,participants=length(idx),components=ref$ncomp,clusters=paste(sort(as.integer(table(grp)),decreasing=TRUE),collapse='/'),note='係数は平均シルエット、統計量は対象者に限定した元の2群とのARI。未検定。')
}
res <- do.call(rbind,results);write.csv(res,file.path(out,'statistics.csv'),row.names=FALSE,na='')
g <- factor(fullgroups); x <- model$means[features]
profile <- do.call(rbind,lapply(features,function(f){v<-x[[f]];data.frame(feature=f,group1_mean=mean(v[g==1]),group2_mean=mean(v[g==2]),difference=mean(v[g==2])-mean(v[g==1]),group1_sd=sd(v[g==1]),group2_sd=sd(v[g==2]))}))
write.csv(profile,file.path(out,'group_profiles.csv'),row.names=FALSE)
counts_order <- as.numeric(counts[model$means$participant_id]); group_summary <- aggregate(counts_order,list(group=g),function(x)c(n=length(x),median=median(x),min=min(x),max=max(x),mean=mean(x)))
print(res);print(group_summary);print(head(profile[order(-abs(profile$difference)),],10))
profile$feature <- factor(profile$feature,levels=profile$feature[order(profile$difference)])
p <- ggplot(profile,aes(difference,feature))+geom_vline(xintercept=0,color='grey70')+geom_point(color='#276c85')+labs(title='群ごとの音響特徴量の差',subtitle='群2の平均 − 群1の平均。分類に使った同じデータの記述値',x='曲内標準化した選択窓の参加者平均の差',y='音響特徴量')+theme_minimal(base_family='Hiragino Sans',base_size=10)
ggsave(file.path(out,'pictures/group_differences.png'),p,width=9,height=12,dpi=160,device=agg_png,bg='white')
# 実際の押下前区間内に収まるフレームの平均・分散を使う。
ref <- read.csv('outputs/exp033/run_20261129/window_statistics.csv',check.names=FALSE)
sel <- read.csv('outputs/exp033/run_20261129/selected_statistics.csv',check.names=FALSE)
features_new <- setdiff(names(sel),c('filename','end_sec'))
for (song in unique(sel$filename)) {
 raw <- ref[ref$filename==song,]; ii <- which(sel$filename==song)
 stopifnot(nrow(raw)==281)
 std <- apply(raw[features_new],2,sd);stopifnot(all(is.finite(std)),all(std>0))
 sel[ii,features_new] <- sweep(sweep(as.matrix(sel[ii,features_new]),2,colMeans(raw[features_new]),'-'),2,std,'/')
}
key <- paste(d$participant_id,d$song,sep='\r'); mi <- match(paste(m$participant_id,m$song,sep='\r'),key);stopifnot(!anyNA(mi))
roundedkey <- function(song,t) paste(song,sprintf('%.8f',t))
times <- d$button_pressed_time[mi];si <- match(roundedkey(m$song,times),roundedkey(sel$filename,sel$end_sec));valid <- !is.na(si)
cat('early trials',sum(times<4),'excluded with insufficient frames',sum(!valid),'\n')
mv <- cbind(m[valid,c('participant_id','song'),drop=FALSE],sel[si[valid],features_new,drop=FALSE]);features <- features_new
modelv <- fit(mv);gv <- cutree(modelv$tree,2); idx <- match(modelv$means$participant_id,model$means$participant_id)
silv <- mean(silhouette(gv,dist(modelv$scores))[,3]);ariv <- ari(fullgroups[idx],gv)
set.seed(20261129); vstability <- numeric(100)
for(b in seq_len(100)){take<-sample(unique(mv$song),10);z<-mv[mv$song %in% take,];re<-fit(z);ii<-match(re$means$participant_id,modelv$means$participant_id);vstability[b]<-ari(gv[ii],cutree(re$tree,2))}
newrow<-data.frame(model='押下前最大4秒の平均と分散・Ward法2群',comparison='平均と分散',coefficient=silv,statistic=ariv,p_value=NA_real_,participants=nrow(modelv$means),components=modelv$ncomp,clusters=paste(sort(as.integer(table(gv)),decreasing=TRUE),collapse='/'),note='係数は平均シルエット、統計量は元の2群とのARI。未検定。')
write.csv(rbind(res,newrow),file.path(out,'statistics.csv'),row.names=FALSE,na='')
profile_new<-do.call(rbind,lapply(features_new,function(f){x<-modelv$means[[f]];data.frame(feature=f,group1_mean=mean(x[gv==1]),group2_mean=mean(x[gv==2]),difference=mean(x[gv==2])-mean(x[gv==1]))}));write.csv(profile_new,file.path(out,'prepress_group_profiles.csv'),row.names=FALSE)
plotdata<-data.frame(PC1=modelv$scores[,1],PC2=modelv$scores[,2],group=factor(gv)); pp<-ggplot(plotdata,aes(PC1,PC2,color=group))+geom_point(alpha=.8,size=2.4)+scale_color_manual(values=c('#276c85','#c45132'),name='群')+coord_equal()+labs(title='押下前区間の平均と変動による参加者の分類',subtitle=paste0(modelv$ncomp,'主成分で分類し、最初の2成分に投影'),x=sprintf('第1主成分（%.1f%%）',100*modelv$variance[1]),y=sprintf('第2主成分（%.1f%%）',100*modelv$variance[2]),caption='点は参加者。表示の2成分だけで群の分離は判断できない。')+theme_minimal(base_family='Hiragino Sans')
ggsave(file.path(out,'pictures/variance_clusters.png'),pp,width=9,height=7,dpi=160,device=agg_png,bg='white')
cat('variance_result\n');print(newrow);cat('variance_stability',mean(vstability),quantile(vstability,c(.025,.975)),'\n');print(head(profile_new[order(-abs(profile_new$difference)),],10))
# 因子負荷量は標準化した特徴量と主成分得点の相関。
loading <- sweep(modelv$pca$rotation[,seq_len(modelv$ncomp),drop=FALSE],2,modelv$pca$sdev[seq_len(modelv$ncomp)],'*')
stopifnot(max(abs(loading-cor(as.matrix(modelv$means[features_new]),modelv$scores)))<1e-8)
load_table <- data.frame(feature=rownames(loading),loading,check.names=FALSE)
write.csv(load_table,file.path(out,'prepress_factor_loadings.csv'),row.names=FALSE)
rotation_table <- data.frame(feature=rownames(modelv$pca$rotation),modelv$pca$rotation[,seq_len(modelv$ncomp),drop=FALSE],check.names=FALSE)
write.csv(rotation_table,file.path(out,'prepress_pca_loadings.csv'),row.names=FALSE)
variance_table <- data.frame(component=seq_along(modelv$variance),proportion=modelv$variance,cumulative=cumsum(modelv$variance))
write.csv(variance_table,file.path(out,'prepress_pca_variance.csv'),row.names=FALSE)
for(kind in c('mean','var')) {
 rows <- grep(paste0('__',kind,'$'),rownames(loading)); arr <- loading[rows,,drop=FALSE]
 heat_data <- data.frame(feature=rep(rownames(arr),modelv$ncomp),component=rep(colnames(arr),each=nrow(arr)),loading=as.vector(arr))
 heat_data$feature <- factor(heat_data$feature,levels=rev(rownames(arr)))
 label <- if(kind=='mean') '平均' else '分散'
 heat <- ggplot(heat_data,aes(component,feature,fill=loading))+geom_tile(color='white',linewidth=.15)+scale_fill_gradient2(low='#285caa',mid='white',high='#be403e',limits=c(-1,1),name='相関')+labs(title=paste0('主成分と音響特徴量の相関：',label),subtitle='参加者別特徴量と主成分得点の相関（因子負荷量）',x='主成分',y='音響特徴量')+theme_minimal(base_family='Hiragino Sans',base_size=10)+theme(panel.grid=element_blank())
 ggsave(file.path(out,paste0('pictures/prepress_factor_loadings_',kind,'.png')),heat,width=9,height=12,dpi=180,device=agg_png,bg='white')
}
vplot <- ggplot(variance_table[seq_len(min(20,nrow(variance_table))),],aes(component,cumulative))+geom_line(color='#276c85')+geom_point(color='#276c85')+geom_hline(yintercept=.8,linetype='dashed')+scale_y_continuous(labels=scales::label_percent(),limits=c(0,1))+scale_x_continuous(breaks=seq(0,20,2))+labs(title='押下前区間の主成分の累積寄与率',subtitle=paste0('破線は80％、採用は',modelv$ncomp,'成分'),x='主成分数',y='累積寄与率')+theme_minimal(base_family='Hiragino Sans')
ggsave(file.path(out,'pictures/prepress_pca_variance.png'),vplot,width=8,height=5,dpi=180,device=agg_png,bg='white')
agg_png(file.path(out,'pictures/prepress_dendrogram.png'),width=2400,height=1400,res=200,background='white')
par(mar=c(4,5,4,2),family='Hiragino Sans');plot(modelv$tree,labels=FALSE,hang=-1,main='押下前区間の平均・分散による参加者分類',sub=paste0('参加者別平均・主成分',modelv$ncomp,'個・Ward法'),xlab='参加者（個人ラベル非表示）',ylab='結合距離（Ward法）');rect.hclust(modelv$tree,k=2,border='#c45132');dev.off()
