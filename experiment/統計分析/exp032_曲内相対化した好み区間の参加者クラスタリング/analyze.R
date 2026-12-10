suppressPackageStartupMessages({library(readxl); library(ggplot2); library(cluster); library(ragg)})
out <- 'experiment/統計分析/exp032_曲内相対化した好み区間の参加者クラスタリング'
d <- as.data.frame(read_excel('datas/本実験データ_92名 (1).xlsx',sheet='除外後データ'))
d <- d[toupper(as.character(d$is_practice))=='FALSE' & d$song_type=='common',]
stopifnot(!anyDuplicated(d[c('participant_id','song_id')]))
total_n <- length(unique(d$participant_id)); all_trials <- nrow(d)
d <- d[toupper(as.character(d$has_press))=='TRUE',]
d$song <- sub('^common__','',d$song_id)
w <- read.csv('datas/acoustic_features_fixed4sec_step0_1sec_experiment60_2026-11-19.csv',check.names=FALSE,fileEncoding='UTF-8-BOM')
features <- setdiff(names(w),c('filename','window_start_sec','window_end_sec','window_sec'))
w <- w[w$filename %in% unique(d$song),]; stopifnot(length(features)==41,!anyDuplicated(w[c('filename','window_start_sec','window_end_sec')]),all(is.finite(as.matrix(w[features]))))
# 曲内の全281窓を基準に、曲・特徴量ごとにz得点化する。
w <- do.call(rbind, lapply(split(w,w$filename),function(song) {
 song <- song[order(song$window_start_sec),]
 stopifnot(nrow(song)==281,all(abs(song$window_start_sec-(0:280)/10)<1e-8),all(abs(song$window_end_sec-song$window_start_sec-4)<1e-8))
 z <- scale(as.matrix(song[features])); stopifnot(all(is.finite(z)))
 song[features] <- as.data.frame(z); song
}))
stopifnot(all(abs(d$selected_segment_end_sec-d$selected_segment_start_sec-4)<1e-6))
matched <- lapply(split(d,seq_len(nrow(d))),function(row) {
 s <- w[w$filename==row$song,]; s <- s[order(s$window_end_sec),]; stopifnot(nrow(s)>0)
 nearest <- which.min(abs(s$window_end_sec-row$selected_segment_end_sec)); z <- s[nearest,]
 err <- max(abs(z$window_end_sec-row$selected_segment_end_sec),abs(z$window_start_sec-row$selected_segment_start_sec)); stopifnot(err<=0.050001)
 data.frame(participant_id=row$participant_id,song=row$song,match_error=err,z[features],check.names=FALSE)
})
m <- do.call(rbind,matched); counts <- table(m$participant_id)
aggregate_means <- function(z) aggregate(z[features],list(participant_id=z$participant_id),mean)
fit <- function(z,k=NULL) {
 means <- aggregate_means(z); mat <- as.matrix(means[features]); s <- apply(mat,2,sd); if(any(!is.finite(s)|s==0)) stop('定数または欠測の特徴量')
 pca <- prcomp(mat,center=TRUE,scale.=TRUE); variance <- pca$sdev^2/sum(pca$sdev^2); ncomp <- which(cumsum(variance)>=.8)[1]
 scores <- pca$x[,seq_len(ncomp),drop=FALSE]; tree <- hclust(dist(scores),method='ward.D2')
 list(means=means,pca=pca,variance=variance,ncomp=ncomp,scores=scores,tree=tree)
}
model <- fit(m); ks <- 2:4; groups <- lapply(ks,function(k) cutree(model$tree,k)); sil <- sapply(groups,function(g) mean(silhouette(g,dist(model$scores))[,3])); pick <- which.max(sil); best <- ks[pick]
ari <- function(x,y){ t<-table(x,y); ch<-function(z)sum(z*(z-1)/2); n<-length(x); total<-n*(n-1)/2; e<-ch(rowSums(t))*ch(colSums(t))/total; den<-(ch(rowSums(t))+ch(colSums(t)))/2-e; if(abs(den)<1e-12) return(NA_real_);(ch(t)-e)/den }
set.seed(20261129); reps<-100
stability <- matrix(NA_real_,reps,length(ks)); overlap <- integer(reps)
for (b in seq_len(reps)) {
 take <- sample(unique(m$song),10,replace=FALSE); z <- m[m$song %in% take,]; re <- fit(z); idx <- match(re$means$participant_id,model$means$participant_id); overlap[b]<-length(idx)
 for (j in seq_along(ks)) stability[b,j] <- ari(groups[[j]][idx],cutree(re$tree,ks[j]))
}
res <- data.frame(model='Ward法・主成分得点',comparison=paste0('クラスタ数=',ks),coefficient=sil,statistic=colMeans(stability,na.rm=TRUE),p_value=NA_real_,clusters=sapply(groups,function(g) paste(sort(as.integer(table(g)),decreasing=TRUE),collapse='/')),ari_q025=apply(stability,2,quantile,.025,na.rm=TRUE),ari_q975=apply(stability,2,quantile,.975,na.rm=TRUE),note='係数は平均シルエット、統計量は曲10/15の再抽出ARI平均。未検定。')
write.csv(res,file.path(out,'statistics.csv'),row.names=FALSE,na='')
load <- as.data.frame(model$pca$rotation[,seq_len(model$ncomp),drop=FALSE]); load$feature <- rownames(load); write.csv(load,file.path(out,'pca_loadings.csv'),row.names=FALSE)
variance <- data.frame(component=seq_along(model$variance),proportion=model$variance,cumulative=cumsum(model$variance));write.csv(variance,file.path(out,'pca_variance.csv'),row.names=FALSE)
# 標準化した元特徴量と主成分得点の相関（固有ベクトル×主成分標準偏差）。
loading_matrix <- sweep(model$pca$rotation[,seq_len(model$ncomp),drop=FALSE],2,model$pca$sdev[seq_len(model$ncomp)],'*')
stopifnot(max(abs(loading_matrix-cor(as.matrix(model$means[features]),model$scores)))<1e-8)
loading_table <- as.data.frame(loading_matrix); loading_table$feature <- rownames(loading_table)
write.csv(loading_table,file.path(out,'factor_loadings.csv'),row.names=FALSE)
long_load <- data.frame(feature=rep(rownames(loading_matrix),model$ncomp),component=rep(colnames(loading_matrix),each=nrow(loading_matrix)),loading=as.vector(loading_matrix))
long_load$feature <- factor(long_load$feature,levels=rev(features))
heat <- ggplot(long_load,aes(x=component,y=feature,fill=loading))+geom_tile(color='white',linewidth=.15)+scale_fill_gradient2(low='#285caa',mid='white',high='#be403e',limits=c(-1,1),name='相関')+labs(title='主成分と音響特徴量の相関（因子負荷量）',subtitle='標準化後の特徴量と主成分得点の相関係数',x='主成分',y='音響特徴量')+theme_minimal(base_family='Hiragino Sans',base_size=10)+theme(panel.grid=element_blank())
ggsave(file.path(out,'pictures/factor_loadings.png'),heat,width=8,height=12,dpi=180,device=agg_png,bg='white')

# 群分けは採用した全主成分で行い、表示のみ第1・第2主成分に投影する。
projection <- data.frame(PC1=model$scores[,1],PC2=model$scores[,2],group=factor(groups[[pick]]))
scatter <- ggplot(projection,aes(PC1,PC2,color=group))+geom_hline(yintercept=0,color='grey85')+geom_vline(xintercept=0,color='grey85')+geom_point(size=2.5,alpha=.8)+scale_color_manual(values=c('#276c85','#c45132'),name='群')+labs(title='好み区間の特徴による参加者の分布',subtitle=paste0('色は',model$ncomp,'主成分を用いたWard法の',best,'群。点は参加者、表示は2次元'),x=sprintf('第1主成分（寄与率 %.1f%%）',100*model$variance[1]),y=sprintf('第2主成分（寄与率 %.1f%%）',100*model$variance[2]),caption='2次元への投影のため、重なって見える点もあります。')+coord_equal()+theme_minimal(base_family='Hiragino Sans',base_size=12)
ggsave(file.path(out,'pictures/cluster_projection.png'),scatter,width=9,height=7,dpi=180,device=agg_png,bg='white')

agg_png(file.path(out,'pictures/dendrogram.png'),width=2400,height=1400,res=200,background='white');par(mar=c(4,5,4,2),family='Hiragino Sans');plot(model$tree,labels=FALSE,hang=-1,main='曲内相対化した好み区間の参加者分類',sub=paste0('参加者別平均・主成分',model$ncomp,'個・Ward法'),xlab='参加者（個人ラベル非表示）',ylab='結合距離（Ward法）');rect.hclust(model$tree,k=best,border='#c45132');dev.off()
p <- ggplot(variance[1:min(20,nrow(variance)),],aes(component,cumulative))+geom_line(color='#276c85')+geom_point(color='#276c85')+geom_hline(yintercept=.8,linetype='dashed')+scale_y_continuous(labels=scales::label_percent(),limits=c(0,1))+labs(title='主成分の累積寄与率',subtitle='破線は80％',x='主成分数',y='累積寄与率')+theme_minimal(base_family='Hiragino Sans')
ggsave(file.path(out,'pictures/pca_variance.png'),p,width=8,height=5,dpi=160,device=agg_png,bg='white')
cat('total',total_n,'all_trials',all_trials,'press_trials',nrow(m),'selected_participants',length(counts),'no_press',total_n-length(counts),'range',range(counts),'median',median(counts),'max_error',max(m$match_error),'pca',model$ncomp,'variance',cumsum(model$variance)[model$ncomp],'overlap',range(overlap),'\n');print(res);print(table(counts))
