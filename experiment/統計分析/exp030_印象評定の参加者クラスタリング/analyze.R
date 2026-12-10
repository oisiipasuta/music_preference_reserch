suppressPackageStartupMessages({library(readxl); library(ggplot2); library(cluster); library(ragg)})
out <- 'experiment/統計分析/exp030_印象評定の参加者クラスタリング'
items <- c('bright_dark','smooth_rough','rich_thin','clear_muddy','intense_calm','heavy_light','soft_hard','thick_thin')
d <- read_excel('datas/本実験データ_92名 (1).xlsx', sheet='除外後データ')
d <- d[toupper(as.character(d$is_practice)) == 'FALSE' & d$song_type == 'common', ]
stopifnot(nrow(d)>0, !anyDuplicated(d[c('participant_id','song_id')]), !anyNA(d[c('participant_id','song_id',items)]), all(as.matrix(d[items]) %in% 1:7))
participants <- sort(unique(d$participant_id)); songs <- sort(unique(d$song_id))
stopifnot(length(songs)==15, nrow(d)==length(participants)*length(songs), all(table(d$participant_id)==length(songs)))
a <- array(NA_real_, c(length(participants),length(songs),length(items)))
for (j in seq_along(items)) a[cbind(match(d$participant_id,participants),match(d$song_id,songs),j)] <- d[[items[j]]]
stopifnot(!anyNA(a))
# 曲×項目の平均を除き、項目ごとに各参加者の15曲平均を除く。
transform_data <- function(a) {
 for (j in seq_len(dim(a)[3])) {
  m <- a[,,j]; m <- sweep(m, 2, colMeans(m)); m <- sweep(m, 1, rowMeans(m)); a[,,j] <- m
 }
 matrix(a, nrow=dim(a)[1])
}
ari <- function(x,y) {
 t <- table(x,y); ch <- function(z) sum(z*(z-1)/2); n <- length(x); total <- n*(n-1)/2
 expected <- ch(rowSums(t))*ch(colSums(t))/total; denom <- (ch(rowSums(t))+ch(colSums(t)))/2-expected
 if (abs(denom)<1e-12) return(NA_real_); (ch(t)-expected)/denom
}
x <- transform_data(a); tree <- hclust(dist(x), method='ward.D2')
ks <- 2:4
assignments <- lapply(ks, function(k) cutree(tree,k))
scores <- sapply(assignments, function(g) mean(silhouette(g,dist(x))[,3]))
# シルエット最大を暫定的に選択。全候補を報告する。
best <- which.max(scores); k <- ks[best]; groups <- assignments[[best]]
set.seed(20261129); reps <- 200
stability <- sapply(seq_along(ks), function(i) replicate(reps, {
 subset <- sort(sample(seq_along(songs),10,replace=FALSE))
 z <- transform_data(a[,subset,,drop=FALSE]); g <- cutree(hclust(dist(z),method='ward.D2'),ks[i]); ari(assignments[[i]],g)
}))
counts <- sapply(assignments, function(g) paste(sort(as.integer(table(g)),decreasing=TRUE),collapse='/'))
results <- data.frame(model='階層クラスタリング（Ward法）', comparison=paste0('クラスタ数=',ks), coefficient=scores, statistic=colMeans(stability,na.rm=TRUE), p_value=NA_real_, clusters=counts, stability_q025=apply(stability,2,quantile,.025,na.rm=TRUE), stability_q975=apply(stability,2,quantile,.975,na.rm=TRUE), note='係数列はシルエット平均、統計量列は曲10/15の再抽出によるARI平均。p値は未検定。')
write.csv(results,file.path(out,'statistics.csv'),row.names=FALSE,na='')
# 描画の葉には個人を識別できるラベルを表示しない。
agg_png(file.path(out,'pictures/dendrogram.png'),width=2400,height=1400,res=200)
par(mar=c(4,5,4,2),family='Hiragino Sans'); plot(tree, labels=FALSE, hang=-1, main='参加者の印象評定に基づくデンドログラム', xlab='参加者（個人ラベル非表示）', ylab='結合距離（Ward法）', sub='共通15曲・8印象項目、曲と参加者の平均を調整')
rect.hclust(tree,k=k,border='#c45132'); dev.off()
# 曲別偏差の絶対値を平均せず、グループごとの曲間パターンの強さを集約。
profiles <- do.call(rbind,lapply(sort(unique(groups)),function(g) do.call(rbind,lapply(seq_along(items),function(j) {
 m <- a[,,j]; adjusted <- sweep(sweep(m,2,colMeans(m)),1,rowMeans(sweep(m,2,colMeans(m))))
 curve <- colMeans(adjusted[groups==g,,drop=FALSE]); data.frame(cluster=paste0('グループ',g),item=items[j],rms=sqrt(mean(curve^2)),n=sum(groups==g))
}))))
write.csv(profiles,file.path(out,'cluster_summary.csv'),row.names=FALSE)
p <- ggplot(profiles,aes(x=item,y=cluster,fill=rms))+geom_tile(color='white')+geom_text(aes(label=sprintf('%.2f',rms)),size=3)+scale_fill_gradient(low='#f7fbff',high='#12617c',name='平均からの\nずれの大きさ')+labs(title='グループごとの曲別評定パターン',subtitle='曲平均との差を参加者の回答水準で調整後、曲間の二乗平均平方根を表示',x='印象評定項目',y='グループ')+theme_minimal(base_family='Hiragino Sans')+theme(axis.text.x=element_text(angle=40,hjust=1))
ggsave(file.path(out,'pictures/cluster_profiles.png'),p,width=12,height=4,dpi=160,device=agg_png,bg='white')
cat('participants',length(participants),'songs',length(songs),'trials',nrow(d),'chosen_k',k,'\n')
print(results); print(profiles)
