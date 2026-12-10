out<-'experiment/統計分析/exp037_最大4秒窓基準の参加者分類'
fit<-function(path){d<-read.csv(path,check.names=FALSE);f<-setdiff(names(d),c('participant_id','song','song_type'));a<-aggregate(d[f],list(participant_id=d$participant_id),mean);p<-prcomp(as.matrix(a[f]),center=TRUE,scale.=TRUE);n<-which(cumsum(p$sdev^2/sum(p$sdev^2))>=.8)[1];list(ids=a$participant_id,tree=hclust(dist(p$x[,seq_len(n),drop=FALSE]),method='ward.D2'))}
a<-fit('outputs/exp036/run_20261129/features.csv');b<-fit('outputs/exp037/run_20261129/features.csv');ix<-match(a$ids,b$ids);stopifnot(!anyNA(ix),length(ix)==60)
ari<-function(x,y){t<-table(x,y);ch<-function(z)sum(z*(z-1)/2);n<-length(x);e<-ch(rowSums(t))*ch(colSums(t))/(n*(n-1)/2);(ch(t)-e)/((ch(rowSums(t))+ch(colSums(t)))/2-e)}
r<-data.frame(clusters=2:4,ari=sapply(2:4,function(k)ari(cutree(a$tree,k),cutree(b$tree,k)[ix])));write.csv(r,file.path(out,'fixed_comparison.csv'),row.names=FALSE);print(r)
