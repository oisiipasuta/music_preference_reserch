suppressPackageStartupMessages({library(readxl);library(cluster);library(ggplot2);library(ragg)})
out <- 'experiment/統計分析/exp035_追加曲を用いた好み区間の参加者分類'
set.seed(20261129)
d <- as.data.frame(read_excel('datas/本実験データ_92名 (1).xlsx',sheet='除外後データ'))
d <- d[toupper(as.character(d$is_practice))=='FALSE' & d$song_type %in% c('common','random_train','random_test'),]
stopifnot(nrow(d)==2760,!anyDuplicated(d[c('participant_id','song_id')]))
d <- d[toupper(as.character(d$has_press))=='TRUE',]
d$song <- sub('^.*__','',d$song_id)
stopifnot(!anyDuplicated(d[c('participant_id','song')]))
w <- read.csv('datas/acoustic_features_fixed4sec_step0_1sec_experiment60_2026-11-19.csv',check.names=FALSE,fileEncoding='UTF-8-BOM')
features <- setdiff(names(w),c('filename','window_start_sec','window_end_sec','window_sec'))
stopifnot(length(features)==41,!anyDuplicated(w[c('filename','window_start_sec','window_end_sec')]),all(d$song %in% w$filename),all(is.finite(as.matrix(w[features]))))
w <- do.call(rbind,lapply(split(w,w$filename),function(s) {s<-s[order(s$window_start_sec),];stopifnot(nrow(s)==281,all(abs(s$window_start_sec-(0:280)/10)<1e-8),all(abs(s$window_end_sec-s$window_start_sec-4)<1e-8)); z<-scale(as.matrix(s[features]));stopifnot(all(is.finite(z)));s[features]<-as.data.frame(z);s}))
stopifnot(all(abs(d$selected_segment_end_sec-d$selected_segment_start_sec-4)<1e-6))
index <- match(paste(d$song,round(d$selected_segment_end_sec*10)),paste(w$filename,round(w$window_end_sec*10)))
stopifnot(!anyNA(index))
err <- pmax(abs(w$window_start_sec[index]-d$selected_segment_start_sec),abs(w$window_end_sec[index]-d$selected_segment_end_sec))
stopifnot(max(err)<=.050001)
m <- data.frame(participant_id=d$participant_id,song=d$song,type=d$song_type,w[index,features],check.names=FALSE)
fit <- function(z) {means<-aggregate(z[features],list(participant_id=z$participant_id),mean);p<-prcomp(as.matrix(means[features]),center=TRUE,scale.=TRUE);v<-p$sdev^2/sum(p$sdev^2);nc<-which(cumsum(v)>=.8)[1];scores<-p$x[,seq_len(nc),drop=FALSE]; list(means=means,scores=scores,ncomp=nc,var=sum(v[seq_len(nc)]),tree=hclust(dist(scores),method='ward.D2'))}
ari <- function(x,y){t<-table(x,y);ch<-function(z)sum(z*(z-1)/2);n<-length(x);total<-n*(n-1)/2;e<-ch(rowSums(t))*ch(colSums(t))/total;den<-(ch(rowSums(t))+ch(colSums(t)))/2-e;if(abs(den)<1e-12)return(NA_real_);(ch(t)-e)/den}
common <- m[m$type=='common',]; ct <- table(common$participant_id);at<-table(m$participant_id)
ids <- names(ct)[ct>=10]
conditions <- list('共通曲・全員'=common,'全曲・全員'=m,'共通曲・10曲以上'=common[common$participant_id %in% ids,], '全曲・同一参加者'=m[m$participant_id %in% ids,], '全曲・10曲以上'=m[m$participant_id %in% names(at)[at>=10],])
summary_rows<-list(); stability_rows<-list(); models<-list()
for (nm in names(conditions)) {
 z<-conditions[[nm]];mod<-fit(z);models[[nm]]<-mod;ks<-2:4;g<-lapply(ks,function(k)cutree(mod$tree,k));sil<-sapply(g,function(x)mean(silhouette(x,dist(mod$scores))[,3]));songs<-unique(z$song);nkeep<-floor(length(songs)*2/3); reari<-matrix(NA_real_,100,3); n_part<-integer(100)
 for(b in 1:100){take<-sample(songs,nkeep);zz<-z[z$song %in% take,];rr<-fit(zz);ix<-match(rr$means$participant_id,mod$means$participant_id);n_part[b]<-length(ix);for(j in 1:3)reari[b,j]<-ari(g[[j]][ix],cutree(rr$tree,ks[j]))}
 cnt<-as.numeric(table(z$participant_id));for(j in 1:3) summary_rows[[length(summary_rows)+1]]<-data.frame(model=nm,comparison=paste0(ks[j],'群'),coefficient=sil[j],statistic=mean(reari[,j],na.rm=TRUE),p_value=NA_real_,participants=length(cnt),trials=nrow(z),songs=length(songs),median_press=median(cnt),min_press=min(cnt),max_press=max(cnt),components=mod$ncomp,variance=mod$var,group_sizes=paste(sort(as.integer(table(g[[j]])),decreasing=TRUE),collapse='/'),ari_q025=quantile(reari[,j],.025,na.rm=TRUE),ari_q975=quantile(reari[,j],.975,na.rm=TRUE),min_overlap=min(n_part),note='係数は平均シルエット、統計量は曲再抽出ARI平均。未検定')
 for(j in 1:3)stability_rows[[length(stability_rows)+1]]<-data.frame(condition=nm,k=ks[j],ari=reari[,j])
}
summary<-do.call(rbind,summary_rows);write.csv(summary,file.path(out,'statistics.csv'),row.names=FALSE,na='')
# 同一参加者、同じ群数で共通曲と全曲を用いた分類の一致。
a<-models[['共通曲・10曲以上']];b<-models[['全曲・同一参加者']];ix<-match(a$means$participant_id,b$means$participant_id);stopifnot(!anyNA(ix));agreement<-data.frame(k=2:4,ari=sapply(2:4,function(k)ari(cutree(a$tree,k),cutree(b$tree,k)[ix])));write.csv(agreement,file.path(out,'agreement.csv'),row.names=FALSE)
# 各参加者の押下曲をランダムに半分に分け、訓練曲の分類が保留曲に現れるか検討する。
# 全曲条件は共通曲と追加曲をそれぞれ半分に分けて構成比を保つ。
held<-list(); nperm<-199; nsplit<-40
for(nm in c('共通曲・10曲以上','全曲・同一参加者','全曲・10曲以上')){
 z<-conditions[[nm]]; spl<-split(z,z$participant_id); observed<-numeric(nsplit); null<-matrix(NA_real_,nsplit,nperm); saved<-vector('list',nsplit)
 for(b in 1:nsplit){train<-list();test<-list();for(i in seq_along(spl)){v<-spl[[i]];strata<-if(nm=='共通曲・10曲以上')rep('common',nrow(v)) else ifelse(v$type=='common','common','other');tidx<-unlist(lapply(split(seq_len(nrow(v)),strata),function(ind) {if(length(ind)<2) return(integer(0));sample(ind,floor(length(ind)/2))}),use.names=FALSE);train[[i]]<-v[tidx,,drop=FALSE];test[[i]]<-v[-tidx,,drop=FALSE]}
 tr<-do.call(rbind,train);te<-do.call(rbind,test);mod<-fit(tr);labs<-cutree(mod$tree,2);tm<-aggregate(te[features],list(participant_id=te$participant_id),mean);idx<-match(tm$participant_id,mod$means$participant_id);stopifnot(!anyNA(idx));labs<-labs[idx];x<-as.matrix(tm[features]);x<-scale(x,center=TRUE,scale=FALSE);total<-sum(x^2);score<-function(g){n<-table(g);cent<-rowsum(x,g)/as.vector(n);sum(rowSums(cent^2)*as.vector(n))/total};observed[b]<-score(labs);saved[[b]]<-list(x=x,labs=labs,total=total)
 }
 for(j in 1:nperm){perm<-sample(seq_len(nrow(saved[[1]]$x)));for(b in 1:nsplit){v<-saved[[b]];g<-v$labs[perm];nn<-table(g);cent<-rowsum(v$x,g)/as.vector(nn);null[b,j]<-sum(rowSums(cent^2)*as.vector(nn))/v$total}}
 nullmeans<-colMeans(null);held[[nm]]<-data.frame(model=nm,comparison='訓練曲2群と保留曲の特徴量の関連',coefficient=mean(observed),statistic=mean(nullmeans),p_value=(1+sum(nullmeans>=mean(observed)))/(nperm+1),splits=nsplit,permutations=nperm,observed_q025=quantile(observed,.025),observed_q975=quantile(observed,.975),note='係数は保留曲の41特徴量における群間平方和比の40分割平均。統計量は各分割で参加者の群ラベルを無作為化した平均。探索的。')
}
heldout<-do.call(rbind,held);write.csv(heldout,file.path(out,'heldout.csv'),row.names=FALSE,na='')
# 検定・係数を統一CSVにも収録。
allcols<-union(names(summary),names(heldout));extend<-function(df){for(n in setdiff(allcols,names(df)))df[[n]]<-NA;df[allcols]};write.csv(rbind(extend(summary),extend(heldout)),file.path(out,'statistics.csv'),row.names=FALSE,na='')
stab<-do.call(rbind,stability_rows);stab<-stab[stab$k==2,];p<-ggplot(stab,aes(x=condition,y=ari,fill=condition))+geom_hline(yintercept=0,color='grey70')+geom_boxplot(outlier.alpha=.3,show.legend=FALSE)+coord_flip()+labs(title='曲を選び直したときの分類の一致',subtitle='2群・100回。条件ごとに対象曲の3分の2を抽出',x='分析条件',y='調整Rand指数（ARI）',caption='同じ参加者の比較は「共通曲・10曲以上」と「全曲・同一参加者」。')+theme_minimal(base_family='Hiragino Sans',base_size=12);ggsave(file.path(out,'pictures/stability.png'),p,width=10,height=6,dpi=160,device=agg_png,bg='white')
counts<-data.frame(condition=names(conditions),participants=sapply(conditions,function(x)length(unique(x$participant_id))),trials=sapply(conditions,nrow),median=sapply(conditions,function(x)median(as.numeric(table(x$participant_id)))),minimum=sapply(conditions,function(x)min(as.numeric(table(x$participant_id)))),maximum=sapply(conditions,function(x)max(as.numeric(table(x$participant_id)))));write.csv(counts,file.path(out,'counts.csv'),row.names=FALSE)
cat('照合最大誤差',max(err),'\n');print(counts);print(summary[,c('model','comparison','coefficient','statistic','group_sizes','ari_q025','ari_q975')]);print(agreement);print(heldout)
