suppressPackageStartupMessages({library(ggplot2);library(ragg)})
out <- 'experiment/統計分析/exp036_追加曲の好み区間平均分散による参加者分類'
m <- read.csv('outputs/exp036/run_20261129/features.csv',check.names=FALSE)
f <- setdiff(names(m),c('participant_id','song','song_type'))
a <- aggregate(m[f],list(participant_id=m$participant_id),mean)
stopifnot(nrow(a)==60,length(f)==74)
x <- scale(as.matrix(a[f]));p <- prcomp(as.matrix(a[f]),center=TRUE,scale.=TRUE);v <- p$sdev^2/sum(p$sdev^2);n <- which(cumsum(v)>=.8)[1];score<-p$x[,seq_len(n),drop=FALSE];g <- cutree(hclust(dist(score),method='ward.D2'),4)
rows <- lapply(seq_along(f),function(j){y<-x[,j];mu<-sapply(1:4,function(k)mean(y[g==k]));ss<-sum((y-mean(y))^2);between<-sum(sapply(1:4,function(k)sum(g==k)*(mu[k]-mean(y))^2));data.frame(feature=f[j],eta_squared=between/ss,group1=mu[1],group2=mu[2],group3=mu[3],group4=mu[4],difference_3_minus_1=mu[3]-mu[1],max_abs_pc_correlation=max(abs(cor(y,score))),loading_squared_sum=sum(p$rotation[j,seq_len(n)]^2))})
r<-do.call(rbind,rows);r<-r[order(-r$eta_squared),];write.csv(r,file.path(out,'four_group_feature_diagnostics.csv'),row.names=FALSE)
# PCA空間のユークリッド距離における元の標準化変数の線形投影係数の二乗和。
# 群差やクラスタ寄与をこの値だけから推定できない。
rot<-p$rotation[,seq_len(n),drop=FALSE];load<-sweep(rot,2,p$sdev[seq_len(n)],'*');write.csv(data.frame(feature=f,load,check.names=FALSE),file.path(out,'four_group_pc_correlations.csv'),row.names=FALSE)
for(kind in c('eta','split')){z<-if(kind=='eta')r[order(-r$eta_squared),] else r[order(-abs(r$difference_3_minus_1)),];z<-head(z,20);z$value<-if(kind=='eta')z$eta_squared else z$difference_3_minus_1;z$feature<-factor(z$feature,levels=z$feature[order(z$value)]);q<-ggplot(z,aes(value,feature))+geom_vline(xintercept=0,color='grey70')+geom_col(fill='#34758b')+labs(title=if(kind=='eta')'4群の違いが大きい音響特徴量' else '群1と群3の違いが大きい音響特徴量',subtitle=if(kind=='eta')'分類と同じデータの記述。群間平方和の割合が大きい上位20項目' else '群3の標準化平均 − 群1の標準化平均。上位20項目',x=if(kind=='eta')'群間平方和／全平方和' else '参加者間で標準化した群平均の差',y='音響特徴量',caption='群を作った同じ特徴量の記述であり、独立した検証ではありません。')+theme_minimal(base_family='Hiragino Sans',base_size=11);ggsave(file.path(out,paste0('pictures/four_group_feature_',kind,'.png')),q,width=10,height=9,dpi=160,device=agg_png,bg='white')}
cat('群間差上位\n');print(head(r[,1:7],12),row.names=FALSE);cat('群1・3差上位\n');print(head(r[order(-abs(r$difference_3_minus_1)),c('feature','eta_squared','group1','group3','difference_3_minus_1')],12),row.names=FALSE)
group_pc <- aggregate(as.data.frame(score),list(group=g),mean)
group_pc$participants <- as.integer(table(g)[as.character(group_pc$group)])
write.csv(group_pc,file.path(out,'four_group_pc_scores.csv'),row.names=FALSE)
