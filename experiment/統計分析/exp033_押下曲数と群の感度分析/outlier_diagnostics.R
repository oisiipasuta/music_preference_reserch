# 元の前処理・分類を再実行する。候補IDはgit除外の中間フォルダにのみ保存。
source('experiment/統計分析/exp033_押下曲数と群の感度分析/analyze.R',local=TRUE)
scores <- modelv$scores
stopifnot(nrow(scores)>ncol(scores)+1,requireNamespace('MASS',quietly=TRUE))
set.seed(20261129)
robust <- MASS::cov.rob(scores,method='mcd',nsamp=5000)
distance2 <- mahalanobis(scores,center=robust$center,cov=robust$cov)
cut99 <- qchisq(.99,df=ncol(scores));cut999 <- qchisq(.999,df=ncol(scores))
flag99 <- distance2>cut99;flag999 <- distance2>cut999
stopifnot(all(is.finite(distance2)),sum(!flag999)>ncol(scores)+1)
# 候補の特定用。識別情報を含むため公開成果物やログには出さない。
private_candidates <- data.frame(participant_id=modelv$means$participant_id[flag999],robust_distance_squared=distance2[flag999],press_song_count=as.numeric(table(mv$participant_id)[modelv$means$participant_id[flag999]]))
private_path <- 'outputs/exp033/run_20261129/participant_outlier_candidates.csv'
write.csv(private_candidates,private_path,row.names=FALSE);Sys.chmod(private_path,mode='0600')
# 閾値を固定した探索的感度分析。元分類と重なる対象者でARIを求める。
kept <- modelv$means$participant_id[!flag999]
re <- fit(mv[mv$participant_id %in% kept,]); idx <- match(re$means$participant_id,modelv$means$participant_id)
ari_keep <- ari(gv[idx],cutree(re$tree,2))
counts_by_person <- table(mv$participant_id);counts_order <- as.numeric(counts_by_person[modelv$means$participant_id])
rows <- data.frame(model=c('ロバスト距離・99%目安','ロバスト距離・99.9%目安','99.9%候補を除外して再分類'),comparison=c('候補人数','候補人数','元の群とのARI'),coefficient=c(sum(flag99),sum(flag999),ari_keep),statistic=c(cut99,cut999,NA),p_value=NA_real_,n_participants=c(nrow(scores),nrow(scores),sum(!flag999)),note=c('係数は候補人数、統計量は二乗距離の目安。','係数は候補人数、統計量は二乗距離の目安。','係数は共通参加者でのARI。探索的な感度分析、未検定。'))
write.csv(rows,file.path(out,'outlier_statistics.csv'),row.names=FALSE,na='')
# 各特徴量で中央値からの差をMADで割り、候補群の特徴を集約する。
x <- as.matrix(modelv$means[features_new]); med <- apply(x,2,median); spread <- apply(x,2,mad); stopifnot(all(spread>0))
zs <- abs(sweep(sweep(x,2,med,'-'),2,spread,'/'))
summary_features <- data.frame(feature=features_new,flagged_median_abs_robust_z=apply(zs[flag999,,drop=FALSE],2,median),other_median_abs_robust_z=apply(zs[!flag999,,drop=FALSE],2,median),flagged_over_3=colSums(zs[flag999,,drop=FALSE]>3))
write.csv(summary_features,file.path(out,'outlier_feature_summary.csv'),row.names=FALSE)
plotdata <- data.frame(PC1=scores[,1],PC2=scores[,2],candidate=ifelse(flag999,'外れ値候補','その他'))
p <- ggplot(plotdata,aes(PC1,PC2,colour=candidate,shape=candidate))+geom_point(size=2.8,alpha=.8)+scale_color_manual(values=c('外れ値候補'='#c45132','その他'='#276c85'),name='分類')+scale_shape_manual(values=c('外れ値候補'=17,'その他'=16),name='分類')+coord_equal()+labs(title='押下前特徴量の外れ値候補',subtitle=paste0('5主成分のロバスト距離で抽出。図は最初の2成分に投影（候補',sum(flag999),'名）'),x=sprintf('第1主成分（%.1f%%）',100*modelv$variance[1]),y=sprintf('第2主成分（%.1f%%）',100*modelv$variance[2]),caption='点は参加者。2次元の見た目だけで候補と判定していない。')+theme_minimal(base_family='Hiragino Sans')
ggsave(file.path(out,'pictures/outlier_candidates.png'),p,width=9,height=7,dpi=180,device=agg_png,bg='white')
cat('OUTLIER_SUMMARY\n');print(rows);cat('counts median candidates',median(counts_order[flag999]),'others',median(counts_order[!flag999]),'\n');cat('candidate group sizes',paste(table(gv[flag999]),collapse='/'),'\n');cat('refit groups',paste(table(cutree(re$tree,2)),collapse='/'),'components',re$ncomp,'\n');print(head(summary_features[order(-summary_features$flagged_median_abs_robust_z),],8))
