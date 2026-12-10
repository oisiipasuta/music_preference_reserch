# 実験34の前処理、除外候補、6成分と3群をそのまま再現する。
source('experiment/統計分析/exp034_外れ値候補除外後の参加者分類/analyze.R',local=TRUE)
choices <- c('メロディが心地よかった','リズムが心地よかった','音の重なりや響きが良かった','音色が好みだった','展開が印象的だった','落ち着きや安定感があった','感情的に強く惹かれた','意外性や新鮮さがあった')
key <- paste(d$participant_id,d$song,sep='\r');zi <- match(paste(z$participant_id,z$song,sep='\r'),key)
stopifnot(!anyNA(zi),!anyDuplicated(key),!anyNA(d$selection_reason[zi]))
reason <- sub('^選択理由: ','',d$selection_reason[zi]);reason <- sub(' / 補足:[\\s\\S]*$','',reason,perl=TRUE)
tokens <- strsplit(reason,'、',fixed=TRUE)
stopifnot(all(vapply(tokens,function(x)length(x)>0&&all(x %in% choices),logical(1))))
mat <- sapply(choices,function(c) vapply(tokens,function(x)c %in% x,logical(1)))
stopifnot(nrow(mat)==nrow(z),all(rowSums(mat)>0))
a <- data.frame(participant_id=z$participant_id,mat,check.names=FALSE)
by_person <- aggregate(a[choices],list(participant_id=a$participant_id),mean)
idx <- match(model34$means$participant_id,by_person$participant_id);stopifnot(!anyNA(idx))
g3 <- assignment[[match(3,ks)]]; denom <- as.numeric(table(z$participant_id)[model34$means$participant_id])
frames <- lapply(seq_along(choices),function(i) data.frame(PC1=model34$scores[,1],PC2=model34$scores[,2],PC3=model34$scores[,3],group=g3,reason=choices[i],fraction=by_person[[choices[i]]][idx],trials=denom))
long <- do.call(rbind,frames);long$reason <- factor(long$reason,levels=choices)
# 個人は出力せず、群×理由ごとの等参加者重みの平均と、押下あり試行における選択率を出力。
rows <- do.call(rbind,lapply(seq_along(choices),function(i) do.call(rbind,lapply(1:3,function(k){p<-frames[[i]];p<-p[p$group==k,];data.frame(reason=choices[i],group=k,participants=nrow(p),mean_participant_fraction=mean(p$fraction),participants_ever=sum(p$fraction>0),trials=sum(p$trials),reason_trials=sum(round(p$fraction*p$trials)),trial_fraction=sum(p$fraction*p$trials)/sum(p$trials))}))))
write.csv(rows,file.path(out,'selection_reason_by_group.csv'),row.names=FALSE)
for(axis in c(2,3)) {
 long$vertical <- if(axis==2) long$PC2 else long$PC3
 p <- ggplot(long,aes(PC1,vertical,color=fraction))+geom_point(size=1.7,alpha=.9)+facet_wrap(~reason,ncol=4)+scale_color_gradient(low='#e4e9ed',high='#b33429',limits=c(0,1),labels=scales::label_percent(),name='選択割合')+coord_equal()+labs(title='選択理由別に見た参加者の分布',subtitle='色は各参加者が押下した曲で、その理由を選択した割合（複数選択可）',x=sprintf('第1主成分（%.1f%%）',100*model34$variance[1]),y=sprintf('第%d主成分（%.1f%%）',axis,100*model34$variance[axis]),caption='各パネルは同じ参加者・同じ座標。割合は参加者ごとの押下曲数が分母。')+theme_minimal(base_family='Hiragino Sans',base_size=11)+theme(strip.text=element_text(size=10),legend.position='bottom')
 ggsave(file.path(out,paste0('pictures/selection_reason_pc1_pc',axis,'.png')),p,width=16,height=9,dpi=170,device=agg_png,bg='white')
}
cat('REASON SUMMARY\n');print(rows);cat('total trials',nrow(z),'participants',nrow(model34$means),'multiple reason trials',sum(rowSums(mat)>1),'\n')
