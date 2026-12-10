library(ggplot2)
library(ragg)
base <- 'experiment/統計分析/exp036_追加曲の好み区間平均分散による参加者分類'
out <- 'experiment/統計分析/exp040_クラスター平均と主成分の解釈'
scores <- read.csv(file.path(base, 'four_group_pc_scores.csv'), check.names=FALSE)
correlations <- read.csv(file.path(base, 'four_group_pc_correlations.csv'), check.names=FALSE)
features <- read.csv(file.path(base, 'four_group_feature_diagnostics.csv'), check.names=FALSE)
stopifnot(nrow(scores)==4, sum(scores$participants)==60, nrow(features)==74, nrow(correlations)==74)
pc_names <- c('第1主成分\nRMSとクロマ・周波数の対比', '第2主成分\nMFCCとGクロマ変動の対比', '第3主成分\nMFCCとEクロマの対比', '第4主成分\nMFCCとDクロマ変動の対比', '第5主成分\nMFCCの平均と変動の対比')
group_names <- c('群1\n第2・第3成分高', '群2\n第1成分高', '群3\n第2・第3成分低', '群4\n第1成分低')
font <- 'Hiragino Sans'
theme_set(theme_minimal(base_family=font, base_size=12) + theme(plot.background=element_rect(fill='white', colour=NA), panel.background=element_rect(fill='white', colour=NA)))
s <- do.call(rbind, lapply(1:5, function(i) data.frame(group=factor(scores$group, levels=1:4, labels=group_names), pc=factor(pc_names[i], levels=pc_names), value=scores[[paste0('PC',i)]])))
p <- ggplot(s,aes(group,value,fill=group))+geom_col(show.legend=FALSE)+geom_hline(yintercept=0)+facet_wrap(~pc,scales='free_y',nrow=1)+labs(title='クラスター別の主成分得点の平均',subtitle='群名と成分名は今回の結果の仮称。各パネルは縦軸の尺度が異なります',x='クラスター',y='主成分得点の平均',caption='60人の4群分類。平均は群内のばらつきを表しません。')
ggsave(file.path(out,'pictures/主成分の群平均.png'),p,width=18,height=5.5,device=ragg::agg_png,dpi=160)
cs <- do.call(rbind,lapply(1:5,function(i){v<-correlations[[paste0('PC',i)]]; ix<-head(order(abs(v),decreasing=TRUE),5); data.frame(pc=factor(pc_names[i], levels=pc_names),feature=correlations$feature[ix],value=v[ix])}))
cs$label <- paste(cs$pc,cs$feature,sep='：')
cs$label <- factor(cs$label,levels=rev(cs$label))
p <- ggplot(cs,aes(value,label,fill=value>0))+geom_col(show.legend=FALSE)+facet_wrap(~pc,scales='free_y',ncol=1)+scale_y_discrete(labels=function(x) sub('^.*：','',x))+scale_fill_manual(values=c('#4075a7','#db755d'))+labs(title='各主成分と特徴量の相関',subtitle='絶対値の大きい各5特徴量。符号は今回の主成分の向きに対応',x='相関係数',y='特徴量',caption='相関は意味や因果関係を示すものではありません。')
ggsave(file.path(out,'pictures/主成分と特徴量の相関.png'),p,width=10,height=13,device=ragg::agg_png,dpi=160)
f <- do.call(rbind,lapply(1:4,function(i)data.frame(group=factor(group_names[i], levels=group_names),feature=features$feature,value=features[[paste0('group',i)]])))
f$feature <- factor(f$feature,levels=rev(features$feature))
p <- ggplot(f,aes(group,feature,fill=value))+geom_tile()+scale_fill_gradient2(low='#3c6ea6',mid='white',high='#c65b4c',midpoint=0,name='平均')+labs(title='全74特徴量のクラスター別平均',subtitle='曲内相対値を参加者間で標準化した後の群平均',x='クラスター',y='特徴量',caption='同じデータで群を作成した探索的な記述です。')+theme(axis.text.y=element_text(size=7),panel.grid=element_blank())
ggsave(file.path(out,'pictures/特徴量の群平均.png'),p,width=12,height=19,device=ragg::agg_png,dpi=160)
rows <- do.call(rbind,lapply(1:5,function(i)data.frame(method='記述統計：主成分得点の群平均',term=paste0('群',scores$group,'・PC',i),estimate=scores[[paste0('PC',i)]],statistic=NA_real_,p_value=NA_real_,adjusted_p_value=NA_real_,n=scores$participants)))
write.csv(rows,file.path(out,'statistics.csv'),row.names=FALSE,na='')

# 全特徴量の相関を成分ごとに表示し、順位付き集計を保存する。
all_cor <- do.call(rbind, lapply(1:5, function(i) {
  v <- correlations[[paste0('PC',i)]]
  ix <- order(abs(v), decreasing=TRUE)
  data.frame(component=paste0('PC',i), feature=correlations$feature[ix], correlation=v[ix], absolute_rank=seq_along(ix))
}))
write.csv(all_cor, file.path(out,'主成分と全特徴量の相関.csv'), row.names=FALSE)
for (i in 1:5) {
  d <- subset(all_cor, component==paste0('PC',i))
  d$feature <- factor(d$feature, levels=rev(d$feature))
  p <- ggplot(d, aes(correlation,feature,fill=correlation>0)) + geom_col(show.legend=FALSE) +
    geom_vline(xintercept=0,colour='grey35') +
    scale_fill_manual(values=c('#4075a7','#db755d')) +
    scale_x_continuous(limits=c(-1,1),breaks=seq(-1,1,0.5)) +
    labs(title=paste0('第',i,'主成分と全74特徴量の相関'),
         subtitle=paste0(gsub('\n','：',pc_names[i]),'（仮称）｜相関の絶対値順'),
         x='特徴量と主成分得点の相関係数',y='特徴量',
         caption='参加者間で標準化した特徴量との相関。符号は今回のPCAの向きに対応。') +
    theme(axis.text.y=element_text(size=7),panel.grid.minor=element_blank())
  ggsave(file.path(out,paste0('pictures/第',i,'主成分_全特徴量との相関.png')),p,width=11,height=19,device=ragg::agg_png,dpi=160)
}
report <- c('# 各主成分と特徴量の相関：詳細', '',
 '各表は参加者間で標準化した74特徴量と各主成分得点の相関について、絶対値上位15項目を表示する。正の値はその成分の得点が高い参加者ほど当該特徴量が高い方向、負は低い方向を示す。符号は今回のPCAの向きに依存する。相関は因果関係や独立した検定ではない。', '',
 '[全370件の相関CSV](主成分と全特徴量の相関.csv)。特徴量ごとの値は各曲の基準窓に対する相対値を参加者平均した後、参加者間で標準化している。', '')
for (i in 1:5) {
 d <- head(subset(all_cor,component==paste0('PC',i)),15)
 report <- c(report, paste0('## ',gsub('\n','：',pc_names[i]),'（仮称）'), '',
 paste0('[全74特徴量の図](pictures/第',i,'主成分_全特徴量との相関.png)'), '',
 '| 絶対値の順位 | 特徴量 | 相関係数 |', '|---:|---|---:|',
 sprintf('| %d | `%s` | %+.3f |',d$absolute_rank,d$feature,d$correlation), '')
}
report <- c(report, '## 読み方と注意', '',
 '`__mean` は選択区間内のフレーム値の平均、`__var` はその分散を表す。各値は曲内標準化後に参加者ごとに平均しているため、音量などの絶対値ではない。クロマは音高クラス別の特徴量、MFCCはスペクトル形状を要約した係数であり、特定の感情や聴感に一対一で対応しない。', '',
 '相関上位は互いに似た情報を共有しうるため、順位を独立した重要度や因果的な寄与と解釈しない。第1成分の非常に強い相関の原因は未検証。成分ごとに同じ特徴量が異なる向きで関連することもある。新規曲・参加者や代表区間の聴取で検証する必要がある。')
writeLines(report,file.path(out,'主成分と特徴量の詳細.md'),useBytes=TRUE)
