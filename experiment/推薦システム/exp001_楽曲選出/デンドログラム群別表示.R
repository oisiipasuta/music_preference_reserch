library(ggplot2)
library(png)
img <- readPNG('experiment/推薦システム/exp001_楽曲選出/pictures/デンドログラム_保存図.png')
branch <- img[33:572, 67:841, , drop=FALSE]
# 距離75以下の枝を、保存済み図の左からの群サイズに従って着色。
# 群をまたぐ75超の結合は灰色。分割と群番号はノートブックの出力に基づく。
sizes <- c(432,264,108,264,660)
bounds <- c(0,cumsum(sizes))/sum(sizes)
colors <- c('#0072B2','#D55E00','#009E73','#CC79A7','#E69F00')
rgb_cols <- col2rgb(colors)/255
h <- dim(branch)[1]; w <- dim(branch)[2]
for (y in seq_len(h)) for (x in seq_len(w)) {
  rgb <- branch[y,x,1:3]; intensity <- max(rgb)-min(rgb)
  if (intensity > .08 && min(rgb) < .95) {
    strength <- 1-min(rgb)
    if ((h-y)/(h-1)*200 <= 75) {
      k <- min(5L, findInterval((x-.5)/w, bounds, all.inside=TRUE))
      branch[y,x,1:3] <- 1-strength*(1-rgb_cols[,k])
    } else branch[y,x,1:3] <- 1-strength*(1-c(.35,.35,.35))
  }
}
centers <- (head(bounds,-1)+tail(bounds,-1))/2
p <- ggplot() + annotation_raster(as.raster(branch),xmin=0,xmax=1,ymin=0,ymax=200,interpolate=FALSE) + geom_hline(yintercept=75,linetype='dashed',linewidth=.5,colour='#333333') + annotate('text',x=.99,y=78,label='分割のしきい値：75',hjust=1,size=3.7) + scale_x_continuous(limits=c(0,1),breaks=centers,labels=paste0('群',1:5,'\n',sizes,'曲'),expand=c(0,0)) + scale_y_continuous(breaks=seq(0,200,25),limits=c(0,200),expand=c(0,0)) + labs(title='候補楽曲の階層的クラスタリング',subtitle='距離75で分けた5クラスタを色分け',x='候補楽曲（1,728曲）',y='クラスタ間の結合距離',caption='第1〜第7主成分の得点を使用。しきい値を超える群間の結合は灰色。\n保存済みの図を着色。楽曲ごとの目盛りは省略。') + theme_classic(base_size=14) + theme(plot.title=element_text(face='bold',size=19),plot.subtitle=element_text(size=12,margin=margin(t=7,b=10)),axis.title=element_text(size=13),axis.text=element_text(size=11),plot.caption=element_text(hjust=0,size=10,margin=margin(t=12)),plot.margin=margin(18,22,18,18))
ggsave('experiment/推薦システム/exp001_楽曲選出/pictures/デンドログラム_5群色分け.png',p,device=ragg::agg_png,width=11,height=7.4,dpi=180,bg='white')
