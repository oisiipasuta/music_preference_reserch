library(ggplot2)
library(png)
# 保存済み画像の枝の描画領域のみを切り出す。再計算はしない。
img <- readPNG('experiment/推薦システム/exp001_楽曲選出/pictures/デンドログラム_保存図.png')
branch <- img[33:572, 67:841, , drop=FALSE]
p <- ggplot() + annotation_raster(as.raster(branch), xmin=0, xmax=1, ymin=0, ymax=200, interpolate=FALSE) + scale_x_continuous(breaks=NULL, expand=c(0,0)) + scale_y_continuous(breaks=seq(0,200,25), limits=c(0,200), expand=c(0,0)) + labs(title='候補楽曲の階層的クラスタリング', subtitle='楽曲全体の音響特徴量を用いたデンドログラム（ウォード法）', x='候補楽曲（1,728曲）', y='クラスタ間の結合距離', caption='第1〜第7主成分の得点を使用。距離75をしきい値として5群に分割。\n枝はノートブックの保存済み図から転用。楽曲ごとの目盛りは省略。') + theme_classic(base_size=14) + theme(plot.title=element_text(face='bold',size=19),plot.subtitle=element_text(size=12,margin=margin(t=7,b=10)),axis.title=element_text(size=13),axis.text.y=element_text(size=11),plot.caption=element_text(hjust=0,size=10,margin=margin(t=12)),plot.margin=margin(18,22,18,18))
ggsave('experiment/推薦システム/exp001_楽曲選出/pictures/デンドログラム_日本語.png',p,device=ragg::agg_png,width=11,height=7,dpi=180,bg='white')
