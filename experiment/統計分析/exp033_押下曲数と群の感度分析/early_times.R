library(readxl)
x <- read_excel('datas/本実験データ_92名 (1).xlsx',sheet='除外後データ')
x <- x[toupper(as.character(x$is_practice))=='FALSE' & x$song_type=='common' & toupper(as.character(x$has_press))=='TRUE' & x$button_pressed_time>0,]
dir.create('outputs/exp033/run_20261129',recursive=TRUE,showWarnings=FALSE)
z <- unique(data.frame(filename=sub('^common__','',x$song_id),end_sec=x$button_pressed_time))
write.csv(z,'outputs/exp033/run_20261129/press_times.csv',row.names=FALSE)
