suppressPackageStartupMessages(library(readxl))
d<-as.data.frame(read_excel('datas/本実験データ_92名 (1).xlsx',sheet='除外後データ'))
d<-d[toupper(as.character(d$is_practice))=='FALSE' & d$song_type %in% c('common','random_train','random_test'),]
stopifnot(nrow(d)==2760,!anyDuplicated(d[c('participant_id','song_id')]))
d<-d[toupper(as.character(d$has_press))=='TRUE',]
t<-table(d$participant_id[d$song_type=='common']);ids<-names(t)[t>=10]
d<-d[d$participant_id %in% ids,];d$song<-sub('^.*__','',d$song_id)
stopifnot(length(unique(d$participant_id))==60,nrow(d)==1533,!anyDuplicated(d[c('participant_id','song')]),all(abs(d$selected_segment_end_sec-d$selected_segment_start_sec-4)<1e-6))
x<-d[c('participant_id','song','song_type','selected_segment_start_sec','selected_segment_end_sec','selection_reason')]
x$selection_reason<-sub(' *(/ *)?補足:.*$','',x$selection_reason)
write.csv(x,'outputs/exp037/run_20261129/trials.csv',row.names=FALSE,na='');Sys.chmod('outputs/exp037/run_20261129/trials.csv','0600')
