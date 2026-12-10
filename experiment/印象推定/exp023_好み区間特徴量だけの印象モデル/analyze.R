library(ordinal)
source("src/common_song_trials.R")
source("src/fixed_song_windows.R")
source("src/stepwise_ordinal.R")

source("src/selected_window_impression_models.R")

out <- "experiment/印象推定/exp023_好み区間特徴量だけの印象モデル"
trials <- subset(read_common_song_trials(names(impression_rating_labels)), has_press == "TRUE")
workers <- as.integer(Sys.getenv("EXP023_WORKERS", unset = "8"))
run_selected_window_impression_models(trials, out, "共通", workers)
