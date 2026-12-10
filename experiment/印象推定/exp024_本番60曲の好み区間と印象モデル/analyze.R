library(ordinal)
source("src/common_song_trials.R")
source("src/fixed_song_windows.R")
source("src/stepwise_ordinal.R")

source("src/selected_window_impression_models.R")

out <- "experiment/印象推定/exp024_本番60曲の好み区間と印象モデル"
song_types <- c("common", "random_train", "random_test")
all_trials <- read_song_trials(song_types, names(impression_rating_labels))
trials <- subset(all_trials, has_press == "TRUE")
stopifnot(length(unique(trials$song)) == 60L,
          setequal(trials$song, all_trials$song),
          all(as.matrix(trials[names(impression_rating_labels)]) %in% as.character(1:7)))
workers <- as.integer(Sys.getenv("EXP024_WORKERS", unset = "8"))
run_selected_window_impression_models(trials, out, "本番", workers)
