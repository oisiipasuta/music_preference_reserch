read_fixed_song_windows <- function(songs) {
  input <- "datas/acoustic_features_fixed4sec_step0_1sec_experiment60_2026-11-19.csv"
  windows <- read.csv(input, fileEncoding = "UTF-8-BOM")
  windows <- subset(windows, filename %in% songs)
  features <- setdiff(names(windows), c("filename", "window_start_sec", "window_end_sec", "window_sec"))
  windows$tick <- as.integer(round(10 * windows$window_end_sec))
  stopifnot(length(features) == 41, setequal(windows$filename, songs),
            all(windows$window_sec == 4),
            all(abs(windows$window_end_sec - windows$tick / 10) < 1e-8),
            all(abs(windows$window_start_sec - (windows$tick / 10 - 4)) < 1e-8),
            all(vapply(split(windows$tick, windows$filename), function(tick)
              identical(sort(tick), 40:320), logical(1))))
  stopifnot(all(is.finite(as.matrix(windows[features]))))
  list(windows = windows, features = features)
}

match_fixed_song_windows <- function(trials, windows) {
  window_keys <- paste(windows$filename, windows$tick)

  # Round to the nearest ending time, choosing the earlier window at a tie.
  trial_tick <- as.integer(ceiling(10 * trials$selected_segment_end_sec - 0.5 - 1e-8))
  matched <- match(paste(trials$song, trial_tick), window_keys)
  stopifnot(!anyNA(matched))
  errors <- pmax(abs(trials$selected_segment_start_sec - windows$window_start_sec[matched]),
                 abs(trials$selected_segment_end_sec - windows$window_end_sec[matched]))
  stopifnot(all(errors <= 0.05 + 1e-8))
  list(rows = matched, errors = errors)
}

summarize_fixed_song_windows <- function(windows, features) {
  full_ticks <- seq(40L, 320L, by = 40L)
  tiles <- subset(windows, tick %in% full_ticks)
  stopifnot(all(table(tiles$filename) == 8L))
  aggregate(tiles[features], list(song = tiles$filename), mean)
}
