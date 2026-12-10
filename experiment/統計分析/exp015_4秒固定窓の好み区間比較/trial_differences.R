read_exp015_trial_inputs <- function() {
  input <- "datas/acoustic_features_fixed4sec_step0_1sec_experiment60_2026-11-19.csv"
  trials <- subset(read_common_song_trials(), has_press == "TRUE")
  audio <- read.csv(input, fileEncoding = "UTF-8-BOM")
  windows <- audio[audio$filename %in% trials$song, ]
  time_columns <- c("filename", "window_start_sec", "window_end_sec", "window_sec")
  features <- setdiff(names(windows), time_columns)
  stopifnot(length(features) == 41, setequal(windows$filename, trials$song),
            all(windows$window_sec == 4),
            all(abs(windows$window_end_sec - windows$window_start_sec - 4) < 1e-8),
            all(is.finite(as.matrix(windows[features]))))

  by_song <- lapply(split(windows, windows$filename), function(song) {
    song <- song[order(song$window_start_sec), ]
    song$tick <- as.integer(round(10 * song$window_start_sec))
    stopifnot(identical(song$tick, 0:280),
              all(abs(song$window_start_sec - song$tick / 10) < 1e-8))
    z <- scale(as.matrix(song[features]))
    stopifnot(all(is.finite(z)))
    song[features] <- as.data.frame(z)
    song
  })

  list(trials = trials, features = features, by_song = by_song)
}

collect_exp015_trial_differences <- function(inputs, step_ticks) {
  trials <- inputs$trials
  by_song <- inputs$by_song
  features <- inputs$features
  per_song <- lapply(split(trials, trials$song), function(observed) {
    song <- by_song[[observed$song[1]]]
    song <- song[song$tick %% step_ticks == 0, ]
    z <- as.matrix(song[features])
    # Compare non-overlapping intervals by integer tenths of a second.
    non_overlap <- abs(outer(song$tick, song$tick, "-")) >= 40
    n_reference <- rowSums(non_overlap)
    stopifnot(all(n_reference > 0))
    window_delta <- z - (non_overlap %*% z) / n_reference

    errors <- abs(outer(observed$selected_segment_end_sec, song$window_end_sec, "-"))
    nearest <- apply(errors, 1, function(error) which(error <= min(error) + 1e-9)[1])
    match_error <- pmax(abs(observed$selected_segment_end_sec - song$window_end_sec[nearest]),
                       abs(observed$selected_segment_start_sec - song$window_start_sec[nearest]))
    stopifnot(all(match_error <= step_ticks / 20 + 1e-6))
    list(delta = window_delta[nearest, , drop = FALSE], trials = observed[c("participant_id", "song_id")],
         match_error = match_error, n_reference = n_reference[nearest])
  })
  song_means <- do.call(rbind, lapply(per_song, function(song) colMeans(song$delta)))
  errors <- unlist(lapply(per_song, function(song) song$match_error), use.names = FALSE)
  counts <- unlist(lapply(per_song, function(song) song$n_reference), use.names = FALSE)
  delta <- do.call(rbind, lapply(per_song, "[[", "delta"))
  trial_keys <- do.call(rbind, lapply(per_song, "[[", "trials"))
  list(song_means = song_means, delta = delta, trials = trial_keys,
       errors = errors, counts = counts)
}

