read_exp007_trial_differences <- function(compare_halves = FALSE, exclude_crossing = FALSE,
                                          step_sec = 1) {
  stopifnot(step_sec %in% c(0.1, 1))
  trials <- readxl::read_excel("datas/本実験データ_92名 (1).xlsx", col_types = "text")
  trials <- subset(trials, song_type == "common" & has_press %in% c("TRUE", "1", "1.0"))
  trials$filename <- sub("^common__", "", trials$song_id)
  end <- as.numeric(trials$selected_segment_end_sec)
  start <- as.numeric(trials$selected_segment_start_sec)
  missing_end <- is.na(end) & !is.na(start) & start > 0
  end[missing_end] <- start[missing_end] + 4
  stopifnot(!anyNA(end), !anyDuplicated(trials[c("participant_id", "song_id")]))

  audio <- read.csv("datas/acoustic_features_sliding_max4sec_step0_1sec.csv", fileEncoding = "UTF-8-BOM")
  audio <- subset(audio, filename %in% trials$filename)
  features <- setdiff(names(audio)[vapply(audio, is.numeric, logical(1))],
                      c("window_start_sec", "window_end_sec", "window_sec"))
  stopifnot(length(features) == 41, !anyDuplicated(audio[c("filename", "window_end_sec")]))
  by_song <- split(audio, audio$filename)
  by_song <- lapply(by_song, function(song) {
    song <- song[order(song$window_end_sec), ]
    z <- scale(as.matrix(song[features]))
    z[!is.finite(z)] <- 0
    song[features] <- as.data.frame(z)
    if (step_sec == 1) {
      return(subset(song, abs(window_end_sec - round(window_end_sec)) <= 1e-5))
    }
    stopifnot(isTRUE(all.equal(song$window_end_sec, (1:320) / 10)),
              all(abs(song$window_start_sec - pmax(0, song$window_end_sec - 4)) < 1e-8))
    song
  })

  differences <- lapply(seq_len(nrow(trials)), function(i) {
    song <- by_song[[trials$filename[i]]]
    error <- abs(song$window_end_sec - end[i])
    selected <- which.min(error)
    if (step_sec == 0.1) {
      selected <- which(error <= min(error) + 1e-9)[1]
      stopifnot(error[selected] <= 0.050001,
                abs(song$window_start_sec[selected] - start[i]) <= 0.050001)
    }
    if (exclude_crossing) {
      stopifnot(is.finite(start[i]))
      crosses <- start[i] < 16 && end[i] > 16
      matched_same_half <- if (end[i] <= 16) song$window_end_sec[selected] <= 16 else
        song$window_start_sec[selected] >= 16
      if (crosses || !matched_same_half) return(NULL)
    }
    if (compare_halves) return(as.numeric(song[selected, features]))
    reference <- which(song$window_end_sec <= song$window_start_sec[selected] + 1e-7 |
                         song$window_start_sec >= song$window_end_sec[selected] - 1e-7)
    if (!length(reference)) return(NULL)
    as.numeric(song[selected, features]) - colMeans(song[reference, features])
  })
  eligible <- !vapply(differences, is.null, logical(1))
  delta <- as.data.frame(do.call(rbind, differences[eligible]))
  names(delta) <- features
  list(trials = trials, eligible = eligible, delta = delta, features = features,
       start = start, end = end)
}
