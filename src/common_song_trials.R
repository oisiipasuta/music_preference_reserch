# Shared input checks for the common-song experiments. Run from repository root.
read_common_song_trials <- function(extra_columns = character()) {
  read_song_trials("common", extra_columns)
}

read_song_trials <- function(song_types, extra_columns = character()) {
  workbook <- "datas/本実験データ_92名 (1).xlsx"
  columns <- c("participant_id", "song_id", "song_type", "is_practice", "has_press",
               "audio_duration_sec", "playback_completion_ratio", "press_count",
               "press_time_sec_history", "selected_audio_time_sec",
               "selected_segment_start_sec", "selected_segment_end_sec",
               "selected_segment_duration_sec", "selected_segment_rule")
  columns <- union(columns, extra_columns)
  trials <- readxl::read_excel(workbook, sheet = "除外後データ", col_types = "text")
  trials <- as.data.frame(subset(trials, song_type %in% song_types & is_practice == "FALSE",
                                  select = columns))
  mapping <- readxl::read_excel(workbook, sheet = "楽曲名の対応表", col_types = "text")
  stopifnot(all(trials$song_id %in% mapping[["修正後"]]),
            setequal(trials$song_type, song_types),
            all(startsWith(trials$song_id,
                           ifelse(trials$song_type == "common", "common__", "random_sets__"))),
            !anyNA(trials[c("song_id", "participant_id", "has_press")]),
            !anyDuplicated(trials[c("song_id", "participant_id")]),
            all(trials$has_press %in% c("TRUE", "FALSE")),
            all(as.numeric(trials$audio_duration_sec) == 32),
            all(as.numeric(trials$playback_completion_ratio) == 1))
  trials$song <- sub("^.*__", "", trials$song_id)
  stopifnot(length(unique(trials$song)) == length(unique(trials$song_id)))
  numeric_columns <- c("press_count", "selected_audio_time_sec", "selected_segment_start_sec",
                       "selected_segment_end_sec", "selected_segment_duration_sec")
  trials[numeric_columns] <- lapply(trials[numeric_columns], as.numeric)
  pressed <- subset(trials, has_press == "TRUE")
  stopifnot(all(pressed$press_count >= 1),
            all(pressed$selected_segment_rule == "pre_4sec"),
            all(pressed$selected_segment_duration_sec == 4),
            all(abs(pressed$selected_segment_end_sec - pressed$selected_segment_start_sec - 4) < 1e-6),
            all(pressed$selected_segment_start_sec >= 0 & pressed$selected_segment_end_sec <= 32))
  trials
}

read_common_four_second_windows <- function() {
  windows <- read.csv("datas/acoustic_features_sliding_max4sec_step0_1sec.csv",
                      fileEncoding = "UTF-8-BOM")
  windows <- subset(windows, startsWith(source_path, "music_wav/common/") & window_sec == 4)
  windows$song <- tools::file_path_sans_ext(basename(windows$source_path))
  windows$tick <- round(10 * windows$window_end_sec)
  stopifnot(!anyDuplicated(windows[c("song", "tick")]),
            all(abs(windows$window_start_sec - (windows$tick / 10 - 4)) < 1e-7),
            all(vapply(split(windows$tick, windows$song), function(tick)
              identical(as.integer(sort(tick)), 40:320), logical(1))))
  windows
}
