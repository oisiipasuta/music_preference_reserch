participant_window_means <- function(data) {
  trials <- data$trials
  delta <- as.data.frame(data$delta)
  stopifnot(nrow(delta) == nrow(trials), ncol(delta) == 41L,
            !anyNA(trials), !anyDuplicated(trials), all(is.finite(as.matrix(delta))))
  aggregate(delta, list(participant = trials$participant_id), mean)
}

participant_tests <- function(data, condition) {
  trials <- data$trials
  trial_counts <- table(trials$participant_id)
  means <- participant_window_means(data)
  stopifnot(nrow(means) == length(trial_counts))

  result <- do.call(rbind, lapply(setdiff(names(means), "participant"), function(feature) {
    test <- t.test(means[[feature]], mu = 0, alternative = "two.sided")
    data.frame(condition, feature, method = "participant_level_one_sample_t",
               mean_diff = unname(test$estimate), ci_low = test$conf.int[1],
               ci_high = test$conf.int[2], statistic = unname(test$statistic),
               df = unname(test$parameter), p_value = test$p.value,
               n_participants = nrow(means), n_songs = length(unique(trials$song_id)),
               n_trials = nrow(trials), min_trials_per_participant = min(trial_counts),
               max_trials_per_participant = max(trial_counts))
  }))
  result$p_fdr <- p.adjust(result$p_value, method = "BH")
  result$significant_fdr <- result$p_fdr < 0.05
  result[order(result$p_fdr, result$p_value), ]
}

ordered_keys <- function(trials) {
  trials <- as.data.frame(trials[order(trials$participant_id, trials$song_id), ])
  rownames(trials) <- NULL
  trials
}
