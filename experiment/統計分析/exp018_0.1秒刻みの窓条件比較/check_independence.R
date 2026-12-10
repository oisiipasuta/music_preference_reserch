source("src/common_song_trials.R")
source("src/participant_window_tests.R")
source("experiment/統計分析/exp007_提示コードのFDR再現/trial_differences.R")
source("experiment/統計分析/exp015_4秒固定窓の好み区間比較/trial_differences.R")

workbook <- "datas/本実験データ_92名 (1).xlsx"
raw <- readxl::read_excel(workbook, sheet = "除外後データ", col_types = "text")
consent <- unique(raw[raw$song_type == "common" & raw$is_practice == "FALSE",
                      c("participant_id", "consented_at")])
serial <- as.numeric(consent$consented_at)
stopifnot(!anyNA(consent), !anyDuplicated(consent$participant_id), all(is.finite(serial)))
consent$day <- floor(serial)

fixed <- collect_exp015_trial_differences(read_exp015_trial_inputs(), 1)
maximum <- read_exp007_trial_differences(step_sec = 0.1)
maximum$trials <- maximum$trials[maximum$eligible, c("participant_id", "song_id")]
stopifnot(identical(ordered_keys(fixed$trials), ordered_keys(maximum$trials)))
participants <- sort(unique(fixed$trials$participant_id))
day <- factor(consent$day[match(participants, consent$participant_id)])
stopifnot(!anyNA(day))
sizes <- as.numeric(table(day))

participant_matrix <- function(data) {
  ids <- data$trials$participant_id
  sums <- rowsum(as.matrix(data$delta), ids)
  sums[participants, , drop = FALSE] / as.numeric(table(ids)[participants])
}

# A participant's two conditions and all their features move together.
fixed_means <- participant_matrix(fixed)
maximum_means <- participant_matrix(maximum)
z <- scale(cbind(fixed_means, maximum_means), center = TRUE, scale = FALSE)
total_ss <- colSums(z^2)
stopifnot(all(total_ss > 0))
day_r_squared <- function(matrix) {
  by_day <- rowsum(matrix, day)
  colSums(by_day^2 / sizes) / total_ss
}

observed <- day_r_squared(z)
set.seed(1801)
permutations <- 9999
null_max <- replicate(permutations, max(day_r_squared(z[sample.int(nrow(z)), , drop = FALSE])))
omnibus_p <- (1 + sum(null_max >= max(observed))) / (permutations + 1)
strongest <- which.max(observed)
conditions <- c(rep("固定4秒", ncol(fixed_means)), rep("最大4秒", ncol(maximum_means)))
cat(sprintf("同意日の人数（昇順）: %s\n", paste(sort(sizes), collapse = ", ")))
cat(sprintf("日による最大の説明率: %.4f（%s、%s） | 全82項目の置換p値: %.4f\n",
            observed[strongest], conditions[strongest], colnames(z)[strongest], omnibus_p))

check_omissions <- function(data, condition) {
  baseline <- participant_tests(data, condition)
  by_day <- lapply(seq_along(sizes), function(i) {
    keep <- day[match(data$trials$participant_id, participants)] != levels(day)[i]
    subset_data <- list(trials = data$trials[keep, ], delta = data$delta[keep, , drop = FALSE])
    result <- participant_tests(subset_data, condition)
    result <- result[match(baseline$feature, result$feature), ]
    data.frame(omitted = sizes[i], participants = result$n_participants[1],
               significant = sum(result$significant_fdr),
               retained = sum(baseline$significant_fdr & result$significant_fdr &
                                sign(baseline$mean_diff) == sign(result$mean_diff)))
  })
  print(do.call(rbind, by_day)[order(sizes, decreasing = TRUE), ], row.names = FALSE)
}

cat("固定4秒窓\n")
check_omissions(fixed, "fixed")
cat("最大4秒窓\n")
check_omissions(maximum, "maximum")
