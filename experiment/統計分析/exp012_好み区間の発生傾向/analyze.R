library(readxl)
library(ggplot2)

out <- "experiment/統計分析/exp012_好み区間の発生傾向"
trials <- read_excel("datas/本実験データ_92名 (1).xlsx", sheet = "除外後データ",
                     col_types = "text")
trials <- subset(trials, song_type == "common" & is_practice == "FALSE")
stopifnot(!anyDuplicated(trials[c("participant_id", "song_id")]),
          all(trials$has_press %in% c("TRUE", "FALSE")),
          all(as.numeric(trials$audio_duration_sec) == 32),
          all(as.numeric(trials$playback_completion_ratio) == 1))
pressed <- trials$has_press == "TRUE"
time <- as.numeric(trials$selected_audio_time_sec)
stopifnot(all(is.finite(time[pressed])), all(time[pressed] >= 0 & time[pressed] < 32))

first <- which(pressed & time < 16)
second <- which(pressed & time >= 16)
first <- first[order(time[first])]
second <- second[order(time[second])]
first_time <- time[first]
second_time <- time[second] - 16
grid <- sort(unique(c(0, first_time, second_time, 16)))
first_grid <- findInterval(grid, first_time) + 1L
second_grid <- findInterval(grid, second_time) + 1L
person <- as.integer(factor(trials$participant_id))
song <- as.integer(factor(trials$song_id))
n_people <- max(person)
n_songs <- max(song)

curves <- function(weights) {
  early <- c(0, cumsum(weights[first]))
  late <- c(0, cumsum(weights[second]))
  cbind(first = early[first_grid] / tail(early, 1),
        second = late[second_grid] / tail(late, 1))
}
frequency <- function(weights) {
  (sum(weights[second]) - sum(weights[first])) / sum(weights)
}
weights <- rep(1, nrow(trials))
observed_curves <- curves(weights)
observed_difference <- observed_curves[, "second"] - observed_curves[, "first"]
observed_frequency <- frequency(weights)
max_gap <- max(abs(observed_difference))
max_index <- which.max(abs(observed_difference))

# Resample people and songs separately, retaining their crossed trial structure.
set.seed(20261118)
n_boot <- 9999
bootstrap <- replicate(n_boot, {
  person_weights <- tabulate(sample.int(n_people, replace = TRUE), n_people)
  song_weights <- tabulate(sample.int(n_songs, replace = TRUE), n_songs)
  weights <- person_weights[person] * song_weights[song]
  boot_curves <- curves(weights)
  boot_difference <- boot_curves[, "second"] - boot_curves[, "first"]
  c(frequency = frequency(weights),
    max_deviation = max(abs(boot_difference - observed_difference)))
})
stopifnot(all(is.finite(bootstrap)))
frequency_ci <- quantile(bootstrap["frequency", ], c(.025, .975), names = FALSE)
radius <- unname(quantile(bootstrap["max_deviation", ], .95))
timing_upper <- min(1, max_gap + radius)

leave_one_out <- sapply(seq_len(n_songs), function(excluded) {
  weights <- as.numeric(song != excluded)
  x <- curves(weights)
  c(frequency = frequency(weights), max_gap = max(abs(x[, "second"] - x[, "first"])))
})

result <- data.frame(
  metric = c("selection_rate_second_minus_first", "max_absolute_conditional_cdf_gap"),
  method = c("crossed_bootstrap_percentile", "crossed_bootstrap_simultaneous_band"),
  estimate = c(observed_frequency, max_gap),
  lower_95 = c(frequency_ci[1], max(0, max_gap - radius)),
  upper_95 = c(frequency_ci[2], timing_upper),
  p_value_approx = c(
    (1 + sum(abs(bootstrap["frequency", ] - observed_frequency) >= abs(observed_frequency))) / (n_boot + 1),
    (1 + sum(bootstrap["max_deviation", ] >= max_gap)) / (n_boot + 1)
  ),
  example_equivalence_margin = c(.05, .10),
  within_example_margin = c(max(abs(frequency_ci)) < .05, timing_upper < .10),
  loo_min = apply(leave_one_out, 1, min),
  loo_max = apply(leave_one_out, 1, max),
  n_trials = nrow(trials), n_first = length(first), n_second = length(second),
  n_participants = n_people, n_songs = n_songs, n_boot = n_boot
)
write.csv(result, file.path(out, "statistics.csv"), row.names = FALSE)
print(result, row.names = FALSE)
cat(sprintf("Maximum gap at %.4f s; first %.5f, second %.5f; band radius %.5f\n",
            grid[max_index], observed_curves[max_index, "first"],
            observed_curves[max_index, "second"], radius))

# Duplicate x values at each jump so the confidence band follows the step curve.
steps <- c(1, rep(seq.int(2, length(grid)), each = 2))
values <- c(rep(seq_len(length(grid) - 1), each = 2), length(grid))
plot_data <- data.frame(time = grid[steps], difference = observed_difference[values])
plot_data$lower <- pmax(-1, plot_data$difference - radius)
plot_data$upper <- pmin(1, plot_data$difference + radius)
plot_data$lower[plot_data$time == 16] <- 0
plot_data$upper[plot_data$time == 16] <- 0
curves_data <- data.frame(time = rep(grid, 2), proportion = as.vector(observed_curves),
                          half = rep(c("First half", "Second half"), each = length(grid)))
pct <- function(x) sprintf("%g%%", round(x * 100, 1))
pp <- function(x) sprintf("%g pp", round(x * 100, 1))
base <- theme_minimal(base_size = 13) + theme(legend.position = "top")
cdf_plot <- ggplot(curves_data, aes(time, proportion, color = half)) +
  geom_step(linewidth = .9) +
  scale_color_manual(values = c("#16638A", "#B24D2F")) +
  scale_x_continuous(breaks = seq(0, 16, 2)) +
  scale_y_continuous(labels = pct, limits = c(0, 1)) +
  labs(title = "Timing of the final preferred selection", subtitle = "Conditional on a selection in each half",
       x = "Time within the 16-second cycle (s)", y = "Cumulative share", color = NULL) + base
difference_plot <- ggplot(plot_data, aes(time, difference)) +
  geom_hline(yintercept = c(-.10, .10), color = "#B24D2F", linetype = "dotted") +
  geom_hline(yintercept = 0, color = "grey50", linetype = "dashed") +
  geom_ribbon(aes(ymin = lower, ymax = upper), fill = "#16638A", alpha = .20) +
  geom_line(color = "#16638A", linewidth = .75) +
  scale_x_continuous(breaks = seq(0, 16, 2)) +
  scale_y_continuous(labels = pp) +
  labs(title = "Difference in cumulative timing",
       subtitle = "Second half minus first half, with a simultaneous 95% band",
       x = "Time within the 16-second cycle (s)", y = "Cumulative share difference") + base
ggsave(file.path(out, "pictures", "cumulative_timing.png"), cdf_plot, width = 8, height = 5, dpi = 160, bg = "white")
ggsave(file.path(out, "pictures", "timing_difference.png"), difference_plot, width = 8, height = 5, dpi = 160, bg = "white")
