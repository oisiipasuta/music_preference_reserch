library(survival)
library(ggplot2)
source("src/common_song_trials.R")

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) <= 1)
change_path <- if (length(args)) args[1] else "outputs/exp013/analysis_v1/acoustic_changes.csv"
out <- "experiment/推薦システム/exp014_押下候補からの最終選択"
pictures <- file.path(out, "pictures")
dir.create(pictures, recursive = TRUE, showWarnings = FALSE)

all_trials <- read_common_song_trials()
trials <- subset(all_trials, has_press == "TRUE" & press_count >= 2)
times <- lapply(strsplit(trials$press_time_sec_history, ";", fixed = TRUE), as.numeric)
selected <- Map(function(history, time) abs(history - time) < 1e-6,
                times, trials$selected_audio_time_sec)
stopifnot(all(lengths(times) == trials$press_count),
          all(is.finite(unlist(times))),
          all(unlist(times) >= 0 & unlist(times) < 32),
          all(vapply(selected, any, logical(1))),
          all(abs(trials$selected_segment_start_sec - pmax(0, trials$selected_audio_time_sec - 4)) < 1e-6),
          all(abs(trials$selected_segment_end_sec - pmax(4, trials$selected_audio_time_sec)) < 1e-6))
eligible <- lengths(lapply(selected, which)) == 1L
n_ambiguous <- sum(!eligible)
trials <- trials[eligible, ]
times <- times[eligible]
selected <- selected[eligible]

counts <- lengths(times)
trial <- rep(seq_len(nrow(trials)), counts)
order <- sequence(counts)
candidate <- data.frame(
  trial = trial, participant = trials$participant_id[trial], song = trials$song[trial],
  selected = unlist(selected), press_time = unlist(times), press_count = counts[trial],
  first_press = as.integer(order == 1L), last_press = as.integer(order == counts[trial])
)
# Take a candidate from the original 4-second selection rule and the selected segment
# from the stored bounds. The two agree for the selected candidate as checked above.
candidate$end <- pmax(4, candidate$press_time)
candidate$start <- candidate$end - 4
candidate$start[candidate$selected] <- trials$selected_segment_start_sec
candidate$end[candidate$selected] <- trials$selected_segment_end_sec
candidate$tick <- round(candidate$end * 10)
candidate$event_time <- 1
candidate$second_half <- as.integer(candidate$press_time >= 16)
candidate$crosses_boundary <- as.integer(candidate$start < 16 & candidate$end > 16)

window <- read_common_four_second_windows()
changes <- read.csv(change_path, stringsAsFactors = FALSE)
metadata <- c("filename", "source_path", "window_start_sec", "window_end_sec", "window_sec",
              "song", "tick")
features <- setdiff(names(window), metadata)
key <- function(data) paste(data$song, data$tick, sep = "::")
window_keys <- key(window)
change_index <- match(window_keys, key(changes))
index <- match(key(candidate), window_keys)
stopifnot(length(features) == 41, setequal(features, setdiff(names(changes), c("song", "tick"))),
          !anyDuplicated(key(changes)), !anyNA(change_index), nrow(changes) == nrow(window),
          !anyNA(index),
          all(abs(window$window_start_sec[index] - candidate$start) <= .050001),
          all(abs(window$window_end_sec[index] - candidate$end) <= .050001),
          all(table(candidate$trial[candidate$selected]) == 1L),
          sum(candidate$selected) == nrow(trials))

# Center by song and divide by the pooled within-song SD across all stimulus windows.
# Within-trial choice likelihood is invariant to a constant offset within each song.
standardize <- function(values) {
  values <- as.matrix(values)
  for (rows in split(seq_len(nrow(window)), window$song)) {
    values[rows, ] <- scale(values[rows, , drop = FALSE], scale = FALSE)
  }
  s <- sqrt(colSums(values^2) / (nrow(window) - length(unique(window$song))))
  stopifnot(all(is.finite(s) & s > 0))
  sweep(values, 2, s, "/")[index, , drop = FALSE]
}

acoustic <- list(level = standardize(window[features]),
                 change = standardize(changes[change_index, features]))
formula_order <- Surv(event_time, selected) ~ first_press + last_press +
  splines::ns(press_time, df = 3) + second_half + crosses_boundary + strata(trial)

fit_model <- function(formula, data) {
  # With one event per trial, the Breslow conditional likelihood is exact.
  coxph(formula, data = data, method = "breslow", cluster = participant,
        robust = TRUE, na.action = na.fail)
}

coefficient_rows <- function(terms, beta, se, family, model) {
  stopifnot(all(is.finite(beta)), all(is.finite(se) & se > 0))
  z <- beta / se
  data.frame(family = family, model = model, term = terms,
             coefficient = beta, robust_se = se, odds_ratio = exp(beta),
             ci_low = exp(beta - qnorm(.975) * se), ci_high = exp(beta + qnorm(.975) * se),
             statistic = z, statistic_type = "robust_Wald_z",
             p_value = 2 * pnorm(-abs(z)), row.names = NULL)
}

extract_terms <- function(fit, terms, family, model) {
  estimates <- coef(fit)[terms]
  se <- sqrt(diag(vcov(fit)))[terms]
  coefficient_rows(terms, estimates, se, family, model)
}

order_terms <- c("first_press", "last_press")
order_model <- fit_model(formula_order, candidate)
order_results <- extract_terms(order_model, order_terms, "press_order", "time_and_order")
contrast <- c(-1, 1)
last_first <- coefficient_rows(
  "last_vs_first", sum(coef(order_model)[order_terms] * contrast),
  sqrt(drop(t(contrast) %*% vcov(order_model)[order_terms, order_terms] %*% contrast)),
  "press_order", "time_and_order"
)
order_results <- rbind(order_results, last_first)
order_results$p_holm <- p.adjust(order_results$p_value, "holm")
feature_results <- do.call(rbind, lapply(names(acoustic), function(family) {
  do.call(rbind, lapply(features, function(feature) {
    candidate$value <- acoustic[[family]][, feature]
    fit <- fit_model(update(formula_order, . ~ . + value), candidate)
    row <- extract_terms(fit, "value", family, "time_order_and_one_acoustic_feature")
    row$term <- feature
    row
  }))
}))
feature_results$p_holm <- p.adjust(feature_results$p_value, "holm")
add_sample_sizes <- function(results, candidates) {
  results$n_trials <- length(unique(candidates$trial))
  results$n_participants <- length(unique(candidates$participant))
  results$n_songs <- length(unique(candidates$song))
  results$n_candidates <- nrow(candidates)
  results
}

# Check the observed ZCR association under removals without changing its SD unit.
zcr_sensitivity <- function(rows, label) {
  data <- candidate[rows, ]
  data$value <- acoustic$level[rows, "zcr"]
  fit <- fit_model(update(formula_order, . ~ . + value), data)
  result <- extract_terms(fit, "value", "exploratory_zcr_sensitivity", label)
  result$term <- "zcr"
  result$p_holm <- NA_real_
  add_sample_sizes(result, data)
}
source_group <- substr(candidate$song, 1, 4)
groups <- sort(unique(source_group))
no_early <- !candidate$trial %in% candidate$trial[candidate$press_time < 4]
sensitivity <- do.call(rbind, c(
  list(zcr_sensitivity(no_early, "exclude_trials_with_press_before_4s")),
  lapply(groups, function(group) {
    zcr_sensitivity(source_group != group, paste0("exclude_source_", group))
  })
))
results <- rbind(add_sample_sizes(rbind(order_results, feature_results), candidate), sensitivity)
write.csv(results, file.path(out, "statistics.csv"), row.names = FALSE)

position <- ifelse(candidate$first_press == 1L, "first",
                   ifelse(candidate$last_press == 1L, "last", "middle"))
cat(sprintf("Multi-press trials %d | ambiguous trials %d | included %d | candidates %d | people %d | songs %d\n",
            length(eligible), n_ambiguous, nrow(trials), nrow(candidate),
            results$n_participants[1], results$n_songs[1]))
cat("Selected positions by candidate count category\n")
print(table(ifelse(candidate$press_count[candidate$selected] == 2, "2", "3+"),
            position[candidate$selected]))
cat(sprintf("Presses before 4 s %d | selected before 4 s %d | same-tick trials %d | histories out of time order %d\n",
            sum(candidate$press_time < 4), sum(candidate$selected & candidate$press_time < 4),
            sum(vapply(split(candidate$tick, candidate$trial), function(t) anyDuplicated(t) > 0,
                       logical(1))), sum(vapply(times, is.unsorted, logical(1)))))
print(order_results[c("term", "odds_ratio", "ci_low", "ci_high", "p_holm")], row.names = FALSE)
print(head(feature_results[order(feature_results$p_value),
                           c("family", "term", "odds_ratio", "ci_low", "ci_high", "p_value", "p_holm")], 12),
      row.names = FALSE)
cat(sprintf("Holm p < 0.05 for %d / %d acoustic coefficients\n",
            sum(feature_results$p_holm < .05), nrow(feature_results)))

print(sensitivity[c("model", "n_trials", "odds_ratio", "ci_low", "ci_high")], row.names = FALSE)

plot_intervals <- function(rows, title, subtitle, filename, height, breaks) {
  rows$label <- factor(rows$label, levels = rev(rows$label))
  rows$adjusted <- factor(rows$p_holm < .05, levels = c(FALSE, TRUE),
                          labels = c("p ≥ 0.05", "p < 0.05"))
  plot <- ggplot(rows, aes(odds_ratio, label, color = adjusted, shape = adjusted)) +
    geom_vline(xintercept = 1, linetype = "dashed", color = "grey55") +
    geom_pointrange(aes(xmin = ci_low, xmax = ci_high), orientation = "y", linewidth = .42) +
    scale_x_log10(breaks = breaks) +
    scale_color_manual(values = c("#52636E", "#21658B")) +
    scale_shape_manual(values = c(1, 16)) +
    labs(title = title, subtitle = subtitle, x = "Odds ratio with pointwise 95% CI",
         y = NULL, color = "Holm-adjusted", shape = "Holm-adjusted") +
    theme_minimal(base_size = 12) +
    theme(legend.position = "bottom", panel.grid.major.y = element_blank())
  ggsave(file.path(pictures, filename), plot, width = 9, height = height, dpi = 160, bg = "white")
}

order_results$label <- c("First vs middle", "Last vs middle", "Last vs first")
plot_intervals(order_results, "Press order and the final preferred selection",
               "Within-trial comparison with adjustment for timing", "press_order.png", 3.7, c(.6, .8, 1, 1.25, 1.5, 2, 2.5))
top <- head(feature_results[order(feature_results$p_value), ], 15)
top$label <- paste(ifelse(top$family == "level", "4 s level", "2 s difference"), top$term, sep = " · ")
plot_intervals(top, "Acoustic features and the final preferred selection",
               "Top 15 by unadjusted p-value | Adjusted for press order and timing",
               "acoustic_effects.png", 6.8, c(.8, .9, 1, 1.1, 1.2, 1.3, 1.4))
