fit_stepwise_ordinal <- function(impression, trials, predictors, candidate_groups,
                                 limited_terms = character(), limit = Inf,
                                 reference_terms = NULL) {
  terms <- colnames(predictors)
  shortlist_size <- 6L
  tolerance <- 1e-4
  shortlist_side <- function(pool, scores) {
    head(pool[order(-scores[pool])], shortlist_size)
  }
  control <- clmm.control(innerCtrl = "noWarn", eval.max = 400L, iter.max = 250L,
                          rel.tol = 1e-7, x.tol = 1e-7)

  scores <- as.integer(trials[[impression]])
  stopifnot(!anyNA(scores), setequal(scores, 1:7))
  data <- data.frame(rating = ordered(scores, levels = 1:7),
                     participant = factor(trials$participant_id),
                     song = factor(trials$song_id), predictors)
  # Use all indicator columns so both random intercepts receive a ridge penalty.
  groups <- cbind(model.matrix(~ participant - 1, data), model.matrix(~ song - 1, data))
  counts <- c(nlevels(data$participant), nlevels(data$song))
  cache <- new.env(parent = emptyenv())
  fit_count <- 0L
  fit <- function(selected, parent = NULL, hessian = FALSE) {
    key <- paste(c("model", selected), collapse = "|")
    if (!hessian && exists(key, cache, inherits = FALSE)) return(cache[[key]])
    formula <- reformulate(c(selected, "(1 | participant)", "(1 | song)"), "rating")
    start <- NULL
    if (!is.null(parent)) {
      beta <- setNames(numeric(length(selected)), selected)
      common <- intersect(selected, names(parent$beta))
      if (length(common)) beta[common] <- parent$beta[common]
      start <- list(c(parent$alpha, beta), pmax(0.025, parent$sd))
    }
    estimate <- function(start, ctrl) {
      args <- list(formula = formula, data = data, Hess = hessian, model = FALSE,
                   link = "logit", nAGQ = 1L, control = ctrl)
      if (!is.null(start)) args$start <- start
      suppressWarnings(tryCatch(do.call(clmm, args), error = function(e) NULL))
    }
    valid <- function(m) {
      !is.null(m) && m$optRes$convergence == 0L && all(is.finite(coef(m))) &&
        length(m$gradient) > 0L && all(is.finite(m$gradient)) &&
        max(abs(m$gradient)) < 0.05 && identical(as.character(names(m$beta)), selected) &&
        is.finite(AIC(m)) && nobs(m) == nrow(data)
    }
    m <- estimate(start, control)
    if (!valid(m)) {
      m <- estimate(NULL, clmm.control(innerCtrl = "noWarn", eval.max = 800L, iter.max = 500L))
    }
    if (!valid(m) && !is.null(start)) {
      start[[2]][] <- 0.2
      restart <- clmm.control(innerCtrl = "noWarn", eval.max = 700L, iter.max = 350L,
                              rel.tol = 1e-8, x.tol = 1e-8)
      m <- estimate(start, restart)
    }
    if (!valid(m)) {
      stop(sprintf("%s の候補モデルが収束しませんでした（%s）", impression,
                   paste(selected, collapse = ", ")))
    }
    sd <- vapply(m$ST, function(matrix) matrix[1, 1], numeric(1))
    ran <- ranef(m)
    eta <- as.numeric(ran$participant[as.character(data$participant), 1] +
                      ran$song[as.character(data$song), 1])
    if (length(selected)) eta <- eta + as.vector(predictors[, selected, drop = FALSE] %*% m$beta)
    entry <- list(aic = AIC(m), alpha = m$alpha, beta = m$beta, sd = sd, eta = eta,
                  gradient = max(abs(m$gradient)))
    if (hessian) return(m)
    fit_count <<- fit_count + 1L
    cache[[key]] <- entry
    entry
  }

  score_additions <- function(model, selected, pool) {
    cut <- cbind(0, plogis(outer(-model$eta, unname(model$alpha), "+")), 1)
    prob <- cut[, -1] - cut[, -ncol(cut)]
    category_score <- cut[, -1] + cut[, -ncol(cut)] - 1
    score <- category_score[cbind(seq_len(nrow(data)), scores)]
    weights <- rowSums(prob * category_score^2)
    nuisance <- cbind(1, predictors[, selected, drop = FALSE], groups)
    penalty <- c(rep(0, 1L + length(selected)),
                 rep(1 / pmax(model$sd[c("participant", "song")], 1e-4)^2, counts))
    xtwx <- crossprod(nuisance, weights * nuisance) + diag(penalty)
    x <- predictors[, pool, drop = FALSE]
    cross <- crossprod(nuisance, weights * x)
    info <- colSums(weights * x^2) - colSums(cross * solve(xtwx, cross))
    setNames(abs(as.vector(crossprod(x, score))) / sqrt(pmax(info, 1e-8)), pool)
  }

  chosen <- character()
  current <- fit(chosen)
  base <- current
  path <- data.frame(impression, step = 0L, action = "開始", term = NA_character_,
                     aic = base$aic, total_neighbors = 0L, compared_neighbors = 0L)
  repeat {
    pool <- setdiff(terms, chosen)
    if (sum(chosen %in% limited_terms) >= limit) pool <- setdiff(pool, limited_terms)
    score <- score_additions(current, chosen, pool)
    add_first <- unlist(lapply(candidate_groups, function(group) {
      shortlist_side(intersect(pool, group), score)
    }), use.names = FALSE)
    neighbor <- function(term, action) {
      selected <- if (action == "追加") union(chosen, term) else setdiff(chosen, term)
      selected <- intersect(terms, selected)
      list(action = action, term = term, selected = selected, fitted = fit(selected, current))
    }
    proposed <- c(lapply(add_first, neighbor, action = "追加"),
                  lapply(chosen, neighbor, action = "削除"))
    best <- function(items) items[[which.min(vapply(items, function(x) x$fitted$aic, numeric(1)))]]
    move <- best(proposed)
    checked <- length(proposed)
    if (move$fitted$aic >= current$aic - tolerance) {
      remaining <- lapply(setdiff(pool, add_first), neighbor, action = "追加")
      if (length(remaining)) move <- best(c(proposed, remaining))
      checked <- checked + length(remaining)
    }
    total <- length(pool) + length(chosen)
    if (move$fitted$aic >= current$aic - tolerance) {
      path <- rbind(path, data.frame(impression, step = nrow(path), action = "終了",
                                     term = NA_character_, aic = current$aic,
                                     total_neighbors = total, compared_neighbors = checked))
      stopifnot(checked == total)
      break
    }
    current <- move$fitted
    chosen <- move$selected
    path <- rbind(path, data.frame(impression, step = nrow(path), action = move$action,
                                   term = move$term, aic = current$aic,
                                   total_neighbors = total, compared_neighbors = checked))
    cat(sprintf("%s  段階 %d  %s %s  AIC %.3f\n", impression, nrow(path) - 1L,
                move$action, move$term, current$aic))
    flush(stdout())
  }
  final <- fit(chosen, current, hessian = TRUE)
  reference <- if (is.null(reference_terms)) base else
    fit(intersect(chosen, reference_terms), current)
  stopifnot(abs(AIC(final) - current$aic) < 0.01,
            all(eigen(final$Hessian, symmetric = TRUE, only.values = TRUE)$values > 0))
  estimates <- summary(final)$coefficients[chosen, , drop = FALSE]
  list(chosen = chosen, estimates = estimates, path = path, aic_null = base$aic,
       aic_reference = reference$aic, aic_selected = AIC(final), n_trials = nrow(data),
       participant_sd = final$ST$participant[1, 1], song_sd = final$ST$song[1, 1],
       n_participants = counts[1], n_songs = counts[2], models_evaluated = fit_count)
}
