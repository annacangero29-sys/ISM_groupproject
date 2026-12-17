# Grouped cross-validation framework
# Main CV: folds grouped by track, so the same track is never
# in both the training and the validation part of a fold.

source("scripts/00_load_data.R")
source("scripts/02_score_function.R")

# Assign each group (e.g. track) to one of k folds at random
make_group_folds <- function(groups, k = 5, seed = 123) {
  set.seed(seed)
  ids <- unique(groups)
  fold_of_id <- sample(rep(1:k, length.out = length(ids)))  # spread groups evenly over folds
  names(fold_of_id) <- ids
  unname(fold_of_id[as.character(groups)])                   # fold number for every row
}

folds_track <- make_group_folds(train$track_id, k = 5)

# Checks
table(folds_track)                                   # rows per fold
tapply(train$track_id, folds_track, n_distinct)      # tracks per fold
all(tapply(folds_track, train$track_id, n_distinct) == 1)  # TRUE = no track in two folds

# Generic CV loop
# fit_predict: a function(train_df, new_df) that fits a model on train_df
# and returns a data frame with columns valence_hat and arousal_hat for new_df.
cv_score <- function(fit_predict, data, folds) {
  k_values <- sort(unique(folds))
  scores <- numeric(length(k_values))
  for (i in seq_along(k_values)) {
    k  <- k_values[i]
    tr <- data[folds != k, ]   # training part: all other folds
    va <- data[folds == k, ]   # validation part: this fold
    pred <- fit_predict(tr, va)
    scores[i] <- score_fn(va$valence, va$arousal,
                          pred$valence_hat, pred$arousal_hat,
                          va$track_id)
  }
  scores
}

# Baseline: predict the training mean for every row
baseline_mean <- function(train_df, new_df) {
  tibble(valence_hat = rep(mean(train_df$valence), nrow(new_df)),
         arousal_hat = rep(mean(train_df$arousal), nrow(new_df)))
}

res_mean <- cv_score(baseline_mean, train, folds_track)
round(res_mean, 3)   # score in each fold
mean(res_mean)       # CV estimate
sd(res_mean)         # spread across folds

# Baseline 2: simple linear regression on numeric predictors
# Numeric columns available in both train and test (IDs and targets drop out automatically)
num_vars <- intersect(names(train), names(test))
num_vars <- num_vars[sapply(train[num_vars], is.numeric)]
num_vars <- setdiff(num_vars, c("row_id", "key", "scale", "chord_root", "chord_type"))  # categorical codes
length(num_vars)

linear_simple <- function(train_df, new_df) {
  X_tr  <- train_df[, num_vars]
  X_new <- new_df[, num_vars]
  # Median imputation, medians estimated on the training part only
  med <- sapply(X_tr, median, na.rm = TRUE)
  for (v in num_vars) {
    X_tr[[v]][is.na(X_tr[[v]])]   <- med[v]
    X_new[[v]][is.na(X_new[[v]])] <- med[v]
  }
  m_val <- lm(train_df$valence ~ ., data = X_tr)  # one model per target
  m_aro <- lm(train_df$arousal ~ ., data = X_tr)
  clip <- function(x) pmin(pmax(x, -1), 1)        # targets are bounded in [-1, 1]
  tibble(valence_hat = clip(predict(m_val, X_new)),
         arousal_hat = clip(predict(m_aro, X_new)))
}

res_lm <- cv_score(linear_simple, train, folds_track)
round(res_lm, 3)
mean(res_lm)
sd(res_lm)