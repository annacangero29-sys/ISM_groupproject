# Phase 3 (Anna): linear and regularised models with Marie's pipeline

source("scripts/03_grouped_cv.R")          # data, score, folds, cv_score, baselines
source("scripts/04_preprocessing_marie.R") # fit_preprocess, apply_preprocess

# 1. Pipeline checks (from Marie's example)
prep    <- fit_preprocess(train)
X_train <- apply_preprocess(train, prep)
X_test  <- apply_preprocess(test,  prep)

dim(X_train); dim(X_test)                 # same number of columns?
identical(names(X_train), names(X_test))  # must be TRUE
sum(is.na(X_train)); sum(is.na(X_test))   # both must be 0

# 2. Extra checks
prep$cat_cols                         # which columns are treated as categories
sapply(prep$levels, length)           # 0/1 columns created for each category
length(prep$log_cols)                 # how many features get log-transformed
round(sapply(X_train[prep$log_cols], skewness), 2)  # skewness AFTER the log

# 3. Linear regression with Marie's pipeline, as a model for cv_score()
# linear_pipe(TRUE) and linear_pipe(FALSE) return two different model functions
linear_pipe <- function(drop_similar) {
  function(train_df, new_df) {
    prep  <- fit_preprocess(train_df, drop_similar = drop_similar)  # learned on training folds only
    X_tr  <- apply_preprocess(train_df, prep)
    X_new <- apply_preprocess(new_df, prep)
    m_val <- lm(train_df$valence ~ ., data = X_tr)
    m_aro <- lm(train_df$arousal ~ ., data = X_tr)
    clip  <- function(x) pmin(pmax(x, -1), 1)
    tibble(valence_hat = clip(predict(m_val, X_new)),
           arousal_hat = clip(predict(m_aro, X_new)))
  }
}

res_pipe_reduced <- cv_score(linear_pipe(TRUE),  train, folds_track)
res_pipe_all     <- cv_score(linear_pipe(FALSE), train, folds_track)

results <- tibble(
  model = c("Mean baseline",
            "Linear, 96 numeric features (no pipeline)",
            "Linear + pipeline, similar features removed",
            "Linear + pipeline, all features"),
  cv_score = round(c(mean(res_mean), mean(res_lm),
                     mean(res_pipe_reduced), mean(res_pipe_all)), 3),
  fold_sd  = round(c(sd(res_mean), sd(res_lm),
                     sd(res_pipe_reduced), sd(res_pipe_all)), 3))
results