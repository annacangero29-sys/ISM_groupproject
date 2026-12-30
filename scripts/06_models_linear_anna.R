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

# 4. Regularised regression (ridge, lasso, elastic net) with Marie's pipeline
library(glmnet)

# alpha = 0 ridge, 1 lasso, in between elastic net.
# lambda (penalty strength) is chosen by an inner CV, grouped by track,
# inside the training folds only (nested CV): the validation fold is never used.
glmnet_pipe <- function(alpha, drop_similar = FALSE) {
  function(train_df, new_df) {
    prep  <- fit_preprocess(train_df, drop_similar = drop_similar)
    X_tr  <- as.matrix(apply_preprocess(train_df, prep))
    X_new <- as.matrix(apply_preprocess(new_df, prep))
    inner <- make_group_folds(train_df$track_id, k = 5)   # inner folds by track
    m_val <- cv.glmnet(X_tr, train_df$valence, alpha = alpha, foldid = inner)
    m_aro <- cv.glmnet(X_tr, train_df$arousal, alpha = alpha, foldid = inner)
    clip  <- function(x) pmin(pmax(x, -1), 1)
    tibble(valence_hat = clip(as.numeric(predict(m_val, X_new, s = "lambda.min"))),
           arousal_hat = clip(as.numeric(predict(m_aro, X_new, s = "lambda.min"))))
  }
}

res_ridge <- cv_score(glmnet_pipe(alpha = 0),   train, folds_track)
res_lasso <- cv_score(glmnet_pipe(alpha = 1),   train, folds_track)
res_enet  <- cv_score(glmnet_pipe(alpha = 0.5), train, folds_track)

results <- bind_rows(results, tibble(
  model    = c("Ridge + pipeline", "Lasso + pipeline", "Elastic net (0.5) + pipeline"),
  cv_score = round(c(mean(res_ridge), mean(res_lasso), mean(res_enet)), 3),
  fold_sd  = round(c(sd(res_ridge), sd(res_lasso), sd(res_enet)), 3)))
results

# Fold by fold against the mean baseline (negative = better than the mean)
round(rbind(ridge = res_ridge - res_mean,
            lasso = res_lasso - res_mean,
            enet  = res_enet  - res_mean), 3)

# 5. Separate vs joint prediction of valence and arousal
# Joint model: family = "mgaussian" predicts both targets together,
# with one lambda for both (chosen on the error of the two targets together).
# With lasso, a feature is kept for both targets or for neither.
glmnet_joint <- function(alpha, drop_similar = FALSE) {
  function(train_df, new_df) {
    prep  <- fit_preprocess(train_df, drop_similar = drop_similar)
    X_tr  <- as.matrix(apply_preprocess(train_df, prep))
    X_new <- as.matrix(apply_preprocess(new_df, prep))
    Y     <- cbind(valence = train_df$valence, arousal = train_df$arousal)
    inner <- make_group_folds(train_df$track_id, k = 5)    # inner folds by track
    m     <- cv.glmnet(X_tr, Y, family = "mgaussian", alpha = alpha, foldid = inner)
    pred  <- predict(m, X_new, s = "lambda.min")[, , 1]     # one column per target
    clip  <- function(x) pmin(pmax(x, -1), 1)
    tibble(valence_hat = clip(pred[, "valence"]),
           arousal_hat = clip(pred[, "arousal"]))
  }
}

res_ridge_joint <- cv_score(glmnet_joint(alpha = 0),   train, folds_track)
res_lasso_joint <- cv_score(glmnet_joint(alpha = 1),   train, folds_track)
res_enet_joint  <- cv_score(glmnet_joint(alpha = 0.5), train, folds_track)

results <- bind_rows(results, tibble(
  model    = c("Ridge joint + pipeline", "Lasso joint + pipeline",
               "Elastic net (0.5) joint + pipeline"),
  cv_score = round(c(mean(res_ridge_joint), mean(res_lasso_joint), mean(res_enet_joint)), 3),
  fold_sd  = round(c(sd(res_ridge_joint), sd(res_lasso_joint), sd(res_enet_joint)), 3)))
results

# Fold by fold: joint minus separate (negative = joint is better)
round(rbind(ridge = res_ridge_joint - res_ridge,
            lasso = res_lasso_joint - res_lasso,
            enet  = res_enet_joint  - res_enet), 3)

# 6. Pipeline switches with the best model so far (ridge, joint)
ridge_joint_switch <- function(drop_similar, log_skewed) {
  function(train_df, new_df) {
    prep  <- fit_preprocess(train_df, drop_similar = drop_similar, log_skewed = log_skewed)
    X_tr  <- as.matrix(apply_preprocess(train_df, prep))
    X_new <- as.matrix(apply_preprocess(new_df, prep))
    Y     <- cbind(valence = train_df$valence, arousal = train_df$arousal)
    inner <- make_group_folds(train_df$track_id, k = 5)
    m     <- cv.glmnet(X_tr, Y, family = "mgaussian", alpha = 0, foldid = inner)
    pred  <- predict(m, X_new, s = "lambda.min")[, , 1]
    clip  <- function(x) pmin(pmax(x, -1), 1)
    tibble(valence_hat = clip(pred[, "valence"]),
           arousal_hat = clip(pred[, "arousal"]))
  }
}

switches <- expand_grid(drop_similar = c(FALSE, TRUE), log_skewed = c(TRUE, FALSE))
switch_scores <- map2(switches$drop_similar, switches$log_skewed,
                      function(ds, ls) cv_score(ridge_joint_switch(ds, ls), train, folds_track))
switches$cv_score <- round(sapply(switch_scores, mean), 3)
switches$fold_sd  <- round(sapply(switch_scores, sd), 3)
switches

# 7. Which features does the lasso keep? (fitted on the full training data)
# Not for scoring: only to understand the model. Lambda chosen by track-grouped CV.
prep_full <- fit_preprocess(train, drop_similar = FALSE)
X_full    <- as.matrix(apply_preprocess(train, prep_full))

lasso_val <- cv.glmnet(X_full, train$valence, alpha = 1, foldid = folds_track)
lasso_aro <- cv.glmnet(X_full, train$arousal, alpha = 1, foldid = folds_track)

# Non-zero coefficients, largest effect first (columns are standardised, so comparable)
coef_table <- function(m) {
  b <- coef(m, s = "lambda.min")
  tibble(feature = rownames(b), coef = round(as.numeric(b), 3)) %>%
    filter(feature != "(Intercept)", coef != 0) %>%
    arrange(desc(abs(coef)))
}
lasso_coef_val <- coef_table(lasso_val)
lasso_coef_aro <- coef_table(lasso_aro)

nrow(lasso_coef_val); nrow(lasso_coef_aro)   # how many of the 144 features are kept
print(lasso_coef_val, n = 15)
print(lasso_coef_aro, n = 15)
head(unique(train$film_genres), 10)   # how are genres written?
prep_full$genres                       # which genre columns the pipeline creates

# 8. Genres are separated by spaces, not commas: test a fixed split_genres
# How many test rows have a genre combination known to the pipeline?
mean(test$film_genres %in% prep_full$genres)


prep_fix <- fit_preprocess(train, drop_similar = FALSE)
prep_fix$genres                   # now single genres?

res_ridge_joint_fix <- cv_score(glmnet_joint(alpha = 0), train, folds_track)
round(c(old = mean(res_ridge_joint), fixed = mean(res_ridge_joint_fix)), 3)
round(res_ridge_joint_fix - res_ridge_joint, 3)   # fold by fold (negative = fix is better)