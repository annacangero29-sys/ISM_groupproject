# ------------------------------------------------------------
# Tree-based models (outline 3.1): random forest and boosting - Marie
#
# Run from the project root (open ISM_groupproject.Rproj first).
# Needs: install.packages(c("ranger", "xgboost", "tibble"))
#
# Both models use the same validation as the linear models:
# cv_score(model_function, train, folds_track)
# ------------------------------------------------------------

library(ranger)
library(xgboost)
library(tibble)

# Shared scripts. If one of these lines fails, copy the lines at the top of
# scripts/06_models_linear_anna.R instead: they load the same things.
source("scripts/00_load_data.R")           # train, test
source("scripts/02_score_function.R")      # official score
source("scripts/03_grouped_cv.R")          # cv_score, folds_track
source("scripts/04_preprocessing_marie.R") # fit_preprocess, apply_preprocess

# Predictions must stay between -1 and 1
clip <- function(x) pmin(pmax(x, -1), 1)

# Preprocessing for trees: no log and no scaling (trees do not need them),
# all features kept (drop_similar = FALSE), fitted on the training fold only.
prep_trees <- function(train_df) {
  fit_preprocess(train_df, drop_similar = FALSE, log_skewed = FALSE, scale = FALSE)
}


# ---- 1. Random forest --------------------------------------

rf_model <- function(train_df, new_df) {
  prep  <- prep_trees(train_df)
  X_tr  <- apply_preprocess(train_df, prep)
  X_new <- apply_preprocess(new_df, prep)
  
  fit_v <- ranger(x = X_tr, y = train_df$valence, num.trees = 500,
                  min.node.size = 5, seed = 123)
  fit_a <- ranger(x = X_tr, y = train_df$arousal, num.trees = 500,
                  min.node.size = 5, seed = 123)
  
  tibble(valence_hat = clip(predict(fit_v, data = X_new)$predictions),
         arousal_hat = clip(predict(fit_a, data = X_new)$predictions))
}


# ---- 2. Gradient boosting (xgboost) ------------------------
# Small trees and a small learning rate, because the data set is small.

xgb_params <- list(objective = "reg:squarederror",
                   eta = 0.03,              # learning rate
                   max_depth = 3,           # depth of each tree
                   min_child_weight = 5,
                   subsample = 0.8,         # share of rows per tree
                   colsample_bytree = 0.5)  # share of features per tree
xgb_rounds <- 300                           # number of trees

xgb_model <- function(train_df, new_df) {
  prep  <- prep_trees(train_df)
  X_tr  <- as.matrix(apply_preprocess(train_df, prep))
  X_new <- as.matrix(apply_preprocess(new_df, prep))
  
  set.seed(123)
  fit_v <- xgb.train(params = xgb_params, nrounds = xgb_rounds, verbose = 0,
                     data = xgb.DMatrix(X_tr, label = train_df$valence))
  set.seed(123)
  fit_a <- xgb.train(params = xgb_params, nrounds = xgb_rounds, verbose = 0,
                     data = xgb.DMatrix(X_tr, label = train_df$arousal))
  
  tibble(valence_hat = clip(predict(fit_v, xgb.DMatrix(X_new))),
         arousal_hat = clip(predict(fit_a, xgb.DMatrix(X_new))))
}


# ---- 3. First CV scores ------------------------------------
# Reference: mean baseline 0.561, ridge 0.539 (lower is better)

score_rf <- cv_score(rf_model, train, folds_track)
score_rf

score_xgb <- cv_score(xgb_model, train, folds_track)
score_xgb