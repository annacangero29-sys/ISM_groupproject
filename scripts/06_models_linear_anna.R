# Phase 3 (Anna): linear and regularised models with Marie's pipeline

source("scripts/00_load_data.R")
source("scripts/02_score_function.R")
source("scripts/04_preprocessing_marie.R")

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
length(prep$log_cols)                 # how many features get log1p
round(sapply(X_train[prep$log_cols], skewness), 2)  # skewness AFTER log1p

# Is spectral_centroid_var = 0 another data error?
sum(train$spectral_centroid_var == 0, na.rm = TRUE)          # how many zeros?
sort(train$spectral_centroid_var)[1:5]                        # 5 smallest values
which(train$spectral_centroid_var == 0)                       # which rows?

# Rows 1045 and 751 (same track): which audio values are zero or extreme?
num_cols <- setdiff(names(train)[sapply(train, is.numeric)],
                    c("valence", "arousal", "row_id"))

row_check <- function(r) {
  vals <- unlist(train[r, num_cols])
  # share of training rows below this row's value (0 = smallest, 1 = largest)
  pct <- sapply(num_cols, function(v) mean(train[[v]] < vals[[v]], na.rm = TRUE))
  list(zeros   = num_cols[!is.na(vals) & vals == 0],
       extreme = round(pct[!is.na(pct) & (pct <= 0.005 | pct >= 0.995)], 3))
}

row_check(1045)
row_check(751)