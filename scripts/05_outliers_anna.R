# 2.2 Outliers: which numeric predictors have extreme values?

source("scripts/00_load_data.R")

# Same numeric predictors used in the linear baseline
num_vars <- intersect(names(train), names(test))
num_vars <- num_vars[sapply(train[num_vars], is.numeric)]
num_vars <- setdiff(num_vars, c("row_id", "key", "scale", "chord_root", "chord_type"))

# Rule: a value is "far out" if it lies more than 3 IQR below Q1 or above Q3
outlier_summary <- map_dfr(num_vars, function(v) {
  x   <- train[[v]]
  q1  <- quantile(x, 0.25, na.rm = TRUE)
  q3  <- quantile(x, 0.75, na.rm = TRUE)
  iqr <- q3 - q1
  n_out <- if (iqr == 0) NA else sum(x < q1 - 3 * iqr | x > q3 + 3 * iqr, na.rm = TRUE)
  tibble(variable = v,
         n_out    = n_out,
         pct_out  = round(100 * n_out / sum(!is.na(x)), 1),
         min      = round(min(x, na.rm = TRUE), 2),
         median   = round(median(x, na.rm = TRUE), 2),
         max      = round(max(x, na.rm = TRUE), 2))
})

outlier_summary %>%
  filter(n_out > 0) %>%
  arrange(desc(pct_out)) %>%
  print(n = Inf)

# Variables where the rule cannot be applied (IQR = 0, e.g. mostly constant or binary)
outlier_summary %>% filter(is.na(n_out)) %>% pull(variable)

# Skewness: 0 = symmetric, > 2 = long right tail
skew <- function(x) {
  x <- x[!is.na(x)]
  mean((x - mean(x))^3) / sd(x)^3
}

# Log transform for non-negative variables: log(x + eps),
# eps = half of the smallest positive value (so that log(0) is avoided)
log_eps <- function(x) {
  eps <- min(x[x > 0], na.rm = TRUE) / 2
  log(x + eps)
}

skew_table <- map_dfr(setdiff(num_vars, c("lyrics_present", grep("^gold_", num_vars, value = TRUE))),
                      function(v) {
                        x <- train[[v]]
                        tibble(variable = v,
                               min      = round(min(x, na.rm = TRUE), 3),
                               skew_raw = round(skew(x), 2),
                               skew_log = if (min(x, na.rm = TRUE) >= 0) round(skew(log_eps(x)), 2) else NA)
                      }) %>%
  arrange(desc(skew_raw))

print(skew_table %>% filter(skew_raw > 2), n = Inf)

# Case 1: the three variables with skewness ~36 (one extreme value each?)
vars_extreme <- skew_table$variable[1:3]
vars_extreme                                               # full names

for (v in vars_extreme) print(sort(train[[v]], decreasing = TRUE)[1:5])  # 5 largest values
rows_max <- sapply(vars_extreme, function(v) which.max(train[[v]]))
rows_max                                                   # row of the maximum: same row?
train$track_id[rows_max]

# Case 2: how many exact zeros?
vars_zero <- c(vars_extreme[3], "mfcc_var_1", "pitch_std", "vibrato_extent")
sapply(vars_zero, function(v) sum(train[[v]] == 0, na.rm = TRUE))


# Sentinel values: any absurdly large numbers (|x| >= 1e6) in train or test?
big_train <- sapply(train[num_vars], function(x) sum(abs(x) >= 1e6, na.rm = TRUE))
big_test  <- sapply(test[num_vars],  function(x) sum(abs(x) >= 1e6, na.rm = TRUE))
big_train[big_train > 0]
big_test[big_test > 0]

# All rows of the suspicious track
train %>%
  filter(track_id == "track_85cca9f78a6ee393") %>%
  select(excerpt_id, repetition_contrast, timbre_stability, spectral_contrast_var)

# Largest values of spectral_contrast_var in test (is there a 79-like value too?)
sort(test$spectral_contrast_var, decreasing = TRUE)[1:5]

# Is spectral_centroid_var simply on a large scale (Hz^2)? Compare train and test
quantile(train$spectral_centroid_var, c(0, 0.5, 0.9, 0.99, 1), na.rm = TRUE)
quantile(test$spectral_centroid_var,  c(0, 0.5, 0.9, 0.99, 1), na.rm = TRUE)