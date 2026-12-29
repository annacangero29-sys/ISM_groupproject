# ------------------------------------------------------------
# Preprocessing pipeline (outline 2.3 and 2.4) - Marie
#
# No extra packages needed. Loading this file with source() only
# defines the functions, it does not run anything.
#
#   fit_preprocess(train, ...)    learns everything from the TRAINING rows
#                                 (medians, most frequent categories,
#                                 means, standard deviations, ...)
#   apply_preprocess(data, prep)  applies exactly these learned values to
#                                 any rows (training, validation or test)
#
# Inside the cross-validation: fit on the training fold only, then apply
# to the validation fold (no leakage).
# ------------------------------------------------------------


# ---- Settings ----------------------------------------------

# Columns that are never predictors
ID_COLS     <- c("row_id", "track_id", "excerpt_id", "listener_id")
TARGET_COLS <- c("valence", "arousal")

# Similar features (correlation above 0.9 in train, 1293 rows, after the
# data fixes). One feature per group stays, these 13 are removed when
# drop_similar = TRUE. The feature that stays is chosen WITHOUT the targets:
# the one that is correlated above 0.9 with all others in its group, or the
# first one in the data when that does not decide.
SIMILAR_FEATURES <- c(
  "percussive_ratio", "harmonic_percussive_ratio",   # keep harmonic_ratio
  "num_beats", "danceability",                       # keep bpm
  "mfcc_accel", "timbre_stability",
  "repetition_contrast",                             # keep mfcc_motion
  "pitch_range",                                     # keep pitch_std
  "vibrato_extent",                                  # keep pitch_range.1
  "spectral_rolloff_mean",                           # keep zcr
  "spectral_contrast_var",                           # keep mfcc_var_1
  "mfcc_mean_1", "spectral_complexity_mean"          # keep spectral_contrast_mean
)

# Technical ceiling of onset_density (37.8% of the training rows)
ONSET_CEILING <- 86.5

# Codes that are categories, not numbers
CODE_COLS <- c("key", "scale", "chord_root", "chord_type")

# Pitch features that are missing together
PITCH_COLS <- c("pitch_mean", "pitch_std", "pitch_range")


# ---- Small helper functions --------------------------------

# Most frequent value of a column
most_frequent <- function(x) {
  tab <- table(x)
  names(tab)[which.max(tab)]
}

# Skewness: 0 = balanced, above 1 = long tail to the right
skewness <- function(x) {
  x <- x[!is.na(x)]
  if (length(x) < 3 || sd(x) == 0) return(0)
  mean((x - mean(x))^3) / sd(x)^3
}

# "25-34" -> 25, "65 or older" -> 65 (age band as an ordered number)
age_to_number <- function(x) {
  x <- as.character(x)
  out <- suppressWarnings(as.numeric(sub("^\\D*(\\d+).*$", "\\1", x)))
  out[is.na(x)] <- NA
  out
}

# "Comedy Crime Drama" -> c("Comedy", "Crime", "Drama")
# The genres are separated by spaces (or commas). "Sci-Fi" stays one word.
split_genres <- function(x) {
  lapply(strsplit(ifelse(is.na(x), "", as.character(x)), "[,[:space:]]+"),
         function(g) g[g != ""])
}

# Turn a text into a safe column name
clean_name <- function(x) gsub("[^A-Za-z0-9]+", "_", x)


# ---- Step A: changes that need nothing learned -------------
# These steps are fixed rules, so they are the same for every data set.

basic_steps <- function(data, drop_similar, onset_flag) {
  data <- as.data.frame(data)   # also works when the data is a tibble
  d <- data[, !(names(data) %in% c(ID_COLS, TARGET_COLS)), drop = FALSE]
  
  # Flag: pitch features missing (no clear pitch detected)
  pc <- intersect(PITCH_COLS, names(d))
  if (length(pc) > 0) {
    d$pitch_missing <- as.numeric(rowSums(is.na(d[pc])) > 0)
  }
  
  # Flag: onset_density exactly at its technical ceiling (86.5).
  # The measure is cut off there (censored); values below are real values.
  if (onset_flag && "onset_density" %in% names(d)) {
    d$onset_at_max <- as.numeric(!is.na(d$onset_density) &
                                   d$onset_density >= ONSET_CEILING)
  }
  
  # Age band as an ordered number
  if ("age_band" %in% names(d)) d$age_band <- age_to_number(d$age_band)
  
  # Codes as text, so they are treated as categories later
  for (v in intersect(CODE_COLS, names(d))) d[[v]] <- as.character(d[[v]])
  
  # Remove similar features (switch)
  if (drop_similar) d <- d[, !(names(d) %in% SIMILAR_FEATURES), drop = FALSE]
  
  d
}


# ---- fit_preprocess: learn from the training rows ----------
#
# Switches:
#   drop_similar  TRUE  = remove the 13 similar features
#   log_skewed    TRUE  = log-transform strongly skewed features
#   onset_flag    TRUE  = add the 0/1 flag "onset_density at ceiling (86.5)"
#   mfcc_pca      TRUE  = replace the 26 MFCC columns by principal components
#   scale         TRUE  = standardise all columns (mean 0, sd 1)

fit_preprocess <- function(train, drop_similar = TRUE, log_skewed = TRUE,
                           onset_flag = TRUE, mfcc_pca = FALSE, scale = TRUE,
                           min_genre_rows = 20, pca_variance = 0.90) {
  
  d <- basic_steps(train, drop_similar, onset_flag)
  
  prep <- list(drop_similar = drop_similar, onset_flag = onset_flag,
               mfcc_pca = mfcc_pca, scale = scale)
  
  # Which columns are numbers, which are categories?
  genre_col <- intersect("film_genres", names(d))
  is_num    <- sapply(d, is.numeric)
  prep$num_cols <- names(d)[is_num]
  prep$cat_cols <- setdiff(names(d)[!is_num], genre_col)
  
  # Genres that appear in enough training rows
  prep$genres <- character(0)
  if (length(genre_col) == 1) {
    counts <- table(unlist(split_genres(d$film_genres)))
    prep$genres <- names(counts)[counts >= min_genre_rows]
  }
  
  # Log transform: only skewed features that are never negative.
  # The 0/1 flags and questionnaire items are left alone.
  prep$log_cols <- character(0)
  if (log_skewed) {
    candidates <- setdiff(prep$num_cols,
                          c("pitch_missing", "onset_at_max", "lyrics_present",
                            "film_year", "age_band", "onset_density",
                            grep("^gold_", prep$num_cols, value = TRUE)))
    for (v in candidates) {
      x <- d[[v]]
      if (min(x, na.rm = TRUE) >= 0 && skewness(x) > 1) {
        prep$log_cols <- c(prep$log_cols, v)
      }
    }
  }
  # log(x + eps): eps is half of the smallest positive training value.
  # (log1p does not help for very small values, because log(1 + x) is about x.)
  prep$log_eps <- sapply(prep$log_cols, function(v) {
    x <- d[[v]]
    min(x[!is.na(x) & x > 0]) / 2
  })
  for (v in prep$log_cols) d[[v]] <- log(d[[v]] + prep$log_eps[[v]])
  
  # Missing values: median for numbers, most frequent value for categories
  prep$medians <- sapply(d[prep$num_cols], median, na.rm = TRUE)
  prep$modes   <- sapply(d[prep$cat_cols], most_frequent)
  for (v in prep$num_cols) d[[v]][is.na(d[[v]])] <- prep$medians[[v]]
  for (v in prep$cat_cols) d[[v]][is.na(d[[v]])] <- prep$modes[[v]]
  
  # Categories: remember the levels seen in training.
  # The most frequent level is the reference and gets no own column.
  prep$levels <- lapply(prep$cat_cols, function(v) {
    setdiff(sort(unique(d[[v]])), prep$modes[[v]])
  })
  names(prep$levels) <- prep$cat_cols
  
  # PCA on the MFCC columns (optional)
  prep$mfcc_cols <- grep("^mfcc_(mean|var)_", prep$num_cols, value = TRUE)
  if (mfcc_pca && length(prep$mfcc_cols) > 1) {
    pca <- prcomp(d[prep$mfcc_cols], center = TRUE, scale. = TRUE)
    explained <- cumsum(pca$sdev^2) / sum(pca$sdev^2)
    prep$pca   <- pca
    prep$pca_k <- which(explained >= pca_variance)[1]
  }
  
  # Build the final table once, to learn means and standard deviations
  X <- build_matrix(d, prep)
  prep$means <- colMeans(X)
  prep$sds   <- apply(X, 2, sd)
  prep$keep  <- names(prep$sds)[prep$sds > 0]   # drop constant columns
  
  prep
}


# ---- build_matrix: put all columns together as numbers -----
# (used by fit_preprocess and apply_preprocess, not called directly)

build_matrix <- function(d, prep) {
  num_cols <- prep$num_cols
  X <- d[num_cols]
  
  # MFCC columns -> principal components
  if (prep$mfcc_pca && !is.null(prep$pca)) {
    pcs <- predict(prep$pca, d[prep$mfcc_cols])[, seq_len(prep$pca_k), drop = FALSE]
    colnames(pcs) <- paste0("mfcc_pc", seq_len(prep$pca_k))
    X <- cbind(X[setdiff(num_cols, prep$mfcc_cols)], pcs)
  }
  
  # Categories -> 0/1 columns (one per level, except the reference level)
  for (v in prep$cat_cols) {
    for (lev in prep$levels[[v]]) {
      X[[paste0(v, "_", clean_name(lev))]] <- as.numeric(d[[v]] == lev)
    }
  }
  
  # Genres -> 0/1 columns (a film can have several genres)
  if (length(prep$genres) > 0) {
    row_genres <- split_genres(d$film_genres)
    for (g in prep$genres) {
      X[[paste0("genre_", clean_name(g))]] <-
        as.numeric(sapply(row_genres, function(r) g %in% r))
    }
  }
  
  X
}


# ---- apply_preprocess: use the learned values on any rows --

apply_preprocess <- function(data, prep) {
  d <- basic_steps(data, prep$drop_similar, prep$onset_flag)
  
  # A column that is missing completely is created as empty,
  # so it gets filled with the training value below
  for (v in setdiff(c(prep$num_cols, prep$cat_cols), names(d))) d[[v]] <- NA
  if (length(prep$genres) > 0 && !("film_genres" %in% names(d))) d$film_genres <- NA
  
  for (v in prep$log_cols) d[[v]] <- log(pmax(d[[v]], 0) + prep$log_eps[[v]])
  
  for (v in prep$num_cols) {
    d[[v]] <- as.numeric(d[[v]])
    d[[v]][is.na(d[[v]])] <- prep$medians[[v]]
  }
  for (v in prep$cat_cols) {
    d[[v]] <- as.character(d[[v]])
    d[[v]][is.na(d[[v]])] <- prep$modes[[v]]
    # A category that never appeared in training counts as the reference
  }
  
  X <- build_matrix(d, prep)
  X <- X[, prep$keep, drop = FALSE]
  
  if (prep$scale) {
    for (v in prep$keep) X[[v]] <- (X[[v]] - prep$means[[v]]) / prep$sds[[v]]
  }
  
  X
}


# ============================================================
# Example: how to use the pipeline
# ============================================================
# Run the lines below one by one. They are inside if (FALSE) so that
# nothing happens when this file is loaded with source().

if (FALSE) {
  
  source("scripts/00_load_data.R")           # gives train and test
  source("scripts/04_preprocessing_marie.R") # gives the two functions
  
  # 1. Learn from the training data, then apply to both
  prep    <- fit_preprocess(train)
  X_train <- apply_preprocess(train, prep)
  X_test  <- apply_preprocess(test,  prep)
  
  # 2. Checks
  dim(X_train); dim(X_test)                 # same number of columns?
  identical(names(X_train), names(X_test))  # must be TRUE
  sum(is.na(X_train)); sum(is.na(X_test))   # both must be 0
  prep$log_cols                             # which features were log-transformed
  
  # 3. The switches: "all features" versus "reduced"
  prep_all <- fit_preprocess(train, drop_similar = FALSE)
  ncol(apply_preprocess(train, prep_all))   # more columns
  prep_pca <- fit_preprocess(train, mfcc_pca = TRUE)
  ncol(apply_preprocess(train, prep_pca))   # fewer columns
  
  # 4. As a model function for cv_score() (example: random forest)
  # library(ranger); library(tibble)
  # rf_model <- function(train_df, new_df) {
  #   prep  <- fit_preprocess(train_df, log_skewed = FALSE, scale = FALSE)
  #   X_tr  <- apply_preprocess(train_df, prep)
  #   X_new <- apply_preprocess(new_df, prep)
  #   fit_v <- ranger(x = X_tr, y = train_df$valence, num.trees = 500, seed = 123)
  #   fit_a <- ranger(x = X_tr, y = train_df$arousal, num.trees = 500, seed = 123)
  #   tibble(valence_hat = predict(fit_v, data = X_new)$predictions,
  #          arousal_hat = predict(fit_a, data = X_new)$predictions)
  # }
  # cv_score(rf_model, train, folds_track)
}