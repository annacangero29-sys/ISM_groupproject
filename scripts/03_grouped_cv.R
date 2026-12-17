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