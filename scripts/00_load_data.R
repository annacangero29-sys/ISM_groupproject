library(tidyverse)
set.seed(123)

train <- read_csv("data/train.csv")
test  <- read_csv("data/test.csv")
sub   <- read_csv("data/submission_template.csv")

# Data errors found in 2.2 (see scripts/05_outliers_anna.R):
# placeholder values (1e9) and one impossible value (79.4, all others <= 1.03).
# They are set to NA and then imputed like the other missing values.
fix_data_errors <- function(df) {
  df %>% mutate(
    repetition_contrast   = if_else(repetition_contrast >= 1e6, NA_real_, repetition_contrast),
    timbre_stability      = if_else(timbre_stability    >= 1e6, NA_real_, timbre_stability),
    spectral_contrast_var = if_else(spectral_contrast_var > 10, NA_real_, spectral_contrast_var)
  )
}
train <- fix_data_errors(train)
test  <- fix_data_errors(test)   # no such values in test, applied for safety

# One training row has no audio signal (rms = 0, 36 audio features exactly 0,
# plus the two 1e9 values): its audio extraction failed, so it is removed.
# The track keeps its other 7 rows.
train <- train %>% filter(is.na(rms) | rms > 0)

dim(train)
dim(test)
dim(sub)
sum(test$rms == 0, na.rm = TRUE)   # test rows without audio signal (should be 0)