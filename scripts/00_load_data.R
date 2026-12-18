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

dim(train)
dim(test)
dim(sub)
