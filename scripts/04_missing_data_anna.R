# 2.2 Missing data: overview of missing values per variable, train vs test

source("scripts/00_load_data.R")

common <- intersect(names(train), names(test))   # only columns present in both sets

miss <- bind_rows(train = train[common], test = test[common], .id = "set") %>%
  group_by(set) %>%
  summarise(across(everything(), ~ round(mean(is.na(.)) * 100, 1))) %>%   # % missing
  pivot_longer(-set, names_to = "variable", values_to = "pct_missing") %>%
  pivot_wider(names_from = set, values_from = pct_missing) %>%
  filter(train > 0 | test > 0) %>%     # keep only variables with some missing values
  arrange(desc(test))

print(miss, n = Inf)

# Are the three pitch features missing on the same rows?
sum(is.na(train$pitch_mean))
sum(is.na(train$pitch_mean) & is.na(train$pitch_std) & is.na(train$pitch_range))

# Is missing pitch related to the targets? (if yes, a "missing" flag could be useful)
train %>%
  group_by(pitch_missing = is.na(pitch_mean)) %>%
  summarise(n = n(), valence = mean(valence), arousal = mean(arousal))

# What is pitch_range.1? Compare it with pitch_range
summary(train[, c("pitch_range", "pitch_range.1")])
cor(train$pitch_range, train$pitch_range.1, use = "complete.obs")