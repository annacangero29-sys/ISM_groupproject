library(ggplot2)

# ---- 1. Load data and get an overview ----------------------

# Shared loading script (also fixes the 3 wrong values in train)
source("scripts/00_load_data.R")
train <- as.data.frame(train)

dim(train)                       # rows, columns
str(train, list.len = 20)        # first 20 columns with type

cat("Tracks:    ", length(unique(train$track_id)), "\n")
cat("Excerpts:  ", length(unique(train$excerpt_id)), "\n")
cat("Listeners: ", length(unique(train$listener_id)), "\n")

# How many annotations per excerpt?
summary(as.numeric(table(train$excerpt_id)))

# ---- 2. Split columns into groups --------------------------

id_cols      <- c("row_id", "track_id", "excerpt_id", "listener_id")
target_cols  <- c("valence", "arousal")
cat_audio    <- c("key", "scale", "chord_root", "chord_type")   # codes, not numbers!
context_cols <- c("film_year", "film_genres", "music_origin", "lyrics_present")
listener_cols <- c("age_band", "gender_group", "occupation_group",
                   "nationality_group", "formative_years_region",
                   grep("^gold_", names(train), value = TRUE))

# Numeric audio features = every numeric column that is in no other group
other <- c(id_cols, target_cols, cat_audio, context_cols, listener_cols)
num_audio <- setdiff(names(train)[sapply(train, is.numeric)], other)

cat("Numeric audio features:", length(num_audio), "\n")
print(num_audio)   # quick check that nothing is listed here that does not belong

# Categorical codes as factors
for (v in intersect(cat_audio, names(train))) train[[v]] <- factor(train[[v]])

# ---- 3. Missing values -------------------------------------

audio_all <- intersect(c(num_audio, cat_audio), names(train))
na_share  <- sort(colMeans(is.na(train[audio_all])), decreasing = TRUE)
na_table  <- data.frame(feature = names(na_share),
                        share_missing = round(as.numeric(na_share), 3))
head(na_table, 20)
write.csv(na_table, "figures/missing_values_audio_marie.csv", row.names = FALSE)

# Missing values for all variables, by group
groups <- list(Audio = audio_all, Listener = listener_cols, Context = context_cols)
na_all <- do.call(rbind, lapply(names(groups), function(g) {
  cols <- intersect(groups[[g]], names(train))
  data.frame(group = g, feature = cols,
             share_missing = round(colMeans(is.na(train[cols])), 3),
             row.names = NULL)
}))
na_all <- na_all[order(-na_all$share_missing), ]
head(na_all, 20)
aggregate(share_missing ~ group, na_all, mean)
write.csv(na_all, "figures/missing_values_all_marie.csv", row.names = FALSE)

# ---- 4. Unit of analysis: one row per annotation -----------
# Check: do the audio values differ between rows of the same excerpt?
cat("Rows:", nrow(train),
    "| distinct excerpt/audio combinations:",
    nrow(unique(train[c("excerpt_id", num_audio)])), "\n")
# Result: almost every row has its own audio values (1264 of 1294).
# The audio features describe the moment of the annotation, not the whole
# excerpt. So every analysis below uses all rows: the audio values of a
# row together with the rating of that row.

# ---- 5. Distributions --------------------------------------

# Summary statistics of all numeric audio features
summ <- t(sapply(train[num_audio], function(x) {
  c(mean = mean(x, na.rm = TRUE), sd = sd(x, na.rm = TRUE),
    min = min(x, na.rm = TRUE), median = median(x, na.rm = TRUE),
    max = max(x, na.rm = TRUE))
}))
round(summ, 3)
write.csv(round(summ, 4), "figures/summary_statistics_audio_marie.csv")

# Histograms of selected features (change the list as you like)
show <- intersect(c("rms", "zcr", "bpm", "onset_density",
                    "spectral_centroid_mean", "spectral_flatness_mean",
                    "pitch_mean", "dissonance_mean", "key_strength"),
                  num_audio)
long <- stack(train[show])
p_hist <- ggplot(long, aes(values)) +
  geom_histogram(bins = 30, fill = "#2a6f8f", colour = "white") +
  facet_wrap(~ind, scales = "free") +
  labs(title = "Distribution of selected audio features",
       x = "Feature value", y = "Number of annotations") +
  theme_minimal()
print(p_hist)
ggsave("figures/histograms_audio_marie.png", p_hist, width = 10, height = 7)

# The targets themselves (all individual annotations)
p_target <- ggplot(train, aes(valence, arousal)) +
  geom_point(alpha = 0.3, colour = "#2a6f8f") +
  geom_hline(yintercept = 0, colour = "grey50") +
  geom_vline(xintercept = 0, colour = "grey50") +
  coord_fixed(xlim = c(-1, 1), ylim = c(-1, 1)) +
  labs(title = "Ratings in the valence/arousal plane",
       x = "Valence", y = "Arousal") +
  theme_minimal()
print(p_target)
ggsave("figures/valence_arousal_marie.png", p_target, width = 6, height = 6)

# ---- 6. Redundant features ---------------------------------

cor_mat <- cor(train[num_audio], use = "pairwise.complete.obs")

# List all pairs with |r| > 0.9
idx <- which(abs(cor_mat) > 0.9 & upper.tri(cor_mat), arr.ind = TRUE)
high_cor <- data.frame(feature_1 = rownames(cor_mat)[idx[, 1]],
                       feature_2 = colnames(cor_mat)[idx[, 2]],
                       r = round(cor_mat[idx], 3))
high_cor <- high_cor[order(-abs(high_cor$r)), ]
print(high_cor)
write.csv(high_cor, "figures/highly_correlated_pairs_marie.csv", row.names = FALSE)

# Check the suspects from the dataset guide directly
# (Spearman, because e.g. an inverse is not a linear relationship)
check_pair <- function(a, b) {
  if (all(c(a, b) %in% names(train))) {
    r <- cor(train[[a]], train[[b]], use = "complete.obs", method = "spearman")
    cat(sprintf("%-28s ~ %-24s Spearman = %6.3f\n", a, b, r))
  } else cat("Column missing:", a, "or", b, "\n")
}
check_pair("harmonic_percussive_ratio", "harmonic_ratio")
check_pair("pitch_range.1", "pitch_range")
check_pair("timbre_stability", "mfcc_motion")
check_pair("repetition_contrast", "self_similarity_mean")
check_pair("danceability", "bpm")
check_pair("num_beats", "bpm")

# Heatmap of the correlations
cor_long <- as.data.frame(as.table(cor_mat))
names(cor_long) <- c("f1", "f2", "r")
p_cor <- ggplot(cor_long, aes(f1, f2, fill = r)) +
  geom_tile() +
  scale_fill_gradient2(low = "#b2182b", mid = "white", high = "#2166ac",
                       limits = c(-1, 1)) +
  labs(title = "Correlations between the audio features",
       x = NULL, y = NULL, fill = "Pearson r") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 90, hjust = 1, size = 5),
        axis.text.y = element_text(size = 5))
print(p_cor)
ggsave("figures/correlation_heatmap_marie.png", p_cor, width = 11, height = 10)

# ---- 7. Relationship with valence and arousal --------------

cor_target <- data.frame(
  feature = num_audio,
  r_valence = sapply(num_audio, function(v)
    cor(train[[v]], train$valence, use = "complete.obs", method = "spearman")),
  r_arousal = sapply(num_audio, function(v)
    cor(train[[v]], train$arousal, use = "complete.obs", method = "spearman")),
  row.names = NULL
)
cor_target[-1] <- round(cor_target[-1], 3)

# Strongest relationships
head(cor_target[order(-abs(cor_target$r_arousal)), ], 10)
head(cor_target[order(-abs(cor_target$r_valence)), ], 10)
write.csv(cor_target, "figures/correlation_with_targets_marie.csv", row.names = FALSE)

# Bar chart: the 15 features with the strongest relationship
cor_target$max_abs <- pmax(abs(cor_target$r_valence), abs(cor_target$r_arousal))
top <- head(cor_target[order(-cor_target$max_abs), ], 15)
top_long <- rbind(
  data.frame(feature = top$feature, target = "Valence", r = top$r_valence),
  data.frame(feature = top$feature, target = "Arousal", r = top$r_arousal))
top_long$feature <- factor(top_long$feature, levels = rev(top$feature))
p_top <- ggplot(top_long, aes(r, feature, fill = target)) +
  geom_col(position = "dodge") +
  scale_fill_manual(values = c(Valence = "#2a6f8f", Arousal = "#a0522d")) +
  labs(title = "Audio features with the strongest correlation to the targets",
       x = "Spearman correlation (individual ratings)",
       y = "Audio feature", fill = "Target") +
  theme_minimal()
print(p_top)
ggsave("figures/top_features_marie.png", p_top, width = 8, height = 6)

# ---- 8. Categorical audio features -------------------------

for (v in intersect(cat_audio, names(train))) {
  cat("\n", v, ":\n")
  print(table(train[[v]], useNA = "ifany"))
}

# Major versus minor (scale: 0 = minor, 1 = major)
if ("scale" %in% names(train)) {
  sc <- rbind(
    data.frame(scale = train$scale, target = "Valence", value = train$valence),
    data.frame(scale = train$scale, target = "Arousal", value = train$arousal))
  sc <- sc[!is.na(sc$scale), ]
  levels(sc$scale) <- c("0" = "Minor", "1" = "Major")[levels(sc$scale)]
  p_scale <- ggplot(sc, aes(scale, value)) +
    geom_boxplot(fill = "#cfe3ee") +
    facet_wrap(~target) +
    labs(title = "Minor versus major",
         x = "Musical mode", y = "Rating") +
    theme_minimal()
  print(p_scale)
  ggsave("figures/minor_major_marie.png", p_scale, width = 7, height = 4)
}

# ---- 9. onset_density at its upper limit -------------------

max(train$onset_density, na.rm = TRUE)            # highest value
sum(train$onset_density >= 85, na.rm = TRUE)      # number of rows at 85 or more
mean(train$onset_density >= 85, na.rm = TRUE)     # share of rows at 85 or more


max(train$onset_density)
sum(train$onset_density >= 85)
sum(train$onset_density == max(train$onset_density))
nrow(train)
