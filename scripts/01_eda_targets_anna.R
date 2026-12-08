source("scripts/00_load_data.R")

summary(train[, c("valence", "arousal")])
sd(train$valence)
sd(train$arousal)
cor(train$valence, train$arousal)

train %>%
  select(valence, arousal) %>%
  pivot_longer(everything(), names_to = "target", values_to = "value") %>%
  ggplot(aes(value)) +
  geom_histogram(bins = 30, fill = "#2A6F8A", color = "white") +
  facet_wrap(~target) +
  labs(title = "Distribution of valence and arousal",
       x = "Rating (-1 to +1)", y = "Number of annotations") +
  theme_minimal()

ggsave("figures/01_target_histograms.png", width = 8, height = 4, dpi = 150)

circle <- tibble(t = seq(0, 2 * pi, length.out = 200), x = cos(t), y = sin(t))

ggplot(train, aes(valence, arousal)) +
  geom_path(data = circle, aes(x, y), color = "grey60", inherit.aes = FALSE) +
  geom_hline(yintercept = 0, color = "grey80") +
  geom_vline(xintercept = 0, color = "grey80") +
  geom_point(alpha = 0.35, color = "#2A6F8A") +
  coord_fixed(xlim = c(-1, 1), ylim = c(-1, 1)) +
  labs(title = "Annotations in the affect circumplex",
       x = "Valence (unpleasant to pleasant)",
       y = "Arousal (calm to activated)") +
  theme_minimal()

ggsave("figures/02_circumplex_scatter.png", width = 6, height = 6, dpi = 150)

tracks    <- train %>% count(track_id, name = "n_ratings")
listeners <- train %>% count(listener_id, name = "n_ratings")

summary(tracks$n_ratings)
summary(listeners$n_ratings)
sum(tracks$n_ratings == 1)

ggplot(tracks, aes(n_ratings)) +
  geom_histogram(binwidth = 1, fill = "#2A6F8A", color = "white") +
  labs(title = "Ratings per track",
       x = "Number of ratings", y = "Number of tracks") +
  theme_minimal()

ggsave("figures/03_ratings_per_track.png", width = 6, height = 4, dpi = 150)

library(lme4)

decompose <- function(var) {
  f <- as.formula(paste(var, "~ 1 + (1 | track_id) + (1 | listener_id)"))
  m <- lmer(f, data = train)
  vc <- as.data.frame(VarCorr(m))
  vc$share <- round(vc$vcov / sum(vc$vcov), 3)
  vc[, c("grp", "vcov", "share")]
}

decompose("valence")
decompose("arousal")

both <- bind_rows(train = train, test = test, .id = "set")

cat_vars <- c("age_band", "gender_group", "occupation_group",
              "nationality_group", "formative_years_region",
              "music_origin", "lyrics_present")

props <- both %>%
  select(set, all_of(cat_vars)) %>%
  mutate(across(-set, as.character)) %>%
  pivot_longer(-set, names_to = "variable", values_to = "level") %>%
  count(set, variable, level) %>%
  group_by(set, variable) %>%
  mutate(prop = n / sum(n)) %>%
  ungroup()

ggplot(props, aes(level, prop, fill = set)) +
  geom_col(position = "dodge") +
  facet_wrap(~variable, scales = "free_x") +
  scale_fill_manual(values = c(train = "#2A6F8A", test = "#A0522D")) +
  labs(x = NULL, y = "Proportion", fill = NULL) +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

ggsave("figures/04_train_vs_test_categorical.png", width = 10, height = 7, dpi = 150)

both %>%
  group_by(set) %>%
  summarise(across(c(film_year, starts_with("gold_")), ~ mean(.x, na.rm = TRUE))) %>%
  pivot_longer(-set) %>%
  pivot_wider(names_from = set, values_from = value) %>%
  mutate(diff = test - train) %>%
  print(n = Inf)

ggplot(train, aes(age_band, valence)) + geom_boxplot(fill = "#EAF3F7") + theme_minimal()
ggplot(train, aes(age_band, arousal)) + geom_boxplot(fill = "#EAF3F7") + theme_minimal()