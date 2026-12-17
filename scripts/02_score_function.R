# Official challenge score
# For each annotation: Euclidean distance between observed and predicted (valence, arousal).
# Then average the distances within each track, then average the track means
# (every track has equal weight). Lower is better.

score_fn <- function(valence, arousal, valence_hat, arousal_hat, track_id) {
  d <- sqrt((valence - valence_hat)^2 + (arousal - arousal_hat)^2)  # distance per row
  track_means <- tapply(d, track_id, mean)                           # mean per track
  mean(track_means)                                                  # mean across tracks
}

# Check with the example from the course site:
# track A has distances 0.20 and 0.40, track B has 0.50. Expected score: 0.40
check <- score_fn(
  valence     = c(0.20, 0.40, 0.50),
  arousal     = c(0, 0, 0),
  valence_hat = c(0, 0, 0),
  arousal_hat = c(0, 0, 0),
  track_id    = c("A", "A", "B")
)
check  # should print 0.4