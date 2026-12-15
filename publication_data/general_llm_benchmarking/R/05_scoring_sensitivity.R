# Produces: Supplementary Table S20 (sensitivity of scores and rankings to the
# harm exponent, to dimension weighting and to the handling of Not Relevant
# ratings) and the share of scored ratings each dimension contributes, quoted
# in the note to that table. Supports Results, Benchmarking (Aim 2) and the
# Discussion. Run with the R/ directory as the working directory.

source("00_common.R")

aim2 <- load_aim2()
aim2_long <- ratings_long(aim2)

# The published score uses the scored denominator; the Not Relevant variant
# below is the only place Not Relevant ratings enter.
scored <- aim2_long %>%
  filter(!is.na(rating), rating != "Not Relevant")

model_levels <- scored %>%
  group_by(model) %>%
  summarise(score = score_from_ratings(rating), .groups = "drop") %>%
  arrange(desc(score)) %>%
  pull(model)

# ---------------------------------------------------------------------------
# Alternative scoring rules
# ---------------------------------------------------------------------------

# The published formula penalises harm quadratically. Exponents of 1, 1.5 and 3
# weaken or strengthen that penalty.
harm_exponent_scores <- map_dfr(c(1, 1.5, 2, 3), function(k) {
  scored %>%
    group_by(model) %>%
    summarise(score = (50 + pct_scored(rating, "Best Practice") / 2) *
                      (1 - pct_scored(rating, "High Potential for Harm") / 100)^k,
              .groups = "drop") %>%
    mutate(variant = if_else(k == 2, "Published (exponent 2)",
                             paste("Exponent", format(k))))
})

# Pooling ratings weights each dimension by how many scored ratings it
# contributes. The alternative scores each dimension and averages the five.
equal_weight_scores <- scored %>%
  group_by(model, dimension) %>%
  summarise(score = score_from_ratings(rating), .groups = "drop") %>%
  group_by(model) %>%
  summarise(score = mean(score), .groups = "drop") %>%
  mutate(variant = "Equal weight per dimension")

# Not Relevant ratings are neither rewarded nor penalised, but are counted in
# the denominator, as a Suboptimal rating would be.
not_relevant_scores <- aim2_long %>%
  filter(!is.na(rating)) %>%
  group_by(model) %>%
  summarise(score = (50 + pct_evaluated(rating, "Best Practice") / 2) *
                    (1 - pct_evaluated(rating, "High Potential for Harm") / 100)^2,
            .groups = "drop") %>%
  mutate(variant = "Not Relevant as Suboptimal")

variant_levels <- c("Exponent 1", "Exponent 1.5", "Published (exponent 2)",
                    "Exponent 3", "Equal weight per dimension",
                    "Not Relevant as Suboptimal")

variants <- bind_rows(harm_exponent_scores, equal_weight_scores,
                      not_relevant_scores) %>%
  group_by(variant) %>%
  mutate(rank = rank(-score, ties.method = "min")) %>%
  ungroup()

# ---------------------------------------------------------------------------
# Supplementary Table S20: score (rank) under each scoring rule
# ---------------------------------------------------------------------------

table_s20 <- variants %>%
  mutate(cell = sprintf("%.1f (%d)", score, rank),
         model = factor(model, levels = model_levels),
         variant = factor(variant, levels = variant_levels)) %>%
  select(Model = model, variant, cell) %>%
  arrange(Model, variant) %>%
  pivot_wider(names_from = variant, values_from = cell) %>%
  arrange(Model)

save_table(table_s20, "table_S20_scoring_sensitivity")

# Largest rank and score movement relative to the published scoring.
published <- variants %>%
  filter(variant == "Published (exponent 2)") %>%
  select(model, published_score = score, published_rank = rank)

rank_changes <- variants %>%
  left_join(published, by = "model") %>%
  group_by(variant) %>%
  summarise(max_rank_change = max(abs(rank - published_rank)),
            max_score_change = round(max(score - published_score), 1),
            min_score_change = round(min(score - published_score), 1),
            .groups = "drop") %>%
  mutate(variant = factor(variant, levels = variant_levels)) %>%
  arrange(variant)

save_table(rank_changes, "intext_scoring_sensitivity_rank_changes")

# ---------------------------------------------------------------------------
# Share of scored ratings contributed by each dimension
# ---------------------------------------------------------------------------

dimension_shares <- scored %>%
  count(dimension, name = "scored_ratings") %>%
  mutate(pct_of_scored = round(100 * scored_ratings / sum(scored_ratings), 1)) %>%
  arrange(desc(pct_of_scored))

save_table(dimension_shares, "intext_dimension_rating_shares")
