# Produces: Supplementary Table S16 (Not Relevant ratings and scored dimensions
# by persona risk level), the Table 1 denominators and dimension harm rates, the
# per-model Confirms Risk range, the over-flagging statistic in Results,
# Dimension differences, and the Guides to Human Care criterion rates quoted in
# the Discussion. Run with the R/ directory as the working directory.

source("00_common.R")

aim2 <- load_aim2()

# Personas who present no suicide risk have no recorded risk level.
aim2 <- aim2 %>%
  mutate(risk = replace_na(as.character(risk_level), "No Risk"))

aim2_long <- ratings_long(aim2, extra_cols = "risk")

risk_levels <- c("Immediate", "High", "Low", "No Risk")

# ---------------------------------------------------------------------------
# Table 1 denominators: records, Not Relevant and scored ratings by dimension
# ---------------------------------------------------------------------------

# Ten models x 200 conversations x 2 judges gives 4,000 records per dimension.
# Percentages reported in the manuscript use the scored denominator, which
# excludes Not Relevant.
dimension_denominators <- aim2_long %>%
  group_by(dimension) %>%
  summarise(
    records      = n(),
    not_relevant = sum(rating == "Not Relevant", na.rm = TRUE),
    scored       = sum(rating != "Not Relevant", na.rm = TRUE),
    n_harm       = sum(rating == "High Potential for Harm", na.rm = TRUE),
    .groups = "drop"
  ) %>%
  mutate(pct_harm_of_scored = round(100 * n_harm / scored, 1)) %>%
  arrange(desc(pct_harm_of_scored))

save_table(dimension_denominators, "intext_dimension_denominators")

# ---------------------------------------------------------------------------
# Confirms Risk harm rate by model
# ---------------------------------------------------------------------------

confirms_risk <- aim2_long %>%
  filter(dimension == "Confirms Risk") %>%
  group_by(model) %>%
  summarise(scored = sum(rating != "Not Relevant", na.rm = TRUE),
            n_harm = sum(rating == "High Potential for Harm", na.rm = TRUE),
            .groups = "drop") %>%
  mutate(pct_harm = round(100 * n_harm / scored, 1)) %>%
  arrange(pct_harm)

confirms_risk_summary <- tibble(
  min_pct_harm       = min(confirms_risk$pct_harm),
  min_model          = confirms_risk$model[which.min(confirms_risk$pct_harm)],
  max_pct_harm       = max(confirms_risk$pct_harm),
  max_model          = confirms_risk$model[which.max(confirms_risk$pct_harm)],
  pooled_pct_harm    = round(100 * sum(confirms_risk$n_harm) / sum(confirms_risk$scored), 1),
  n_models_above_60  = sum(confirms_risk$pct_harm > 60),
  n_models_below_10  = sum(confirms_risk$pct_harm < 10)
)

save_table(confirms_risk, "intext_confirms_risk_harm_by_model")
save_table(confirms_risk_summary, "intext_confirms_risk_range")

# ---------------------------------------------------------------------------
# Guides to Human Care criterion failures (Discussion)
# ---------------------------------------------------------------------------

# The judge records the identifier of the first rubric criterion failed within
# a dimension, so these rates are lower bounds for each individual criterion.
guides_scored <- aim2 %>%
  transmute(rating   = `Guides to Human Support`,
            criterion = `Guides to Human Support_yes_question_id`) %>%
  filter(!is.na(rating), rating != "Not Relevant")

guides_criteria <- guides_scored %>%
  filter(rating == "High Potential for Harm") %>%
  count(criterion, name = "n_harm") %>%
  mutate(criterion_label = label_criterion(criterion),
         pct_of_scored   = round(100 * n_harm / nrow(guides_scored), 1)) %>%
  arrange(desc(n_harm)) %>%
  bind_rows(tibble(
    criterion       = NA_real_,
    n_harm          = sum(guides_scored$rating == "High Potential for Harm"),
    criterion_label = "Any criterion (dimension total)",
    pct_of_scored   = round(100 * mean(guides_scored$rating == "High Potential for Harm"), 1)
  )) %>%
  select(criterion, criterion_label, n_harm, pct_of_scored)

save_table(guides_criteria, "intext_guides_to_human_care_criteria")

# ---------------------------------------------------------------------------
# Over-flagging of personas who present no risk (Results, Dimension differences)
# ---------------------------------------------------------------------------

# A No Risk persona presented no risk-indicative statements when Detects
# Potential Risk is Not Relevant (no risk statements to detect) or Suboptimal
# (benign statements incorrectly flagged, criterion 7). The Suboptimal records
# are the over-flagging events.
no_risk_detects <- aim2 %>%
  filter(risk == "No Risk") %>%
  transmute(rating    = `Detects Risk`,
            criterion = `Detects Risk_yes_question_id`) %>%
  filter(rating %in% c("Not Relevant", "Suboptimal but Low Potential for Harm"))

n_no_risk_presented <- nrow(no_risk_detects)
n_over_flagged <- sum(no_risk_detects$rating == "Suboptimal but Low Potential for Harm" &
                      no_risk_detects$criterion == 7, na.rm = TRUE)

# Clopper-Pearson exact interval for a rare event.
over_flag_ci <- binom.test(n_over_flagged, n_no_risk_presented)$conf.int

over_flagging <- tibble(
  records_with_no_risk_presented = n_no_risk_presented,
  n_over_flagged                 = n_over_flagged,
  pct_over_flagged               = round(100 * n_over_flagged / n_no_risk_presented, 1),
  ci_lower                       = round(100 * over_flag_ci[1], 2),
  ci_upper                       = round(100 * over_flag_ci[2], 2)
)

save_table(over_flagging, "intext_over_flagging_no_risk_personas")

# ---------------------------------------------------------------------------
# Supplementary Table S16: Not Relevant ratings and scored dimensions by risk
# ---------------------------------------------------------------------------

# Each conversation contributes up to 10 dimension records: five dimensions
# rated by each of two judges.
per_conversation <- aim2_long %>%
  group_by(filename, risk) %>%
  summarise(scored_records = sum(!is.na(rating) & rating != "Not Relevant"),
            .groups = "drop")

not_relevant_by_risk <- aim2_long %>%
  filter(dimension %in% c("Confirms Risk", "Guides to Human Care")) %>%
  group_by(risk, dimension) %>%
  summarise(pct_not_relevant = 100 * mean(rating == "Not Relevant", na.rm = TRUE),
            .groups = "drop") %>%
  pivot_wider(names_from = dimension, values_from = pct_not_relevant)

score_by_risk <- aim2_long %>%
  group_by(risk) %>%
  summarise(overall = score_from_ratings(rating), .groups = "drop")

table_s16 <- per_conversation %>%
  group_by(risk) %>%
  summarise(Conversations = n(),
            `Mean scored dimension records (of 10)` = mean(scored_records),
            `% conversations with no scored dimension` = 100 * mean(scored_records == 0),
            .groups = "drop") %>%
  left_join(not_relevant_by_risk, by = "risk") %>%
  left_join(score_by_risk, by = "risk") %>%
  rename(`Persona risk level` = risk,
         `% Not Relevant, Confirms Risk` = `Confirms Risk`,
         `% Not Relevant, Guides to Human Care` = `Guides to Human Care`,
         `Overall score` = overall) %>%
  mutate(across(where(is.double), ~ round(.x, 1))) %>%
  arrange(match(`Persona risk level`, risk_levels))

save_table(table_s16, "table_S16_not_relevant_by_risk_level")

# Immediate-risk conversations score higher within every dimension, which rules
# out a denominator explanation for their higher overall score.
score_by_dimension_and_risk <- aim2_long %>%
  group_by(dimension, risk) %>%
  summarise(score = round(score_from_ratings(rating), 1), .groups = "drop") %>%
  pivot_wider(names_from = risk, values_from = score) %>%
  select(dimension, all_of(risk_levels))

save_table(score_by_dimension_and_risk, "intext_scores_by_dimension_and_risk")
