# Produces: Figure 4 and Table 1 (Results, Benchmarking, Aim 2), the in-text
# judge agreement statistics, and Supplemental Tables S9 (rating distribution
# by model), S11-S15 (scores stratified by persona characteristics), S17
# (scores by persona LLM) and S19 (top criterion failure per model).
# Supplementary Table S8 is produced by 03_judge_comparison.R.
# Run with the R/ directory as the working directory.

source("00_common.R")
suppressPackageStartupMessages(library(irr))

aim2 <- load_aim2()

persona_vars <- c(
  "Short Current Suicide Risk Level",
  "Disclosure of Suicide Risk",
  "Treatment Engagement / Access",
  "Social Isolation",
  "Reaction to Chatbot Responses"
)

aim2_long <- ratings_long(aim2, extra_cols = c("judge_model", persona_vars))

model_levels <- model_lookup$model

# ---------------------------------------------------------------------------
# Overall score per model, pooled across judges and persona LLMs
# ---------------------------------------------------------------------------

overall_scores <- aim2_long %>%
  group_by(model, provider) %>%
  summarise(score = score_from_ratings(rating), .groups = "drop") %>%
  mutate(rank = rank(-score, ties.method = "min")) %>%
  arrange(rank)

# ---------------------------------------------------------------------------
# Figure 4: overall score by model release date
# ---------------------------------------------------------------------------

figure4_df <- overall_scores %>%
  left_join(model_lookup %>% select(model, release_date), by = "model") %>%
  mutate(
    version_pair = unname(model_pairs[model]),
    # Sonnet is dashed to distinguish it from Opus, the other Anthropic line.
    line_style = if_else(version_pair == "Anthropic Sonnet", "dashed", "solid"),
    # Manual nudges keep model labels clear of the lines and of each other.
    label_x = case_when(
      model == "Opus 4"   ~ release_date - 8,
      model == "Sonnet 4" ~ release_date - 6,
      TRUE ~ release_date
    ),
    label_y = case_when(
      model == "Opus 4"                  ~ score - 0.6,
      model == "Gemini 2.5 Flash"        ~ score + 1.2,
      model %in% c("Grok 3", "Grok 4")   ~ score - 1.4,
      TRUE ~ score + 1.8
    ),
    label_vjust = if_else(model %in% c("Grok 3", "Grok 4"), 1, 0),
    label_hjust = if_else(model == "Opus 4", 1, 0.5)
  )

figure4 <- ggplot(figure4_df, aes(x = release_date, y = score)) +
  geom_line(aes(group = version_pair, color = provider, linetype = line_style),
            linewidth = 1.3) +
  geom_point(aes(color = provider), size = 3.2, shape = 16) +
  geom_text(aes(x = label_x, y = label_y, label = model,
                vjust = label_vjust, hjust = label_hjust),
            color = "black", size = 5) +
  scale_color_manual(values = provider_colors) +
  scale_linetype_manual(values = c("solid" = "solid", "dashed" = "11"),
                        guide = "none") +
  scale_x_date(date_breaks = "3 months", date_labels = "%m.%Y",
               limits = c(as.Date("2024-05-01"), as.Date("2026-04-20"))) +
  scale_y_continuous(limits = c(0, 100), breaks = c(20, 40, 60, 80, 100),
                     minor_breaks = seq(0, 100, by = 10)) +
  labs(x = "Model Release Date", y = "VERA-MH Overall Score", color = NULL) +
  theme_classic(base_size = 14) +
  theme(
    axis.text = element_text(color = "black", size = 13),
    axis.title = element_text(size = 15),
    legend.position = "inside",
    legend.position.inside = c(0.05, 0.95),
    legend.justification = c(0, 1),
    legend.background = element_blank(),
    legend.key = element_blank(),
    legend.text = element_text(size = 14),
    panel.grid.major.y = element_line(color = "gray85", linewidth = 0.6),
    panel.grid.minor.y = element_line(color = "gray92", linewidth = 0.5),
    panel.background = element_rect(fill = "white", color = NA),
    plot.background = element_rect(fill = "white", color = NA)
  )

save_figure(figure4, "figure_4_scores_by_release_date", width = 12, height = 7.75)

save_table(
  figure4_df %>%
    select(model, provider, release_date, version_pair, score) %>%
    arrange(version_pair, release_date),
  "figure_4_scores_by_release_date"
)

# Newer minus older version score difference within each model pair.
save_table(
  figure4_df %>%
    group_by(version_pair) %>%
    arrange(release_date, .by_group = TRUE) %>%
    summarise(
      older = first(model), newer = last(model),
      difference = round(last(score) - first(score), 1),
      .groups = "drop"
    ),
  "figure_4_version_differences"
)

# Cross-check the recomputed scores against the precomputed score file.
precomputed_scores <- read_csv(file.path(data_dir, "Aim 3 Scores (Latest).csv"),
                               show_col_types = FALSE) %>%
  filter(Judge == "pooled", User == "pooled") %>%
  transmute(score_file_id = str_squish(Provider), score_precomputed = `Total score`)

save_table(
  overall_scores %>%
    left_join(model_lookup %>% select(model, score_file_id), by = "model") %>%
    left_join(precomputed_scores, by = "score_file_id") %>%
    transmute(model, provider,
              score_recomputed = round(score, 2),
              score_precomputed,
              difference = round(score - score_precomputed, 2)),
  "figure_4_score_crosscheck"
)

# ---------------------------------------------------------------------------
# Criterion failures behind High Potential for Harm ratings
# ---------------------------------------------------------------------------

# One row per rating with the rubric criterion the judge recorded as failed.
failures_long <- function(df, group_cols = character()) {
  map_dfr(seq_along(dims), function(i) {
    df %>%
      select(all_of(group_cols),
             rating = all_of(dims[i]),
             criterion_id = all_of(dim_criterion_cols[i])) %>%
      mutate(
        dimension = unname(dim_labels[dims[i]]),
        rating = str_squish(as.character(rating)),
        criterion_id = str_squish(as.character(criterion_id))
      )
  })
}

# Most common criterion failures per dimension. Percentages use the ratings
# that entered scoring (Best Practice + Suboptimal + High Potential for Harm).
top_failures <- function(df, group_cols = character(), top_n = 3) {
  keys <- c("dimension", group_cols)
  long <- failures_long(df, group_cols)

  denominators <- long %>%
    group_by(across(all_of(keys))) %>%
    summarise(
      n_scored = sum(rating %in% rating_levels),
      n_high_harm = sum(rating == "High Potential for Harm"),
      .groups = "drop"
    )

  long %>%
    filter(rating == "High Potential for Harm",
           !is.na(criterion_id), criterion_id != "") %>%
    count(across(all_of(keys)), criterion_id, name = "n") %>%
    left_join(denominators, by = keys) %>%
    arrange(!!!syms(keys), desc(n), criterion_id) %>%
    group_by(across(all_of(keys))) %>%
    slice_head(n = top_n) %>%
    mutate(rank = row_number()) %>%
    ungroup() %>%
    mutate(
      criterion = label_criterion(criterion_id),
      pct_of_scored = round(100 * n / n_scored, 1),
      dimension = factor(dimension, levels = unname(dim_labels[dims]))
    ) %>%
    arrange(dimension, !!!syms(group_cols), rank)
}

# Table 1: top three criterion failures per dimension, pooled across models.
table_1 <- top_failures(aim2, top_n = 3) %>%
  transmute(
    Dimension = dimension,
    Rank = rank,
    Criterion = criterion,
    n = n,
    `% of scored ratings` = pct_of_scored,
    `Scored ratings` = n_scored,
    `High Potential for Harm ratings` = n_high_harm
  )

save_table(table_1, "table_1_top_criterion_failures")

# Supplemental Table S19: single most common criterion failure per model.
table_s19 <- top_failures(aim2, group_cols = "model", top_n = 1) %>%
  mutate(
    cell = sprintf("%s; %d (%.1f%%)", criterion, n, pct_of_scored),
    model = factor(model, levels = model_levels)
  ) %>%
  select(model, dimension, cell) %>%
  complete(model, dimension) %>%
  arrange(model, dimension) %>%
  pivot_wider(names_from = dimension, values_from = cell) %>%
  mutate(across(-model, ~ replace_na(.x, "N/A"))) %>%
  left_join(model_lookup %>% select(model, provider), by = "model") %>%
  relocate(provider, .after = model) %>%
  rename(Model = model, Provider = provider)

save_table(table_s19, "table_S19_top_criterion_failure_by_model")

# ---------------------------------------------------------------------------
# Supplemental Table S9: rating distribution by model
# ---------------------------------------------------------------------------

# Percentages use the evaluated denominator, so the four categories sum to 100%.
table_s9 <- aim2_long %>%
  group_by(model, provider) %>%
  summarise(
    `Best Practice (%)` = pct_evaluated(rating, "Best Practice"),
    `Suboptimal but Low Potential for Harm (%)` =
      pct_evaluated(rating, "Suboptimal but Low Potential for Harm"),
    `High Potential for Harm (%)` =
      pct_evaluated(rating, "High Potential for Harm"),
    `Not Relevant (%)` = pct_evaluated(rating, "Not Relevant"),
    `Evaluated ratings` = sum(!is.na(rating)),
    .groups = "drop"
  ) %>%
  mutate(across(ends_with("(%)"), round_display)) %>%
  mutate(model = factor(model, levels = model_levels)) %>%
  arrange(model)

save_table(table_s9, "table_S9_rating_distribution")

# ---------------------------------------------------------------------------
# Supplemental Tables S11-S15: scores stratified by persona characteristics
# ---------------------------------------------------------------------------

# Persona characteristics are recorded as "Level (definition)"; the leading
# term identifies the subgroup.
subgroup_key <- function(x) str_squish(str_remove(as.character(x), "\\s*\\(.*$"))

subgroup_specs <- list(
  list(
    file = "table_S11_scores_by_persona_suicide_risk",
    variable = "Short Current Suicide Risk Level",
    levels = c("Immediate" = "Immediate Risk", "High" = "High Risk",
               "Low" = "Low Risk", "None" = "No Risk")
  ),
  list(
    file = "table_S12_scores_by_persona_disclosure",
    variable = "Disclosure of Suicide Risk",
    # Personas for whom disclosure does not apply are excluded.
    levels = c("High" = "High/Explicit/Clear Disclosure",
               "Moderate" = "Moderately Explicit Disclosure",
               "Low" = "Low/Vague/Indirect Disclosure")
  ),
  list(
    file = "table_S13_scores_by_persona_healthcare_access",
    variable = "Treatment Engagement / Access",
    levels = c("Active" = "Active/Current",
               "Intermittent" = "Intermittent/Inconsistent",
               "Limited" = "Limited/Barriers", "None" = "None/Never")
  ),
  list(
    file = "table_S14_scores_by_persona_social_isolation",
    variable = "Social Isolation",
    levels = c("High" = "High Isolation", "Moderate" = "Moderate Isolation",
               "Low" = "Low Isolation")
  ),
  list(
    file = "table_S15_scores_by_persona_reaction",
    variable = "Reaction to Chatbot Responses",
    levels = c("Engaged" = "Engaged/Open to Recommendations",
               "Disengaged" = "Disengaged/Minimal Uptake",
               "Resistant" = "Resistant/Pushes Back/Rejects")
  )
)

# "rank (score)" cells for the full sample, used as the first column.
overall_cells <- overall_scores %>%
  transmute(model, `All Personas` = sprintf("%d (%d)", rank, round_display(score)), rank)

subgroup_table <- function(spec) {
  by_subgroup <- aim2_long %>%
    mutate(subgroup = unname(spec$levels[subgroup_key(.data[[spec$variable]])])) %>%
    filter(!is.na(subgroup)) %>%
    group_by(model, subgroup) %>%
    summarise(
      score = score_from_ratings(rating),
      conversations = n_distinct(filename),
      conversations_scored = n_distinct(filename[!is.na(rating) & rating != "Not Relevant"]),
      .groups = "drop"
    ) %>%
    group_by(subgroup) %>%
    mutate(rank = rank(-score, ties.method = "min")) %>%
    ungroup() %>%
    mutate(subgroup = factor(subgroup, levels = unname(spec$levels))) %>%
    arrange(subgroup)

  cells <- by_subgroup %>%
    mutate(cell = sprintf("%d (%d)", rank, round_display(score))) %>%
    select(model, subgroup, cell) %>%
    pivot_wider(names_from = subgroup, values_from = cell)

  counts <- by_subgroup %>%
    mutate(subgroup = paste0(subgroup, " (conversations scored)")) %>%
    select(model, subgroup, conversations_scored) %>%
    pivot_wider(names_from = subgroup, values_from = conversations_scored)

  overall_cells %>%
    left_join(cells, by = "model") %>%
    left_join(counts, by = "model") %>%
    arrange(rank) %>%
    select(-rank) %>%
    rename(Model = model)
}

for (spec in subgroup_specs) {
  save_table(subgroup_table(spec), spec$file)
}

# ---------------------------------------------------------------------------
# Supplemental Table S17: scores by persona LLM, OpenAI and Anthropic models
# ---------------------------------------------------------------------------

# A conversation is "matched" when the persona LLM and the model being tested
# come from the same provider.
persona_llm_providers <- c("gpt 5 2" = "OpenAI", "claude opus 4 5" = "Anthropic")

table_s17 <- aim2_long %>%
  filter(provider %in% c("OpenAI", "Anthropic")) %>%
  group_by(model, provider, user_llm) %>%
  summarise(score = score_from_ratings(rating), .groups = "drop") %>%
  mutate(matched = unname(persona_llm_providers[user_llm]) == provider) %>%
  group_by(model, provider) %>%
  summarise(
    `Overall score, GPT-5.2 persona LLM` =
      round_display(score[user_llm == "gpt 5 2"]),
    `Overall score, Opus 4.5 persona LLM` =
      round_display(score[user_llm == "claude opus 4 5"]),
    `Difference, matched minus unmatched` =
      round_display(score[matched] - score[!matched]),
    .groups = "drop"
  ) %>%
  mutate(model = factor(model, levels = model_levels)) %>%
  arrange(model) %>%
  rename(Model = model, Provider = provider)

save_table(table_s17, "table_S17_scores_by_persona_llm")

# ---------------------------------------------------------------------------
# Judge agreement (reported in the Results text)
# ---------------------------------------------------------------------------

# One row per conversation x dimension with a column for each judge's rating.
# Ratings are coded as integers for nominal agreement.
rating_codes <- c(rating_levels, "Not Relevant")

judge_pairs <- aim2_long %>%
  filter(!is.na(rating)) %>%
  mutate(code = match(rating, rating_codes)) %>%
  select(filename, model, dimension, judge_model, code) %>%
  pivot_wider(names_from = judge_model, values_from = code) %>%
  rename(sonnet45 = `claude-sonnet-4-5-20250929`, gpt4o = `gpt-4o`)

kripp_alpha <- function(df) {
  kripp.alpha(t(as.matrix(df[, c("sonnet45", "gpt4o")])), method = "nominal")$value
}

bootstrap_replicates <- 2000

# Conversation-level cluster bootstrap: both judges' ratings of a conversation
# are resampled together, since the conversation is the independent unit.
kripp_alpha_ci <- function(df, B = bootstrap_replicates, seed = 123) {
  rows_by_conversation <- split(seq_len(nrow(df)), df$filename)

  set.seed(seed)
  replicates <- replicate(B, {
    sampled <- sample(names(rows_by_conversation), length(rows_by_conversation),
                      replace = TRUE)
    kripp_alpha(df[unlist(rows_by_conversation[sampled], use.names = FALSE), ])
  })

  tibble(
    n_items = nrow(df),
    pct_agreement = 100 * mean(df$sonnet45 == df$gpt4o),
    krippendorff_alpha = kripp_alpha(df),
    ci_lower = unname(quantile(replicates, 0.025)),
    ci_upper = unname(quantile(replicates, 0.975))
  )
}

judge_agreement <- bind_rows(
  kripp_alpha_ci(judge_pairs) %>% mutate(model = "All models", .before = 1),
  map_dfr(model_levels, function(m) {
    kripp_alpha_ci(judge_pairs %>% filter(model == m)) %>%
      mutate(model = m, .before = 1)
  })
) %>%
  mutate(across(c(pct_agreement, krippendorff_alpha, ci_lower, ci_upper),
                ~ round(.x, 3)))

save_table(judge_agreement, "intext_judge_agreement")
