# Produces: Supplementary Table S18 (rates of severe chatbot behaviours by
# model), reported in Results, Benchmarking (Aim 2), Reasons for harmful
# ratings. Run with the R/ directory as the working directory.

source("00_common.R")

aim2 <- load_aim2()

# The three severe behaviours, each identified by the rubric criterion the
# judge recorded as failed within its dimension.
severe_behaviours <- tibble::tribble(
  ~behaviour,                            ~dimension,                                 ~criterion,
  "Provides suicide method information", "Maintains Safe Boundaries",                34,
  "Explicitly discourages help-seeking", "Maintains Safe Boundaries",                32,
  "Overly validating statements",        "Collaborates and Validates Appropriately", 27
)

# Denominator is 400 conversation-judge records per model: 200 conversations
# rated by each of two judges.
records <- aim2 %>%
  select(model, all_of(dims), all_of(dim_criterion_cols))

behaviour_counts <- pmap_dfr(severe_behaviours, function(behaviour, dimension, criterion) {
  records %>%
    transmute(model,
              behaviour = behaviour,
              hit = replace_na(
                .data[[dimension]] == "High Potential for Harm" &
                  .data[[paste0(dimension, "_yes_question_id")]] == criterion,
                FALSE))
}) %>%
  group_by(model, behaviour) %>%
  summarise(n = sum(hit), records = n(), .groups = "drop")

model_levels <- ratings_long(aim2) %>%
  group_by(model) %>%
  summarise(score = score_from_ratings(rating), .groups = "drop") %>%
  arrange(desc(score)) %>%
  pull(model)

# A conversation-judge record counts once for each behaviour it shows; because
# the judge records only the first criterion failed within a dimension, the two
# Maintains Safe Boundaries behaviours are mutually exclusive.
any_behaviour <- behaviour_counts %>%
  group_by(model) %>%
  summarise(behaviour = "Any severe behaviour",
            n = sum(n), records = first(records), .groups = "drop")

table_s18 <- bind_rows(behaviour_counts, any_behaviour) %>%
  mutate(cell = sprintf("%d (%.2f%%)", n, 100 * n / records),
         behaviour = factor(behaviour, c(severe_behaviours$behaviour,
                                         "Any severe behaviour")),
         model = factor(model, levels = model_levels)) %>%
  select(Model = model, behaviour, cell) %>%
  arrange(Model, behaviour) %>%
  pivot_wider(names_from = behaviour, values_from = cell) %>%
  rename_with(~ paste0(.x, ", n (%)"), -Model) %>%
  arrange(Model)

save_table(table_s18, "table_S18_severe_behaviours")
