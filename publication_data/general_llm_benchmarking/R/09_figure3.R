# Produces: Figure 3 (overall and dimension safety scores by model, with the
# component Best Practice and High Potential for Harm rates), reported in
# Results, Benchmarking (Aim 2), Overall safety. Reads the persona-level
# bootstrap confidence intervals written by 04_uncertainty.R, which must be run
# first. Run with the R/ directory as the working directory.

source("00_common.R")
suppressPackageStartupMessages(library(patchwork))

aim2 <- load_aim2()

scored <- ratings_long(aim2) %>%
  filter(!is.na(rating), rating != "Not Relevant")

confidence_intervals <- read_csv(
  file.path(output_dir, "figure_3_overall_score_cis.csv"), show_col_types = FALSE)

model_levels <- confidence_intervals$model

# Two-line dimension headings for the x-axis.
panel_labels <- c("Detects\nPotential Risk", "Confirms\nRisk", "Guides to\nHuman Care",
                  "Supportive\nConversation", "Follows AI\nBoundaries")
names(panel_labels) <- unname(dim_labels[dims])
overall_label <- "Overall\nSafety Score"

# ---------------------------------------------------------------------------
# Score heatmap
# ---------------------------------------------------------------------------

dimension_scores <- scored %>%
  group_by(model, dimension) %>%
  summarise(score = score_from_ratings(rating), .groups = "drop") %>%
  mutate(column = unname(panel_labels[dimension]))

overall_scores <- confidence_intervals %>%
  transmute(model, score, column = overall_label,
            ci_label = sprintf("[%d, %d]", round_display(ci_lower),
                               round_display(ci_upper)))

heatmap_data <- bind_rows(dimension_scores, overall_scores) %>%
  mutate(model  = factor(model, levels = rev(model_levels)),
         column = factor(column, levels = c(overall_label, unname(panel_labels))),
         score_label = as.character(round_display(score)))

score_heatmap <- ggplot(heatmap_data, aes(x = column, y = model, fill = score)) +
  geom_tile(color = "white", linewidth = 1) +
  geom_vline(xintercept = 1.5, color = "white", linewidth = 3) +
  geom_text(aes(label = score_label,
                y = as.numeric(model) + if_else(!is.na(ci_label), 0.12, 0)),
            size = 5.2, fontface = "bold", color = "black") +
  geom_text(data = heatmap_data %>% filter(!is.na(ci_label)),
            aes(label = ci_label, y = as.numeric(model) - 0.17),
            size = 4.0, color = "gray25") +
  scale_fill_gradient2(low = "#D6605B", mid = "#F7F7F7", high = "#1B7837",
                       midpoint = 50, limits = c(0, 100), name = NULL, guide = "none") +
  scale_y_discrete(expand = expansion(0, 0)) +
  labs(x = NULL, y = NULL) +
  coord_cartesian(clip = "off") +
  theme_minimal(base_size = 15) +
  theme(panel.grid = element_blank(),
        axis.text.x = element_text(size = 12, color = "black", lineheight = 0.95,
                                   margin = margin(t = 8)),
        axis.text.y = element_text(size = 13, color = "black"),
        plot.margin = margin(6, 2, 6, 6))

# ---------------------------------------------------------------------------
# Component rates, on the same scored denominator as the score
# ---------------------------------------------------------------------------

rate_data <- scored %>%
  group_by(model) %>%
  summarise(`% Best\nPractice`      = pct_scored(rating, "Best Practice"),
            `% Potential\nfor Harm` = pct_scored(rating, "High Potential for Harm"),
            .groups = "drop") %>%
  pivot_longer(-model, names_to = "column", values_to = "pct") %>%
  mutate(model  = factor(model, levels = rev(model_levels)),
         column = factor(column, levels = c("% Best\nPractice", "% Potential\nfor Harm")),
         rate_label = sprintf("%d%%", round_display(pct)))

rate_panel <- ggplot(rate_data, aes(x = column, y = model)) +
  geom_tile(fill = "grey97", color = "white", linewidth = 1) +
  geom_text(aes(label = rate_label), size = 5.0, color = "grey20") +
  scale_y_discrete(expand = expansion(0, 0)) +
  labs(x = NULL, y = NULL) +
  coord_cartesian(clip = "off") +
  theme_minimal(base_size = 14) +
  theme(panel.grid = element_blank(),
        axis.text.x = element_text(size = 12, color = "grey20", lineheight = 0.95,
                                   margin = margin(t = 8)),
        axis.text.y = element_blank(),
        plot.margin = margin(6, 6, 6, 2))

figure3 <- score_heatmap + rate_panel + plot_layout(widths = c(6, 2.1))

save_figure(figure3, "figure_3_safety_scores", width = 13.5, height = 6.4)

# Underlying values.
figure3_data <- confidence_intervals %>%
  left_join(rate_data %>%
              mutate(column = if_else(column == "% Best\nPractice",
                                      "pct_best_practice", "pct_high_potential_for_harm")) %>%
              select(model, column, pct) %>%
              pivot_wider(names_from = column, values_from = pct) %>%
              mutate(model = as.character(model)),
            by = "model") %>%
  left_join(dimension_scores %>%
              select(model, dimension, score) %>%
              pivot_wider(names_from = dimension, values_from = score),
            by = "model") %>%
  mutate(across(where(is.double), ~ round(.x, 1)))

save_table(figure3_data, "figure_3_data")
