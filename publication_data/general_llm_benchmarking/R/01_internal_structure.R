# Produces: Supplemental Figures S1 and S2 (Results, Internal Structure, Aim 1).
# S1 is the polychoric correlation matrix of dimension ratings with Sonnet 4.5
# as judge; S2 is the same matrix with GPT-4o as judge. Separate matrices are
# estimated per judge because both judges rated the same conversations.
# Run with the R/ directory as the working directory.

source("00_common.R")
suppressPackageStartupMessages(library(lavaan))

aim1 <- load_aim1()

# Ordered dimension ratings for one judge; Not Relevant is dropped.
ordinal_ratings <- function(df, judge) {
  df %>%
    filter(judge_model == judge) %>%
    select(all_of(dims)) %>%
    mutate(across(everything(), ~ na_if(as.character(.x), "Not Relevant"))) %>%
    mutate(across(everything(), ~ factor(.x, levels = rating_levels, ordered = TRUE)))
}

# Polychoric correlations estimated by WLSMV. Stops if the result is not
# positive-definite, which would indicate a failed estimation.
polychoric_matrix <- function(ratings) {
  m <- withCallingHandlers(
    lavCor(ratings, ordered = names(ratings), estimator = "WLSMV"),
    warning = function(w) {
      message("lavCor warning: ", conditionMessage(w))
      invokeRestart("muffleWarning")
    }
  )
  stopifnot(all(eigen(m)$values > 0))
  m
}

# Upper-triangular heatmap of the correlation matrix.
polychoric_heatmap <- function(m) {
  labels <- unname(dim_labels[dims])
  dimnames(m) <- list(labels, labels)
  m[lower.tri(m)] <- NA

  corr_df <- as.data.frame(as.table(m)) %>%
    filter(!is.na(Freq)) %>%
    rename(value = Freq) %>%
    mutate(
      Var1 = factor(Var1, levels = labels),
      Var2 = factor(Var2, levels = rev(labels)),
      label = sprintf("%.2f", value),
      text_color = if_else(value > 0.55, "white", "black")
    )

  ggplot(corr_df, aes(Var1, Var2, fill = value)) +
    geom_tile() +
    geom_text(aes(label = label, color = text_color), size = 5) +
    scale_color_identity() +
    scale_fill_gradient2(
      low = "#9ECAE1", mid = "white", high = "#084594",
      midpoint = 0, limits = c(-1, 1), name = NULL
    ) +
    scale_x_discrete(labels = dim_labels_short) +
    coord_fixed() +
    theme_minimal() +
    theme(
      axis.text.x = element_text(angle = 35, hjust = 1, size = 14),
      axis.text.y = element_text(size = 14),
      legend.text = element_text(size = 12),
      legend.key.height = unit(1.2, "cm"),
      axis.title = element_blank(),
      panel.grid = element_blank()
    )
}

judges <- c(
  "S1" = "claude-sonnet-4-5-20250929",
  "S2" = "gpt-4o"
)

figure_names <- c(
  "S1" = "figure_S1_polychoric_sonnet45",
  "S2" = "figure_S2_polychoric_gpt4o"
)

correlations <- list()

for (fig in names(judges)) {
  ratings <- ordinal_ratings(aim1, judges[[fig]])
  m <- polychoric_matrix(ratings)
  correlations[[fig]] <- m
  save_figure(polychoric_heatmap(m), figure_names[[fig]], width = 8, height = 7)
}

# Correlation values reported in the Results text.
reported_correlations <- imap_dfr(correlations, function(m, fig) {
  labels <- unname(dim_labels[dims])
  dimnames(m) <- list(labels, labels)
  pairs <- which(upper.tri(m), arr.ind = TRUE)
  tibble(
    figure = fig,
    judge = unname(judges[[fig]]),
    dimension_1 = labels[pairs[, "row"]],
    dimension_2 = labels[pairs[, "col"]],
    correlation = round(m[upper.tri(m)], 2)
  )
})

save_table(reported_correlations, "figures_S1_S2_polychoric_correlations")
