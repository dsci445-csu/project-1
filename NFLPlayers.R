# NFLplayers.R  (Cody)
# Objects for the player-level slides. Sourced from the group presentation.
# This does NOT rerun the models. It uses the final results from Players.Rmd.
# Keep this file and the two CSVs written by Players.Rmd in the same folder
# as the presentation Rmd:
#   player_only_super_bowl_predictions_2026_week13.csv
#   player_only_2026_playoff_simulation.csv

library(dplyr)
library(readr)
library(tibble)
library(ggplot2)
library(scales)

# ---- Model comparison (leave-one-season-out CV, scored at Week 13) -------
# ---- Model comparison (leave-one-season-out CV, scored at Week 13) -------
player_model_comparison <- tribble(
  ~model,           ~brier,  ~median_rank, ~top5,
  "Ridge",          0.0298,  5,            10,
  "Random Forest",  0.0302,  7,            7,
  "XGBoost",        0.0305,  5,            9,
  "LASSO",          0.0310,  8,            7,
  "Guess 1/32 (Baseline)",     0.0303,  NA,           NA
)

# ---- Direct 2026 Super Bowl probabilities (through Week 13) --------------
sb_file <- "player_only_super_bowl_predictions_2026_week13.csv"

player_sb_predictions <- if (file.exists(sb_file)) {
  read_csv(sb_file, show_col_types = FALSE) |>
    transmute(team, probability = win_probability) |>
    slice_max(probability, n = 32)
} else {
  tibble(
    team = c("CIN", "JAX", "DET", "LV", "SF", "KC", "DAL", "HOU", "LA", "BUF"),
    probability = c(4.63, 4.48, 4.44, 4.32, 4.32, 4.12, 3.99, 3.97, 3.83, 3.65) / 100
  )
}

# ---- Playoff simulation (10,000 brackets) ---------------------------------
sim_file <- "player_only_2026_playoff_simulation.csv"

player_playoff_sim <- if (file.exists(sim_file)) {
  read_csv(sim_file, show_col_types = FALSE) |>
    transmute(team, probability = `Super Bowl Champion` / 100)
} else {
  # Approximate values read from the chart; the CSV replaces these.
  tibble(
    team = c("SF", "CIN", "BUF", "JAX", "DET", "KC", "CHI",
             "LA", "NE", "CAR", "NYG", "MIN", "PIT", "DEN"),
    probability = c(19.8, 12.4, 11.9, 10.9, 8.8, 5.7, 5.1,
                    4.8, 4.7, 4.5, 4.3, 3.0, 2.1, 2.1) / 100
  )
}