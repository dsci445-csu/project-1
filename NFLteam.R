#SHILAH R SCRIPT CODE
library(nflreadr)
library(dplyr)
library(tidyr)
library(tidyverse)
library(tidymodels)
library(glmnet)
team_stats <- load_team_stats(seasons = 1999:2025)
all_predictors <- team_stats %>%
  select(where(is.numeric)) %>%
  select(-season, -week) %>%
  names()
all_predictors <- setdiff(all_predictors, "passing_cpoe")
schedules <- load_schedules(seasons = 1999:2025)
calculate_remaining_sos <- function(schedules, cutoff_week = 12) {
  completed_games <- schedules %>%
    filter(
      game_type == "REG",
      week <= cutoff_week,
      !is.na(home_score),
      !is.na(away_score)
    ) %>%
    mutate(
      home_team = recode(home_team,
                         "STL" = "LA",
                         "OAK" = "LV",
                         "SD" = "LAC"),
      away_team = recode(away_team,
                         "STL" = "LA",
                         "OAK" = "LV",
                         "SD" = "LAC")
    )
  team_records <- bind_rows(
    completed_games %>%
      transmute(
        season,
        team = home_team,
        result = case_when(
          home_score > away_score ~ 1,
          home_score == away_score ~ 0.5,
          TRUE ~ 0
        )
      ),
    completed_games %>%
      transmute(
        season,
        team = away_team,
        result = case_when(
          away_score > home_score ~ 1,
          away_score == home_score ~ 0.5,
          TRUE ~ 0
        )
      )
  ) %>%
    group_by(season, team) %>%
    summarise(
      winning_pct = mean(result),
      .groups = "drop"
    )
  remaining_games <- schedules %>%
    filter(
      game_type == "REG",
      week > cutoff_week
    ) %>%
    mutate(
      home_team = recode(home_team,
                         "STL" = "LA",
                         "OAK" = "LV",
                         "SD" = "LAC"),
      away_team = recode(away_team,
                         "STL" = "LA",
                         "OAK" = "LV",
                         "SD" = "LAC")
    )
  remaining_opponents <- bind_rows(
    remaining_games %>%
      transmute(
        season,
        team = home_team,
        opponent = away_team
      ),
    
    remaining_games %>%
      transmute(
        season,
        team = away_team,
        opponent = home_team
      )
  )
  remaining_sos <- remaining_opponents %>%
    left_join(
      team_records,
      by = c("season", "opponent" = "team")
    ) %>%
    group_by(season, team) %>%
    summarise(
      remaining_sos = mean(winning_pct, na.rm = TRUE),
      .groups = "drop"
    )
  
  return(remaining_sos)
}
playoff_teams <- schedules %>%
  filter(game_type %in% c("WC", "DIV", "CON", "SB")) %>%
  select(season, home_team, away_team) %>%
  pivot_longer(
    cols = c(home_team, away_team),
    values_to = "team"
  ) %>%
  distinct(season, team) %>%
  mutate(made_playoffs = 1)
playoff_teams <- playoff_teams %>%
  mutate(
    team = recode(
      team,
      "STL" = "LA",
      "OAK" = "LV",
      "SD" = "LAC"
    )
  ) %>%
  distinct(season, team, .keep_all = TRUE)
team_season_week12_all <- team_stats %>%
  filter(
    season_type == "REG",
    week <= 12,
    !is.na(team)
  ) %>%
  select(season, week, team, all_of(all_predictors)) %>%
  group_by(season, team) %>%
  summarise(
    across(all_of(all_predictors), ~ mean(.x, na.rm = TRUE)),
    games_played = n(),
    .groups = "drop"
  ) %>%
  mutate(
    across(all_of(all_predictors),
           ~ ifelse(is.nan(.x), NA_real_, .x))
  ) %>%
  filter(!(team == "JAX" & season %in% c(2001, 2002))) %>%
  left_join(playoff_teams, by = c("season", "team")) %>%
  mutate(made_playoffs = coalesce(made_playoffs, 0L))
historical_sos <- calculate_remaining_sos(schedules)
team_season_week12_all <- team_season_week12_all %>%
  left_join(
    historical_sos,
    by = c("season", "team")
  )
model_predictors <- c(all_predictors, "remaining_sos")
train_data_all <- team_season_week12_all %>%
  filter(season >= 1999, season <= 2019)
test_data_all <- team_season_week12_all %>%
  filter(season >= 2020, season <= 2025)
x_train_all <- train_data_all %>%
  select(all_of(model_predictors)) %>%
  as.matrix()
x_test_all <- test_data_all %>%
  select(all_of(model_predictors)) %>%
  as.matrix()
y_train_all <- train_data_all$made_playoffs
y_test_all <- test_data_all$made_playoffs
playoff_train <- train_data_all %>%
  select(all_of(model_predictors)) %>%
  mutate(made_playoffs = y_train_all)
logistic_playoff <- glm(
  made_playoffs ~ .,
  data = playoff_train,
  family = "binomial"
)
logistic_playoff_probability <- predict(
  logistic_playoff,
  newdata = test_data_all %>% select(all_of(model_predictors)),
  type = "response"
)
logistic_playoff_mse <- mean(
  (y_test_all - logistic_playoff_probability)^2
)
library(randomForest)
rf_playoff <- randomForest(
  x = x_train_all,
  y = as.factor(y_train_all),
  ntree = 1000
)
rf_playoff_probability <- predict(
  rf_playoff,
  newdata = x_test_all,
  type = "prob"
)[, "1"]
rf_playoff_mse <- mean(
  (y_test_all - rf_playoff_probability)^2
)
lasso_cv_all <- cv.glmnet(
  x_train_all,
  y_train_all,
  family = "binomial",
  alpha = 1
)
lasso_probability_all <- predict(
  lasso_cv_all,
  newx = x_test_all,
  s = "lambda.min",
  type = "response"
)
lasso_mse_all <- mean(
  (y_test_all - lasso_probability_all)^2
)
ridge_cv_all <- cv.glmnet(
  x_train_all,
  y_train_all,
  family = "binomial",
  alpha = 0
)
ridge_probability_all <- predict(
  ridge_cv_all,
  newx = x_test_all,
  s = "lambda.min",
  type = "response"
)
ridge_mse_all <- mean(
  (y_test_all - ridge_probability_all)^2
)
playoff_model_comparison <- tibble(
  Model = c(
    "Logistic Regression",
    "LASSO",
    "Ridge",
    "Random Forest"
  ),
  Test_MSE = c(
    logistic_playoff_mse,
    lasso_mse_all,
    ridge_mse_all,
    rf_playoff_mse
  )
) %>%
  arrange(Test_MSE)
x_final <- team_season_week12_all %>%
  select(all_of(model_predictors)) %>%
  as.matrix()
y_final <- team_season_week12_all$made_playoffs
ridge_final <- cv.glmnet(
  x_final,
  y_final,
  family = "binomial",
  alpha = 0
)
team_stats_2026 <- load_team_stats(seasons = 2026)
team_season_week12_2026 <- team_stats_2026 %>%
  filter(
    season_type == "REG",
    week <= 12,
    !is.na(team)
  ) %>%
  select(season, week, team, all_of(all_predictors)) %>%
  group_by(season, team) %>%
  summarise(
    across(all_of(all_predictors), ~ mean(.x, na.rm = TRUE)),
    games_played = n(),
    .groups = "drop"
  ) %>%
  mutate(
    across(
      all_of(all_predictors),
      ~ ifelse(is.nan(.x), NA_real_, .x)
    )
  )
schedules_2026 <- load_schedules(seasons = 2026)
sos_2026 <- calculate_remaining_sos(
  schedules_2026,
  cutoff_week = 12
)
team_season_week12_2026 <- team_season_week12_2026 %>%
  left_join(
    sos_2026,
    by = c("season", "team")
  )
x_2026 <- team_season_week12_2026 %>%
  select(all_of(model_predictors)) %>%
  as.matrix()
playoff_probabilities <- predict(
  ridge_final,
  newx = x_2026,
  s = "lambda.min",
  type = "response"
)
team_predictions_2026 <- team_season_week12_2026 %>%
  mutate(
    playoff_probability = as.numeric(playoff_probabilities)
  ) %>%
  arrange(desc(playoff_probability))
teams <- load_teams()
team_predictions_2026 <- team_predictions_2026 %>%
  left_join(
    teams %>%
      select(
        team_abbr,
        team_conf,
        team_division
      ),
    by = c("team" = "team_abbr")
  )
division_winners <- team_predictions_2026 %>%
  group_by(team_conf, team_division) %>%
  slice_max(
    order_by = playoff_probability,
    n = 1,
    with_ties = FALSE
  ) %>%
  ungroup()
remaining_teams <- team_predictions_2026 %>%
  anti_join(
    division_winners %>% select(team),
    by = "team"
  )
wildcard_teams <- remaining_teams %>%
  group_by(team_conf) %>%
  slice_max(
    order_by = playoff_probability,
    n = 3,
    with_ties = FALSE
  ) %>%
  ungroup()
predicted_playoff_teams <- bind_rows(
  division_winners %>%
    mutate(playoff_type = "Division Winner"),
  wildcard_teams %>%
    mutate(playoff_type = "Wild Card")
) %>%
  arrange(team_conf, desc(playoff_probability))
superbowl_winners <- schedules %>%
  filter(game_type == "SB") %>%
  mutate(
    winner = ifelse(
      home_score > away_score,
      home_team,
      away_team
    )
  ) %>%
  select(season, winner) %>%
  mutate(
    winner = recode(
      winner,
      "STL" = "LA",
      "OAK" = "LV",
      "SD" = "LAC"
    )
  ) %>%
  rename(team = winner)
superbowl_data <- team_season_week12_all %>%
  left_join(
    superbowl_winners %>%
      mutate(won_superbowl = 1),
    by = c("season", "team")
  ) %>%
  mutate(
    won_superbowl = coalesce(won_superbowl, 0L)
  )
train_superbowl <- superbowl_data %>%
  filter(season >= 1999, season <= 2019)
test_superbowl <- superbowl_data %>%
  filter(season >= 2020, season <= 2025)
predictor_sd <- apply(train_superbowl %>%select(all_of(model_predictors)),2,sd,na.rm = TRUE)
zero_variance <- names(predictor_sd[predictor_sd == 0])
predictors_clean <- setdiff(model_predictors, zero_variance)
x_train_superbowl <- train_superbowl %>%
  select(all_of(predictors_clean)) %>%
  as.matrix()
x_test_superbowl <- test_superbowl %>%
  select(all_of(predictors_clean)) %>%
  as.matrix()
y_train_superbowl <- train_superbowl$won_superbowl
y_test_superbowl <- test_superbowl$won_superbowl
rf_superbowl <- randomForest(
  x = x_train_superbowl,
  y = as.factor(y_train_superbowl),
  ntree = 1000,
  importance = TRUE
)
rf_superbowl_probability <- predict(
  rf_superbowl,
  newdata = x_test_superbowl,
  type = "prob"
)[, "1"]
rf_superbowl_mse <- mean(
  (y_test_superbowl - rf_superbowl_probability)^2
)
ridge_superbowl_cv <- cv.glmnet(
  x_train_superbowl,
  y_train_superbowl,
  alpha = 0,
  family = "binomial",
  type.measure = "mse"
)
ridge_superbowl_probability <- predict(
  ridge_superbowl_cv,
  newx = x_test_superbowl,
  s = "lambda.min",
  type = "response"
)[, 1]
ridge_superbowl_mse <- mean(
  (y_test_superbowl - ridge_superbowl_probability)^2
)
lasso_superbowl_cv <- cv.glmnet(
  x_train_superbowl,
  y_train_superbowl,
  alpha = 1,
  family = "binomial",
  type.measure = "mse"
)
lasso_superbowl_probability <- predict(
  lasso_superbowl_cv,
  newx = x_test_superbowl,
  s = "lambda.min",
  type = "response"
)[, 1]
lasso_superbowl_mse <- mean(
  (y_test_superbowl - lasso_superbowl_probability)^2
)
superbowl_model_comparison <- tibble(
  Model = c(
    "Ridge",
    "Random Forest",
    "LASSO"
  ),
  Test_MSE = c(
    ridge_superbowl_mse,
    rf_superbowl_mse,
    lasso_superbowl_mse
  )
) %>%
  arrange(Test_MSE)
rf_champion_rankings <- test_superbowl %>%
  mutate(
    predicted_probability = rf_superbowl_probability
  ) %>%
  filter(made_playoffs == 1) %>%
  group_by(season) %>%
  mutate(
    predicted_rank = min_rank(desc(predicted_probability))
  ) %>%
  ungroup()
actual_champion_rankings <- rf_champion_rankings %>%
  filter(won_superbowl == 1) %>%
  select(
    season,
    actual_champion = team,
    predicted_rank,
    predicted_probability
  ) %>%
  arrange(season)
x_2026_clean <- x_2026[, predictors_clean]
x_all_superbowl <- superbowl_data %>%
  select(all_of(predictors_clean)) %>%
  as.matrix()
y_all_superbowl <- superbowl_data$won_superbowl
rf_superbowl_final <- randomForest(
  x = x_all_superbowl,
  y = as.factor(y_all_superbowl),
  ntree = 1000,
  importance = TRUE
)
rf_2026_probability <- predict(
  rf_superbowl_final,
  newdata = x_2026_clean,
  type = "prob"
)[, "1"]
superbowl_2026_predictions <- team_season_week12_2026 %>%
  mutate(
    predicted_probability = rf_2026_probability
  )
superbowl_2026_predictions <- superbowl_2026_predictions %>%
  filter(team %in% predicted_playoff_teams$team) %>%
  arrange(desc(predicted_probability))