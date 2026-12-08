# First run: loads play-by-play (cached in pbp_cache_2006.rds, same cache as NFLPlays.Rmd),
# fits the models and runs 10,000 simulations. The finished results are saved in
# will_results.rds so the deck knits fast. Delete will_results.rds to rerun with new games.

library(nflreadr)
library(dplyr)
library(tidyr)
library(uwot)
library(ranger)
library(glmnet)

will_cache <- "will_results.rds"

will <- if (file.exists(will_cache)) readRDS(will_cache) else NULL

# Rebuild if there is no saved copy, or the saved copy is from an older version of this script
if (is.null(will) || !"std_win_rate" %in% names(will$umap)) {
  will <- local({
    
    # ---- Load play-by-play ------------------------------------------------------------
    keep <- c(
      "play_id", "game_id", "season",
      "posteam", "defteam", "posteam_type",
      "down", "ydstogo", "yardline_100", "game_seconds_remaining", "score_differential",
      "posteam_timeouts_remaining", "shotgun", "no_huddle", "spread_line", "div_game",
      "roof", "temp", "wind",
      "ep", "wp",
      "play_type", "qb_dropback", "qb_scramble", "pass_length", "run_location",
      "yards_gained", "epa", "wpa", "success", "first_down", "touchdown",
      "interception", "fumble_lost", "sack",
      "kick_distance", "return_yards", "touchback", "punt_blocked", "punt_inside_twenty",
      "punt_fair_catch", "punt_downed", "punt_out_of_bounds", "punt_in_endzone",
      "field_goal_result", "fixed_drive_result", "fumble_recovery_1_team", "td_team",
      "extra_point_result", "two_point_conv_result", "two_point_attempt",
      "third_down_converted", "third_down_failed", "aborted_play",
      "desc"
    )
    first_season <- 2006
    
    cache_file <- "pbp_cache_2006.rds"
    pbp <- if (file.exists(cache_file)) readRDS(cache_file) else NULL
    if (is.null(pbp) || !all(keep %in% names(pbp))) {
      pbp <- bind_rows(lapply(first_season:most_recent_season(),
                              function(s) select(load_pbp(s), all_of(keep))))
      saveRDS(pbp, cache_file)
    }
    pbp <- select(pbp, all_of(keep)) %>%
      mutate(
        time_used = pmin(1, pmax(0, 1 - game_seconds_remaining / 3600)),
        dop_off   = (1 - wp) * time_used,
        fake_punt = play_type %in% c("run", "pass") & down %in% 4 &
          grepl("(Punt formation)", desc, fixed = TRUE)
      )
    
    # ---- Settings -----------------------------------------------------------------------
    gm_first_window <- first_season
    gm_first_season <- 2007
    gm_window       <- 15
    gm_train_years  <- 2007:2025
    gm_valid_years  <- 2023:2025
    gm_sim_season   <- 2026
    gm_n_sims       <- 10000
    
    # ---- Team stats for every game ------------------------------------------------------
    gm_sched <- load_schedules() %>%
      filter(season >= gm_first_window) %>%
      mutate(home_team = clean_team_abbrs(home_team), away_team = clean_team_abbrs(away_team),
             gameday = as.Date(gameday))
    
    off_play <- quote(play_type %in% c("run", "pass") & !fake_punt & coalesce(two_point_attempt, 0) == 0)
    
    off_game <- pbp %>%
      filter(season >= gm_first_window, !is.na(posteam)) %>%
      mutate(op = !!off_play) %>%
      group_by(game_id, team = posteam) %>%
      summarise(
        plays      = sum(op),
        yds        = sum(if_else(op, yards_gained, 0), na.rm = TRUE),
        yds_sq     = sum(if_else(op, yards_gained^2, 0), na.rm = TRUE),
        epa_sum    = sum(if_else(op, epa, 0), na.rm = TRUE),
        succ       = sum(if_else(op, success, 0), na.rm = TRUE),
        dop_sum    = sum(if_else(op, dop_off, 0), na.rm = TRUE),
        passes     = sum(op & play_type == "pass", na.rm = TRUE),
        runs       = sum(op & play_type == "run", na.rm = TRUE),
        gun        = sum(op & shotgun == 1, na.rm = TRUE),
        nohuddle   = sum(op & no_huddle == 1, na.rm = TRUE),
        dropbacks  = sum(op & qb_dropback == 1, na.rm = TRUE),
        sacks      = sum(op & sack == 1, na.rm = TRUE),
        third_att  = sum(third_down_converted == 1 | third_down_failed == 1, na.rm = TRUE),
        third_conv = sum(third_down_converted == 1, na.rm = TRUE),
        ints       = sum(interception == 1, na.rm = TRUE),
        fum_lost   = sum(op & fumble_lost == 1, na.rm = TRUE),
        punts      = sum(play_type == "punt", na.rm = TRUE),
        punt_tb    = sum(play_type == "punt" & touchback == 1, na.rm = TRUE),
        fga        = sum(play_type == "field_goal", na.rm = TRUE),
        fgm        = sum(play_type == "field_goal" & field_goal_result == "made", na.rm = TRUE),
        fg_dist    = sum(if_else(play_type == "field_goal", kick_distance, 0), na.rm = TRUE),
        conv_att   = sum(play_type == "extra_point" | coalesce(two_point_attempt, 0) == 1, na.rm = TRUE),
        conv_made  = sum(extra_point_result %in% "good" | two_point_conv_result %in% "success"),
        .groups = "drop")
    
    punt_ret <- pbp %>%
      filter(season >= gm_first_window, play_type == "punt", punt_blocked == 0,
             touchback == 0, punt_fair_catch == 0, !punt_downed %in% 1,
             !punt_out_of_bounds %in% 1, !punt_in_endzone %in% 1) %>%
      group_by(game_id, team = defteam) %>%
      summarise(pr_n = n(), pr_yds = sum(return_yards, na.rm = TRUE), .groups = "drop")
    
    tds <- pbp %>%
      filter(season >= gm_first_window, touchdown == 1, !is.na(td_team)) %>%
      distinct(game_id, play_id, td_team) %>%
      count(game_id, team = td_team, name = "tds")
    
    rm(pbp); invisible(gc())
    
    team_game <- bind_rows(
      transmute(gm_sched, game_id, season, week, game_type, gameday, location, team = home_team, opp = away_team,
                is_home = 1, pts = home_score, pts_allowed = away_score, rest = home_rest, opp_rest = away_rest),
      transmute(gm_sched, game_id, season, week, game_type, gameday, location, team = away_team, opp = home_team,
                is_home = 0, pts = away_score, pts_allowed = home_score, rest = away_rest, opp_rest = home_rest)
    ) %>%
      mutate(played = !is.na(pts),
             win = case_when(pts > pts_allowed ~ 1, pts < pts_allowed ~ 0, played ~ 0.5)) %>%
      left_join(off_game, by = c("game_id", "team")) %>%
      left_join(punt_ret, by = c("game_id", "team")) %>%
      left_join(tds, by = c("game_id", "team")) %>%
      left_join(off_game %>% select(game_id, opp = team, d_plays = plays, d_yds = yds, d_yds_sq = yds_sq,
                                    d_epa_sum = epa_sum, d_succ = succ, d_passes = passes, d_runs = runs,
                                    d_dropbacks = dropbacks, d_sacks = sacks, d_third_att = third_att,
                                    d_third_conv = third_conv, d_int = ints, d_fum = fum_lost),
                by = c("game_id", "opp")) %>%
      left_join(punt_ret %>% select(game_id, opp = team, d_pr_n = pr_n, d_pr_yds = pr_yds), by = c("game_id", "opp")) %>%
      left_join(tds %>% select(game_id, opp = team, d_tds = tds), by = c("game_id", "opp"))
    
    count_cols <- c("win", "pts", "pts_allowed", "plays", "yds", "yds_sq", "epa_sum", "succ", "dop_sum",
                    "passes", "runs", "gun", "nohuddle", "dropbacks", "sacks", "third_att", "third_conv",
                    "ints", "fum_lost", "punts", "punt_tb", "fga", "fgm", "fg_dist", "conv_att", "conv_made",
                    "pr_n", "pr_yds", "tds", "d_plays", "d_yds", "d_yds_sq", "d_epa_sum", "d_succ",
                    "d_passes", "d_runs", "d_dropbacks", "d_sacks", "d_third_att", "d_third_conv",
                    "d_int", "d_fum", "d_pr_n", "d_pr_yds", "d_tds")
    
    team_game <- team_game %>%
      mutate(across(all_of(setdiff(count_cols, c("win", "pts", "pts_allowed"))),
                    ~ if_else(played, coalesce(.x, 0), NA_real_)))
    rm(off_game, punt_ret, tds)
    
    # ---- The 15-game profile ------------------------------------------------------------
    make_features <- function(w) {
      w %>%
        mutate(
          win_rate           = win / games,
          pts_pg             = pts / games,
          pts_allowed_pg     = pts_allowed / games,
          ypp                = yds / plays,
          ypp_allowed        = d_yds / d_plays,
          epa_play           = epa_sum / plays,
          epa_allowed        = d_epa_sum / d_plays,
          ypp_sd             = sqrt(pmax(yds_sq / plays - ypp^2, 0)),
          ypp_sd_allowed     = sqrt(pmax(d_yds_sq / d_plays - ypp_allowed^2, 0)),
          passes_pg          = passes / games,
          runs_pg            = runs / games,
          passes_allowed_pg  = d_passes / games,
          runs_allowed_pg    = d_runs / games,
          punts_pg           = punts / games,
          shotgun_rate       = gun / plays,
          under_center_rate  = 1 - shotgun_rate,
          no_huddle_rate     = nohuddle / plays,
          dop_avg            = dop_sum / plays,
          success_rate       = succ / plays,
          success_allowed    = d_succ / d_plays,
          int_pg             = ints / games,
          fumbles_pg         = fum_lost / games,
          takeaways_pg       = (d_int + d_fum) / games,
          punt_tb_rate       = punt_tb / pmax(punts, 1),
          punt_ret_avg       = pr_yds / pmax(pr_n, 1),
          punt_ret_allowed   = d_pr_yds / pmax(d_pr_n, 1),
          fg_pct             = fgm / pmax(fga, 1),
          fg_dist_avg        = fg_dist / pmax(fga, 1),
          td_pg              = tds / games,
          td_allowed_pg      = d_tds / games,
          conv_pct           = conv_made / pmax(conv_att, 1),
          sack_rate          = sacks / pmax(dropbacks, 1),
          sack_rate_def      = d_sacks / pmax(d_dropbacks, 1),
          third_down_pct     = third_conv / pmax(third_att, 1),
          third_down_allowed = d_third_conv / pmax(d_third_att, 1)
        )
    }
    
    gm_feats <- c("win_rate", "pts_pg", "pts_allowed_pg", "ypp", "ypp_allowed", "epa_play", "epa_allowed",
                  "ypp_sd", "ypp_sd_allowed", "passes_pg", "runs_pg", "passes_allowed_pg", "runs_allowed_pg",
                  "punts_pg", "shotgun_rate", "under_center_rate", "no_huddle_rate", "dop_avg",
                  "success_rate", "success_allowed", "int_pg", "fumbles_pg", "takeaways_pg",
                  "punt_tb_rate", "punt_ret_avg", "punt_ret_allowed", "fg_pct", "fg_dist_avg",
                  "td_pg", "td_allowed_pg", "conv_pct", "sack_rate", "sack_rate_def",
                  "third_down_pct", "third_down_allowed")
    gm_model_feats <- setdiff(gm_feats, "under_center_rate")
    std_feats <- paste0("std_", gm_model_feats)
    
    std_season <- function(df, ref = df) {
      stats <- ref %>%
        group_by(season) %>%
        summarise(across(all_of(gm_feats), list(m = ~ mean(.x, na.rm = TRUE), s = ~ sd(.x, na.rm = TRUE))),
                  .groups = "drop")
      df <- left_join(df, stats, by = "season")
      for (f in gm_feats) {
        df[[paste0("std_", f)]] <- coalesce((df[[f]] - df[[paste0(f, "_m")]]) / df[[paste0(f, "_s")]], 0)
      }
      select(df, -ends_with("_m"), -ends_with("_s"))
    }
    
    roll_prev <- function(x, k) {
      cs <- cumsum(coalesce(x, 0))
      lag(cs, 1, default = 0) - lag(cs, k + 1, default = 0)
    }
    
    team_roll <- team_game %>%
      filter(played) %>%
      arrange(team, gameday) %>%
      group_by(team) %>%
      mutate(result = win,
             games = pmin(row_number() - 1, gm_window),
             across(all_of(count_cols), ~ roll_prev(.x, gm_window))) %>%
      ungroup() %>%
      make_features() %>%
      filter(season >= gm_first_season) %>%
      std_season()
    
    to_matchups <- function(tr) {
      me  <- select(tr, game_id, season, week, game_type, location, team, opp, is_home, result, rest, opp_rest, all_of(std_feats))
      you <- select(tr, game_id, opp = team, all_of(std_feats))
      out <- inner_join(me, you, by = c("game_id", "opp"), suffix = c("", ".opp"))
      for (f in std_feats) out[[f]] <- out[[f]] - out[[paste0(f, ".opp")]]
      out %>%
        mutate(home = case_when(location == "Neutral" ~ 0, is_home == 1 ~ 1, TRUE ~ -1),
               rest_diff = coalesce(rest - opp_rest, 0)) %>%
        select(game_id, season, week, game_type, team, opp, win = result, home, rest_diff, all_of(std_feats))
    }
    gm_x <- c("home", "rest_diff", std_feats)
    
    matchups <- filter(to_matchups(team_roll), win != 0.5)
    
    # ---- UMAP of team-seasons -----------------------------------------------------------
    gm_playoff_teams <- gm_sched %>%
      filter(game_type != "REG") %>%
      select(season, home_team, away_team) %>%
      pivot_longer(-season, values_to = "team") %>%
      distinct(season, team) %>%
      mutate(made_playoffs = TRUE)
    
    team_season_std <- team_game %>%
      filter(played, game_type == "REG", season >= gm_first_season) %>%
      group_by(team, season) %>%
      summarise(games = n(), across(all_of(count_cols), ~ sum(.x, na.rm = TRUE)), .groups = "drop") %>%
      make_features() %>%
      std_season() %>%
      left_join(gm_playoff_teams, by = c("season", "team")) %>%
      mutate(made_playoffs = case_when(season == gm_sim_season ~ "season in progress",
                                       made_playoffs %in% TRUE ~ "made playoffs",
                                       TRUE ~ "missed playoffs"))
    set.seed(1)
    team_std_emb <- umap(as.matrix(team_season_std[std_feats]), n_neighbors = 15, min_dist = 0.1)
    team_season_std <- mutate(team_season_std, umap1 = team_std_emb[, 1], umap2 = team_std_emb[, 2])
    
    gm_sb_winners <- gm_sched %>%
      filter(game_type == "SB", !is.na(result)) %>%
      transmute(season,
                team = if_else(home_score > away_score, home_team, away_team),
                sb_winner = TRUE)
    
    team_season_std <- team_season_std %>%
      left_join(gm_sb_winners, by = c("season", "team")) %>%
      mutate(sb_winner = coalesce(sb_winner, FALSE))
    
    # ---- Choosing the model -------------------------------------------------------------
    fit_gm <- function(df, type) {
      X <- as.matrix(df[gm_x]); y <- df$win
      folds <- as.integer(factor(df$season))
      switch(type,
             logistic = glm(win ~ ., family = binomial, data = df[c("win", gm_x)]),
             lasso    = cv.glmnet(X, y, family = "binomial", alpha = 1, foldid = folds),
             ridge    = cv.glmnet(X, y, family = "binomial", alpha = 0, foldid = folds),
             forest   = ranger(factor(win) ~ ., data = df[c("win", gm_x)], probability = TRUE,
                               num.trees = 500, min.node.size = 25, importance = "permutation", seed = 1))
    }
    
    predict_gm <- function(fit, df) {
      if (inherits(fit, "glm"))       return(unname(predict(fit, df, type = "response")))
      if (inherits(fit, "cv.glmnet")) return(as.numeric(predict(fit, as.matrix(df[gm_x]), s = "lambda.min", type = "response")))
      predict(fit, df)$predictions[, "1"]
    }
    
    game_probs <- function(fit, df) {
      df %>%
        mutate(p_raw = predict_gm(fit, df)) %>%
        group_by(game_id) %>%
        mutate(p = (p_raw + (1 - rev(p_raw))) / 2) %>%
        ungroup() %>%
        filter(home >= 0) %>%
        filter(!duplicated(game_id))
    }
    
    score_probs <- function(g) {
      r <- rank(g$p); n1 <- sum(g$win == 1); n0 <- sum(g$win == 0)
      tibble(games    = nrow(g),
             accuracy = mean((g$p > 0.5) == (g$win == 1)),
             log_loss = -mean(g$win * log(g$p) + (1 - g$win) * log(1 - g$p)),
             brier    = mean((g$p - g$win)^2),
             auc      = (sum(r[g$win == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0))
    }
    
    gm_types    <- c("logistic", "lasso", "ridge", "forest")
    gm_fit_part <- filter(matchups, season %in% setdiff(gm_train_years, gm_valid_years))
    gm_valid    <- filter(matchups, season %in% gm_valid_years)
    
    gm_compare <- bind_rows(lapply(gm_types, function(t)
      score_probs(game_probs(fit_gm(gm_fit_part, t), gm_valid)) %>% mutate(model = t, .before = 1)))
    
    valid_games <- gm_valid %>% filter(home >= 0) %>% filter(!duplicated(game_id)) %>%
      left_join(select(gm_sched, game_id, spread_line), by = "game_id")
    gm_baselines <- tibble(model = c("always pick home team", "always pick betting favorite"),
                           accuracy = c(mean(valid_games$win[valid_games$home == 1]),
                                        mean((valid_games$spread_line > 0) == (valid_games$win == 1), na.rm = TRUE)))
    
    gm_best_type <- gm_compare$model[which.min(gm_compare$log_loss)]
    gm_fit  <- fit_gm(filter(matchups, season %in% gm_train_years), gm_best_type)
    gm_2026 <- game_probs(gm_fit, filter(matchups, season == gm_sim_season))
    
    gm_weights <- if (inherits(gm_fit, "cv.glmnet")) {
      cf <- coef(gm_fit, s = "lambda.min"); tibble(variable = rownames(cf), weight = as.numeric(cf))
    } else if (inherits(gm_fit, "glm")) {
      tibble(variable = names(coef(gm_fit)), weight = unname(coef(gm_fit)))
    } else {
      tibble(variable = names(gm_fit$variable.importance), weight = gm_fit$variable.importance)
    }
    gm_weights <- gm_weights %>% filter(variable != "(Intercept)") %>% mutate(variable = sub("^std_", "", variable))
    
    # ---- 2026 simulation ----------------------------------------------------------------
    gm_teams <- load_teams() %>%
      select(team = team_abbr, conf = team_conf, division = team_division) %>%
      arrange(team)
    tm <- gm_teams$team
    
    gm_now <- team_game %>%
      filter(played) %>%
      arrange(team, gameday) %>%
      group_by(team) %>%
      slice_tail(n = gm_window) %>%
      summarise(games = n(), across(all_of(count_cols), ~ sum(.x, na.rm = TRUE)), .groups = "drop") %>%
      mutate(season = gm_sim_season) %>%
      make_features() %>%
      std_season(ref = filter(team_roll, season == gm_sim_season)) %>%
      arrange(match(team, tm))
    
    pair_probs <- function(home) {
      g <- expand.grid(a = seq_along(tm), b = seq_along(tm))
      df <- as.data.frame(as.matrix(gm_now[g$a, std_feats]) - as.matrix(gm_now[g$b, std_feats]))
      df$home <- home; df$rest_diff <- 0
      matrix(predict_gm(gm_fit, df), length(tm), dimnames = list(tm, tm))
    }
    P_home    <- (pair_probs(1) + 1 - t(pair_probs(-1))) / 2
    P_neutral <- (pair_probs(0) + 1 - t(pair_probs(0))) / 2
    
    gm_rating <- tibble(team = tm, rating = (rowSums(P_neutral) - diag(P_neutral)) / (length(tm) - 1)) %>%
      left_join(gm_teams, by = "team")
    
    gm_left <- gm_sched %>%
      filter(season == gm_sim_season, game_type == "REG", is.na(result)) %>%
      mutate(h = match(home_team, tm), a = match(away_team, tm))
    side <- function(sign) {
      df <- as.data.frame(sign * (as.matrix(gm_now[gm_left$h, std_feats]) - as.matrix(gm_now[gm_left$a, std_feats])))
      df$home <- sign * if_else(gm_left$location == "Neutral", 0, 1)
      df$rest_diff <- sign * coalesce(gm_left$home_rest - gm_left$away_rest, 0)
      df
    }
    gm_left$p_home <- (predict_gm(gm_fit, side(1)) + 1 - predict_gm(gm_fit, side(-1))) / 2
    
    gm_record <- team_game %>%
      filter(season == gm_sim_season, game_type == "REG", played) %>%
      group_by(team) %>%
      summarise(w = sum(win == 1), l = sum(win == 0), t = sum(win == 0.5), .groups = "drop")
    cur_wins <- with(gm_record, (w + 0.5 * t)[match(tm, team)])
    
    set.seed(2026)
    home_won <- matrix(runif(nrow(gm_left) * gm_n_sims), nrow(gm_left)) < gm_left$p_home
    H <- outer(gm_left$h, seq_along(tm), "==") * 1
    A <- outer(gm_left$a, seq_along(tm), "==") * 1
    sim_wins <- cur_wins + t(H) %*% home_won + t(A) %*% (!home_won)
    sim_key  <- sim_wins + matrix(runif(length(sim_wins), 0, 0.01), nrow(sim_wins))
    
    seed_conference <- function(key, conf_name) {
      ci <- which(gm_teams$conf == conf_name)
      dw <- sapply(split(ci, gm_teams$division[ci]), function(ix) ix[which.max(key[ix])])
      dw <- dw[order(-key[dw])]
      wc <- setdiff(ci, dw); wc <- wc[order(-key[wc])][1:3]
      c(dw, wc)
    }
    
    play_game <- function(hi, lo, P) if (runif(1) < P[hi, lo]) hi else lo
    play_conf <- function(s) {
      wc  <- c(play_game(s[2], s[7], P_home), play_game(s[3], s[6], P_home), play_game(s[4], s[5], P_home))
      div <- c(s[1], wc); div <- div[order(match(div, s))]
      cf  <- c(play_game(div[1], div[4], P_home), play_game(div[2], div[3], P_home))
      cf  <- cf[order(match(cf, s))]
      list(div = div, conf = cf, champ = play_game(cf[1], cf[2], P_home))
    }
    sim_bracket <- function(afc, nfc) {
      a <- play_conf(afc); n <- play_conf(nfc)
      list(div = c(a$div, n$div), conf = c(a$conf, n$conf), sb = c(a$champ, n$champ),
           win = play_game(a$champ, n$champ, P_neutral))
    }
    tally <- function(res) {
      share <- function(k) tabulate(unlist(lapply(res, `[[`, k)), length(tm)) / length(res)
      tibble(team = tm, divisional = share("div"), conf_title_game = share("conf"),
             super_bowl = share("sb"), champion = share("win"))
    }
    
    fields   <- lapply(seq_len(gm_n_sims), function(i)
      list(afc = seed_conference(sim_key[, i], "AFC"), nfc = seed_conference(sim_key[, i], "NFC")))
    full_res <- lapply(fields, function(f) sim_bracket(f$afc, f$nfc))
    share_of <- function(pick) tabulate(unlist(lapply(fields, pick)), length(tm)) / gm_n_sims
    
    gm_outlook <- gm_teams %>%
      mutate(record     = with(gm_record, paste0(w, "-", l, if_else(t > 0, paste0("-", t), "")))[match(team, gm_record$team)],
             proj_wins  = rowMeans(sim_wins),
             playoffs   = share_of(function(f) c(f$afc, f$nfc)),
             div_title  = share_of(function(f) c(f$afc[1:4], f$nfc[1:4])),
             top_seed   = share_of(function(f) c(f$afc[1], f$nfc[1])),
             sb_win_all_sims = tally(full_res)$champion) %>%
      left_join(select(gm_rating, team, rating), by = "team") %>%
      arrange(conf, desc(playoffs), desc(proj_wins))
    
    # ---- Projected bracket ("if the playoffs started today") ----------------------------
    proj_field <- function(conf_name) {
      o  <- filter(gm_outlook, conf == conf_name)
      dw <- o %>% group_by(division) %>% slice_max(div_title, n = 1, with_ties = FALSE) %>% ungroup() %>% arrange(desc(proj_wins))
      wc <- o %>% filter(!team %in% dw$team) %>% slice_max(playoffs, n = 3, with_ties = FALSE) %>% arrange(desc(proj_wins))
      bind_rows(dw, wc) %>% mutate(seed = 1:7)
    }
    gm_field <- bind_rows(proj_field("AFC"), proj_field("NFC"))
    
    set.seed(1)
    fixed_res <- lapply(seq_len(gm_n_sims), function(i)
      sim_bracket(match(gm_field$team[gm_field$conf == "AFC"], tm), match(gm_field$team[gm_field$conf == "NFC"], tm)))
    
    gm_bracket <- gm_field %>%
      select(conf, seed, team, record, proj_wins) %>%
      left_join(tally(fixed_res), by = "team") %>%
      arrange(desc(champion))
    
    # ---- Everything the slides need -----------------------------------------------------
    list(
      counts      = list(plays = sum(team_game$plays, na.rm = TRUE),
                         games = n_distinct(team_game$game_id[team_game$played]),
                         team_seasons = nrow(team_season_std),
                         n_feats = length(std_feats)),
      window      = gm_window,
      n_sims      = gm_n_sims,
      train_years = gm_train_years,
      valid_years = gm_valid_years,
      compare     = gm_compare,
      baselines   = gm_baselines,
      best        = gm_best_type,
      test_2026   = score_probs(gm_2026),
      weights     = gm_weights,
      umap        = select(team_season_std, team, season, made_playoffs, sb_winner, umap1, umap2, std_win_rate),
      games_left  = nrow(gm_left),
      outlook     = gm_outlook,
      bracket     = gm_bracket
    )
  })
  saveRDS(will, will_cache)
}
