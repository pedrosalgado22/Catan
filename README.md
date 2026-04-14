# What drives winning in Catan?

An end-to-end data science project extracting, engineering, cleaning and modelling competitive patterns from 43,947 online Catan games, with the goal of understanding what drives winning the board game created in 1995, as well as attempting to predict game outcomes at different game horizons.

> **Scope:** This analysis targets **standard vanilla 4-player games with a 10 VP win condition** (the canonical competitive format). Expansions (Cities & Knights, Explorers & Pirates, etc) and games under different rules (different VP thresholds, player counts, bot players, gold tiles, friendly robber, non-standard karma or discard rules) were identified and excluded during cleaning.

---

![Image](https://github.com/user-attachments/assets/6ae03100-bbea-4f8e-a38f-2e03e7d70686)

---

## Research Question

*What drives winning in Catan — and how accurately can we predict the winner from the game state at 50%, 75%, and the end of the game?*

The project is structured around three interconnected goals:

1. **General data exploration/visualization** — Understand the basic statistical patterns around winning. Since Catan is such a personal, subjective, and volatile game, a main focus of this project was placed on effective data visualization. There is no single recipe to win, and everyone's strategy is personal. This project recognizes that Catan is too unpredictable, personal and different game to game for a simple list of top features to be useful. Instead, the priority was on providing fun, easy to read visualizations that everyone can take and apply to their own strategies. At the end of the day, Catan is a board game whose fun comes from its always different landscape, and this project recognizes its place as such.
2. **Win driver analysis** — Identify and quantify which game features are the main structural drivers of a win.
3. **Predictive modelling** — Construct models that attempt to minimize the variance remaining at 50% and 75% of the game and sucessfully predict the winner.

---

## Repository Contents

| File | Description |
|---|---|
| `jsonstructure.ipynb` | Raw JSON schema exploration and mapping |
| `jsonextraction.ipynb` | Full extraction pipeline  |
| `parquetcleaning.ipynb` | 66-check coherence audit, validation, and cleaning |
| `catan_50model.ipynb` | EDA, feature engineering, and winner prediction at 50% game completion |
| `catan_75model.ipynb` | EDA, feature engineering, and winner prediction at 75% game completion |
| `catan_101model.ipynb` | End-game prediction and feature attribution — what variables most predict winning |
| `catan_complete.parquet` | Full extracted dataset: output of `jsonextraction.ipynb` |
| `catan_cleaned.parquet` | Final clean dataset ready for analysis |

---

## Data Source

- **Origin:** [github.com/Catan-data/dataset](https://github.com/Catan-data/dataset), with 43,947 anonymised four-player games from Colonist.io
- **Format:** One JSON file per game (~6.9 GB uncompressed)
- **Privacy:** Fully anonymised: no usernames, no user IDs, no country codes; player colours, all game events, and board states preserved

```bash
tar -xzf games.tar.gz
# produces games/ with 43,947 JSON files
```

This project does not redistribute the raw data. Download from the source and point the extraction notebook at your local `games/` folder.

Each game JSON contains: `playerUserStates` (anonymised player info), `playOrder` (turn order by colour), `gameSettings` (configuration), and `eventHistory` (full event log, end-game state, turn count, and initial board state including map layout).

---

## Dataset

Each row represents **one player in one game**. The final clean dataset contains **161,604 rows across 40,413 games** and **147 variables** per row.

| | Before Cleaning | After Cleaning |
|---|---|---|
| Rows | 171,402 | 161,604 |
| Games | 43,947 | 40,413 |
| Dropped | — | ~7,800 rows / ~3,500 games |


### Variables (147)

The **Level** column indicates whether a variable is identical for all four players in a game (Game) or varies per player (Player).

| # | Variable | Description | Level |
|---|---|---|---|
| 1 | `game_id` | Unique game identifier | Game |
| 2 | `start_time` | Game start timestamp | Game |
| 3 | `total_turns` | Total number of turns in the game | Game |
| 4 | `game_duration_ms` | Game duration in milliseconds | Game |
| 5 | `victory_points_to_win` | VP threshold to win (always 10 after cleaning) | Game |
| 6 | `max_players` | Maximum players allowed in lobby (always 4 after cleaning) | Game |
| 7 | `game_speed` | Game speed setting (int enum) | Game |
| 8 | `bot_speed` | Bot action speed setting (int enum) | Game |
| 9 | `game_type` | Game mode type (int enum) | Game |
| 10 | `is_ranked` | Whether game affects ELO ranking (bool) | Game |
| 11 | `is_discord` | Whether game was played via Discord (bool) | Game |
| 12 | `friendly_robber` | Robber cannot target players with ≤2 VP (always False after cleaning) | Game |
| 13 | `card_discard_limit` | Cards held before forced discard on 7 (always 7 after cleaning) | Game |
| 14 | `karma_active` | Whether karma system is active (always True after cleaning) | Game |
| 15 | `player_id` | Player color key from `endGameState` (1/2/3/5 etc.) | Player |
| 16 | `player_color` | Color integer: 1=Blue, 2=Red, 3=Orange, 4=Brown, 5=White, 6=Green, 9=Cyan, 11=Purple | Player |
| 17 | `player_color_name` | Player color as string | Player |
| 18 | `is_bot` | Whether player is a bot (always False after cleaning) | Player |
| 19 | `database_icon` | Player avatar icon ID | Player |
| 20 | `play_order_position` | Turn order position 1–4 (1=first) | Player |
| 21 | `rank` | Final rank (1=winner, 4=last) | Player |
| 22 | `winner` | Whether this player won (bool) | Player |
| 23 | `vp_settlements` | Settlements on board at game end (1 VP each) | Player |
| 24 | `vp_cities` | Cities on board at game end (2 VP each) | Player |
| 25 | `vp_dev_cards` | VP dev cards held at game end (1 VP each) — VP key 2 | Player |
| 26 | `vp_largest_army` | Held Largest Army at end (0/1, worth 2 VP) — VP key 3 | Player |
| 27 | `vp_longest_road` | Held Longest Road at end (0/1, worth 2 VP) — VP key 4 | Player |
| 28 | `dev_cards_used` | Total development cards played | Player |
| 29 | `dev_cards_bought` | Total development cards purchased | Player |
| 30 | `resources_used` | Total resource cards spent | Player |
| 31 | `proposed_trades` | All trade proposals made — includes failed/rejected, bank and player | Player |
| 32 | `successful_trades` | Player-to-player trades completed as proposer — excludes bank trades | Player |
| 33 | `resource_income_blocked` | Times robber blocked resource income | Player |
| 34 | `trade_loss` | Resources lost through trades | Player |
| 35 | `gold_income` | Resources gained from gold tiles (always 0 after cleaning) | Player |
| 36 | `dev_card_loss` | Resources spent buying dev cards | Player |
| 37 | `robbing_loss` | Resources lost to robber/knight | Player |
| 38 | `rolling_loss` | Resources lost to 7 being rolled (discard) | Player |
| 39 | `trade_income` | Resources gained through trades | Player |
| 40 | `dev_card_income` | Resources gained from dev cards (YoP/Monopoly) | Player |
| 41 | `robbing_income` | Resources gained by using robber/knight | Player |
| 42 | `rolling_income` | Resources gained from dice rolls | Player |
| 43 | `total_resource_loss` | Total resources lost (all sources) | Player |
| 44 | `total_resource_score` | Net resource score (income − loss) | Player |
| 45 | `total_resource_income` | Total resources gained (all sources) | Player |
| 46 | `dice_count_2` | Times a 2 was rolled this game | Game |
| 47 | `dice_count_3` | Times a 3 was rolled this game | Game |
| 48 | `dice_count_4` | Times a 4 was rolled this game | Game |
| 49 | `dice_count_5` | Times a 5 was rolled this game | Game |
| 50 | `dice_count_6` | Times a 6 was rolled this game | Game |
| 51 | `dice_count_7` | Times a 7 was rolled this game | Game |
| 52 | `dice_count_8` | Times an 8 was rolled this game | Game |
| 53 | `dice_count_9` | Times a 9 was rolled this game | Game |
| 54 | `dice_count_10` | Times a 10 was rolled this game | Game |
| 55 | `dice_count_11` | Times an 11 was rolled this game | Game |
| 56 | `dice_count_12` | Times a 12 was rolled this game | Game |
| 57 | `total_brick_drawn` | Total brick drawn from bank this game (dice + trades + YoP) | Game |
| 58 | `total_wool_drawn` | Total wool drawn from bank this game | Game |
| 59 | `total_grain_drawn` | Total grain drawn from bank this game | Game |
| 60 | `total_ore_drawn` | Total ore drawn from bank this game | Game |
| 61 | `total_lumber_drawn` | Total lumber drawn from bank this game | Game |
| 62 | `total_dev_cards_drawn` | Total dev cards drawn from bank this game | Game |
| 63 | `total_knights_in_game` | Knight cards drawn this game | Game |
| 64 | `total_vp_cards_in_game` | VP dev cards drawn this game | Game |
| 65 | `total_monopoly_in_game` | Monopoly cards drawn this game | Game |
| 66 | `total_road_building_in_game` | Road Building cards drawn this game | Game |
| 67 | `total_year_of_plenty_in_game` | Year of Plenty cards drawn this game | Game |
| 68 | `events_settlements_built` | Total settlements placed (setup + mid-game) | Player |
| 69 | `events_cities_built` | Cities placed | Player |
| 70 | `events_roads_built` | Total roads placed (setup + mid-game) | Player |
| 71 | `events_first_city_turn` | Turn number of first city built (−1 if never) | Player |
| 72 | `events_bank_trades` | Times player traded with bank/port | Player |
| 73 | `events_player_trades` | Times player traded with another player as proposer  | Player |
| 74 | `events_knights_played` | Knight cards played | Player |
| 75 | `events_vp_cards_played` | VP cards revealed  | Player |
| 76 | `events_monopoly_played` | Monopoly cards played | Player |
| 77 | `events_road_building_played` | Road Building cards played | Player |
| 78 | `events_year_of_plenty_played` | Year of Plenty cards played | Player |
| 79 | `events_robber_moved` | Times robber was moved this game | Game |
| 80 | `events_times_discarded` | Times player discarded cards on 7 | Player |
| 81 | `starting_settlement_1` | Corner ID of first starting settlement | Player |
| 82 | `starting_settlement_2` | Corner ID of second starting settlement | Player |
| 83 | `starting_pip_score` | Sum of pip values of all adjacent starting tiles across both settlements | Player |
| 84 | `starting_resource_diversity` | Count of unique resources adjacent to starting settlements | Player |
| 85 | `has_lumber_start` | Access to lumber at start (bool) | Player |
| 86 | `has_brick_start` | Access to brick at start (bool) | Player |
| 87 | `has_ore_start` | Access to ore at start (bool) | Player |
| 88 | `has_grain_start` | Access to grain at start (bool) | Player |
| 89 | `has_wool_start` | Access to wool at start (bool) | Player |
| 90 | `has_road_resources` | Has both lumber AND brick at start (bool) | Player |
| 91 | `has_city_resources` | Has both ore AND grain at start (bool) | Player |
| 92 | `vp_total` | settlements×1 + cities×2 + vp_cards×1 + army×2 + road×2 | Player |
| 93 | `achieved_largest_army` | Player held Largest Army at game end (bool) — empirically identical to `vp_largest_army` in clean dataset | Player |
| 94 | `achieved_longest_road` | Player held Longest Road at game end (bool) — empirically identical to `vp_longest_road` in clean dataset | Player |
| 95 | `dev_card_efficiency` | `dev_cards_used / dev_cards_bought` (ratio 0–1) | Player |
| 96 | `trade_success_rate` | `successful_trades / proposed_trades` (ratio 0–1) | Player |
| 97 | `seven_ratio` | `dice_count_7 / total_dice_rolls` (robber roll frequency) — game-level because dice are shared | Game |
| 98 | `income_per_turn` | `total_resource_income / total_turns` | Player |
| 99 | `vp_per_turn` | `vp_total / total_turns` (scoring pace) | Player |
| 100 | `resources_per_city` | `rolling_income / (vp_cities + 1)`  | Player |
| 101 | `income_rank_in_game` | Rank by `total_resource_income` within game (1=highest) | Player |
| 102 | `vp_rank_in_game` | Rank by `vp_total` within game (1=highest) | Player |
| 103 | `starting_pip_score_1` | Pip score of first starting settlement | Player |
| 104 | `starting_pip_score_2` | Pip score of second starting settlement | Player |
| 105 | `first_to_city` | First player in game to build a city (bool)  | Player |
| 106 | `player_brick_drawn` | Brick from dice rolls + starting settlements | Player |
| 107 | `player_wool_drawn` | Wool from dice rolls + starting settlements | Player |
| 108 | `player_grain_drawn` | Grain from dice rolls + starting settlements | Player |
| 109 | `player_ore_drawn` | Ore from dice rolls + starting settlements | Player |
| 110 | `player_lumber_drawn` | Lumber from dice rolls + starting settlements | Player |
| 111 | `player_brick_from_trades` | Brick from bank/port trades + Year of Plenty | Player |
| 112 | `player_wool_from_trades` | Wool from bank/port trades + Year of Plenty | Player |
| 113 | `player_grain_from_trades` | Grain from bank/port trades + Year of Plenty | Player |
| 114 | `player_ore_from_trades` | Ore from bank/port trades + Year of Plenty | Player |
| 115 | `player_lumber_from_trades` | Lumber from bank/port trades + Year of Plenty | Player |
| 116 | `player_brick_total_from_bank` | Total brick from bank (dice + setup + trades + YoP). Verified: sum across all players per game equals `total_brick_drawn` in all games. | Player |
| 117 | `player_wool_total_from_bank` | Total wool from bank | Player |
| 118 | `player_grain_total_from_bank` | Total grain from bank | Player |
| 119 | `player_ore_total_from_bank` | Total ore from bank | Player |
| 120 | `player_lumber_total_from_bank` | Total lumber from bank | Player |
| 121 | `first_to_longest_road` | First player to claim Longest Road (bool) | Player |
| 122 | `first_to_largest_army` | First player to claim Largest Army (bool) | Player |
| 123 | `settlements_at_25pct` | Active settlements at 25% of game (net of city upgrades) | Player |
| 124 | `cities_at_25pct` | Cities on board at 25% | Player |
| 125 | `has_longest_road_at_25pct` | Holds Longest Road at 25% (bool) | Player |
| 126 | `has_largest_army_at_25pct` | Holds Largest Army at 25% (bool) | Player |
| 127 | `dev_vps_at_25pct` | VP dev cards held at 25% | Player |
| 128 | `vp_at_25pct` | VP at 25%: settlements+cities+LR+LA+dev_vps | Player |
| 129 | `is_leading_at_25pct` | Highest VP at 25% (bool; if tie → both True) | Player |
| 130 | `settlements_at_50pct` | Active settlements at 50% | Player |
| 131 | `cities_at_50pct` | Cities at 50% | Player |
| 132 | `has_longest_road_at_50pct` | Holds Longest Road at 50% (bool) | Player |
| 133 | `has_largest_army_at_50pct` | Holds Largest Army at 50% (bool) | Player |
| 134 | `dev_vps_at_50pct` | VP dev cards held at 50% | Player |
| 135 | `vp_at_50pct` | VP at 50%: settlements+cities+LR+LA+dev_vps | Player |
| 136 | `is_leading_at_50pct` | Highest VP at 50% (bool; if tie → both True) | Player |
| 137 | `settlements_at_75pct` | Active settlements at 75% | Player |
| 138 | `cities_at_75pct` | Cities at 75% | Player |
| 139 | `has_longest_road_at_75pct` | Holds Longest Road at 75% (bool) | Player |
| 140 | `has_largest_army_at_75pct` | Holds Largest Army at 75% (bool) | Player |
| 141 | `dev_vps_at_75pct` | VP dev cards held at 75% | Player |
| 142 | `vp_at_75pct` | VP at 75%: settlements+cities+LR+LA+dev_vps | Player |
| 143 | `is_leading_at_75pct` | Highest VP at 75% (bool; if tie → both True) | Player |
| 144 | `port_accesses_total` | Number of distinct ports accessed by player (0–9) | Player |
| 145 | `first_port_access_turn` | Turn when first port access was established (−1 if never) | Player |
| 146 | `has_port_access_at_50` | Player had established port access by the 50% mark (bool) | Player |
| 147 | `first_to_city_at_50` | First player to build a city and did so by the 50% mark (bool) | Player |


### Notes on specific variables:

1. `has_largest_army_at_25pct` and `has_longest_road_at_25pct` are technically player-level but are empirically near-zero variance (0.000023 and 0.000348 respectively) across the full clean dataset, as no player claims either achievement by the 25% mark in virtually any game. 

2. `achieved_largest_army` and `achieved_longest_road` were engineered as "ever held at any point" flags but validated on the full dataset: 0 cases of achieved=1 and vp=0 for either. In the clean dataset these are functionally end-game holder flags, not ever-held flags.

3. Several variables are constant across the entire dataset after cleaning: `victory_points_to_win` always 10, `max_players` always 4, `friendly_robber` always False, `karma_active` always True, `card_discard_limit` always 7, `is_bot` always False, `gold_income` always 0.

4. **VP formula** across all snapshots and end game: `settlements×1 + cities×2 + longest_road×2 + largest_army×2 + dev_vp_cards×1`.

5. **Starting position pip scores** follow standard Catan probabilities (6/8 = 5 pips, 5/9 = 4, 4/10 = 3, 3/11 = 2, 2/12 = 1, 7 = 0). Corner adjacency geometry uses (x, y, z): z=0 adjacent to (x,y), (x+1,y), (x,y+1); z=1 adjacent to (x,y), (x−1,y+1), (x,y+1). Individual pip scores per settlement computed separately and merged back.

6. **Snapshot computation** fires at `completedTurns ≥ floor(totalTurns × pct)` via full event log replay. Longest Road: ≥5 roads required, first-claimer-retains-on-tie, validated vs end-game. Largest Army: ≥3 knights AND strictly more than all other players, first-claimer-retains-on-tie, validated 100% vs end-game. VP dev cards tracked via `victoryPointsState` key "2" — server-side count as cards are bought not when revealed; monotonically non-decreasing; validated 100%. In the board game, these cards might not be revealed when obtained. However, they were counted as a victory point the moment obtained by the player in this analysis.

7. **Port access** sourced from `portEdgeStates` in `initialState.mapState`. 9 ports per game: 4× generic 3:1, one each of brick/grain/ore/lumber/wool 2:1. Port edges mapped to 2 endpoint corners via `edge_to_corners` — adjacency rules derived empirically from 895 setup pairs with 0 errors. 1,188/1,188 port edges validated.

### Data Quirks and limitations

1. **`rolling_income` inconsistency:** 88% of players: diff = +3 vs `player_X_drawn`; 12%: diff = 0. In some games the starting resources before the first dice roll were counted as `rolling_income` while in others they were not. That explains the +3 difference (the 3 starting cards). Server/game-version difference, not a code bug.

2. **`player_X_drawn` naming:** Only covers dice production + starting resources (type 47 events). Gap with `total_X_drawn` explained by type 116 + type 21 events.

3. **Dev card enum 10:** Never appears — only enum 11 is used for knights. Likely to be related to non-vanilla versions, harmless.

4. **Dev card label swap:** Enums 12 and 13 were mislabelled in source, as the standard deck has 5 VP cards and 2 monopoly cards but raw counts were reversed in the original metadata description; Column names swapped to correct.

5. **Incomplete Metadata:** The lack of information regarding not only type events but specifically the difference in version being played and/or expansion used made the extraction and cohesion validations harder than originally believed. Not only are these informations not originally present but the variable `game_type` does not do a good job with the clear border between different games. For example, the remaining games ( which adhere to all vanilla rules) have 4 different `game_type` values: 6,5,3,8. Not only that, but the majority of games deemed uncoherent for the current objetive and dropped also belonged to these `game_type`. The lack of clarity for vanilla games vs others made the process more tedious than originally considered.


## Methodology

### Stage 1 — JSON Schema Exploration (`jsonstructure.ipynb`)

Before extraction, the raw JSON structure was fully mapped and documented: the nested hierarchy of `playerUserStates`, `playOrder`, `gameSettings`, and `eventHistory`; all event type codes and their meanings; piece enums (road, settlement, city); resource enums (brick, wool, grain, ore, lumber); dev card enums; board coordinate systems (hex, corner, edge); VP dictionary structure; and pip values per dice number. This stage is purely a reference and schema map.

---

### Stage 2 — Feature Extraction (`jsonextraction.ipynb`)

The extraction pipeline parses every game JSON and produces one row per player per game. The entire pipeline is event-replay based.

**`parse_events`** counts buildings by phase and piece type, dev cards played by type, completed trades distinguished from proposals using the correct event types, discard events, and robber moves.

**`get_starting_settlements`**, **`get_adjacent_tiles`**, and **`get_starting_position_features`** locate the first two settlements per player, compute pip score via hex corner adjacency geometry, count unique resource access, and set per-resource and combination access flags.

**`extract_new_features`** tracks each resource independently across three event streams — type 47 (dice/setup production), type 116 (bank/port trades), type 21 (Year of Plenty) — and records first-to achievement flags from type 66 events.

**`extract_snapshots`** replays the full event log computing board state at 25%, 50%, and 75% of total turns.

**`extract_port_features`** maps port edges to corner IDs and replays events to detect settlements/cities on port corners.

 **`extract_pip_per_settlement`** computes individual pip scores per starting settlement separately and merges back.

Per-player engineered features (dev card efficiency, trade success rate, seven ratio, income per turn, VP per turn, resources per city) computed inline. Within-game income and VP ranks added post-aggregation. Output saved to `catan_complete.parquet`.

*See `jsonextraction.ipynb` for additional information.*


---

### Stage 3 — Data Cleaning & Validation (`parquetcleaning.ipynb`)

**66 distinct coherence checks** spanning across data quality and missingness, resource income tracking, VP progression and snapshot monotonicity, achievement validity, building constraints, dev card constraints, income breakdown identity, game completion and winner consistency, game settings consistency, starting position validity, VP snapshot reconstruction at all three horizons, gameplay boundary constraints, data label validation (where the monopoly/VP label swap was caught and corrected), and feature engineering validity.

The dataset contained no missing values for coherent games. Regarding statistical treatments such as outlier or skewness corrections, the predictive variables across the three models are mainly comprised of discrete distributions, so no additional treatments beyond cohesion checks were applied. Since tree-based models were chosen, which split on rank order rather than magnitude, and SHAP results displayed no concerning signs, the original strategy was maintained.


Some features like `has_port_access_at_50` and `first_to_city_at_50` were engineered during cleaning.


### Validation Summary

| Check | Result |
|---|---|
| Building identity: `events_settlements_built == vp_settlements + events_cities_built` | ✓ |
| `successful_trades == events_player_trades` | ✓ |
| `player_X_total_from_bank` sum == `total_X_drawn` per game (all 5 resources) | ✓ |
| Snapshot Longest Road vs. end-game | ✓ |
| Snapshot Largest Army vs. end-game | ✓ |
| `achieved_longest_road` vs `vp_longest_road` mismatches | ✓ |
| `achieved_largest_army` vs `vp_largest_army` mismatches | ✓ |
| Winner uniqueness | ✓ |
| VP total formula reconstruction | ✓ |
| Dev cards used ≤ bought, knights played ≤ dev cards bought | ✓ |
| Cities ≤ 4, roads ≤ 15, total dev cards ≤ 25 per game | ✓ |
| Port edge and corner mapping | ✓ |
| Resource stats and activity stats internal consistency | ✓ |

*See `parquetcleaning.ipynb` for additional information.*


---

## Evaluation Metric — Game-Level Accuracy

> Standard accuracy, precision, and recall are not appropriate evaluation tools for these algorithms and this is worth stating clearly before any model results.

The class imbalance is structural, with always one and ONLY one winner per `game_id`. A model predicting every player as a loser achieves ~75% row-level accuracy with zero useful information.

**Thus, the metric used throughout this project is game-level accuracy.** For every `game_id`, the model is forced to make exactly one and only one winner prediction: it assigns a predicted probability of winning to each of the four players, then picks the highest as its prediction. A custom `strict_game_top1_scorer` implements this and is passed directly into all `RandomizedSearchCV` and `cross_val_score` calls. The models are tuned and evaluated against this metric, not row-level accuracy.

The models' goal is to consistently place the true winner at the top of the probability ordering within each group of four players. Row-level precision, recall, and F1 are computed separately for diagnostics purposes.



---

## Models — Overview Across All Three Horizons and Major Limitations




Obviously, comparing game-level accuracy at a snapshot point versus at the end of the game is akin to comparing apples and oranges. The models do not share the same purpose nor do they have access to anywhere near the same information. It must also be noted that despite the **end-game model** obviously accessing end-game information, the variables retained do not leak any direct VP count (see `catan_101_model.ipynb`).

However, the difference in results serves to highlight a major limitation of this project. As the main goal was always to understand the key drivers of winning in Catan (with the predictive algorithms idea emerging during extraction to add even more insight into those drivers) the extraction pipeline was built primarily as a tool to extract end-game variables, with very little information captured regarding the game state at the snapshot points.

As the **mid-point algorithms** were built, it became evident that they were nowhere close to the full predictive power of a purpose-built algorithm for this task, and that there was no way to meaningfully improve them without more data (see models below). Any iteration of this project attempting to build the most powerful predictive models at the **50% and 75% turn marks** should, at the very least, have access to the same version of features relative to their respective turn marks as the **end-game model** had. That is the major limitation of this project. A **data availability limitation, not a conceptual limitation of snapshot modelling**

A future improvement would primarily involve extracting the same data currently available at game end for the 50% and 75% counterparts. This will be a considerably more complicated challenge, as many of the features present in the original, unprocessed dataset (from which a portion of this one was derived) are exclusively end-game features, with all snapshot features requiring significantly more extraction effort.

> As such, all snapshot models should be viewed within their limitations: ineffective, far from their true predictive capacity, adding only minor inputs into the question of what drives winning in Catan.

---

## 50% Model (`catan_50model.ipynb`)


Catan is a game of heavy variance where every single resource earned is dictated by dice rolls, which by themselves have significant variance throughout the game: it is practically tradition to play a game where a number with a high pip just refuses to be rolled for a large portion of the turns, leaving players with the impression that somehow a 4 is more valuable than a 9 (and the certainty that this will hold as such for the remainder of the game). Not only that, but the first-place player throughout the game is almost always going to be (successfully) targeted by other players, whether by using the robber on them, targeting their volatile achievements (roads, army), or imposing trade embargos. Thus, predicting a game of Catan at different snapshots will always be a complicated task, where the goal is defined as reducing variance as much as possible in a game built by it.

The graph below is a clear example of that, where the leader at the 50% mark (defined as the first to reach the maximum VP recorded at the time) only wins 34.04% of the time. Even when enlarging the possibility to ties (meaning that if all 4 players were tied for Victory Points, that still would count as the leader winning), they still only win 58.21% of the time.

---

<img width="1104" height="515" alt="Image" src="https://github.com/user-attachments/assets/77bb3f8c-9e51-4a50-a94e-ef0c8e81607d" />

---

### Baselines — 50% Model

Therefore, any baseline for the model should take into account the obvious predictor: who is currently leading?

| Baseline | Accuracy |
|---|---|
| Random (1 of 4 players) | 25.00% |
| Leader at 50% wins the game | 34.04% |
| Any tied max-VP player at 50% wins | 58.21% * |


The 58.21% figure is an obviously misleading benchmark, as it counts any tied leader winning as correct. Unfortunately, the model does not have the same privilege, as it is only allowed one winner per `game_id`. Therefore, we can probably pinpoint some realistic accuracy marks for our model to rest between 34% and 58%, where 34% would be the model's success rate if it relied solely on its main predictor (minimum baseline) and 58% would be the model's game-level accuracy if it achieved 100% accuracy when deciphering ties at the half-game mark.

The working feature set was reduced from 147 to 40 columns, maintaining core identifiers, starting position features, 25% and 50% snapshots, and key engineered features including port access and first-to-city flags. The dataset was separated in train and test subsets using `GroupShuffleSplit` (80/20), separating by `game_id`, with some exploratory data analysis and data preprocessing done before modelling.


### Data Transformation — 50% Model

A `FeatureEngineer` class was created, engineering new variables to increase predictive power such as: leader VP at 25% and 50% checkpoints, VP difference from leader at each checkpoint, trajectory deltas between checkpoints (VP gain, settlement gain, city gain, dev VP gain), gap-closing metric, full resource coverage at start, city ratio, city ratio gain, and lead status change between checkpoints.

Afterwards, two additional classes were created: one to convert boolean variables into binaries, and another to standardize all data excluding `game_id`, `winner`, and any binary columns. A pipeline was assembled with the three classes, and both subsets were then fitted through it (see `catan_50_model.ipynb` for additional information).


### Models & Tuning — 50% Model

Tree-based models were deemed the right family for this data. This feature set is a mix of binary flags, ordinal integers with a few continuous variables. Trees make no distributional assumptions and handle all of these identically by splitting on thresholds. Non-linear interactions between variables are captured automatically without manual engineering.

Thus, four classifiers were implemented: **Random Forest**, **Extra Trees**, **XGBoost** and **Logistic Regression**, with Logistic Regression chosen to provide a different perspective as a parametric, linear model. Hyperparameter tuning was done to all models via `RandomizedSearchCV` using the game-level scorer as the target.

### Results — 50% Model

| Model | Game-Level CV Accuracy |
|---|---|
| Random Forest | 39.21% |
| Extra Trees | 39.21% |
| Logistic Regression | 39.24% |
| XGBoost | 39.85% |

The spread across four architecturally distinct families is around **0.6 percentage points**, a near-identical convergence that is itself a key finding.

After the lackluster results for the base models additional strategies to augment accuracy were tested, such as ensemble and OOF Stacking. XGBoost, as the best model, was then tested on the Test set, achieving a Game-level single-winner accuracy of 40.38%

| Ensemble | Test Accuracy |
|---|---|
| Hard Voting | 40.27% |
| Soft Voting | 40.26% |
| Weighted Soft Voting (RF=3, ET=3, XGB=5, LR=2) | 40.38% |
| OOF Stacking (meta Logistic Regression) | 40.47% |

Best result: **40.47%** — ~15.5 pp above the random baseline, ~6.5 pp above the VP-leader baseline.

Among the 4,811 games the best ensemble called incorrectly:

| True winner ranked | Games | Share |
|---|---|---|
| 2nd by probability | 2,125 | 44.2% |
| 3rd | 1,570 | 32.6% |
| 4th | 1,116 | 23.2% |

Looking at the cumulative correctiveness:

> Partial-credit formula used: Top1 + miss_rate*( (0.6)Rank2 + (0.3)Rank3 + (0.1)Rank4 )

---

<img width="1078" height="578" alt="Image" src="https://github.com/user-attachments/assets/e0da5106-4281-43fb-b9ab-1b778098a007" />


---


### Confusion Matrix — 50% Model

---

<img width="1578" height="488" alt="Image" src="https://github.com/user-attachments/assets/ffc3ee0b-0a04-4cfb-904b-ba72d25022bc" />

---

The confusion matrices for the main models show what was discussed early on in the introduction. At the 50% mark, the models are practically forced to pick a winner, displaying near-zero recall at the row level. Once again, this metric is not exactly important for this specific scenario, but it shows the amount of uncertainty and lack of information available for these models to confidently select winners, stemming from both the amount of variance and uncertainty left at the halfway point of a Catan game as well as the lack of enough data to reduce that same variance as much as possible. Basically, it displays what we already suspected earlier: Catan is an extremely hard game to predict at the halfway mark, and this amount of data is not enough to do it confidently.



### The Feature Ceiling — 50% Model

All four families, different ensembles with multiple combinations, calibration, stacking, and AI-assisted improvements such as feature engineering and OOF all converged at 39–40%. It did not matter the tools tried, features engineered, or data treatment strategies — all results hit the same wall. The model hit a **structural data ceiling**. The 100% model SHAP analysis would later confirm exactly why: the variables that predict winning the most are simply not available at the 50% snapshot.

---

<img width="1759" height="978" alt="Image" src="https://github.com/user-attachments/assets/abd57737-39ed-4ffc-9bdc-106c7e39103a" />

---

### Feature Importance — 50% Model

---

<img width="1780" height="611" alt="Image" src="https://github.com/user-attachments/assets/67b47b34-a868-45f9-9e6e-c9321887f304" />

---

One advantage of the lesser amount of data points available at the snapshot mark is that it significantly reduced the amount of multicollinearity when compared to the final model, allowing for a more immediate analysis of the built-in and permutation feature importance. As such, only starting pip 1 and 2 were dropped before feature analysis.

Built-in importance places `is_leading_at_50pct` at 0.47, nearly 5x the second feature, visually dominating the chart. In permutation importance, however, it drops to 4th or 5th. XGBoost built-in importance overweights binary flags that the tree uses as early high-level splits. The model uses the leading flag to divide the population early, but that does not mean it carries the most actual information. Permutation importance, measuring the real accuracy drop when the feature is removed, is the honest metric. `is_leading_at_50pct` matters, but as a summary of the real signals underneath it.

Despite similar values for feature importance, longest road holder showed almost twice as much permutation importance than army holder, one of the most interesting findings here, with all ensembles agreeing that road holder is on average 2x as important for game-level accuracy. This is not a complete truth, as roads are easier to capture early on. However, neither seem to hold that much weight, mainly when considering the 2 victory points given, which will comprise a large portion of their VP pool early on.

Cities are, without surprise, the leading important aspect, topping permutation importance and being the top feature after the VP-tied ones on built-in importance. The models attribute vast importance to the first city builder, meaning not only are cities important for winning but the sooner you build them the better positioned you are. More than just 2x the VP, the main reason for such importance early on is that cities in Catan multiply the amount of resources for a specific dice roll. A player who urbanises early sets the pace of the game and compounds their resources earlier than anyone else. This compounding resource accumulation is deemed by the models as one of the main predictors, beyond the 2 victory points that come with it. Thus, although such findings are to be expected, the models place a significant amount of importance on early city building when compared to any other game facet.

The models also attribute some non-negligible importance to `play_order_position`, with values between 0.0048 and 0.0071, with the permutation importance suggesting there is a real but modest effect of turn order on winning probability at the 50% mark.

Settlements at 50% are a signal of what you have not done. Given that settlements and cities have a correlation of −0.74 at the 50% snapshot, more settlements at 50% largely means fewer cities. The model is picking up that settlement count at this horizon is partly a proxy for not having urbanised yet. Wide vs. tall is a genuine strategic trade-off in Catan, and the models seem to prefer tall.

---

<img width="1779" height="611" alt="Image" src="https://github.com/user-attachments/assets/36c8ffa4-d721-4cfb-aab0-8a2fbf37427d" />

---

One interesting fact in line with everything so far: the maximum permutation accuracy drop here is 0.044 (4.4 pp). At the 100% model, there are 5 predictors alone with bigger permutation drops. That comparison summarises the entire 50% model limitation in one number. Every feature available at the halfway snapshot is a shadow of the actual behavioural variables that drive winning. You can see the board, but you cannot see how much a player has spent, how many roads they have built over the full game, or how efficiently they have deployed their dev cards.

---

<img width="1078" height="527" alt="Image" src="https://github.com/user-attachments/assets/77d61ec3-00e1-4a78-92c8-f038cca9bd7b" />

---


## 75% Model (`catan_75model.ipynb`)

The 75% model is a direct re-run of the 50% model framework adjusted to a new time horizon, with the same model families, same evaluation methodology, same game-level accuracy metric. The key differences are the feature set, which now also uses the 75% snapshot information and a more advanced set of engineered features more meaningful at this later game stage. The notebook structure is intentionally parallel and with the purpose of finding new patterns and information that change substantially from `catan_50model.ipynb`, serving as a continuation of the latter.

### Baselines — 75% Model

A similar Baseline analysis to the one done in `catan_50model.ipynb` gives us similar results as before, which is even more interesting:

---

<img width="1112" height="515" alt="Image" src="https://github.com/user-attachments/assets/dac6b8e4-d608-408a-b083-fa004e8e8d57" />

---

Despite the percentage of the leader being the winner increasing by 5.83%, the percentage including ties actually decreased.

---

<img width="986" height="539" alt="Image" src="https://github.com/user-attachments/assets/3898f46f-c44e-44aa-aadd-25c80bc1bfd2" />

---

While the first part makes sense, since as the game progresses the leftover standard deviation decreases, making ties less frequent, the fact that the percentage of leader including ties actually marginally drops shows the amount of variance available in a game of Catan. A model that guesses that the leader at three quarters of the game wins would be right less than 40% of the time, while a model that also correctly guesses the winner in 100% of the ties would be correct about the final winner less often than a model capable of doing the same at 50%. However, since there are fewer ties and fewer 3/4-way ties, the model is expected to get closer to that baseline than the previous one.

---

<img width="990" height="590" alt="Image" src="https://github.com/user-attachments/assets/3525baa0-8bf2-496a-99a9-4b293d21d352" />

---


| Baseline | Accuracy |
|---|---|
| Random (1 of 4 players) | 25.00% |
| VP leader at 75% wins the game | 39.87% |
| Any tied max-VP player at 75% wins | 57.47% |


### New Engineered Features — 75% Model

The `FeatureEngineer` class for the 75% model generates over 40 derived features from the snapshot data, including all trajectory and gap features from the 50% model extended to the 75% horizon, plus some new ones to try to mitigate the lack of predictive data recognised in the previous model, such as the `unstealable_vp` / `stealable_vp` split, the most conceptually interesting new addition. 

A player who has built their score into permanent structures is in a fundamentally different position from a player who holds Longest Road and Largest Army at 3 quarters of the game, structurally fragile conquests. 

Some of the new features engineered at 75_model are:


| Feature | Description |
|---|---|
| `unstealable_vp` | Hard floor of a player's final score. Settlements and cities cannot be lost, VP dev cards cannot be stolen. |
| `stealable_vp` | The fragile portion of a player's score. VP that can be claimed by an opponent (Longest Road and Largest Army (2 VP each)) |
| `vp_acceleration` | Rate of VP gain between consecutive snapshots to capture recent momentum |
| `pip_score_imbalance` | How lopsided the two starting settlements are. |
| `lead_count` | How many of the three snapshots (25%, 50%, 75%) the player was leading. Consistently leading is different from a late surge. |
| `vp_rank` | Actual VP rank within the game at each snapshot |
| `rank_improvement` | Whether the player improved their VP rank between consecutive snapshots |


### Results — 75% Model

| Model | CV Game-Level Accuracy |
|---|---|
| Extra Trees | 47.45% |
| Random Forest | 47.58% |
| Logistic Regression | 47.95% |
| **XGBoost** | **48.49%** 

| Ensemble | Test Accuracy |
|---|---|
| Soft Voting | 48.25% |
| Weighted Soft Voting (RF=3, ET=3, XGB=5, LR=4) | 48.16% |
| **Hard Voting** | **48.48%** |
| XGBoost (tuned, test) | 48.43% |
| OOF Stacking | 47.95% |

Best result: **48.48%**, **8.56 pp improvement over the VP-leader-at-75% baseline**. In general, this is a pretty unenthusiastic improvement over the 50_model, with the added features and the smaller leftover variance only allowing for an increase in accuracy similar to the increase in the lower baseline.

---

<img width="1182" height="539" alt="Image" src="https://github.com/user-attachments/assets/bdb3c302-6b88-4327-ba1e-a7d33e36c287" />


---

Among the 4,168 games XGBoost called incorrectly:

| True winner ranked | Games | Share |
|---|---|---|
| 2nd by probability | 2,184 | 52.40% |
| 3rd | 1,292 | 31.0% |
| 4th | 692 | 16.6% |

Looking at the cumulative correctiveness:





<img width="1078" height="578" alt="Image" src="https://github.com/user-attachments/assets/7085a903-49e2-4f6d-8f94-620ea693a06e" />

---

 A similar wall to the previous predictive attempt was reached in this algorithm as well, in which no different strategy, feature or model would break the 48% mark, where the same data availability limitation applies. The new engineered features add some signal but do not break through the structural limit.

---

<img width="1734" height="978" alt="Image" src="https://github.com/user-attachments/assets/7d6b5f1e-8a3a-482f-8045-5d7e167cbc0a" />

---


### Confusion Matrix — 75% Model

All families got increasingly more comfortable in predicting a winner at row level, displaying much higher recalls for all algorithms:



<img width="1578" height="488" alt="Image" src="https://github.com/user-attachments/assets/0e40a0d8-4723-48aa-8b92-05bb2d91c26b" />

---

0.00 means the algorithm is certain a specific row is not the winner, while 1.00 means it is 100% confident a player is the winner. At the 75% level we can see that the model starts to gain higher confidence in predicting winners, as well as a bigger percentage in being certain of losers (had more 0–0.2 probability predictions at the 75_model (23.5%) than at the 50% level (22.1%)). Despite still being a generally unconfident algorithm (with the majority of rows sitting in its uncertainty spectrum), its more spread distribution and allocation of predictions in the extremes shows its growing confidence:

---

<img width="1078" height="527" alt="Image" src="https://github.com/user-attachments/assets/39934878-114a-4742-8aa4-85467958831e" />

---

### Feature Importance — 75% Model & Updated Findings from 50_model


<img width="1780" height="611" alt="Image" src="https://github.com/user-attachments/assets/542d7a39-c34c-4106-8875-125d1fd92053" />

---

1. `unstealable_vp_75`, a newly engineered feature that did not exist in the 50% model, immediately dominates feature importance across all models, ahead of general cities count and even straight-up VP count. This displays that the models seem to agree with the hypothesis that a player who has built their score into permanent structures is in a fundamentally different position from a player holding the same VP through Longest Road and Largest Army. The contrast between stealable and unstealable also displays a severe difference between the two. 
Despite the obvious fact that unstealable points would always be more valuable than stealable (since stealable is at most 4/10 of the points, while you could technically win with 10/10 unstealable points), I would have believed that stealable importance would at least be reasonably below unstealable. After all, those stealable conquests could in a lot of games signify the gap between winners and losers, since everyone starts with 2 settlements and games will usually have some correlation in the pacing of settlement building and upgrading. However, the models disagree, with `stealable_vp_75` appearing in XGBoost at 0.054 (roughly a quarter of the unstealable value) and not appearing at all in the other two models. The difference is significant, especially in the first three quarters of the game, and it seems to signal that those volatile conquests should maybe come more from a late-game push to bridge the gap or as a cost opportunity, and never from spending the game chasing an achievement you might never reach while turning your game into an example of sunk cost fallacy.

2. For permutation importance, models still prefer tall over wide, and they seem to prefer it even more at three quarters of the game.

3. Trajectory and momentum features emerge with interesting results, suggesting that game momentum is important to close or maintain the gap during the course of the game. As a game with high variance and changing patterns, knowing how to adapt to them and taking advantage when they are beneficial to you (for example, having a city on 4 that unexplainably paid out 3 times in 2 rounds) is key to a winning game. 

4. Longest road keeps signalling that it is more important than largest army, with all models agreeing on it. At this point, this is a clear pattern: road-based strategy is persistently more predictive of winning than knight-based strategy at every mid-game horizon the models have examined.

5. Wool start sneakily appears in two permutation charts, an interesting aspect as wool is usually not regarded by players as a major resource. This might have more to do with the fact that strong wool access allows for a more flexible game (dev cards and settlements) than necessarily it being the most important resource.

---

<img width="1779" height="611" alt="Image" src="https://github.com/user-attachments/assets/818f8bf4-0765-4922-b5e3-b1328eac53fc" />

---

## 100% Model (`catan_100model.ipynb`)

### Purpose and Framing — 100% Model

At the end of the game, the winner is already known. There is no real-world prediction value in building a model that identifies the winner of a finished game whose complete information you already possess. Thus, **the main purpose of this notebook is not to predict anything but to understand the latent factors and patterns that winning games in Catan have.**

Still, before the deep dive into the SHAP analysis to figure out which variables matter most in a winning game, the original algorithm families previously run in the 50_model and 75_model were also experimented in this dataset just to understand how much more information could be added to the model with so much more data.

### Feature Selection — 100% Model

All 147 starting features were originally considered, as well as the same feature engineering class from the 75_model. From the original 147, everything that allowed models to track Victory Points at the end of the game was dropped, directly or indirectly, before the predictive model. This included features such as direct VP counts, final cities, settlements, and achievement tallies that allowed the model to reconstruct VP count, as well as any derived or engineered feature that used one of the original direct VP leakage sources. Although preventing end game leakage in an end game set is paradoxical, the goal here was to run the previous features used in the 75_model along with the game information features that the model had no access to in midpoint terms, to understand just how much information these are able to add to a predictive model (and how big the loss was in not having their snapshot counterparts). These end game statistics with no direct VP leakage include variables such as `rolling_income`, `rolling_loss`, `trade_income`, `trade_loss`, `dev_card_income`, `dev_card_loss`, `robbing_income`, `robbing_loss`, `total_resource_income`, `total_resource_loss`, `total_resource_score`, `income_per_turn`, `income_rank_in_game` (see `catan_100model.ipynb` for more information).


### Models & Tuning — 100% Model

Same pipeline, four classifiers, and tuning approach as the 50% and 75% models, with the added end game statistics variables.


### Results — 100% Model

| Model | Best CV Game-Level Accuracy |
|---|---|
| Extra Trees | 72.53% |
| Random Forest | 75.29% |
| Logistic Regression | 85.43% |
| **XGBoost** | **88.83%** |

| Ensemble | Test Accuracy |
|---|---|
| Hard Voting | 85.25% |
| Soft Voting (equal weights) | 84.58% |
| Weighted Soft Voting (RF=2, ET=2, XGB=5, LR=4) | 87.21% |
| **OOF Stacking (meta Logistic Regression)** | **88.07%**  |

Best result: **88.96%** (XGBoost - Test), a massive improvement in performance over previous models, displaying the importance of the game statistics not incorporated in the snapshot datasets and how much they were the major limitation of this project. While snapshot models with mid-game statistics are unlikely to get near this model's game level accuracy, the importance of these variables in mid-game predictions was underestimated. Also, this dataset successfully prevents any direct count or VP leakage into the algorithms (for comparison, just leaving Longest Road's final holder alone raises some of the models' accuracy to 96%, a clear sign of overfitting and leakage). 



This algorithm has absolutely no practical value, as there is no real life situation where it is necessary to predict a Catan game with 50 and 75% status as well as access to end game secondary statistics but no direct read into the final VP tally, but it was meant to display how much untapped potential there could be in the 50 and 75 models and how a revamp of those algorithms could be much more accurate with access to a lot more midterm secondary statistics.

---

<img width="984" height="540" alt="Image" src="https://github.com/user-attachments/assets/6608e587-97af-4b08-9cee-900d366fa845" />

---

However, my favourite discovery was the lack of a similar wall in the general game-level accuracy the same way there existed one in the midpoint ones. This model, which was not optimized and just copied the pipelines from the previous models, could probably be improved, and also goes to show just how much the previous models had nowhere to improve:

<img width="1747" height="989" alt="Image" src="https://github.com/user-attachments/assets/dd8b440f-1c6e-49f6-9c56-000e89380949" />

---

**Row-level diagnostics:**

Among the 892 games XGBoost called incorrectly:

| True winner ranked | Games | Share |
|---|---|---|
| 2nd by probability | 776  | 87.00% |
| 3rd | 102  | 11.43% |
| 4th | 14  | 1.57% |

Looking at the cumulative correctiveness:





<img width="1089" height="590" alt="Image" src="https://github.com/user-attachments/assets/c9dfd5dd-2fd2-45a6-823a-d5ece442ee86" />

---


### Confusion Matrix — 100% Model

The confusion matrix for the final algorithm looks a lot "healthier" than previous ones, with a much more accurate, precise, and above all confident model:


<img width="1589" height="494" alt="Image" src="https://github.com/user-attachments/assets/d94a581b-aca9-4dfc-94d2-a19acebc2d9e" />

---

The increase in recall and predictions with a predicted P between 0–0.2 and 0.8–1.0 displays this increase in accuracy:





<img width="1089" height="540" alt="Image" src="https://github.com/user-attachments/assets/ae6a8edc-1b2f-432d-8d32-22acbd7d0cdc" />

---


<img width="984" height="540" alt="Image" src="https://github.com/user-attachments/assets/cd78dd6d-e4d9-40dd-b28f-a920894fe2b8" />

---

### Multicollinearity Analysis — 100% Model

Before running a full SHAP analysis, a dedicated multicollinearity analysis was performed to address a known problem: when two features are nearly identical, SHAP distributes credit between them in ways that are mathematically valid but semantically meaningless, making each appear less important than it truly is. This also happens in Permutation, where importance has the same problem (when you shuffle one feature, its correlated partner compensates, making the shuffled feature appear unimportant). 


**Identifying and dropping correlated features (|r| > 0.70):**

The correlation analysis surfaced numerous highly correlated pairs, many above r > 0.95. Some were essentially duplicates (`successful_trades` and `events_player_trades` at r = 1.00), others measured the same concept differently (every `player_X_drawn` and its `player_X_total_from_bank` counterpart sat above r = 0.96), and others were naturally linked through game mechanics (`rolling_income` and `total_resource_income` at r = 0.95). 23 features with r > ~0.70 were dropped.

**Remaining correlations kept:**

The remaining correlated pairs were kept because they represent conceptually distinct features that correlate due to Catan's natural game mechanics, not because they measure the same thing. For example, `rolling_income` and `total_resource_loss` (r = 0.83) represent opposite sides of the economy, and the negative correlation between settlements and cities at each snapshot (r = −0.74) represents the genuine strategic tradeoff between building wide and building tall.

**Dilution factor diagnostic:**

A dilution factor diagnostic was run to verify the remaining correlations were not distorting importance. The dilution factor measures how much SHAP credit is being split across a group of related features. Values near 1.0 indicate clean signal, values above 3.0 would indicate significant splitting. Every group came back at a maximum of 1.8x, indicating a cleaner, more multicollinearity-free dataset for analysis.


## SHAP Takeaways — 100% Model

**SHAP TreeExplainer applied to the tuned XGBoost model on the reduced feature set. Global importance ranked by mean absolute SHAP value:**

<img width="989" height="790" alt="Image" src="https://github.com/user-attachments/assets/95ff05b8-a9df-43fa-85d4-bb3fb62f41fc" />





1. Cities, as always, absolutely dominate every analysis they are a part of. It is not even close. They are valued to the point that the model believes how soon you build your first city matters more than things like your income rank or how many roads you build and knights you play COMBINED.

2. For the first time, army exceeds road importance at any level, although it is a close call (3.21 vs 3.05).

3. Settlements keep being penalized by the model, being the lowest out of the five VP sources.

4. Resources used and your income rank in game are also, unsurprisingly, extremely important.

5. Ore is the only resource to make an appearance in the global mean importance, and ports have a decent to moderate importance.



---



 ## Permutation importance (game-level accuracy drop when feature is shuffled) reveals some similar stories:


<img width="990" height="790" alt="Image" src="https://github.com/user-attachments/assets/b73e306f-3090-4682-b225-c05280b3e4b0" />



1. Cities, once again, keep leading every single aspect by a significant margin. Shuffling `vp_cities` drops game-level accuracy by more than 30 percentage points, with a world of difference to the following variables. In fact, how early a city is built keeps some relevance in the permutation spectrum, which is incredible since every other behavioural variable essentially disappears in permutation importance once the VP components are present (`resources_used`, `events_roads_built`, `events_knights_played` all drop to near zero).

2. Longest Road surpasses Largest Army once again, as it has been common throughout the project, by a significant difference this time.

3. Development cards VP experience a slight decline from the importance placed on it above by global mean importance, which is likely to be explained further by the beeswarm.

---

## Beeswarm:


<img width="789" height="1139" alt="Image" src="https://github.com/user-attachments/assets/e541cefa-1e4b-4e50-8a70-0b761ec08220" />



1. Cities have a clean and monotonic relation. More cities push the prediction towards winning, fewer cities push you towards losing, a clear and unambiguous read that is consistent with the overwhelming dominance of cities in the analysis. For further context, first city turn displays a similar pattern on a smaller scale. The sooner you start your urbanization the better, with no in betweens.

2. `vp_dev_cards` has the widest spread of any feature, with high values extending past +10 SHAP, further right than anything else in the chart. This means VP dev cards are a high variance, high impact component. The mean SHAP is elevated because those decisive wins are very large in magnitude even if they are not the most common path. In permutation importance the signal is lower because the feature is rarely the deciding factor across games. The best possible read to make from these is, if used right, they are incredible tools to win, but that is rarely the case.

3. Road beats army, once again.

4. Settlements, despite up until now being imposed a little bit of negative value by the models, have a pretty interesting beeswarm here: a clear difficulty of the model to distinguish between a successful expansion with a lot of settlements or a straight-up difficulty to urbanise, heavily penalizable in game. This makes this beeswarm the most complex and heavily reliant on context, with the graph showing a near perfect conditional relation.

---

 ## Secondary graphs with interesting findings:




<img width="989" height="540" alt="Image" src="https://github.com/user-attachments/assets/78477d91-a72f-405a-82a3-6b28700e62c2" />






----

1. The "behaviour" family, with no VP components, ranks higher for losers than winners, with losers showing a higher behavioural SHAP magnitude than winners as they never translated into VP components. This is essentially all the sunken cost absorbed by losers that and how much higher it tends to be compared to winners. All the roads built without capturing the 2 VP flag, all the development cards bought without achieving the largest army or getting lucky enough to score a victory point. This visualization is one of the most powerful in displaying the issues with overinvestment in Catan.

---

<img width="889" height="790" alt="Image" src="https://github.com/user-attachments/assets/7e4788c9-640c-4423-9982-f4c4c133b4ae" />


1. This visualization is not the easiest to read, but the numbers underneath show some interesting findings, as both `events_first_city_turn` and `resources_used` appear in 4 of the 20 highest interactions.

    a. For `resources_used`, despite its interactions being obvious with other pairs, it displays the cost of achieving something and how this variable interacts with VP scores. Getting Longest Road with 6 roads is different than getting it with 12. This interaction with all Victory Points marks is a sort of efficiency metric for the model, registering how every player's achievements interact with how many resources were used in their pursuit.

    b. As for `events_first_city_turn`, the fact that it interacts so heavily with all components is fascinating. At every point, the model flags just how important it is to urbanize as early as possible. Building cities earlier allows for quicker compounding income which will later fund other areas of the game. Some of these discoveries will be discussed later, but learning just how much value algorithms place in urbanizing as early as possible has been one of the major findings so far.


---


## What Actually Drives Winning?




 ### Which resource is the most valuable?

A common debate amongst Catan players is which resource is the most valuable, with generally very little consensus being achieved. As such, I ran an importance analysis similar to the one above but controlled to resource based variables only:



<img width="989" height="590" alt="Image" src="https://github.com/user-attachments/assets/bdb7c224-b898-4981-9717-739a98417637" />

---


<img width="782" height="740" alt="Image" src="https://github.com/user-attachments/assets/6fa50470-dc48-40c5-94a1-637f08b5a8b0" />



1. Ore is far and away the most valued resource by the model, which makes sense, as it attributed similar results to the resource most needed for cities, with all ore variants of the resource features leading their respective area in importance. Still, the difference is astonishing, with the beeswarm once again showing a clean, monotonic relation. Specifically, the giant blue tail means that despite having a lot of ore being a positive advantage, not drawing ore at all is the single most detrimental factor to a player's performance when it comes to resources.

2. One thing that caught my eye immediately with suspicion was just how much the SHAP models valued brick and wool, right below ore (although at different scales). This was very suspicious to me, as it did not correlate to my experience. And as soon as I saw the beeswarm, everything made sense. The model does give them a lot of importance, a lot of negative importance. The beeswarm practically shows a negative correlation to brick drawn and a more ambiguous, still negative importance to wool. This is the model's polite version of saying that a player whose hand is commonly filled by these two resources should wait for the next game. (However, the models do like a brick start, probably due to the early doors it unlocks as well as trade requests. A practically inverse beeswarm for the start when compared to its drawing in the full game.)

3. Grain and lumber have more ambiguous beeswarms, sitting between the ore fascination and the brick disgust felt by the algorithms when it comes to resources. However, grain's left tail is worryingly long and blue, displaying that a lot of grain might actually be detrimental to a game. Basically, you need grain in moderation, since almost every path requires some of it but you cannot do anything with 6 wheats in your hand that does not require an exorbitant amount of other resources.

4. Lumber, with a similarly ambiguous beeswarm, is not as negative as wheat when it comes to exaggerated holding, probably due to the fact that it is "easier" to get rid of a full hand of lumber than wheat (the option to default to roads, which require 50% lumber, is always there, while meanwhile the only thing requiring more than 33% grain is a city, which will require 60% of the game's most valuable resource). Also, starting without lumber is, according to the graph, a pretty bad sign.



**For starts only:**




<img width="764" height="340" alt="Image" src="https://github.com/user-attachments/assets/816fad0f-602a-4916-9ca2-1b523c28edf2" />

---

<img width="989" height="590" alt="Image" src="https://github.com/user-attachments/assets/ac4813c9-8324-42b6-b5a3-fc41374adcad" />

---

### Permutation results:



<img width="989" height="590" alt="Image" src="https://github.com/user-attachments/assets/3a8b0155-e4b7-4269-91f6-7ea89e15f692" />



1. In permutation importance the model does give a little higher value to wool and adjusts its ambiguous earlier opinion of lumber to a near importance of ore. This means that, despite the model not ranking lumber's magnitude as highly as ore, it is usually a very clear sign in the majority of games, both in lumber drawn and lumber traded for. Lumber is not the central attacking midfielder capable of winning a game on its own but serves a very important role as the number 6 in controlling the game. The model does not value it very highly when predicting a game, but it suffers a lot when predicting it without it. Lumber acts as a sort of floor that you need, specifically in the beginning, to not be stuck with only 2 settlements, but it struggles to retain as much importance throughout, with that initial key role still giving it a higher importance than other resources.

2. Brick does not recover at all from the negative opinion held by the model earlier. This happens with brick having only three hexagons when compared to lumber, grain, and wool's four. It is a key part in why ore is so valuable. Even then, it is still valued as a below average resource.

3. My biggest surprise in the restricted resource analysis was the lack of importance given to grain. Perhaps it is a self-imposed blind due to my own experience, but I always perceived grain as a key resource. I cannot think of a single reason to explain why wool of all resources would appear as more important across all metrics than grain, but according to the results, they might be. Some possibilities:

   - The 4 tiles versus ore's 3 (but that does not seem to affect lumber as much).
   - The fact that wheat is one of only 2 resources that have nothing where they are required at 50% or more (although wool has an even lower threshold, at 33%).
   - Grain's importance is dissipated as a consequence of low feature variance and marginal utility saturation, where it acts as a baseline state that everyone owns, everyone can trade for, and everyone prepares for, while wool is more of a specialized resource for strategies like development cards (regardless, they are still available in the same quantities).
   - The connection wheat has to the most valuable, most required resource in the game (ore) lowers its value, as to get rid of big quantities of wheat you need a lot of the scarcest material (the possibility that makes the most sense, as I guess wheat without an ore source is inefficient.

   Regardless, this barely makes sense to me, as they are available in similar hex counts and have the same development card requirement. In vanilla games, wool and wheat are available in similar quantities, and grain is needed for everything wool is but with the added cities requirement as well.

---


**For starts only:**



<img width="990" height="590" alt="Image" src="https://github.com/user-attachments/assets/b33b864b-ab19-487f-adf9-2d45ef6103da" />



---

## Longest Road vs Longest Army?

Another long lasting debate amongst Catan players, which throughout this project saw an advantage given to Road all times but one. As I was not that sure of the size of the difference attributed by the model since I thought the fact that knights have such a high multicollinearity with development cards could be lowering the importance of army against road, a controlled experiment was ran with only the variables respective to the two Victory Point flags:

<img width="989" height="590" alt="Image" src="https://github.com/user-attachments/assets/bd7dc219-f6ae-4843-bfb6-5b6b0281b239" />

---


<img width="778" height="420" alt="Image" src="https://github.com/user-attachments/assets/3d10c432-cf34-4e0c-8e3a-1d791a1acf3c" />

---

<img width="989" height="590" alt="Image" src="https://github.com/user-attachments/assets/5ba2bfdd-601f-43f5-9932-2da29acc9522" />




1. A landslide victory to Longest Road.



----



## What is the most efficient Catan game possible?

The biggest takeaway from any analysis done in this project is that efficiency is king for a successful game of Catan. Models heavily penalize low efficiency games (sunken cost chasing, not enough upgraded settlements) while strongly rewarding efficient ones. Answering "What is the most efficient way to win in Catan?" is a heavily nuanced and subjective question that will depend on every facet of the current game being played, since every game is vastly different and there is no way to have the same strategy every time: the resources available to you (for example, if a lot of ore is at your disposable, then pursuing dev cards and cities as soon as possible is key), the surrounding players (if they are aggressive traders, it might be best to diversify your portfolio over pip efficiency), or cost opportunities in the game (no player has more than 2 knights while you have a good source of ore and sheep). However, for knowledge, these are the 5 most common Catan winning compositions and how they compare to our findings:



<img width="1189" height="590" alt="Image" src="https://github.com/user-attachments/assets/cbd085b5-f7bd-4d8f-9157-8e5c18e62c29" />



1. None of the top 3 most popular combinations have more than 2 cities, with the third most popular not even upgrading its second original settlement, and the first and third most popular combinations relying heavily on them, undervalued by the model throughout this project.

2. 4 out of 5 of the most popular winning combinations hold Longest Road, which is genuinely surprising even if the models spent the entire time hyping the road achievement up. At every corner of this project, Longest Road seems a clear winner over its volatile flag competitor.

3. There seem to exist some defined clusters between settlements and Longest Road (which makes sense, as a lot of settlements require a lot of roads and a lot of roads give lots of opportunities for cost effective settlements) against cities and development card purchases (ore-based strategies, highly efficient to a user with access to it). This graph introduces the idea of some well defined clusters when it comes to winning strategies, suggesting that some level of elasticity might exist when it comes to winning against completely uncorrelated game winning achievements. Speaking of cluster:

## Cluster Analysis

A concise cluster analysis was done on final Victory Point sources to identify some of the early patterns observed above:

---

<img width="628" height="723" alt="Image" src="https://github.com/user-attachments/assets/1b694a69-e738-4f61-a6da-54e60c5bf6fc" />

---
### 4 main winning clusters are identified:

1. **Cluster 0:** Maximum strength on cities and development card victory points. These are the classic "playing tall", ore-rich games, as the resource is key for both. Interestingly, this cluster loads very low on Largest Army, which is peculiar since a maximum in development card victory points indicates a high volume of development card purchases, from which knights constitute a large majority of the deck. These are games where the player builds tall first, and the maximum development card VPs indicate that they got lucky when drawing, pulling a number of VP cards multiple standard deviations above the regular median. A minor third settlement strength still shows that expansion holds some importance even in these games.

2. **Cluster 1:** The other, more likely side of the Cluster 0 strategy. A high strength on cities, indicating a preference for tall over wide, with a much lower but still relevant development card VP presence and a maximum on Largest Army. This is a similar game with likely similar resources available and a similarly high purchase of development cards, but where the odds were less in the player's favour, giving them a lot of knights (the most common card in the development deck) instead of the victory points scarcely present in it. It is likely that this game is a lot more common than the previous, with Cluster 0 being a "luckier" version of the same strategy.

3. **Cluster 2:** The most peculiar cluster, as both volatile victory point achievements record near maximum strength. These are games where the winning player managed to get both Largest Army and Longest Road, with the rest of their victory points coming from settlements, displaying a wide game occupying a lot of the board with a high rate of development card purchases and a complete distaste for urbanization. The fact that Longest Road is not accompanied by maximum settlement strength indicates that this is probably an inefficient strategy, since not taking full advantage of a big road network to build settlements is a loss of efficiency. Also, the near zero cities strength is ridiculous, especially given that there was apparently a decent amount of ore available when looking at army and development card VPs. Probably the most uncommon cluster in general, the most inefficient and most certainly the least preferred by the models according to the results, but still an evidently important winning strategy in Catan.

4. **Cluster 3:** Most likely the cluster in which the top combinations above belong to, as well as the most common winning strategy in Catan due to its diversity in resources used and its dependency on more common resources. This game is characterized by a wide over tall strategy, in which settlements and Longest Road naturally retain maximum strength, but still a well balanced game, displaying moderate strength in cities (indicating that at least the best pip score settlements were urbanized) as well as a low to moderate development card VP presence. This is the most well balanced winning game, not heavily dependent on any single resource and a full maximization of its road network to build settlements.

---

<img width="989" height="590" alt="Image" src="https://github.com/user-attachments/assets/693f3f1b-9bf4-4122-b57e-13524ad592fc" />


1. As expected, the most balanced cluster is by far the most common winning game, with Cluster 1 and its heavier urbanization and army coming in second. These two clusters combined form an absolute majority of winning games, displaying the two most common winning strategies in Catan and how they differ from each other, with Cluster 1 scoring the highest where Cluster 3 scores the lowest and vice versa to a larger degree (more on key takeaways).

2. Cluster 0, characterized by a very lucky draw from the development card deck, is the least common winning game cluster, which is understandable since every time you buy a development card there is a 5/25 chance to pull a VP and this winning pattern is characterized by pulling 2 to 3+ of them while not pulling enough knights out of the 14 available in the same deck to win Largest Army. Still, the fact that this strategy even qualified as a winning game cluster is an interesting revelation by itself.

3. Cluster 2 displays a respectable number as the third biggest cluster, with 6,249 winning games where the winning player grabbed both volatile victory point flags, one of my own major shocks as I cannot recall a lot of personal experiences where this strategy actually succeeded, as the risk of falling into a sunken cost fallacy in at least one of them is usually too high.


---

<img width="1190" height="1014" alt="Image" src="https://github.com/user-attachments/assets/c210264e-cd5a-42bf-b71c-ad03b75d933d" />




---

The most interesting part of the resource distribution per cluster is that it is not as skewed as one might think. Despite having obvious patterns that dictate a player's strategy from the beginning of the game, there are not as many major skews as one might have thought, indicating that a lot of the different winning strategies come down to player choice and pivoting, taking advantage of the best cost opportunities at specific times in the game, and making efficiency moves at the right moment, rather than being forced throughout a whole game to play a specific style.

1. For example, Cluster 1, a tall/army heavy cluster, has the biggest brick mean, more than both Longest Road clusters. Cluster 0, which wins due to development cards, has by far the lowest wool mean. Cluster 1 has the lowest grain dependency despite having so many cities. The 2 clusters with the most lumber? The ones without Longest Road. For every distribution correlated with the respective winning strategy, there is one inversely correlated.

2. All winning players have a decent access to all resources, with only wool in Cluster 0 being worryingly low (a cluster with the highest strength in development cards, by the way, so apparently that Cluster just got incredibly lucky even in the resources it lacked). A key reading from this might be that winning is less about having a monopoly on a specific resource and more about multi-resource liquidity. Winners are generalists who specialize at the margins.

3. There are still however some patterns, most notably in the starting resources. Clusters 0 and 1 load the highest on ore, as the two tall playing clusters. Cluster 0's lack of starting brick and Cluster 2's lack of ore probably played a role in those games going in the noted directions.

4. Overall, the average read from the cluster's resource total is more important than a read in a singular resource. In a game like Catan, the board is naturally skewed. One person gets all the ore, another gets a majority of the wheat. Regardless, the rules and construction costs are always stable. This creates a bottleneck effect where your success is more likely to be dictated by your rarest resource, not your most abundant one. You can control 100% of the game's ore (the most valuable resource, statistically) and still be the furthest from winning. The flatness in the resource data proves that winners are players who have successfully smoothed out the board's natural skewness, by whatever means they found avaliable.

This balance is also a direct result of opportunistic pivoting, the human element fighting back against the board's non-beneficial patterns. Catan is a zero sum game of space: if you settle on the high probability ore, you are statistically blocked from the high probability brick, for example. This is the inverse correlation pointed above. A winner does not just sit on their ore and hope for the best, they recognize when the cost of a victory point in one direction, like building a long road, becomes too high because they lack the resources or the space. At that moment, they pivot. They take the lumber they did not really want earlier and trade it away or use it for a surgical expansion toward a port. The data looks consistent because winning strategies eventually converge on the same level of efficiency, regardless of where they started.
Ultimately, the clusters do not show four different types of players so much as four different ways to solve the board's scarcity. By the end of a game, a winner has transformed a skewed, random production into a highly efficient engine, consistent across all resources. For all the talk throughout the project about how both models and human pattern recognition strongly point to efficiency as a key driver of winning in Catan, no other data visualization makes that case as clearly as the distribution of resources across all clusters.



## Final Takeaways





**Starting position barely matters** — One of the biggest Catan debates relates to the importance of your starting position, whether starting first or even starting last is the most beneficial. This is contradicted when checking the statistics, as the Ablation stats only give a 27.9475% predictive ability to Starting Position, marginally above the random 25% baseline. Where you place in the order pack makes no difference. The behaviour-only model (no snapshot or VP count variables) at 81.9% is the most telling number: what you do in the game is far more important than where you started or even what your board looks like at any given snapshot.



<img width="889" height="490" alt="Image" src="https://github.com/user-attachments/assets/a877abb0-664d-4bdc-a9ce-3a43e2cba466" />


---

**Urbanizing early** — According to all findings, building a city as quickly as possible is one of the major drivers in a successful game. And if for any Catan player the idea to build a city when possible is not a completely new discovery, the importance placed on it by the models over other forms of expansion has some interesting roots: urbanizing your two cities as quickly as you can is by far the quickest and most efficient way to compound resources as early as possible.

Just comparing it against building your third settlement versus your first city (which will, on paper, both result in +3 income possibilities) helps us understand this. For starters, a city will cost 5 resources, over the at the very minimum 6 to the usual 8 a new settlement will cost as your first move. Not only that, but it is almost impossible that the third settlement will have a better pip score than the first or second settlement. Thus, early urbanization on both settlements will always be more efficient than the third settlement, given the 2 to 4 resources saved per city versus a new settlement as well as an increasing chance at better and more resources due to the 2x multiplier on the better pip hexagon.

This has some caveats:

1. Eventually, you have to build new settlements. And if you wait for your double city, there might not be enough space on the board. This means every player will have to adjust and control their surroundings, as it is probably not a good idea to wait for the second city if a neighbour is building a road to your last available hexagon space.

2. These moves will not work without early wheat and especially ore access. Players placing settlements on no ore or weak ore are at a disadvantage to follow these advices, and it is up to them if it is worth it to actively search for trades in order to access these resources or quickly pivot their starting strategy if the market is unfavourable to them. Still, model's value on quick city building is too big to ignore and not differentiate (but that is probably the reason ore ranks so highly against other resources, especially in the start).

Now, saying to build a city early is different than saying to prioritize tall playing. What seems to be evident is that regardless of the game strategy, getting a city off the ground early is the best way to compound your resources to then follow whatever strategy you want (and your portfolio allows). Speaking of building cities:

---

**Cities Lead Every Analysis, Every Model, Every Metric, and Every Horizon** — There is no point in this project where cities are not the dominant factor. They top built-in importance, permutation importance, mean and permutation SHAP. They hold the strongest pairwise interaction in the dataset. `events_first_city_turn` is the only behavioural variable to survive in permutation importance once all VP components are present, meaning even after the model can directly see how many cities you ended with, when you built your first one still matters independently. The decision on playing tall will depend on both the resources avaliable at any time to the player as well as its personal preference, and will not be an avaliable strategy in all games, mainly in the beginning where resource distribution is the most skewed. As stated at the start, this project is not necessarily focused on providing everyone with a strict recipe in how to win at Catan, but to serve as an additional fun tool to aid and redirect your strategies. However, if it was up to the algorithms to write a recipe for such, they clearly would rank spamming cities as the first, second and third strategies, which might not exactly be the full picture:

---


**Is City Importance Overstated?** — Models struggle understand that a city is an upgrade of a settlement after the third city. It sees two independent columns, `vp_cities` and `vp_settlements`, with no semantic awareness that one was built by consuming the other. What it does pick up on is the statistical relationship between them. The 0.981 pairwise interaction, the strongest in the entire dataset, tells you the model learned that their joint distribution matters enormously. The −0.74 snapshot correlation it found at the 50% and 75% marks captures the wide-vs-tall tradeoff statistically, but it arrives at these through correlation, not through any understanding of the underlying mechanic. So is city importance partially inflated? Probably yes. If it properly understood the upgrade after the third built city, it might attribute less standalone importance to city count as a raw number and more to the efficiency of the transition itself, which is exactly what `events_first_city_turn` (a city built without the additional settlement cost) partially captures and why that variable survives in permutation importance even after the model can see the final city count directly. However, city importance is not purely an artifact of this correlation. A city produces double resources per dice roll compared to the settlement it replaced, and is by any metric a more efficient way of coumpounding resources and VPs when compared to building another settlement (given all resources are equally avaliable, which again, is an assumption that holds in a hypotesis but rarely in a real game, hence why this strategy will vary so significantly, and why models value ore so highly). That compounding income advantage accumulates across every remaining turn and funds every other strategic path. The model captures this through the interaction between cities and income-related variables. City importance is probably somewhat overstated at the raw magnitude level due to the model not internalizing the VP tradeoff, but the directional conclusion, that cities matter more than any other single factor, holds up on the resource compounding argument alone, independent of the VP counting issue. A more accurate statement than saying that models overestimate cities would probably be that models underestimate settlements, since cities ranking so highly makes sense, while settlements having such ambiguous importance levels throughout does not. 

---

**Settlements Are Undervalued by the Models, Probably More Than Any Other Feature in This Project** — Throughout every analysis, the model assigns an ambiguous and often penalizing role to settlements, despite them being the foundational building block of any Catan strategy. The beeswarm is the clearest evidence: it is the only VP component where high values push the prediction in both directions simultaneously, creating a near-perfect conditional relationship. The model struggles heavily with distinguishing between a successful wide expansion and a failure to urbanize, both of which produce a high settlement count at game end. This is not a flaw in the analysis, but more of an accurate reflection of the game's duality. Five settlements and zero cities versus five settlements and two cities represent completely different strategic realities, a distinction the model only resolves through its interaction with `vp_cities` at 0.981, the strongest pairwise interaction in the entire dataset. The clearest sign of this undervaluation is the high importance value given to cities when a settlement is the necessary input for a future city, the very thing so praised by the models. Settlements are versatile, the building block to cities and a great way to diversify your portfolio and occupy board space from your opponents. Their undervaluation stems from their value residing in some of the hardest areas for an algorithm to understand, such as seeing the board space and its strategic occupation and blocking, or recognizing how it is much easier to access all resource families through settlements, as well as the model attributing all the efficiency praise to cities while failing to understand that settlements are their building block. If my human pattern recognition had a veto on the models' findings, I would use it here.

---

**Ore Is King** — Whether due to its scarcity (only 3 hexagons compared to 4 for most other resources), its unmatched trade value, or its role as the primary ingredient for cities, ore dominates every resource analysis in this project. The beeswarm shows a clean monotonic relationship, as more ore drawn strongly predicts winning. But the most important signal is the blue tail: not drawing ore at all is the single most detrimental resource factor across the entire dataset. The model does not care nearly as much about how much ore you have as it cares about whether you have any at all. It rewards building 5 cities far less than it penalizes building none. Your ceiling in Catan is largely determined by your ore access, because without it, two of the game's highest-value actions, cities and dev cards, are structurally inaccessible.

---

**Longest Road > Largest Army, by a Clear and Consistent Margin** — this is arguably the most consistent finding in the entire project. At every single horizon examined, 50%, 75%, and game end, with all ensembles agreeing, and even in a controlled experiment isolating only the variables specific to each achievement, Longest Road consistently outranks Largest Army. The controlled road vs. army analysis produced the definition of a landslide. There was a legitimate concern that this finding could be an artifact of multicollinearity between knights and dev cards bought inflating army's apparent competition, so the controlled experiment was specifically run to rule that out. It did not close the gap. Part of this is accessibility: roads are a deterministic path built with common resources, while Largest Army requires buying dev cards, drawing knights specifically out of a 25-card deck, and playing at least three of them while only being able to play one per turn. But even controlling for this, at game end when both achievements are fully determined, Longest Road is the more predictive flag. A road-based strategy is more likely to end in a win than a knight-based one, and 40,413 games of data agree on it consistently.


---


**The Most Common Winning Cluster Is Also the Most Versatile One** — Cluster 3, characterized by wide expansion and Longest Road, is by far the most common winning composition across 40,413 games, and a key reason is its flexibility. Unlike Clusters 0 and 1, which are heavily dependent on a high ore pool and show near-zero values in other strengths, Cluster 3 draws on more common resources and does not require a dominant ore position to execute. More players can realistically access this strategy regardless of board configuration. But beyond accessibility, Cluster 3 also shows the most balanced resource profile, which the cluster resource analysis identifies as a signal of opportunistic pivoting rather than rigid execution. A player in Cluster 3 can transition toward Cluster 1 by pivoting to cities if ore becomes available mid-game, or absorb both volatile achievements to shift toward Cluster 2. Clusters 0 and 1, with their near-zero settlement and road strength, have essentially locked into a direction. The most common way to win Catan is also the most forgiving: a Longest Road backbone with enough strategic flexibility to take advantage of whatever the board and the other players present.

---

**Specific Resource Deficiency Matters More Than Resource Abundance** — Across the cluster resource analysis, one of the more counterintuitive results is how similar resource distributions are between clusters representing fundamentally different winning strategies. For every distribution correlated with a specific winning strategy there is one inversely correlated: Cluster 1, the tall and army-heavy cluster, has the biggest brick mean, more than both Longest Road clusters. Cluster 0, winning through development cards, has the lowest wool mean. These inversions reflect the zero-sum nature of Catan's board placement: if you occupy the high-probability ore hexagons, you are statistically blocked from the high-probability brick. Winners do not win because they monopolized a resource. They win because they smoothed out the board's natural scarcity through trading, port access, and opportunistic plays, arriving at multi-resource liquidity. The question is less about whether you have access to a resource and more about whether you are completely cut off from it. Abundance is nice, but a total deficiency is a strategic death sentence. The models quantify this clear example through ore's beeswarm, where not having ore at all produces the single largest negative SHAP tail in the entire resource analysis, far larger in magnitude than the positive tail from having a lot of it.

---

**Losers Overspend, Winners Convert** — One of the most powerful visualizations in the project shows that the behaviour feature family, containing no VP components, registers higher mean SHAP for losers than for winners. The model uses behavioural features most strongly to explain losing patterns: all the roads built without capturing the 2 VP flag, all the dev cards bought without achieving Largest Army, all the resources spent without translating into permanent VP structures. Losers are identifiable by their overinvestment in pursuits that did not pay off, and the efficiency gap between winners and losers is in how reliably those actions converted into victory points. This is also exactly what the stealable vs. unstealable VP split at the 75% model reveals: models heavily discount volatile achievements relative to permanent ones not because Longest Road or Largest Army are bad, but because chasing them without securing them first is one of the clearest patterns associated with losing.

---

**VP Dev Cards Are a High Variance, High Impact Path, Not the Median Route** — The beeswarm tells this story better than any table: `vp_dev_cards` has the widest spread of any feature in the analysis, with high values extending past +10 SHAP, further right than anything else in the chart. Most players hold 0 to 1 VP dev cards and it barely moves their prediction. But the players who stacked 3 or 4 of them won decisively, and with a force the model registers as the most extreme positive push in the dataset. In permutation importance the signal is lower because the feature is rarely the deciding factor across the full distribution of games, but the mean SHAP is elevated because when it does decide a game, it does so emphatically. The practical read is not to chase VP dev cards as a primary strategy but to recognize that if you happen to be drawing a lot of development cards for another reason (army, road building) and VP cards start appearing, you are sitting on one of the most powerful accelerators in the game. The worst version of this is buying development cards specifically hunting for VP cards, as the beeswarm also shows that high dev card purchase volume without the VP card payoff pushes strongly negative.

---

**A Winning Catan Game Converges on Resource Balance Regardless of Strategy** — The most striking result from the cluster resource analysis is not any individual resource distribution but the overall flatness across clusters. Despite clusters representing strategies as different as maximising cities and dev card VP versus building as wide as possible and securing both volatile achievements, the actual resource distributions at game end are not nearly as skewed as the strategic differences would suggest. This is the data's way of saying that winning is not about having a monopoly on a specific resource and more about multi-resource liquidity arriving at the right moments. A player who controls all the ore on the board and still loses did so because they could not access enough brick for early roads, or enough wool for the dev cards that would have tipped them over. Winners are generalists who specialize at the margins. They recognize when the cost of continuing in one direction becomes too high relative to its likely VP return, and they pivot. The flatness in the resource data is not an absence of pattern, it is the pattern. It is 40,413 games worth of players fighting back against the board's natural skewness and eventually arriving at similar resource states through completely different paths.


---

## Tech Stack

| Tool / Library | Category | Purpose |
|---|---|---|
| Python 3 | Language | Core analysis language |
| Jupyter Notebooks | Environment | Interactive development |
| VS Code | Environment | Primary IDE |
| Markdown | Language | Documentation |
| `pandas` | Data | Data manipulation and aggregation |
| `numpy` | Data | Numerical operations |
| `scipy.stats` | Data | Statistical distributions for hyperparameter search spaces |
| `joblib` | Data | Model checkpointing and serialisation |
| `pyarrow` / Parquet | Data I/O | Columnar dataset storage and I/O |
| `json` / `glob` | Data I/O | Raw JSON game file parsing |
| `urllib.request` / `pathlib` | Data I/O | File handling and dataset download |
| GitHub API + OAuth token | Data I/O | Dataset loading in hosted notebook environment |
| CSV | Data I/O | Intermediate data format |
| `sklearn.ensemble` — `RandomForestClassifier`, `ExtraTreesClassifier`, `VotingClassifier` | ML | Ensemble models |
| `sklearn.model_selection` — `GroupShuffleSplit`, `GroupKFold`, `RandomizedSearchCV`, `cross_val_score`, `cross_val_predict` | ML | Group-aware splitting, tuning, cross-validation |
| `sklearn.preprocessing` — `StandardScaler` | ML | Feature scaling |
| `sklearn.pipeline` — `Pipeline` | ML | Modelling pipelines |
| `sklearn.linear_model` — `LogisticRegression` | ML | Linear classifier and OOF meta-learner |
| `sklearn.base` — `BaseEstimator`, `TransformerMixin` | ML | Custom transformer classes |
| `sklearn.compose` — `ColumnTransformer` | ML | Column-selective preprocessing |
| `sklearn.metrics` — `accuracy_score`, `precision_recall_fscore_support`, `confusion_matrix` | ML | Model evaluation |
| `sklearn.calibration` — `CalibratedClassifierCV` | ML | Isotonic probability calibration |
| `xgboost` | ML | Gradient boosted trees |
| `shap` | ML | SHAP explainability — global importance, beeswarm plots, interaction values, feature family comparison, dilution diagnostic, ablation study |
| `tqdm` | Utility | Progress tracking during extraction loops |
| `ipywidgets` | Utility | Interactive notebook widgets |
| `matplotlib` | Visualisation | Core plotting |
| `seaborn` | Visualisation | Statistical visualisation (including correlation heatmaps) |
| Claude, Gemini | AI Tools | Baseline ceiling estimation; AI-assisted feature engineering experiments; multicollinearity reduction approach suggestion |

---

## Data Citation

Catan-data/dataset (2025). *43,947 anonymized 4-player Catan games.* [https://github.com/Catan-data/dataset](https://github.com/Catan-data/dataset)

---

*An end-to-end data science project from raw event logs to competitive win prediction and attribution in standard Catan.*
