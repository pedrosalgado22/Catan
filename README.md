# What drives winning in Catan?

An end-to-end data science project extracting, engineering, cleaning and modelling competitive patterns from 43,947 online Catan games, with the goal of understanding what drives winning the board game created in 1995, as well as attempting to predict game outcomes at different game horizons.

> **Scope:** This analysis targets **standard vanilla 4-player games with a 10 VP win condition** (the canonical competitive format). Expansions (Cities & Knights, Explorers & Pirates, etc) and games under different rules (different VP thresholds, player counts, bot players, gold tiles, friendly robber, non-standard karma or discard rules) were identified and excluded during cleaning.

---

![Image](https://github.com/user-attachments/assets/6ae03100-bbea-4f8e-a38f-2e03e7d70686)

---

## Research Question

*What drives winning in Catan — and how accurately can we predict the winner from the game state at 50%, 75%, and the end of the game?*

The project is structured around three interconnected goals:

1. **General data exploration** — understand the basic statistical patterns around winning
2. **Win driver analysis** — build algorithms to identify and quantify which game features are the main structural drivers of a win
3. **Predictive modelling** — construct models that attempt to minimize the variance remaining at 50% and 75% of the game and sucessfully predict the winner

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

**Notes on specific variables:**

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

### See `jsonextraction.ipynb` for additional information.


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
| `achieved_longest_road` vs `vp_longest_road` mismatches | 0 across full dataset (161,604 rows) ✓ |
| `achieved_largest_army` vs `vp_largest_army` mismatches | 0 across full dataset (161,604 rows) ✓ |
| Winner uniqueness | ✓ |
| VP total formula reconstruction | ✓ |
| Dev cards used ≤ bought, knights played ≤ dev cards bought | ✓ |
| Cities ≤ 4, roads ≤ 15, total dev cards ≤ 25 per game | ✓ |
| Port edge and corner mapping | 1,188/1,188 valid ✓ |
| Resource stats and activity stats internal consistency | 0 mismatches ✓ |

### See `parquetcleaning.ipynb` for additional information.


---

## Evaluation Metric — Game-Level Accuracy

> Standard accuracy, precision, and recall are not appropriate evaluation tools for these algorithms and this is worth stating clearly before any model results.

The class imbalance is structural, with always one and ONLY one winner per `game_id`. A model predicting every player as a loser achieves ~75% row-level accuracy with zero useful information.

**Thus, the metric used throughout this project is game-level accuracy.** For every `game_id`, the model is forced to make exactly one and only one winner prediction: it assigns a predicted probability of winning to each of the four players, then picks the highest as its prediction. A custom `strict_game_top1_scorer` implements this and is passed directly into all `RandomizedSearchCV` and `cross_val_score` calls. The models are tuned and evaluated against this metric, not row-level accuracy.

The models' goal is to consistently place the true winner at the top of the probability ordering within each group of four players. Row-level precision, recall, and F1 are computed separately for diagnostics purposes.

### Confusion Matrices

Because the models almost never assign `winner = 1` at the row level (recall ≈ 0.02 in the 50% model, 0.18 in the 75% model), standard confusion matrices look uncharacteristic. The pattern is genuinely interesting: a near-empty true positive cell at 50% reflects the extreme probability compression at that horizon and leftover game variance at 50% mark, with the model having near-zero confidence to actually predict a winner, while the 75% and 100% matrices show progressively more confident separation as more game information becomes available. The evolution across the three matrices tells a clear story about how the models increase in confidence for their predictions as more data becomes available and less variance in the game remains.

---

<img width="984" height="540" alt="Image" src="https://github.com/user-attachments/assets/f7441d40-22cf-447e-b133-3aed179e4bab" />

---

## Models — Overview Across All Three Horizons and Major Limitations


<img width="984" height="540" alt="Image" src="https://github.com/user-attachments/assets/41d1e4c8-db7d-4ff1-9146-f84dfb57fd81" />

---


Obviously, comparing game-level accuracy at a snapshot point versus at the end of the game is akin to comparing apples and oranges. The models do not share the same purpose nor do they have access to anywhere near the same information. It must also be noted that despite the **end-game model** obviously accessing end-game information, the variables retained do not leak any direct VP count (see `catan_101_model.ipynb`).

However, the difference in results serves to highlight a major limitation of this project. As the main goal was always to understand the key drivers of winning in Catan (with the predictive algorithms idea emerging during extraction to add even more insight into those drivers) the extraction pipeline was built primarily as a tool to extract end-game variables, with very little information captured regarding the game state at the snapshot points.

As the **mid-point algorithms** were built, it became evident that they were nowhere close to the full predictive power of a purpose-built algorithm for this task, and that there was no way to meaningfully improve them without more data (see models below). Any iteration of this project attempting to build the most powerful predictive models at the **50% and 75% turn marks** should, at the very least, have access to the same version of features relative to their respective turn marks as the **end-game model** had. That is the major limitation of this project. A **data availability limitation, not a conceptual limitation of snapshot modelling**

A future improvement would primarily involve extracting the same data currently available at game end for the 50% and 75% counterparts. This will be a considerably more complicated challenge, as many of the features present in the original, unprocessed dataset (from which a portion of this one was derived) are exclusively end-game features, with all snapshot features requiring significantly more extraction effort.

> As such, all snapshot models should be viewed within their limitations: ineffective, far from their true predictive capacity, adding only minor inputs into the question of what drives winning in Catan.

---

## 50% Model (`catan_50model.ipynb`)


Catan is a game of heavy variance where every single resource earned is dictated by dice rolls, which by themselves have significant variance throughout the game — it is practically tradition to play a game where a number with a high pip just refuses to be rolled for a large portion of the turns, leaving players with the impression that somehow a 4 is more valuable than a 9 (and the certainty that this will hold exactly as such for the remainder of the game). Not only that, but the first-place player throughout the game is almost always going to be (successfully) targeted by other players, whether by using the robber on them, targeting their volatile achievements (roads, army), or imposing trade embargos. Thus, predicting a game of Catan at different snapshots will always be a complicated task, where the goal is defined as reducing variance as much as possible in a game built by it.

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

> Partial-credit formula used: Top1 + miss_rate*(0.6*Rank2 + 0.3*Rank3 + 0.1*Rank4)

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

While the first part makes sense, since as the game progresses so does the standard deviation across all players' Victory Points, making ties less frequent, the fact that the percentage of leader including ties actually marginally drops shows the amount of variance available in a game of Catan. A model that guesses that the leader at three quarters of the game wins would be right less than 40% of the time, while a model that also correctly guesses the winner in 100% of the ties would be correct about the final winner less often than a model capable of doing the same at 50%. However, since there are fewer ties and fewer 3/4-way ties, the model is expected to get closer to that baseline than the previous one.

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

### Purpose and Framing

At the end of the game, the winner is already known. There is no real-world prediction value in building a model that identifies the winner of a finished game whose complete information you already possess. Thus, **the main purpose of this notebook is not to predict anything but to understand the latent factors and patterns that winning games in Catan have.**

Still, before the deep dive into the SHAP analysis to figure out which variables matter most in a winning game, the original algorithm families previously run in the 50_model and 75_model were also experimented in this dataset just to understand how much more information could be added to the model with so much more data.

### Feature Selection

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

### Multicollinearity Analysis and Feature Reduction

Before running SHAP, a dedicated multicollinearity analysis was performed to address a known problem: when two features are nearly identical, SHAP distributes credit between them in ways that are mathematically valid but semantically meaningless, making each appear less important than it truly is. Permutation importance has the same problem — shuffle one feature, its correlated partner compensates, making the shuffled feature appear unimportant. This creates false rankings where isolated features look artificially dominant relative to concepts measured by multiple correlated variables.

**Phase 1 — Identifying correlated pairs (|r| > 0.70):**

The correlation analysis surfaced numerous highly correlated pairs, many at r > 0.95:

| Feature 1 | Feature 2 | Correlation |
|---|---|---|
| `successful_trades` | `events_player_trades` | 1.000 |
| `player_brick_drawn` | `player_brick_total_from_bank` | 0.994 |
| `player_grain_drawn` | `player_grain_total_from_bank` | 0.993 |
| `rolling_loss` | `events_times_discarded` | 0.990 |
| `player_wool_drawn` | `player_wool_total_from_bank` | 0.985 |
| `player_ore_drawn` | `player_ore_total_from_bank` | 0.975 |
| `player_lumber_drawn` | `player_lumber_total_from_bank` | 0.966 |
| `resources_used` | `total_resource_score` | 0.964 |
| `rolling_income` | `total_resource_income` | 0.947 |
| `dev_cards_bought` | `dev_cards_used` | 0.913 |
| `dev_cards_used` | `events_knights_played` | 0.912 |
| `dev_card_income` | `events_monopoly_played` | 0.893 |
| `trade_loss` | `events_bank_trades` | 0.889 |
| `total_resource_income` | `total_resource_loss` | 0.884 |
| `first_to_city` | `first_to_city_at_50` | 0.864 |
| `achieved_largest_army` | `first_to_largest_army` | 0.838 |
| `resources_used` | `rolling_income` | 0.790 |

**Phase 2 — Dropping near-duplicate features (r > ~0.90):**

Guiding principles: prefer causes over effects; prefer fundamental measurements over derived composites; prefer actionable features over summary statistics.

| Dropped | Kept | Reasoning |
|---|---|---|
| `events_player_trades` | `successful_trades` | Perfect duplicate (r = 1.0) |
| `player_X_total_from_bank` (all 5) | `player_X_drawn` (all 5) | Near-duplicate per resource |
| `events_times_discarded` | `rolling_loss` | Same concept (r = 0.99) |
| `total_resource_score` | `resources_used` | Derived metric |
| `total_resource_income` | `rolling_income` | Composite; `rolling_income` more fundamental and causal |
| `dev_cards_used` | `dev_cards_bought` | Consequence of buying; purchase is the player decision |
| `events_monopoly_played` | `dev_card_income` | Broader concept retained |
| `trade_loss` | `trade_income` / `events_bank_trades` | Redundant with multiple trade features |
| `first_to_city_at_50` | `first_to_city` | Same concept, different measurement point |
| `first_to_largest_army` | `achieved_largest_army` | Outcome matters more than timing |
| `starting_pip_score_1`, `starting_pip_score_2` | `starting_pip_score` | Partial measures of the same thing |
| `income_per_turn` | `rolling_income` | Derived rate, already captured |

17 features dropped in total.

**Phase 3 — Remaining correlations (|r| 0.70–0.86) kept:**

The remaining correlated pairs were retained because they represent **conceptually distinct features** that correlate due to Catan's natural game mechanics, not because they measure the same thing. For example: `rolling_income` and `total_resource_loss` (r = 0.83) represent opposite sides of the economy and both carry unique strategic information. `dev_cards_bought` and `events_knights_played` (r = 0.83) represent a player decision vs. its consequence. The negative correlations between settlements and cities at each snapshot (`settlements_at_50pct` / `cities_at_50pct` at −0.74) represent a genuine strategic trade-off between building wide and building tall. Clustering or dropping these would destroy information.

**Phase 4 — Dilution factor diagnostic:**

After running SHAP on the reduced feature set, a dilution factor diagnostic was run on conceptually grouped features to verify the remaining correlations were not significantly distorting importance. For each group, the dilution factor = sum of mean |SHAP| across all features in the group / top individual mean |SHAP|. Values near 1.0 indicate clean signal; values above 3.0x would indicate significant splitting.

| Group | Features | Dilution Factor | Verdict |
|---|---|---|---|
| `resource_flow` (`rolling_income`, `resources_used`, `total_resource_loss`) | 3 | **1.1x** | ✅ Essentially no splitting |
| `trade_activity` (`trade_income`, `events_bank_trades`) | 2 | **1.2x** | ✅ Negligible |
| `starting_position` (`starting_pip_score`, `has_brick_start`, `has_road_resources`) | 3 | **1.3x** | ✅ Clean |
| `game_progress` (`settlements_at_50pct`, `cities_at_50pct`, `settlements_at_75pct`, `cities_at_75pct`) | 4 | **1.8x** | ✅ Mild, acceptable |
| `dev_card_strategy` (`dev_cards_bought`, `events_knights_played`, `robbing_income`) | 3 | **2.0x** | ⚠️ Borderline but tolerable |

Every group is within the acceptable zone. The SHAP values from the reduced feature set are trustworthy. `dev_card_strategy` at 2.0x is the only group showing meaningful credit splitting — the true importance of the dev card strategy concept is closer to the 1.44 sum than to the 0.72 top individual, but even at 2.0x this does not warrant further drops since these three features capture genuinely different strategic decisions.


### SHAP Analysis — 100% Model

SHAP TreeExplainer applied to the tuned XGBoost model on the reduced (post-multicollinearity) feature set. Global importance ranked by mean absolute SHAP value:

| Rank | Feature | Mean \|SHAP\| | Direction |
|---|---|---|---|
| 1 | `resources_used` | 5.23 | ↑ Positive |
| 2 | `achieved_longest_road` | 2.02 | ↑ Positive |
| 3 | `events_roads_built` | 1.47 | ↓ **Negative** |
| 4 | `achieved_largest_army` | 1.44 | ↑ Positive |
| 5 | `events_knights_played` | 0.72 | ↓ Negative leaning |
| 6 | `dev_cards_bought` | 0.66 | ↓ Negative leaning |
| 7 | `dev_card_efficiency` | 0.65 | ↑ Positive |
| 8 | `events_road_building_played` | 0.51 | ↑ Positive |
| 9 | `dev_card_income` | 0.47 | ↑ Positive |
| 10 | `dev_vps_at_75pct` | 0.44 | ↑ Positive |
| 11 | `dev_cards_used` | 0.33 | — |
| 12 | `rolling_income` | 0.23 | — |

The direction column is critical and tells the strategic story — see the core finding section below.

Permutation importance (game-level accuracy drop when feature is shuffled):

| Rank | Feature | Accuracy Drop | Std Dev |
|---|---|---|---|
| 1 | `resources_used` | 0.5825 | 0.0059 |
| 2 | `achieved_longest_road` | 0.2615 | 0.0065 |
| 3 | `events_roads_built` | 0.1331 | 0.0031 |
| 4 | `achieved_largest_army` | 0.1324 | 0.0011 |
| 5 | `events_knights_played` | 0.0440 | 0.0012 |
| 6 | `dev_cards_bought` | 0.0400 | 0.0011 |
| 7 | `dev_vps_at_75pct` | 0.0189 | 0.0004 |
| 8 | `events_road_building_played` | 0.0154 | 0.0008 |
| 9 | `dev_card_efficiency` | 0.0146 | 0.0017 |
| 10 | `dev_cards_used` | 0.0108 | 0.0008 |
| 11 | `total_resource_score` | 0.0077 | 0.0013 |
| 12 | `dev_card_income` | 0.0064 | 0.0009 |
| 13 | `total_resource_income` | 0.0022 | 0.0004 |
| 14 | `events_first_city_turn` | 0.0008 | 0.0008 |
| 15 | `rolling_income` | 0.0004 | 0.0002 |

`resources_used` alone accounts for a **58.25 pp drop** in game-level accuracy when shuffled — dominant by a margin that dwarfs everything else.

Top SHAP pairwise interactions:

| Feature 1 | Feature 2 | Mean \|Interaction\| |
|---|---|---|
| `dev_cards_bought` | `resources_used` | 0.329 |
| `resources_used` | `events_roads_built` | 0.300 |
| `resources_used` | `total_resource_score` | 0.243 |
| `dev_card_efficiency` | `resources_used` | 0.254 |
| `events_roads_built` | `achieved_longest_road` | 0.229 |
| `events_knights_played` | `achieved_largest_army` | 0.206 |
| `resources_used` | `achieved_longest_road` | 0.214 |
| `achieved_largest_army` | `achieved_longest_road` | 0.102 |

`resources_used` is involved in five of the eight strongest pairwise interactions — it is not just the most important individual feature but the central hub of the model's decision logic.

### Ablation Study — Feature Family Comparison

Independent XGBoost models trained on each feature family alone:

| Feature Set | Game-Level Accuracy |
|---|---|
| Starting position only | **28.1%** |
| Snapshots only | **47.7%** |
| Behaviour only | **81.9%** |
| Full model (all combined) | **96.4%** |

**Starting position barely matters.** 28.1% is only marginally above random (25% in a 4-player game). This contradicts what many Catan players believe — where you place your initial settlements gives you almost no edge. The snapshot-only model at 47.7% is consistent with the 75% model ceiling, confirming that board state at checkpoints is mildly predictive but not the real signal. The behaviour-only model at 81.9% is the most telling number: what you *do* in the game is far more important than where you started or even what your board looks like at any given snapshot.

*[Placeholder — beeswarm plot visualisation from notebook.]*

### The Core Finding — What Actually Drives Winning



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
