# Catan Win Prediction — From Raw JSON to Machine Learning

An end-to-end data science project extracting, engineering, cleaning and modelling competitive patterns from 43,947 online Catan games, with the goal of understanding what drives winning and predicting game outcomes at multiple game horizons.

> **Scope:** All analysis targets **standard vanilla 4-player games with a 10 VP win condition** — the canonical competitive format. Non-standard variants (different VP thresholds, player counts, bot players, gold tiles, friendly robber, non-standard karma or discard rules) are identified and excluded during cleaning.

---

## Research Question

*What drives winning in Catan — and how accurately can we predict the winner from the game state at 50%, 75%, and the end of the game?*

The project is structured around three interconnected goals:

1. **General data exploration** — understand the basic statistical patterns around winning
2. **Win driver analysis** — identify and quantify which game features most strongly explain a win
3. **Predictive modelling** — build algorithms that predict the winner at 50% and 75% of the game, and use the full end-game feature set to decode the main structural drivers of a win

---

## Repository Contents

| File | Description |
|---|---|
| `jsonstructure.ipynb` | Raw JSON schema exploration and mapping |
| `jsonextraction.ipynb` | Full extraction pipeline — 147 variables per player per game |
| `parquetcleaning.ipynb` | 66-check coherence audit, validation, and cleaning |
| `catan_50model.ipynb` | EDA, feature engineering, and winner prediction at 50% game completion |
| `catan_75model.ipynb` | Winner prediction at 75% — evolution checkpoint with advanced feature engineering |
| `catan_100model.ipynb` | End-game feature attribution — what variables most predict winning |
| `catan_complete.parquet` | Full extracted dataset — all 147 engineered variables |
| `catan_cleaned.parquet` | Final clean dataset ready for analysis |

---

## Data Source

- **Origin:** [github.com/Catan-data/dataset](https://github.com/Catan-data/dataset) — 43,947 anonymised four-player games from Colonist.io
- **Format:** One JSON file per game (~6.9 GB uncompressed)
- **Privacy:** Fully anonymised — no usernames, no user IDs, no country codes; player colours, all game events, and board states preserved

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
| Variables | 147 | 147 |

### Variables (147)

The **Level** column indicates whether a variable is identical for all four players in a game (Game) or varies per player (Player). Validated empirically on both a 200-game random sample and the full dataset. Variables marked with `*` are player-level by definition but are empirically near-zero across the entire clean dataset — see notes below the table.

| # | Variable | Description | Level |
|---|---|---|---|
| 1 | `game_id` | Unique game identifier | Game |
| 2 | `start_time` | Game start timestamp (ISO 8601) | Game |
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
| 63 | `total_knights_in_game` | Knight cards drawn this game (enum 10+11) | Game |
| 64 | `total_vp_cards_in_game` | VP dev cards drawn this game (enum 13) | Game |
| 65 | `total_monopoly_in_game` | Monopoly cards drawn this game (enum 12) | Game |
| 66 | `total_road_building_in_game` | Road Building cards drawn this game (enum 14) | Game |
| 67 | `total_year_of_plenty_in_game` | Year of Plenty cards drawn this game (enum 15) | Game |
| 68 | `events_settlements_built` | Total settlements placed (setup + mid-game). Can exceed 5 — settlements return to supply on city upgrade and can be re-placed. Identity: `events_settlements_built == vp_settlements + events_cities_built` holds 474/474. | Player |
| 69 | `events_cities_built` | Cities placed (mid-game only, type=5, pieceEnum=3) | Player |
| 70 | `events_roads_built` | Total roads placed (setup + mid-game) | Player |
| 71 | `events_first_city_turn` | Turn number of first city built (−1 if never) | Player |
| 72 | `events_bank_trades` | Times player traded with bank/port (event type 116) | Player |
| 73 | `events_player_trades` | Times player traded with another player as proposer (event type 115) | Player |
| 74 | `events_knights_played` | Knight cards played (event type 20, cardEnum 10/11) | Player |
| 75 | `events_vp_cards_played` | VP cards revealed (event type 20, cardEnum 13) — may undercount | Player |
| 76 | `events_monopoly_played` | Monopoly cards played (event type 20, cardEnum 12) | Player |
| 77 | `events_road_building_played` | Road Building cards played (event type 20, cardEnum 14) | Player |
| 78 | `events_year_of_plenty_played` | Year of Plenty cards played (event type 20, cardEnum 15) | Player |
| 79 | `events_robber_moved` | Times robber was moved this game (type=49, from=None) — game-level event | Game |
| 80 | `events_times_discarded` | Times player discarded cards on 7 (event type 55) | Player |
| 81 | `starting_settlement_1` | Corner ID of first starting settlement | Player |
| 82 | `starting_settlement_2` | Corner ID of second starting settlement (null in game 134353330 — abandoned during setup) | Player |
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
| 93 | `achieved_largest_army` | Player held Largest Army at game end (bool) — empirically identical to `vp_largest_army` in clean dataset; see note below | Player |
| 94 | `achieved_longest_road` | Player held Longest Road at game end (bool) — empirically identical to `vp_longest_road` in clean dataset; see note below | Player |
| 95 | `dev_card_efficiency` | `dev_cards_used / dev_cards_bought` (ratio 0–1) | Player |
| 96 | `trade_success_rate` | `successful_trades / proposed_trades` (ratio 0–1) | Player |
| 97 | `seven_ratio` | `dice_count_7 / total_dice_rolls` (robber roll frequency) — game-level because dice are shared | Game |
| 98 | `income_per_turn` | `total_resource_income / total_turns` | Player |
| 99 | `vp_per_turn` | `vp_total / total_turns` (scoring pace) | Player |
| 100 | `resources_per_city` | `rolling_income / (vp_cities + 1)` — excluded from 100% model; see leakage note | Player |
| 101 | `income_rank_in_game` | Rank by `total_resource_income` within game (1=highest) | Player |
| 102 | `vp_rank_in_game` | Rank by `vp_total` within game (1=highest) | Player |
| 103 | `starting_pip_score_1` | Pip score of first starting settlement | Player |
| 104 | `starting_pip_score_2` | Pip score of second starting settlement | Player |
| 105 | `first_to_city` | First player in game to build a city (bool) — derived from `events_first_city_turn`: lowest non-(−1) value per game | Player |
| 106 | `player_brick_drawn` | Brick from dice rolls + starting settlements (type 47 events) | Player |
| 107 | `player_wool_drawn` | Wool from dice rolls + starting settlements | Player |
| 108 | `player_grain_drawn` | Grain from dice rolls + starting settlements | Player |
| 109 | `player_ore_drawn` | Ore from dice rolls + starting settlements | Player |
| 110 | `player_lumber_drawn` | Lumber from dice rolls + starting settlements | Player |
| 111 | `player_brick_from_trades` | Brick from bank/port trades + Year of Plenty (types 116 + 21) | Player |
| 112 | `player_wool_from_trades` | Wool from bank/port trades + Year of Plenty | Player |
| 113 | `player_grain_from_trades` | Grain from bank/port trades + Year of Plenty | Player |
| 114 | `player_ore_from_trades` | Ore from bank/port trades + Year of Plenty | Player |
| 115 | `player_lumber_from_trades` | Lumber from bank/port trades + Year of Plenty | Player |
| 116 | `player_brick_total_from_bank` | Total brick from bank (dice + setup + trades + YoP). Verified: sum across all players per game equals `total_brick_drawn` in all games. | Player |
| 117 | `player_wool_total_from_bank` | Total wool from bank | Player |
| 118 | `player_grain_total_from_bank` | Total grain from bank | Player |
| 119 | `player_ore_total_from_bank` | Total ore from bank | Player |
| 120 | `player_lumber_total_from_bank` | Total lumber from bank | Player |
| 121 | `first_to_longest_road` | First player to claim Longest Road (bool) — type 66 events | Player |
| 122 | `first_to_largest_army` | First player to claim Largest Army (bool) — type 66 events | Player |
| 123 | `settlements_at_25pct` | Active settlements at 25% of game (net of city upgrades) | Player |
| 124 | `cities_at_25pct` | Cities on board at 25% | Player |
| 125 | `has_longest_road_at_25pct` | Holds Longest Road at 25% (bool) — near-zero variance in practice* | Player* |
| 126 | `has_largest_army_at_25pct` | Holds Largest Army at 25% (bool) — near-zero variance in practice* | Player* |
| 127 | `dev_vps_at_25pct` | VP dev cards held at 25% (`victoryPointsState` key `"2"`) | Player |
| 128 | `vp_at_25pct` | VP at 25%: settlements+cities+LR+LA+dev_vps | Player |
| 129 | `is_leading_at_25pct` | Highest VP at 25% (bool; ties → both True) | Player |
| 130 | `settlements_at_50pct` | Active settlements at 50% | Player |
| 131 | `cities_at_50pct` | Cities at 50% | Player |
| 132 | `has_longest_road_at_50pct` | Holds Longest Road at 50% (bool) | Player |
| 133 | `has_largest_army_at_50pct` | Holds Largest Army at 50% (bool) | Player |
| 134 | `dev_vps_at_50pct` | VP dev cards held at 50% | Player |
| 135 | `vp_at_50pct` | VP at 50%: settlements+cities+LR+LA+dev_vps | Player |
| 136 | `is_leading_at_50pct` | Highest VP at 50% (bool; ties → both True) | Player |
| 137 | `settlements_at_75pct` | Active settlements at 75% | Player |
| 138 | `cities_at_75pct` | Cities at 75% | Player |
| 139 | `has_longest_road_at_75pct` | Holds Longest Road at 75% (bool) | Player |
| 140 | `has_largest_army_at_75pct` | Holds Largest Army at 75% (bool) | Player |
| 141 | `dev_vps_at_75pct` | VP dev cards held at 75% | Player |
| 142 | `vp_at_75pct` | VP at 75%: settlements+cities+LR+LA+dev_vps | Player |
| 143 | `is_leading_at_75pct` | Highest VP at 75% (bool; ties → both True) | Player |
| 144 | `port_accesses_total` | Number of distinct ports accessed by player (0–9) | Player |
| 145 | `first_port_access_turn` | Turn when first port access was established (−1 if never) | Player |
| 146 | `has_port_access_at_50` | Player had established port access by the 50% mark (bool) | Player |
| 147 | `first_to_city_at_50` | First player to build a city and did so by the 50% mark (bool) | Player |

**Notes on specific variables:**

`seven_ratio` is game-level — computed from `dice_count_7 / total_dice_rolls`, dice are shared across all players in a game.

`has_largest_army_at_25pct` and `has_longest_road_at_25pct` are technically player-level but are empirically near-zero variance (0.000023 and 0.000348 respectively) across the full clean dataset — no player claims either achievement by the 25% mark in virtually any game. Both are noise features.

`achieved_largest_army` and `achieved_longest_road` were engineered as "ever held at any point" flags but validated on the full dataset: 0 cases of achieved=1 and vp=0 for either. In the clean dataset these are functionally end-game holder flags, not ever-held flags.

Several variables are constant across the entire dataset after cleaning: `victory_points_to_win` always 10, `max_players` always 4, `friendly_robber` always False, `karma_active` always True, `card_discard_limit` always 7, `is_bot` always False, `gold_income` always 0.

**VP formula** across all snapshots and end game: `settlements×1 + cities×2 + longest_road×2 + largest_army×2 + dev_vp_cards×1`.

**Starting position pip scores** follow standard Catan probabilities (6/8 = 5 pips, 5/9 = 4, 4/10 = 3, 3/11 = 2, 2/12 = 1, 7 = 0). Corner adjacency geometry uses (x, y, z): z=0 adjacent to (x,y), (x+1,y), (x,y+1); z=1 adjacent to (x,y), (x−1,y+1), (x,y+1). Individual pip scores per settlement computed separately and merged back.

**Snapshot computation** fires at `completedTurns ≥ floor(totalTurns × pct)` via full event log replay. Longest Road: DFS on each player's road adjacency graph, opponent settlements block the chain, ≥5 roads required, validated 99.2% vs end-game. Largest Army: ≥3 knights AND strictly more than all other players, first-claimer-retains-on-tie, validated 100% vs end-game. VP dev cards tracked via `victoryPointsState` key "2" — server-side count as cards are bought not when revealed; monotonically non-decreasing; validated 100%.

**Port access** sourced from `portEdgeStates` in `initialState.mapState`. 9 ports per game: 4× generic 3:1, one each of brick/grain/ore/lumber/wool 2:1. Port edges mapped to 2 endpoint corners via `edge_to_corners` — adjacency rules derived empirically from 895 setup pairs with 0 errors. 1,188/1,188 port edges validated.

### Known Data Quirks

- **`rolling_income` inconsistency:** 88% of players: diff = +3 vs `player_X_drawn`; 12%: diff = 0. Server-version difference, not a code bug.
- **`player_X_drawn` naming:** Only covers dice production + starting resources (type 47 events). Gap with `total_X_drawn` explained by type 116 + type 21 events.
- **Dev card enum 10:** Never appears — only enum 11 is used for knights. Dead code but harmless.
- **Dev card label swap:** Enums 12 and 13 mislabelled in source. Standard deck has 5 VP cards and 2 monopoly cards but raw counts were reversed; `events_monopoly_played` always 0. Column names swapped to correct.
- **VP key swap:** Source dataset README had VP dictionary keys 2/3/4 swapped. Identified empirically — 121/132 winners reach the target with the corrected mapping vs. 0 with the original.
- **Game 134353330:** Abandoned during setup. Both players have `starting_settlement_2 = null` — the only 2 null values in the full dataset.
- **`events_settlements_built` can exceed 5:** Correct per Catan rules — settlements return to supply on city upgrade. Max observed: 9.
- **Dice rolls vs. total turns:** 4-player games consistently show diff = −8 (8 setup turns, no dice). Six games show diff = −9, likely disconnect/reconnect.
- **35 unparsed event types:** Mostly UI and state sync events. No extracted data is lost.

### Validation Summary

| Check | Result |
|---|---|
| VP key mapping (corrected) | 121/132 winners reach target; 0 false ties |
| Building identity: `events_settlements_built == vp_settlements + events_cities_built` | 474/474 |
| `successful_trades == events_player_trades` | 474/474 |
| `player_X_total_from_bank` sum == `total_X_drawn` per game (all 5 resources) | 132/132 games |
| Snapshot Longest Road vs. end-game | 470/474 (99.2%; 4 genuine tie-break edge cases) |
| Snapshot Largest Army vs. end-game | 474/474 (100%) |
| `achieved_longest_road` vs `vp_longest_road` mismatches | 0 across full dataset (161,604 rows) |
| `achieved_largest_army` vs `vp_largest_army` mismatches | 0 across full dataset (161,604 rows) |
| Winner uniqueness — exactly 1 per game | ✓ |
| VP total formula reconstruction | 0 mismatches |
| Dev cards used ≤ bought, knights played ≤ dev cards bought | 0 violations |
| Cities ≤ 4, roads ≤ 15, total dev cards ≤ 25 per game | Max exactly at limits ✓ |
| Port edge → corner mapping | 1,188/1,188 valid |
| Resource stats and activity stats internal consistency | 0 mismatches |

---

## Methodology

### Stage 1 — JSON Schema Exploration (`jsonstructure.ipynb`)

Before extraction, the raw JSON structure was fully mapped and documented: the nested hierarchy of `playerUserStates`, `playOrder`, `gameSettings`, and `eventHistory`; all event type codes and their meanings; piece enums (road, settlement, city); resource enums (brick, wool, grain, ore, lumber); dev card enums; board coordinate systems (hex, corner, edge); VP dictionary structure; and pip values per dice number. This stage is purely a reference and schema map — no data is produced.

---

### Stage 2 — Feature Extraction (`jsonextraction.ipynb`)

The extraction pipeline parses every game JSON and produces one row per player per game. The entire pipeline is event-replay based — no outcome data is taken at face value without reconstructing it from the event log. Lookup tables defined for all enumerations.

**`parse_events`** counts buildings by phase and piece type, dev cards played by type, completed trades distinguished from proposals using the correct event types (115/116 for completions, not 14/15 which are offers), discard events, and robber moves. Type 22 dev card purchases unreliable — `activityStats.devCardsBought` used instead.

**`get_starting_settlements`**, **`get_adjacent_tiles`**, and **`get_starting_position_features`** locate the first two settlements per player, compute pip score via hex corner adjacency geometry, count unique resource access, and set per-resource and combination access flags.

**`extract_new_features`** tracks each resource independently across three event streams — type 47 (dice/setup production), type 116 (bank/port trades), type 21 (Year of Plenty) — and records first-to achievement flags from type 66 events. `first_to_city` derived from minimum `events_first_city_turn` per game.

**`extract_snapshots`** replays the full event log computing board state at 25%, 50%, and 75% of total turns. Longest Road via **`compute_longest_road`** — DFS on the road adjacency graph implementing the official blocking rule. Edge-to-corner adjacency rules derived empirically from 895 setup pairs with 0 errors.

**`extract_port_features`** maps port edges to corner IDs and replays events to detect settlements/cities on port corners. **`extract_pip_per_settlement`** computes individual pip scores per starting settlement separately and merges back.

Per-player engineered features (dev card efficiency, trade success rate, seven ratio, income per turn, VP per turn, resources per city) computed inline. Within-game income and VP ranks added post-aggregation. Output saved to `catan_complete.parquet`.

---

### Stage 3 — Data Cleaning & Validation (`parquetcleaning.ipynb`)

**66 distinct coherence checks** spanning: data quality and missingness, resource income tracking, VP progression and snapshot monotonicity, achievement validity, building constraints, dev card constraints, income breakdown identity, game completion and winner consistency, game settings consistency, starting position validity, VP snapshot reconstruction at all three horizons, gameplay boundary constraints, data label validation (where the monopoly/VP label swap was caught and corrected), and feature engineering validity.

Filtering: `victory_points_to_win ≠ 10` or `max_players ≠ 4`, `friendly_robber = True`, `karma_active = False`, `card_discard_limit ≠ 7`, any bot player, `gold_income > 0`, two-player games, `rolling_income` vs. resource drawn difference outside [0, −3], and anomalous game states from snapshot and building violations. Nothing silently dropped.

Two features engineered during cleaning: `has_port_access_at_50` and `first_to_city_at_50`.

---

## Evaluation Metric — Game-Level Accuracy

> Standard accuracy, precision, and recall are the wrong tools here and this is worth stating clearly before any model results.

The class imbalance is structural — 3 losers per winner per game. A model predicting every player as a loser achieves ~75% row-level accuracy with zero useful information.

**The metric used throughout this project is game-level accuracy.** For every `game_id`, the model is forced to make exactly one and only one winner prediction — it assigns a predicted probability of winning to each of the four players, then picks the highest as its prediction. If that player is the actual winner, the game scores 1. A custom `strict_game_top1_scorer` implements this and is passed directly into all `RandomizedSearchCV` and `cross_val_score` calls. The models are tuned and evaluated against this metric, not row-level accuracy.

The models function as **within-game rankers** — the goal is consistently placing the true winner at the top of the probability ordering within each group of four players, not crossing any absolute threshold. Row-level precision, recall, and F1 are computed separately for diagnostics only.

### Confusion Matrices

Because the models almost never assign `winner = 1` at the row level — recall ≈ 0.02 in the 50% model, 0.18 in the 75% model — standard confusion matrices look unusual and are not the primary evaluation surface. They are included after each model's results section because the pattern is genuinely interesting: a near-empty true positive cell at 50% reflects extreme probability compression at that horizon, while the 75% and 100% matrices show progressively more confident separation as more game information becomes available. The evolution across the three matrices tells a clear story about what the models are actually doing internally.

*[Confusion matrix visualisations — see individual model notebooks]*

---

## Models — Overview Across All Three Horizons

*[Placeholder — this section will include a cross-model summary block with visualisations showing accuracy evolution across 50%, 75%, and 100% horizons: ~40%, ~48%, ~97%. To be completed with final visualisations.]*

The headline result across all three models: **40% at the 50% game mark → 48% at 75% → 97% at game end.**

The jump from 48% to 97% is not gradual improvement from more game information — it is a phase change. The 100% model has access to variables that are end-game totals only in the current dataset: `resources_used`, `events_roads_built`, `events_knights_played`, `dev_cards_bought`. These are the actual drivers of winning, confirmed by the ablation study (behaviour-only model: 81.9%; snapshot-only: 47.7%; starting position only: 28.1%). The snapshot-based models at 50% and 75% can only see board state, not the underlying behaviour that produced it. This is a **data availability limitation, not a conceptual limitation of snapshot modelling**. A future extraction tracking cumulative action stats at each snapshot horizon — `resources_used_at_50pct`, `roads_built_at_50pct` — would give the mid-game models access to the real signal and would likely break through both ceilings substantially. The current dataset only tracks these as end-game totals.

Key themes for the full cross-model summary:
- Accuracy evolution: 40% → 48% → 97%
- The feature ceiling at each horizon and what causes it
- Most consistently important features across all three models
- What the unstealable vs. stealable VP split reveals at the 75% horizon
- Overall conclusions on what drives winning in standard Catan

---

## 50% Model (`catan_50model.ipynb`)

The working feature set is reduced from 147 to 40 columns — core identifiers, starting position features, 25% and 50% snapshots, and key engineered features including port access and first-to-city flags. Zero missing values. Train-test split via `GroupShuffleSplit` (80/20) by `game_id`. `GroupKFold` (5 splits) throughout cross-validation.

Descriptive statistics and skewness analysis computed for all features. Histograms (50-bin) and per-column bar charts generated. Skewness noted as not particularly informative given the discrete integer nature of most features.

### Baselines — 50% Model

Catan has significant inherent variance — positions shift, leaders collapse, come-from-behind wins are common. Baselines are non-trivial and important to establish carefully.

| Baseline | Accuracy |
|---|---|
| Random (1 of 4 players) | 25.00% |
| VP leader at 50% wins the game | 34.04% |
| Any tied max-VP player at 50% wins | 58.21% *(misleading — see note)* |

The 58.21% figure is a misleading benchmark — it counts any tied leader winning as correct, but a model must pick exactly one. Three LLMs consulted for ceiling estimates: Claude 48%, GPT 62%, Gemini 57%. All three critiqued for anchoring to the 58% metric without accounting for the one-winner-per-game constraint.

*[Placeholder — space reserved for additional baseline commentary.]*

### Feature Engineering — 50% Model

A `FeatureEngineer` class derives: leader VP at 25% and 50% checkpoints, VP difference from leader at each checkpoint, trajectory deltas between checkpoints (VP gain, settlement gain, city gain, dev VP gain), gap-closing metric, full resource coverage at start, city ratio, city ratio gain, and lead status change between checkpoints.

An additional round of AI-assisted feature engineering was attempted. Features suggested by LLMs were implemented and tested and produced no improvement — an independent confirmation of the ceiling.

### Models & Tuning — 50% Model

Four classifiers trained: **Random Forest**, **Extra Trees**, **XGBoost**, **Logistic Regression**. Hyperparameter tuning via `RandomizedSearchCV` with the game-level scorer — XGBoost 120-iteration search over max depth, min child weight, learning rate, n estimators, subsample, colsample by tree, gamma, L1/L2 regularisation; RF and ET 40-iteration searches; LR over C. Isotonic calibration applied post-tuning. Ensembles: hard voting, soft voting, weighted soft voting (multiple weight combinations), OOF stacking with logistic regression meta-learner.

### Results — 50% Model

| Model | Game-Level CV Accuracy |
|---|---|
| Random Forest | 39.36% |
| Extra Trees | 39.50% |
| Logistic Regression | 39.88% |
| XGBoost | 39.97% |

The spread across four architecturally distinct families is **0.6 percentage points** — near-identical convergence that is itself a key finding.

| Ensemble | Test Accuracy |
|---|---|
| Hard Voting | 39.81% |
| Soft Voting (equal weights) | 39.99% |
| Weighted Soft Voting (RF=3, ET=3, XGB=5, LR=2) | 40.37% |
| **Weighted Soft Voting (RF=3, ET=3, XGB=5, LR=4)** | **40.48%** ← best |
| OOF Stacking (meta Logistic Regression) | ~40.00% |

Best result **40.48%** — 15.5 pp above random, 6.5 pp above the VP-leader baseline.

**Row-level diagnostics (not the primary metric):**

| Metric | Value |
|---|---|
| Row-level accuracy | 75.01% |
| Precision (winner class) | 0.60 |
| Recall (winner class) | 0.02 |
| F1 (winner class) | 0.04 |

Near-zero recall — models almost never assign `winner = 1` at the row level. Hard thresholds (P > 0.5) produce 0% recall. Models work purely as rankers.

Mean P(winner) ≈ 0.25, median ≈ 0.24, low standard deviation. ~60–70% of predictions fall in [0.2, 0.3]. Among the 4,811 games the best ensemble called incorrectly:

| True winner ranked | Games | Share |
|---|---|---|
| 2nd by probability | 2,125 | 44.2% |
| 3rd | 1,570 | 32.6% |
| 4th | 1,116 | 23.2% |

| Coverage rule | Result |
|---|---|
| Top-1 strict game-level accuracy | 40.48% |
| Top-2 (winner in top 2 by probability) | ~70–72% |
| Top-3 | ~85–87% |
| Top-4 | 100% |

*[Placeholder — partial credit scoring results to be added. Weighted scheme: rank-2 = 0.6 pts, rank-3 = 0.3 pts, rank-4 = 0.1 pts.]*

`vp_difference_leader_50`, `is_leading_at_50pct`, `vp_gain_25_to_50`, and `gap_closing_25_to_50` rank consistently in the top features across all tree models. Starting position features show moderate importance. After the top 15–20 features, importance drops to near-zero.

### Confusion Matrix — 50% Model

*[Placeholder — confusion matrix visualisation and discussion. Near-zero true positive rate at row level is structurally expected. Sets the reference point for comparison with 75% and 100% matrices.]*

### The Feature Ceiling — 50% Model

All four families, all ensembles, calibration, stacking, and AI-assisted feature engineering converged to 39–40%. Eight-part diagnostic ruled out every non-feature explanation. The 0.6 pp spread across four distinct architectures is the clearest evidence this is a **structural data ceiling**. Estimated absolute ceiling with current features: **42–43%**. The 100% model SHAP analysis later confirmed exactly why: the variables that drive winning are end-game totals only in the current dataset and simply are not available at the 50% snapshot.

---

## 75% Model (`catan_75model.ipynb`)

The 75% model is a direct re-run of the 50% model framework adjusted to the new time horizon — same model families, same evaluation methodology, same game-level accuracy metric. The notebook structure is intentionally parallel. The key differences are the feature set, which now uses the 75% snapshot as its primary horizon, and a more advanced set of engineered features only meaningful at this later game stage. Reduces from 147 to **45 selected columns**.

### Baselines — 75% Model

| Baseline | Accuracy |
|---|---|
| Random (1 of 4 players) | 25.00% |
| VP leader at 75% wins the game | *[placeholder — exact figure to be confirmed]* |
| Any tied max-VP player at 75% wins | *[placeholder]* |

*[Placeholder — LLM ceiling estimates and additional baseline commentary to be added.]*

### New Engineered Features — 75% Model

The `FeatureEngineer` class for the 75% model generates over 40 derived features from the snapshot data, including all trajectory and gap features from the 50% model extended to the 75% horizon, plus:

| Feature | Description |
|---|---|
| `unstealable_vp` | Permanent VP no opponent can take — settlements and cities cannot be lost; VP dev cards cannot be stolen. Computed at all three snapshot horizons. Hard floor of a player's final score. |
| `stealable_vp` | VP that can be claimed by an opponent — Longest Road and Largest Army (2 VP each) can both be taken. Computed at all three snapshot horizons. The fragile portion of a player's score. |
| `vp_acceleration` | Rate of VP gain between consecutive snapshots — positive means building momentum into the final stretch. |
| `pip_score_imbalance` | How lopsided the two starting settlements are. A very lopsided start means one settlement is doing most of the work. |
| `pip_score_min` | Strength of the weaker starting settlement. A strong overall pip score with a very weak second settlement may be more vulnerable to unlucky dice. |
| `lead_count` | How many of the three snapshots (25%, 50%, 75%) the player was leading — 0 to 3. Consistently leading is different from surging late. |
| `vp_rank` | Actual VP rank within the game at each snapshot — full ordinal position (1st–4th), not binary. |
| `rank_improvement` | Whether the player improved their VP rank between consecutive snapshots — captures momentum. |

The `unstealable_vp` / `stealable_vp` split is the most conceptually interesting new addition. A player who has built their score into permanent structures is in a fundamentally different position from a player who holds Longest Road and Largest Army but has fewer buildings — the latter's lead is structurally fragile. `has_longest_road_at_25pct` and `has_largest_army_at_25pct` are confirmed near-zero variance (0.000348 and 0.000023) — noise features in this dataset.

### Models & Tuning — 75% Model

Four classifiers trained: **Random Forest**, **Extra Trees**, **XGBoost**, **Logistic Regression**. Same hyperparameter tuning approach as the 50% model. Best hyperparameters found:

- **XGBoost:** max_depth=7, learning_rate=0.014, n_estimators=871, colsample_bytree=0.97, subsample=0.73, reg_lambda=18.2, reg_alpha=0.0007
- **Logistic Regression:** C=0.00996 (strong regularisation)
- **Extra Trees:** max_depth=13, balanced class_weight, 658 estimators, sqrt features, min_samples_leaf=7
- **Random Forest:** max_depth=15, balanced class_weight, 698 estimators, log2 features, min_samples_leaf=8

Isotonic calibration applied post-tuning. Ensembles: hard voting, soft voting, weighted soft voting [3, 3, 5, 4] (RF, ET, XGB, LR), OOF stacking.

Training data: **129,281 rows across 32,330 unique games** — exactly 4 rows per game. 25.01% base rate for winners, 74.99% for losers.

### Results — 75% Model

| Model | CV Game-Level Accuracy |
|---|---|
| Extra Trees | 47.45% |
| Random Forest | 47.58% |
| Logistic Regression | 47.95% |
| **XGBoost** | **48.49%** ← best single model |

| Ensemble | Test Accuracy |
|---|---|
| Soft Voting (equal weights) | 48.16% |
| Weighted Soft Voting (RF=3, ET=3, XGB=5, LR=4) | 48.15% |
| **Hard Voting** | **48.48%** |
| XGBoost (tuned, test) | 48.43% |
| OOF Stacking (meta Logistic Regression) | 47.95% |

Best result **48.48%** — **8.56 pp improvement over the VP-leader-at-75% baseline**, 8 pp above the 50% model best. OOF stacking at 47.95% is a 0.48 pp loss vs. XGBoost alone — analysis shows only 19.3% of games have all four models agreeing on the winner, meaning the meta-learner has little exploitable signal from the disagreement. Generalisation gap: **−0.06%** (CV 48.49% vs test 48.43%) — effectively zero, confirming the ceiling is genuine and not overfitting.

**Row-level diagnostics (not the primary metric):**

| Metric | Value |
|---|---|
| Row-level accuracy | 75.94% |
| Precision (winner class) | 55.99% |
| Recall (winner class) | 17.69% |

Row-level accuracy is only 0.95 pp above the naive "predict everyone a loser" baseline of 74.99% — all gains are from game-level ranking, not row-level classification.

Predicted probability distribution: mean P(winner) = 0.2488, median = 0.2317, std dev = 0.1617. Only 18.7% of predictions fall in the uncertain 0.4–0.6 range. Zero probability ties across all 8,083 test games. Among the 4,168 games XGBoost called incorrectly:

| True winner ranked | Games | Share |
|---|---|---|
| 2nd by probability | 2,184 | 52.40% |
| 3rd | 1,292 | 31.0% |
| 4th | 692 | 16.6% |

The 52.4% rank-2 figure (vs. 44.2% in the 50% model) shows the 75% model is getting closer in its misses. Weighted partial credit (rank-2 = 0.6 pts, rank-3 = 0.3 pts, rank-4 = 0.1 pts) yields approximately **65–67%**.

| Coverage rule | Result |
|---|---|
| Top-1 strict game-level accuracy | 48.43–48.48% |
| Top-2 | *[placeholder]* |
| Top-3 | *[placeholder]* |
| Top-4 | 100% |

### Confusion Matrix — 75% Model

*[Placeholder — confusion matrix visualisation and discussion. Recall at 17.69% is substantially higher than the 50% model's 2%, reflecting more confident probability separation at the later game state. The 50% → 75% → 100% confusion matrix evolution is one of the clearest illustrations of what additional game information does to the model's internal confidence.]*

### Feature Importance — 75% Model

*[Placeholder — feature importance results to be documented. Key questions: does `unstealable_vp` rank above raw VP figures? Does `vp_acceleration` carry signal beyond snapshot lead flags? Does `lead_count` add anything beyond individual snapshot leading indicators? Does `pip_score_imbalance` or `pip_score_min` surface after controlling for overall pip score?]*

### The Feature Ceiling — 75% Model

All four families cluster between 47.45% and 48.49% in CV — a 1 pp spread, all test results between 47.95% and 48.48%, all ensembles between 48.15% and 48.48%. Same pattern as the 50% model, shifted 8 pp higher. The 75% ceiling is **48%, not 40%** — but it is still a ceiling, and the same data availability limitation applies. The new engineered features add some signal but do not break through the structural limit. Breaking it requires tracking cumulative action stats at snapshot time — that is the data gap.

---

## 100% Model (`catan_100model.ipynb`)

### Purpose and Framing

At game end, you already know who won. There is no real-world prediction value in building a model to identify the winner of a finished game whose complete information you already possess. **The purpose of this model is not prediction. It is attribution.** The question is: given all information about how a game was played from start to finish, which features most strongly characterise and drive a win?

This is the culmination of the project's analytical goals. As a direct consequence, **this model is deliberately prone to leakage and overfitting** in ways the earlier models avoid. The value comes from importance rankings and SHAP decomposition, not the accuracy number.

### Feature Selection and Leakage Decisions

Three variables identified as direct definitional leaks and excluded:

- **`events_cities_built`** — cities cannot be destroyed in standard Catan, so total cities built equals `vp_cities` exactly. Removed.
- **`events_settlements_built`** — combined with other variables can reconstruct `vp_settlements`. Removed.
- **`resources_per_city`** — defined as `rolling_income / (vp_cities + 1)`. With `rolling_income` also in the dataset, `vp_cities` can be back-calculated exactly. Removed.

Variables like `vp_at_75pct` and the full snapshot cluster are heavily correlated with winning but are not definitional leaks — a player leading at 75% still loses a meaningful fraction of games. These are retained.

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

### Baselines — 100% Model

*[Placeholder — baselines to be documented. The VP-leader baseline at game end is structurally different from the 50%/75% versions. The ablation study provides the more informative reference points — see results below.]*

### Models & Tuning — 100% Model

Same four classifiers and tuning approach as the 50% and 75% models. A `FeatureEngineer` pipeline derives 19 temporal trajectory metrics from the snapshot data. Correlation structure checked for pairs above 0.85 — 17 features dropped via the multicollinearity analysis above. SHAP TreeExplainer applied to the tuned XGBoost model for global feature attribution, beeswarm plots, pairwise interaction analysis, feature family comparison, and ablation study.

### Results — 100% Model

| Model | Best CV Game-Level Accuracy |
|---|---|
| Extra Trees (initial CV) | 78.86% |
| Random Forest (initial CV) | 79.25% |
| Extra Trees (tuned) | 82.70% |
| Random Forest (tuned) | 85.91% |
| Logistic Regression | 96.38% |
| **XGBoost** | **97.08%** |

Post-calibration game-level accuracy:

| Model | Calibrated Game-Level Accuracy |
|---|---|
| Extra Trees | 82.70% |
| Random Forest | 85.60% |
| Logistic Regression | 96.33% |
| XGBoost | 96.99% |

| Ensemble | Test Accuracy |
|---|---|
| Hard Voting | 95.42% |
| Soft Voting (equal weights) | 95.51% |
| Weighted Soft Voting (RF=2, ET=2, XGB=5, LR=4) | 96.46% |
| **OOF Stacking (meta Logistic Regression)** | **96.99%** ← best |

Best overall: **96.99%** (OOF stacking) / **96.46%** (Weighted Soft Voting).

**Row-level diagnostics:**

*[Placeholder — row-level accuracy, precision, recall, F1 to be confirmed.]*

Among the 286 games the Weighted Soft Voting ensemble (96.46%) called incorrectly out of 8,083 test games:

| True winner ranked | Games | Share |
|---|---|---|
| 2nd by probability | 266 | 93.01% |
| 3rd | 17 | 5.94% |
| 4th | 3 | 1.05% |

At the XGBoost individual level: 240 incorrect games, 229 (95.42%) with the true winner ranked 2nd. 93–95% of all misses have the true winner ranked second.

*[Placeholder — partial credit scoring and cumulative top-2/3 coverage to be added.]*

### Ablation Study — Feature Family Comparison

Independent XGBoost models trained on each feature family alone:

| Feature Set | Game-Level Accuracy |
|---|---|
| Starting position only | **28.1%** |
| Snapshots only | **47.7%** |
| Behaviour only | **81.9%** |
| Full model (all combined) | **96.4%** |

**Starting position barely matters.** 28.1% is only marginally above random (25% in a 4-player game). This contradicts what many Catan players believe — where you place your initial settlements gives you almost no edge. The snapshot-only model at 47.7% is consistent with the 75% model ceiling, confirming that board state at checkpoints is mildly predictive but not the real signal. The behaviour-only model at 81.9% is the most telling number: what you *do* in the game is far more important than where you started or even what your board looks like at any given snapshot.

### Confusion Matrix — 100% Model

*[Placeholder — confusion matrix visualisation. With the full end-game feature set, the probability compression seen in the 50% and 75% models should be substantially reduced. Comparing all three matrices side by side is one of the most illustrative visuals in the project.]*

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

*[Placeholder — beeswarm plot visualisation from notebook.]*

### The Core Finding — What Actually Drives Winning

The SHAP analysis, permutation importance, ablation study, and dilution diagnostic together paint a consistent picture.

**The three tiers of what matters:**

**Tier 1 — Resource conversion (massive gap to everything else):** `resources_used` at mean |SHAP| 5.23 has more than 2x the importance of the next feature. High values strongly positive, low values strongly negative. Important caveat: `resources_used` is partially tautological — winners build more things, building things costs resources, therefore winners use more resources. It is real signal, but it is also partly a *consequence* of winning rather than purely a cause. The interaction table reinforces its centrality: `resources_used` appears in 5 of the 8 strongest interactions and modifies how the model interprets almost every other feature.

**Tier 2 — Milestone achievements and their costs:** The most strategically interesting finding is the direction contrast between achieving a milestone and pursuing it. `achieved_longest_road` (2.02) and `achieved_largest_army` (1.44) are strongly positive — getting these is valuable. But `events_roads_built` (1.47) is **negative** and `events_knights_played` (0.72) is **negative leaning**. The model is learning that the relationship between investment and achievement matters. Building 12 roads and getting Longest Road is fine. Building 12 roads and not getting it is damaging. The interactions confirm this tension: `events_roads_built ↔ achieved_longest_road` (0.229) and `events_knights_played ↔ achieved_largest_army` (0.206) are among the strongest pairwise interactions.

**Tier 3 — Development card strategy:** Volume bad, efficiency good. `dev_cards_bought` (0.66) and `events_knights_played` (0.72) are negative leaning. `dev_card_efficiency` (0.65) and `events_road_building_played` (0.51) are positive. The specific dev cards that help most are road building (efficient expansion) and VP cards (`dev_vps_at_75pct` at 0.44).

**The rolling income mystery:** `rolling_income` ranks 12th in SHAP (0.23) and 15th in permutation importance (0.0004). Given that the dilution diagnostic confirms the `resource_flow` group has only 1.1x dilution, this low ranking is a real finding, not an artifact of multicollinearity. The model is telling us: it is not about how much income you generate — it is about **what you do with it**. A player with moderate income who builds efficiently beats a player with high income who wastes resources on roads that fail to secure Longest Road or dev cards that don't get used.

**What wins Catan games — in order:**

1. **Convert resources efficiently into buildings and cards** — the single most powerful predictor, though partially tautological
2. **Secure milestone bonuses** — Longest Road and Largest Army are 2 VP each and have enormous model impact
3. **Do not overinvest chasing milestones** — building excess roads or buying excess dev cards actively hurts win probability if the milestone is not achieved
4. **When buying dev cards, use them efficiently** — quality over quantity
5. **Starting position is nearly irrelevant** — 28.1% accuracy starting-position-only vs. 25% random. What you do after setup matters far more than where you place

**One sentence:** Catan rewards efficient resource conversion and strategic milestone capture, not raw income or aggressive overcommitment to any single path.

### Honest Caveats

- **`resources_used` dominance is partly circular** — it is real signal, but winners naturally spend more resources because they are building more. Interpret with care; it does not mean "spend resources and you will win."
- **`rolling_income` suppression** — `rolling_income` correlates at r = 0.79 with `resources_used`. Despite the dilution diagnostic showing clean signal, dice income may be slightly more important than the permutation numbers suggest.
- **These are observational patterns, not causal experiments** — the model finds what correlates with winning across the dataset. Player skill confounds could be present: better players might both use resources efficiently and win more, making efficiency appear causal when it may be a proxy for skill.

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
| Claude, GPT-4, Gemini | AI Tools | Baseline ceiling estimation; AI-assisted feature engineering experiments; multicollinearity reduction approach suggestion |

---

## Data Citation

Catan-data/dataset (2025). *43,947 anonymized 4-player Catan games.* [https://github.com/Catan-data/dataset](https://github.com/Catan-data/dataset)

---

*An end-to-end data science project — from raw event logs to competitive win prediction and attribution in standard Catan.*
