# Catan Win Prediction — From Raw JSON to Machine Learning

An end-to-end data science project that extracts, engineers, cleans, and models competitive patterns from 43,947 online Catan games, with the goal of understanding what drives winning and predicting game outcomes from the mid-game state.

> **Scope:** All analysis targets **standard, vanilla 4-player games with a 10 VP win condition** — the canonical competitive format. Non-standard variants (different VP thresholds, player counts, bot players, gold tiles, friendly robber, non-standard karma/discard rules) are identified and excluded during cleaning.

---

## Research Question

*What drives winning in Catan — and how accurately can we predict the winner from the game state at the halfway point?*

The project is structured around three interconnected goals:

1. **General data exploration** — understand the basic statistical patterns around winning
2. **Win driver analysis** — identify and quantify which game features most strongly explain a win
3. **Predictive modelling** — build algorithms that predict the winner at 50% of the game, and separately use end-game data to decode and classify the main structural drivers of a win

---

## Repository Contents

| File | Description |
|---|---|
| `jsonstructure.ipynb` | Raw JSON schema exploration and mapping |
| `jsonextraction.ipynb` | Full extraction pipeline — 142 variables per player per game |
| `parquetcleaning.ipynb` | 66-check coherence audit, validation, and cleaning |
| `catan_50model.ipynb` | EDA, feature engineering, and winner prediction at 50% game completion |
| `catan_100model.ipynb` | End-game feature attribution — which variables most predict winning *(coming soon)* |
| `catan_complete.parquet` | Full extracted dataset — all 142 engineered variables |
| `catan_cleaned.parquet` | Final clean dataset ready for analysis |

---

## Data Source

- **Origin:** [github.com/Catan-data/dataset](https://github.com/Catan-data/dataset) — 43,947 anonymized four-player games from Colonist.io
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

Each row represents **one player in one game**. The final clean dataset contains **163,593 rows across 40,912 games** and **142 variables** per row.

| | Before Cleaning | After Cleaning |
|---|---|---|
| Rows | 171,402 | 163,593 |
| Games | 43,947 | 40,912 |
| Dropped | — | 7,809 rows / 3,035 games (6.91%) |
| Variables | 142 | 142 |

### Variables

#### Game Metadata & Settings

| # | Variable | Description |
|---|---|---|
| 0 | `game_id` | Unique game identifier |
| 1 | `start_time` | Game start timestamp (ISO 8601) |
| 2 | `total_turns` | Total number of turns in the game |
| 3 | `game_duration_ms` | Game duration in milliseconds |
| 4 | `victory_points_to_win` | VP threshold to win (standard: 10) |
| 5 | `max_players` | Maximum players allowed in lobby |
| 6 | `game_speed` | Game speed setting (int enum) |
| 7 | `bot_speed` | Bot action speed setting (int enum) |
| 8 | `game_type` | Game mode type (int enum) |
| 9 | `is_ranked` | Whether game affects ELO ranking (bool) |
| 10 | `is_discord` | Whether game was played via Discord (bool) |
| 11 | `friendly_robber` | Robber cannot target players with ≤2 VP (bool) |
| 12 | `card_discard_limit` | Cards held before forced discard on 7 (standard: 7) |
| 13 | `karma_active` | Whether karma system is active (bool) |

#### Player Info & Results

| # | Variable | Description |
|---|---|---|
| 14 | `player_id` | Player colour key from `endGameState` |
| 15 | `player_color` | Colour integer: 1=Blue, 2=Red, 3=Orange, 4=Brown, 5=White, 6=Green, 9=Cyan, 11=Purple |
| 16 | `player_color_name` | Player colour as string |
| 17 | `is_bot` | Whether player is a bot (bool) |
| 18 | `database_icon` | Player avatar icon ID |
| 19 | `play_order_position` | Turn order position 1–4 (1 = first) |
| 20 | `rank` | Final rank (1 = winner, 4 = last) |
| 21 | `winner` | Whether this player won (bool) |

#### Victory Points (Raw Breakdown)

| # | Variable | Description |
|---|---|---|
| 22 | `vp_settlements` | Settlements on board at game end (1 VP each) |
| 23 | `vp_cities` | Cities on board at game end (2 VP each) |
| 24 | `vp_dev_cards` | VP dev cards held (1 VP each) — VP key 2 |
| 25 | `vp_largest_army` | Held Largest Army at end (0/1, worth 2 VP) — VP key 3 |
| 26 | `vp_longest_road` | Held Longest Road at end (0/1, worth 2 VP) — VP key 4 |

> **Note on VP keys:** The source dataset's own README had VP dictionary keys 2/3/4 swapped. Identified empirically — 121/132 winners reaching the target with the corrected mapping vs. 0 with the original — corrected during extraction and validated throughout.

#### Activity Stats (`endGameState.activityStats`)

| # | Variable | Description |
|---|---|---|
| 27 | `dev_cards_used` | Total development cards played |
| 28 | `dev_cards_bought` | Total development cards purchased |
| 29 | `resources_used` | Total resource cards spent |
| 30 | `proposed_trades` | All trade proposals — includes failed/rejected, bank and player |
| 31 | `successful_trades` | Player-to-player trades completed as proposer — excludes bank trades |
| 32 | `resource_income_blocked` | Times robber blocked resource income |

> `proposed_trades − (events_bank_trades + events_player_trades)` varies widely (−14 to +49), confirming `proposed_trades` includes failed proposals. `successful_trades` matches `events_player_trades` 474/474 (bank trades not counted).

#### Resource Stats (`endGameState.resourceStats`)

| # | Variable | Description |
|---|---|---|
| 33 | `trade_loss` | Resources lost through trades |
| 34 | `gold_income` | Resources from gold tiles (0 in standard games; all non-zero cases dropped) |
| 35 | `dev_card_loss` | Resources spent buying dev cards |
| 36 | `robbing_loss` | Resources lost to robber/knight |
| 37 | `rolling_loss` | Resources lost to 7 being rolled (discard) |
| 38 | `trade_income` | Resources gained through trades |
| 39 | `dev_card_income` | Resources gained from dev cards (YoP/Monopoly) |
| 40 | `robbing_income` | Resources gained by using robber/knight |
| 41 | `rolling_income` | Resources gained from dice rolls |
| 42 | `total_resource_loss` | Total resources lost (all sources) |
| 43 | `total_resource_score` | Net resource score (income − loss) |
| 44 | `total_resource_income` | Total resources gained (all sources) |

#### Dice Stats, Resource Cards Drawn & Dev Cards Drawn (Game Level)

| # | Variable | Description |
|---|---|---|
| 45–55 | `dice_count_2` … `dice_count_12` | Times each dice value was rolled this game |
| 56–60 | `total_brick_drawn` … `total_lumber_drawn` | Total of each resource drawn from bank (dice production + bank trades + Year of Plenty) |
| 61 | `total_dev_cards_drawn` | Total dev cards drawn from bank |
| 62 | `total_knights_in_game` | Knight cards drawn (enums 10+11) |
| 63 | `total_monopoly_in_game` | Monopoly cards drawn (enum 12) |
| 64 | `total_vp_cards_in_game` | VP dev cards drawn (enum 13) |
| 65 | `total_road_building_in_game` | Road Building cards drawn (enum 14) |
| 66 | `total_year_of_plenty_in_game` | Year of Plenty cards drawn (enum 15) |

> **Dev card label swap:** Enums 12 and 13 were mislabelled in the source data. The standard deck has 5 VP cards and 2 monopoly cards, but the raw data showed totals reversed, and `events_monopoly_played` was always 0 (consistent with monopoly being used privately, not broadcast). Column names were swapped to correct this.

#### Building & Event Stats (Player Level, Parsed from Event Log)

| # | Variable | Description |
|---|---|---|
| 67 | `events_settlements_built` | Total settlements placed (setup + mid-game). Can exceed 5 — settlements return to supply on city upgrade and can be re-placed. Identity: `events_settlements_built == vp_settlements + events_cities_built` holds 474/474. |
| 68 | `events_cities_built` | Cities placed (mid-game only) |
| 69 | `events_roads_built` | Total roads placed (setup + mid-game) |
| 70 | `events_first_city_turn` | Turn number of first city built (−1 if never) |
| 71 | `events_bank_trades` | Times player traded with bank/port (event type 116) |
| 72 | `events_player_trades` | Times player traded with another player as proposer (event type 115) |
| 73 | `events_knights_played` | Knight cards played |
| 74 | `events_monopoly_played` | Monopoly cards played |
| 75 | `events_vp_cards_played` | VP cards revealed (may undercount) |
| 76 | `events_road_building_played` | Road Building cards played |
| 77 | `events_year_of_plenty_played` | Year of Plenty cards played |
| 78 | `events_robber_moved` | Times robber was moved — **game-level**, not player-level |
| 79 | `events_times_discarded` | Times player discarded cards on a 7 roll |

> **Event type reliability notes:** Type 22 (dev card purchases) is unreliable — `activityStats.devCardsBought` used instead. Types 14/15 are trade *offers*, not completions — types 115/116 used for completed trades. 35 event types are unparsed (mostly UI/state events with no relevance to the feature set; no data loss).

#### Starting Position (Player Level)

| # | Variable | Description |
|---|---|---|
| 80 | `starting_settlement_1` | Corner ID of first starting settlement |
| 81 | `starting_settlement_2` | Corner ID of second starting settlement |
| 82 | `starting_pip_score` | Sum of pip values across all tiles adjacent to both starting settlements |
| 83 | `starting_resource_diversity` | Count of unique resources adjacent to starting settlements |
| 84–88 | `has_lumber_start` … `has_wool_start` | Per-resource access flags at start (bool) |
| 89 | `has_road_resources` | Has both lumber AND brick at start (bool) |
| 90 | `has_city_resources` | Has both ore AND grain at start (bool) |

Pip values follow standard Catan probabilities: 6 and 8 = 5 pips, 5 and 9 = 4, 4 and 10 = 3, 3 and 11 = 2, 2 and 12 = 1, 7 = 0. Corner adjacency geometry uses (x, y, z) coordinates: z=0 (up corner) is adjacent to tiles (x,y), (x+1,y), (x,y+1); z=1 (down corner) to (x,y), (x−1,y+1), (x,y+1). Individual pip scores per settlement computed separately and merged back.

#### Engineered Features

| # | Variable | Description |
|---|---|---|
| 91 | `vp_total` | settlements×1 + cities×2 + vp_cards×1 + army×2 + road×2 |
| 92 | `achieved_largest_army` | Player held Largest Army (bool) |
| 93 | `achieved_longest_road` | Player held Longest Road (bool) |
| 94 | `dev_card_efficiency` | `dev_cards_used / dev_cards_bought` (0–1) |
| 95 | `trade_success_rate` | `successful_trades / proposed_trades` (0–1) |
| 96 | `seven_ratio` | `dice_count_7 / total_dice_rolls` |
| 97 | `income_per_turn` | `total_resource_income / total_turns` |
| 98 | `vp_per_turn` | `vp_total / total_turns` |
| 99 | `resources_per_city` | `rolling_income / (vp_cities + 1)` |
| 100 | `income_rank_in_game` | Rank by `total_resource_income` within game (1 = highest) |
| 101 | `vp_rank_in_game` | Rank by `vp_total` within game (1 = highest) |

#### Per-Player Resource Tracking

Three separate event streams tracked independently: type 47 (dice/setup production), type 116 (bank/port trades), type 21 (Year of Plenty).

| # | Variable | Description |
|---|---|---|
| 102 | `first_to_city` | First player in game to build a city (bool) |
| 103–107 | `player_brick_drawn` … `player_lumber_drawn` | Per-resource from dice rolls + starting settlements (type 47) |
| 108–112 | `player_brick_from_trades` … `player_lumber_from_trades` | Per-resource from bank/port trades + Year of Plenty (types 116 + 21) |
| 113–117 | `player_brick_total_from_bank` … `player_lumber_total_from_bank` | Total per-resource from bank (drawn + trades + YoP). Verified: sum across all players equals game-level total for all 5 resources in all games. |
| 118 | `first_to_longest_road` | First player to claim Longest Road (bool) — from type 66 events |
| 119 | `first_to_largest_army` | First player to claim Largest Army (bool) — from type 66 events |

#### Game State Snapshots at 25%, 50%, and 75% of Total Turns

Snapshots fire at `completedTurns ≥ floor(totalTurns × pct)` and are computed by full event log replay. **Longest Road** computed via DFS on each player's road adjacency graph — opponent settlements block the chain, ≥5 roads required; validated 99.2% vs. end-game (4 mismatches are genuine tie-break edge cases). **Largest Army** requires ≥3 knights AND strictly more than all other players; first-claimer-retains-on-tie; validated 100% vs. end-game. **VP dev cards** tracked via `victoryPointsState` key "2" from each event's `stateChange` — reflects server-side count as cards are bought, not when revealed; monotonically non-decreasing; validated 100% against end-game values.

Each snapshot provides 7 variables — `settlements_at_Xpct`, `cities_at_Xpct`, `has_longest_road_at_Xpct`, `has_largest_army_at_Xpct`, `vp_at_Xpct`, `is_leading_at_Xpct`, `dev_vps_at_Xpct` — 21 variables total across the three horizons (indices 120–140).

VP formula at snapshots: `settlements×1 + cities×2 + LR×2 + LA×2 + dev_vps×1`.

#### Port Access Features

Source: `portEdgeStates` in `initialState.mapState`. 9 ports per game: 4× generic 3:1 (type 1), one each of brick/grain/ore/lumber/wool 2:1 (types 2–6). Port edges mapped to 2 endpoint corners via `edge_to_corners` (adjacency rules derived empirically from 895 setup pairs, 0 errors). Validated: 1,188/1,188 port edges across all games map to valid corner IDs. A player "accesses" a port by placing a settlement or city on either of the port's 2 corners — building on both corners counts as 1 access; city upgrades on already-accessed corners do not create new accesses.

| # | Variable | Description |
|---|---|---|
| 141 | `port_accesses_total` | Number of distinct ports accessed by player (0–9) |
| 142 | `first_port_access_turn` | Turn when first port access was established (−1 if never) |

---

### Known Data Quirks

| Quirk | Detail |
|---|---|
| `rolling_income` inconsistency | Inconsistently includes/excludes starting settlement resources. 88% of players: diff = +3 vs `player_X_drawn`; 12%: diff = 0. Server-version difference, not a code bug. |
| `player_X_drawn` naming | Covers only dice production + starting resources (type 47 events). The gap with `total_X_drawn` is fully explained by type 116 + type 21 events. |
| Dev card enum 10 | Never appears in this dataset — only enum 11 is used for knights. Enum-10 branch is dead code but harmless. |
| Dev card label swap | Enums 12 and 13 mislabelled in source; monopoly and VP card column names swapped to correct. |
| VP key swap | Source README had VP dict keys 2/3/4 swapped; corrected empirically during extraction. |
| Game 134353330 | Abandoned during setup (2 events). Both players have `starting_settlement_2 = null` — the only 2 null values in the dataset. |
| `events_settlements_built` can exceed 5 | Correct per Catan rules — settlements return to supply on upgrade and can be re-placed. Max observed: 9. |
| Dice rolls vs. total turns | 4-player games: diff consistently −8 (8 setup turns, no dice). Six games have diff = −9 (likely disconnect/reconnect). Not a code bug. |

---

### Validation Summary

| Check | Result |
|---|---|
| VP key mapping (corrected) | 121/132 winners reach target; 0 false ties |
| Building identity: `events_settlements_built == vp_settlements + events_cities_built` | 474/474 |
| `successful_trades == events_player_trades` | 474/474 |
| `player_X_total_from_bank` sum == `total_X_drawn` (all 5 resources) | 132/132 games |
| Winner uniqueness (exactly 1 per game) | ✓ |
| VP total formula | 0 mismatches |
| `achieved_largest_army` / `achieved_longest_road` | 0 mismatches |
| Snapshot Longest Road vs. end-game | 470/474 (99.2%; 4 tie-break edge cases) |
| Snapshot Largest Army vs. end-game | 474/474 (100%) |
| Dev cards used ≤ bought | 0 violations |
| Knights played ≤ dev cards bought | 0 violations |
| Cities ≤ 4 per player, roads ≤ 15 per player | Max exactly 4 and 15 ✓ |
| Total dev cards per game ≤ 25 | Max exactly 25 ✓ |
| Port edge → corner mapping | 1,188/1,188 valid |
| Resource stats internal consistency | 0 mismatches |
| Activity stats (6 fields) | 0 mismatches |

---

## Methodology

### Stage 1 — JSON Schema Exploration (`jsonstructure.ipynb`)

Before extraction, the raw JSON structure was fully mapped and documented: the nested hierarchy of `playerUserStates`, `playOrder`, `gameSettings`, and `eventHistory`; all event type codes and their meanings; piece enums (road, settlement, city); resource enums; dev card enums; board coordinate systems (hex, corner, edge); VP dictionary structure; and pip values per dice number.

---

### Stage 2 — Feature Extraction (`jsonextraction.ipynb`)

The extraction pipeline parses every game JSON and produces one row per player per game. The full pipeline is event-replay based — no outcome data is taken at face value without parsing the event log. Lookup tables defined for all enumerations. Core extraction functions:

**`parse_events`** counts buildings by phase and piece type, dev cards played by type, completed trades distinguished from proposals, discard events, and robber moves. Event type reliability is documented: type 22 dev card purchases unreliable, `activityStats.devCardsBought` used instead; types 14/15 are trade offers, types 115/116 used for completions.

**`get_starting_settlements`**, **`get_adjacent_tiles`**, and **`get_starting_position_features`** locate the first two settlements per player, compute pip score via hex corner adjacency geometry (z=0 and z=1 corner rules), count unique resource access, and set per-resource and combination access flags.

**`extract_new_features`** tracks each resource independently across three event streams — type 47 (dice/setup production), type 116 (bank/port trades), type 21 (Year of Plenty) — and records first-to achievement flags from type 66 events.

**`extract_snapshots`** replays the full event log to compute board state at 25%, 50%, and 75% of total turns. Tracks net settlements, cities, road segments per player as corner-pair tuples, knight counts, VP dev cards from `victoryPointsState`, corner owners, and dynamic LA/LR holders with tie-breaking logic. Longest Road computed via **`compute_longest_road`** — DFS on the road adjacency graph implementing the official blocking rule (opponent settlements can be reached but not passed through). Edge-to-corner adjacency rules for the DFS derived empirically from 895 setup pairs with 0 errors.

**`extract_port_features`** maps port edges to corner IDs, replays events to detect settlements/cities on port corners, records distinct ports accessed and turn of first access.

**`extract_pip_per_settlement`** computes individual pip scores per starting settlement separately, merged back into the main dataset.

Engineered features computed per player: dev card efficiency, trade success rate, seven ratio, income per turn, VP per turn, resources per city. Within-game income and VP rankings added post-aggregation. Output saved to `catan_complete.parquet`.

---

### Stage 3 — Data Cleaning & Validation (`parquetcleaning.ipynb`)

**66 distinct coherence checks** across: data quality and missingness, resource income tracking, VP progression and snapshot monotonicity, achievement validity, building constraints, dev card constraints, income breakdown identity, game completion and winner consistency, game settings consistency, starting position validity, VP snapshot reconstruction, gameplay boundary constraints, data label validation, and feature engineering validity.

**Filtering criteria (all documented, nothing silently dropped):**

- `victory_points_to_win ≠ 10` or `max_players ≠ 4` → non-standard variants
- `friendly_robber = True`, `karma_active = False`, `card_discard_limit ≠ 7` → non-standard rules
- Any bot player present → human-only games retained
- `gold_income > 0` → non-standard gold tile variant
- Two-player games → excluded as unrepresentative
- `rolling_income` vs. resource drawn difference outside [0, −3] → server version anomalies
- Anomalous game states identified through snapshot and building constraint violations

**Feature engineering additions in cleaning:** `has_port_access_at_50` (port established by the 50% game mark, bool) and `first_to_city_at_50` (first to build a city and did so by the 50% mark, bool).

---

### Stage 4 — Winner Prediction at 50% (`catan_50model.ipynb`)

**Data setup:** After column selection, working feature set reduces from 142 to 40 columns — core identifiers, starting position features, 25% and 50% snapshots, and key engineered features including port access and first-to-city. Zero missing values. `GroupShuffleSplit` (80/20) by `game_id` to prevent game leakage — ~6,274 training rows and ~1,569 test rows. `GroupKFold` (5 splits) used throughout cross-validation.

**Descriptive statistics** and skewness analysis computed for all features, categorised low/moderate/high. Histograms (50-bin) and per-column bar charts generated across all variables. Noted: skewness values are not particularly informative given the discrete integer nature of the features.

**Baselines established before any modelling:**

| Baseline | Accuracy |
|---|---|
| Random (1 of 4 players) | 25.00% |
| VP leader at 50% wins the game | 34.04% |
| Any tied max-VP player at 50% wins | 58.21% *(misleading — see below)* |

The 58.21% figure is explicitly identified as a misleading benchmark — it counts any tied leader winning as correct, whereas a model must pick exactly one winner. Three LLMs were asked to estimate a performance ceiling: Claude at 48%, GPT at 62%, Gemini at 57%. All three were critiqued for anchoring to the 58% metric without accounting for the one-winner-per-game constraint.

---

#### ⚠️ Metric Design — Game-Level Accuracy

> **This is the central methodological distinction of the modelling work.**
>
> Standard row-level accuracy is the wrong metric for this problem. The class imbalance is structural: 3 losers per winner per game. Predicting every player as a loser yields ~75% row accuracy with zero predictive information.
>
> **The correct metric is game-level accuracy:** for each game, rank all four players by predicted winner probability, select the highest-probability player as the predicted winner, and score 1 if correct — 0 otherwise. This is how every model, every ensemble, and every cross-validation fold is evaluated throughout the project. A custom `strict_game_top1_scorer` function implements this and is passed directly into all `RandomizedSearchCV` and `cross_val_score` calls.
>
> This design means the models function as **within-game rankers**, not binary classifiers. The goal is consistently placing the true winner at the top of the probability ordering within each group of four players — not crossing any absolute threshold.

---

**Feature engineering pipeline:** A `FeatureEngineer` class derives: leader VP at 25% and 50% checkpoints, VP difference from the leader at each checkpoint, trajectory deltas between checkpoints (VP gain, settlement gain, city gain, dev VP gain), a gap-closing metric, full resource coverage at start, city ratio, city ratio gain, and lead status change between checkpoints.

**Models trained:** Random Forest, Extra Trees, XGBoost, Logistic Regression.

**Hyperparameter tuning** via `RandomizedSearchCV` with the game-level top-1 accuracy scorer on all four families:
- **XGBoost** — 120-iteration search: max depth, min child weight, learning rate, n estimators, subsample, colsample by tree, gamma, L1/L2 regularisation
- **Random Forest / Extra Trees** — 40-iteration search: estimators, max depth, min samples leaf/split, max features, class weight
- **Logistic Regression** — search over regularisation parameter C

**Isotonic calibration** applied to the best estimator from each family post-tuning.

**Ensemble methods** tested:
- Hard voting (majority vote, XGBoost probability for tie-breaking)
- Soft voting with equal weights
- Weighted soft voting (multiple weight combinations: RF/ET/XGB/LR = 3/3/5/4 and 3/3/5/2)
- OOF stacking — base models generate out-of-fold predictions; a logistic regression meta-learner trains on these unbiased predictions

All ensembles enforce exactly one predicted winner per game via rank-based selection.

**AI-assisted feature engineering** was attempted — additional features suggested by LLMs were implemented and tested. This produced no improvement over the base feature set, providing an independent confirmation of the feature ceiling.

**Diagnostics:** An eight-part wall analysis was conducted after convergence was observed — covering hyperparameter review, class distribution, probability distribution, model disagreement patterns, feature importance (built-in tree importance + permutation importance with game-level accuracy drop), train-test generalisation gap, threshold analysis, and data quality checks. Confusion matrices via cross-validation, cumulative winner-ranking coverage, and a partial-credit scoring scheme were also computed.

---

## Results — 50% Model

#### Model Performance

| Model | Game-Level CV Accuracy |
|---|---|
| Random Forest | 39.36% |
| Extra Trees | 39.50% |
| Logistic Regression | 39.88% |
| XGBoost | **39.97%** |

The spread across all four architecturally distinct families is **0.6 percentage points** — near-identical convergence that is itself a key finding.

| Ensemble | Test Accuracy |
|---|---|
| Hard Voting | 39.81% |
| Soft Voting (equal weights) | 39.99% |
| Weighted Soft Voting (RF=3, ET=3, XGB=5, LR=2) | 40.37% |
| **Weighted Soft Voting (RF=3, ET=3, XGB=5, LR=4)** | **40.48%** ← best overall |
| OOF Stacking (meta Logistic Regression) | ~40.00% |

The best result — **40.48%** — sits 15.5 pp above random and 6.5 pp above the VP-leader baseline, but falls short of all three LLM ceiling estimates.

#### Row-Level Metrics (Diagnostic Only)

When the best XGBoost model is evaluated at the row level:

| Metric | Value |
|---|---|
| Row-level accuracy | 75.01% |
| Precision (winner class) | 0.60 |
| Recall (winner class) | **0.02** |
| F1 (winner class) | 0.04 |

Near-zero recall confirms the models almost never assign `winner = 1` at the row level. Hard thresholds (P(winner) > 0.5) produce 0% recall — no feature combination reliably pushes any player's probability that high. The models work as rankers, not classifiers.

#### Predicted Probability Distribution

Mean P(winner) ≈ 0.25, median ≈ 0.24, low standard deviation. Approximately 60–70% of all predictions fall in the range [0.2, 0.3]. This compressed, uncertain distribution is consistent with limited discriminative information in the feature set at the 50% mark.

#### True Winner Ranking Among Misses

Among the 4,811 games where the best ensemble made an incorrect prediction:

| True winner ranked | Games | Share |
|---|---|---|
| 2nd by probability | 2,125 | **44.2%** |
| 3rd by probability | 1,570 | 32.6% |
| 4th by probability | 1,116 | 23.2% |

Nearly half of all missed predictions had the true winner ranked second. The models capture approximate board state ordering but cannot make the final discrimination in close games.

#### Cumulative and Partial Credit Coverage

| Selection rule | Coverage |
|---|---|
| Top-1 strict | 40.48% |
| Top-2 (winner in top 2 by probability) | ~70–72% |
| Top-3 | ~85–87% |
| Top-4 | 100% |

A partial-credit scoring scheme (rank-2 miss = 0.6 pts, rank-3 = 0.3 pts, rank-4 = 0.1 pts) yields approximately **51–52%** partial score, indicating meaningful ordinal signal even where strict prediction fails.

#### Feature Importance

`vp_difference_leader_50`, `is_leading_at_50pct`, `vp_gain_25_to_50`, and `gap_closing_25_to_50` consistently rank in the top features across all three tree-based models by both built-in importance and permutation importance. Starting position features (`starting_pip_score`, `starting_resource_diversity`) show moderate importance. Special card flags (LA, LR) show variable importance by model. After approximately the top 15–20 features, importance drops to near-zero — the available signal appears exhausted.

#### The Feature Ceiling

After all models, ensembles, calibration, stacking, and AI-assisted feature engineering converged to 39–40%, an eight-part diagnostic ruled out alternative explanations one by one: tuning was exhaustive; class weighting adjustments did not help; the train-test gap is tight (not overfitting); model disagreement is mostly noise not exploitable signal; no threshold placement recovers meaningful recall; data quality is clean. The convergence of four distinct model families within 0.6 pp is the clearest signal that this is a **structural feature ceiling**, not a tuning or architecture problem.

**Estimated absolute ceiling with current features: 42–43%.** Breaching this requires new data sources — player skill ratings, real-time resource counts, or game progression information beyond the 50% snapshot — or a reformulation of the problem as an explicit ranking task.

---

## Planned Next Steps

### `catan_100model.ipynb` — End-Game Feature Attribution

The end-game model trains on the **full 142-variable feature set** using the complete game state. The goal is not predictive accuracy (VP trivially dominates) but **SHAP-based decomposition** — which non-VP variables carry independent signal when all end-state information is available? What does winning look like structurally beyond just accumulating points?

Planned approach: Gradient Boosted Trees (XGBoost/LightGBM) as the base model, SHAP values computed globally and per-player. Features of particular interest: starting pip score contribution after controlling for income, dev card efficiency relative to board income, trade behaviour differences between winners and losers, first-to-city timing, and resource mix at game end. This analysis feeds directly into feature selection for trajectory modelling and archetype discovery.

### Strategic Archetype Discovery (Clustering)

Cluster winning players to empirically recover viable Catan strategies. Working hypothesis: there are a small number of stable archetypes — the resource engine player (high `income_per_turn`, low trade reliance), the trader (high `trade_income`, high `proposed_trades`), the dev card specialist (high `dev_card_efficiency`, `first_to_largest_army`), the road runner (`first_to_longest_road`, high `events_roads_built`). Approach: HDBSCAN on normalised winner-only rows, K-Means as baseline, cluster profiles interpreted through the full variable set. With 40,912 games, the sample is sufficient to recover stable archetypes if they exist.

### Dynamic Win Probability Estimation

Use the three snapshot vectors (25% → 50% → 75%) as a coarse time series and model win probability as a quantity evolving through the game — analogous to in-game win probability models in sports analytics. Logistic regression at each horizon as an interpretable baseline; a recurrent model on the snapshot sequence as an extension. This enables construction of a per-game win probability trajectory and a momentum metric (probability delta between horizons) that may carry signal not captured by static snapshot features.

---

## Tech Stack

### Languages & Environment

| Tool | Purpose |
|---|---|
| Python 3 | Core analysis language |
| Jupyter Notebooks | Interactive development |
| VS Code | Primary IDE |
| Markdown | Documentation |

### Data & ML

| Library | Usage |
|---|---|
| `pandas` | Data manipulation and aggregation |
| `numpy` | Numerical operations |
| `scikit-learn` — `ensemble` | `RandomForestClassifier`, `ExtraTreesClassifier`, `VotingClassifier` |
| `scikit-learn` — `model_selection` | `GroupShuffleSplit`, `GroupKFold`, `RandomizedSearchCV`, `cross_val_score`, `cross_val_predict` |
| `scikit-learn` — `preprocessing` | `StandardScaler` |
| `scikit-learn` — `pipeline` | `Pipeline` |
| `scikit-learn` — `linear_model` | `LogisticRegression` |
| `scikit-learn` — `base` | `BaseEstimator`, `TransformerMixin` (custom transformer classes) |
| `scikit-learn` — `compose` | `ColumnTransformer` |
| `scikit-learn` — `metrics` | `accuracy_score`, `precision_recall_fscore_support`, `confusion_matrix` |
| `scikit-learn` — `calibration` | `CalibratedClassifierCV` (isotonic calibration) |
| `xgboost` | Gradient boosted trees |
| `scipy.stats` | Statistical distributions for hyperparameter search spaces |
| `tqdm` | Progress tracking during extraction loops |
| `ipywidgets` | Interactive notebook widgets |

### Visualisation

| Library | Usage |
|---|---|
| `matplotlib` | Core plotting |
| `seaborn` | Statistical visualisation |

### Data I/O & External

| Tool | Usage |
|---|---|
| `pyarrow` / Parquet | Columnar dataset storage and I/O |
| `json` / `glob` | Raw JSON game file parsing |
| `urllib.request` / `pathlib` | File handling and dataset download |
| GitHub API + OAuth token authentication | Dataset loading in hosted notebook environment |
| CSV | Intermediate data format |

### AI & Analysis Tools

| Tool | Usage |
|---|---|
| Claude, GPT-4, Gemini | Baseline ceiling estimation; AI-assisted feature engineering experiments (documented in `catan_50model.ipynb`) |

---

## Data Citation

Catan-data/dataset (2025). *43,947 anonymized 4-player Catan games.* [https://github.com/Catan-data/dataset](https://github.com/Catan-data/dataset)

---

*An end-to-end data science project — from raw event logs to competitive win prediction in standard Catan.*
