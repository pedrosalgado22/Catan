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
| `catan_75model.ipynb` | Winner prediction at 75% — evolution checkpoint with advanced feature engineering *(coming soon)* |
| `catan_100model.ipynb` | End-game feature attribution — what variables most predict winning *(coming soon)* |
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

### Variables (147) — Game Level vs Player Level

Variables are classified as **game-level** (identical for all 4 players in the same game) or **player-level** (varies per player). This was validated empirically on both a 200-game random sample and the full dataset of 161,604 rows across 40,413 games, checking what percentage of games have a constant value across all four players for each column.

#### Game-Level Variables

All of the following are constant across all four players within each game. Several are also constant across the **entire dataset** as a direct consequence of the cleaning filters applied — `victory_points_to_win` is always 10, `max_players` always 4, `friendly_robber` always False, `karma_active` always True, `card_discard_limit` always 7, `is_bot` always False, `gold_income` always 0. These are structurally uninformative for modelling but retained for completeness.

`seven_ratio` is game-level because it is computed from `dice_count_7 / total_dice_rolls` — dice rolls are shared across all players in a game.

`has_largest_army_at_25pct` and `has_longest_road_at_25pct` are 100% game-level constant not just by design but empirically — in 100% of games checked, no player has claimed either achievement by the 25% game mark, making these variables all-zero throughout the dataset.

| Category | Variables |
|---|---|
| Game metadata | `game_id`, `start_time`, `total_turns`, `game_duration_ms` |
| Game settings | `victory_points_to_win`, `max_players`, `game_speed`, `bot_speed`, `game_type`, `is_ranked`, `is_discord`, `friendly_robber`, `card_discard_limit`, `karma_active` |
| Dice stats | `dice_count_2` … `dice_count_12` (11 variables), `seven_ratio` |
| Resource pool | `total_brick_drawn`, `total_wool_drawn`, `total_grain_drawn`, `total_ore_drawn`, `total_lumber_drawn` |
| Dev card pool | `total_dev_cards_drawn`, `total_knights_in_game`, `total_vp_cards_in_game`, `total_monopoly_in_game`, `total_road_building_in_game`, `total_year_of_plenty_in_game` |
| Game-level events | `events_robber_moved`, `gold_income` |
| Snapshot flags (all-zero in practice) | `has_largest_army_at_25pct`, `has_longest_road_at_25pct` |

#### Player-Level Variables

| Category | Variables |
|---|---|
| Player info | `player_id`, `player_color`, `player_color_name`, `is_bot`, `database_icon`, `play_order_position` |
| End game results | `rank`, `winner` |
| VP breakdown | `vp_settlements`, `vp_cities`, `vp_dev_cards`, `vp_largest_army`, `vp_longest_road` |
| Activity stats | `dev_cards_used`, `dev_cards_bought`, `dev_card_efficiency`, `resources_used`, `proposed_trades`, `successful_trades`, `trade_success_rate`, `resource_income_blocked` |
| Resource stats | `rolling_income`, `rolling_loss`, `trade_income`, `trade_loss`, `dev_card_income`, `dev_card_loss`, `robbing_income`, `robbing_loss`, `total_resource_income`, `total_resource_loss`, `total_resource_score` |
| Engineered resource | `resources_per_city`, `income_per_turn`, `income_rank_in_game`, `vp_total`, `vp_per_turn`, `vp_rank_in_game` |
| Building & event stats | `events_settlements_built`, `events_cities_built`, `events_roads_built`, `events_first_city_turn`, `events_bank_trades`, `events_player_trades`, `events_knights_played`, `events_vp_cards_played`, `events_monopoly_played`, `events_road_building_played`, `events_year_of_plenty_played`, `events_times_discarded` |
| Achievements | `achieved_largest_army`, `achieved_longest_road`, `first_to_city`, `first_to_largest_army`, `first_to_longest_road` |
| Starting position | `starting_settlement_1`, `starting_settlement_2`, `starting_pip_score`, `starting_pip_score_1`, `starting_pip_score_2`, `starting_resource_diversity`, `has_lumber_start`, `has_brick_start`, `has_ore_start`, `has_grain_start`, `has_wool_start`, `has_road_resources`, `has_city_resources` |
| Per-player resource — drawn | `player_brick_drawn`, `player_wool_drawn`, `player_grain_drawn`, `player_ore_drawn`, `player_lumber_drawn` |
| Per-player resource — trades & YoP | `player_brick_from_trades`, `player_wool_from_trades`, `player_grain_from_trades`, `player_ore_from_trades`, `player_lumber_from_trades` |
| Per-player resource — total from bank | `player_brick_total_from_bank`, `player_wool_total_from_bank`, `player_grain_total_from_bank`, `player_ore_total_from_bank`, `player_lumber_total_from_bank` |
| Port access | `port_accesses_total`, `first_port_access_turn`, `has_port_access_at_50` |
| Snapshot 25% | `settlements_at_25pct`, `cities_at_25pct`, `has_longest_road_at_25pct`, `has_largest_army_at_25pct`, `dev_vps_at_25pct`, `vp_at_25pct`, `is_leading_at_25pct` |
| Snapshot 50% | `settlements_at_50pct`, `cities_at_50pct`, `has_longest_road_at_50pct`, `has_largest_army_at_50pct`, `dev_vps_at_50pct`, `vp_at_50pct`, `is_leading_at_50pct`, `first_to_city_at_50` |
| Snapshot 75% | `settlements_at_75pct`, `cities_at_75pct`, `has_longest_road_at_75pct`, `has_largest_army_at_75pct`, `dev_vps_at_75pct`, `vp_at_75pct`, `is_leading_at_75pct` |

**VP formula** across all snapshots and end game: `settlements×1 + cities×2 + longest_road×2 + largest_army×2 + dev_vp_cards×1`.

**Starting position pip scores** follow standard Catan probabilities (6/8 = 5 pips, 5/9 = 4, 4/10 = 3, 3/11 = 2, 2/12 = 1, 7 = 0). Corner adjacency geometry uses (x, y, z) coordinates: z=0 (up corner) adjacent to tiles (x,y), (x+1,y), (x,y+1); z=1 (down corner) to (x,y), (x−1,y+1), (x,y+1). Individual pip scores per settlement computed separately (`starting_pip_score_1`, `starting_pip_score_2`) and merged back alongside the combined `starting_pip_score`.

**Snapshot computation** fires at `completedTurns ≥ floor(totalTurns × pct)` via full event log replay. Longest Road uses DFS on each player's road adjacency graph — opponent settlements block the chain, ≥5 roads required; validated 99.2% vs end-game (4 mismatches are genuine tie-break edge cases). Largest Army requires ≥3 knights AND strictly more than all other players; first-claimer-retains-on-tie; validated 100% vs end-game. VP dev cards tracked via `victoryPointsState` key "2" per event's `stateChange` — reflects server-side count as cards are bought not when revealed; monotonically non-decreasing; validated 100% against end-game values.

**Port access** sourced from `portEdgeStates` in `initialState.mapState`. 9 ports per game: 4× generic 3:1, one each of brick/grain/ore/lumber/wool 2:1. Port edges mapped to 2 endpoint corners via `edge_to_corners` — adjacency rules derived empirically from 895 setup pairs with 0 errors. Validated: 1,188/1,188 port edges map to valid corner IDs. Building on both corners of the same port counts as 1 access; city upgrades on already-accessed corners do not.

**Important finding on `achieved_largest_army` and `achieved_longest_road`:** These were engineered as "ever held at any point" flags but validated on both a 200-game sample and the full 161,604-row dataset, there are 0 cases where `achieved_longest_road = 1` and `vp_longest_road = 0`, and 0 cases where `achieved_largest_army = 1` and `vp_largest_army = 0`. In this dataset, these flags are functionally identical to the end-game VP holder flags. A player who claimed and then lost Longest Road or Largest Army would show achieved=1, vp=0, but this does not occur in the clean dataset.

### Known Data Quirks

- **`rolling_income` inconsistency:** 88% of players: diff = +3 vs `player_X_drawn`; 12%: diff = 0. Server-version difference in the source dataset, not a code bug. Starting settlement resources are always captured in type 47 events but inconsistently included in `rolling_income`.
- **`player_X_drawn` naming:** Only covers dice production + starting resources (type 47 events). The gap with `total_X_drawn` is fully explained by type 116 (bank/port trades) + type 21 (Year of Plenty) events.
- **Dev card enum 10:** Never appears in this dataset — only enum 11 is used for knights. Dead code but harmless.
- **Dev card label swap:** Enums 12 and 13 mislabelled in source. Standard deck has 5 VP cards and 2 monopoly cards but raw counts were reversed, and `events_monopoly_played` was always 0 (monopoly used privately, not broadcast). Column names swapped to correct.
- **VP key swap:** Source dataset README had VP dictionary keys 2/3/4 swapped. Identified empirically — 121/132 winners reach the target with the corrected mapping vs. 0 with the original — corrected during extraction and validated throughout.
- **Game 134353330:** Abandoned during setup. Both players have `starting_settlement_2 = null` — the only 2 null values in the full dataset.
- **`events_settlements_built` can exceed 5:** Correct per Catan rules — settlements return to supply on city upgrade and can be re-placed. Max observed: 9.
- **Dice rolls vs. total turns:** 4-player games consistently show diff = −8 (8 setup turns, no dice). Six games show diff = −9, likely a disconnect/reconnect turn. Not a code bug.
- **35 unparsed event types:** Mostly UI and state sync events with no relevance to the feature set. No extracted data is lost.

### Validation Summary

| Check | Result |
|---|---|
| VP key mapping (corrected) | 121/132 winners reach target; 0 false ties |
| Building identity: `events_settlements_built == vp_settlements + events_cities_built` | 474/474 |
| `successful_trades == events_player_trades` | 474/474 |
| `player_X_total_from_bank` sum == `total_X_drawn` per game (all 5 resources) | 132/132 games |
| Snapshot Longest Road vs. end-game | 470/474 (99.2%; 4 tie-break edge cases) |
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

Before extraction, the raw JSON structure was fully mapped and documented: the nested hierarchy of `playerUserStates`, `playOrder`, `gameSettings`, and `eventHistory`; all event type codes and their meanings; piece enums (road, settlement, city); resource enums (brick, wool, grain, ore, lumber); dev card enums; board coordinate systems (hex, corner, edge); VP dictionary structure; and pip values per dice number. This stage exists purely as a reference and schema map — no data is produced.

---

### Stage 2 — Feature Extraction (`jsonextraction.ipynb`)

The extraction pipeline parses every game JSON and produces one row per player per game. The entire pipeline is event-replay based — no outcome data is taken at face value without reconstructing it from the event log. Lookup tables defined for all enumerations (resources, dev cards, tile types, pip values, VP multipliers, colour names).

**`parse_events`** counts buildings by phase and piece type, dev cards played by type, completed trades distinguished from proposals using the correct event types (115/116 for completions, not 14/15 which are offers), discard events, and robber moves. Event type reliability documented: type 22 dev card purchases unreliable so `activityStats.devCardsBought` is used instead.

**`get_starting_settlements`**, **`get_adjacent_tiles`**, and **`get_starting_position_features`** locate the first two settlements per player, compute pip score via hex corner adjacency geometry, count unique resource access, and set per-resource and combination access flags.

**`extract_new_features`** tracks each resource independently across three event streams — type 47 (dice/setup production), type 116 (bank/port trades), type 21 (Year of Plenty) — and records first-to achievement flags from type 66 events. `first_to_city` derived from minimum `events_first_city_turn` per game.

**`extract_snapshots`** replays the full event log computing board state at 25%, 50%, and 75% of total turns. Tracks net settlements, cities, road segments as corner-pair tuples, cumulative knight counts, VP dev cards from `victoryPointsState`, corner owners, and dynamic LA/LR holders with full tie-breaking logic. Longest Road via **`compute_longest_road`** — DFS on the road adjacency graph implementing the official blocking rule. Edge-to-corner adjacency rules derived empirically from 895 setup pairs with 0 errors (three cases: ez=0, 1, 2).

**`extract_port_features`** maps port edges from the initial board state to corner IDs and replays events to detect settlements/cities on port corners. **`extract_pip_per_settlement`** computes individual pip scores per starting settlement separately and merges back.

Per-player engineered features (dev card efficiency, trade success rate, seven ratio, income per turn, VP per turn, resources per city) computed inline. Within-game income and VP ranks added post-aggregation. Output saved to `catan_complete.parquet`. A 12+ check internal validation covers resource accounting identities, VP formula correctness, building event constraints, Catan rule boundaries, winner uniqueness, and snapshot reconstruction accuracy.

---

### Stage 3 — Data Cleaning & Validation (`parquetcleaning.ipynb`)

**66 distinct coherence checks** spanning: data quality and missingness, resource income tracking, VP progression and snapshot monotonicity, achievement validity (LA/LR uniqueness per snapshot, knight count minimums, road length minimums), building constraints, dev card constraints, income breakdown identity, game completion and winner consistency, game settings consistency, starting position validity, VP snapshot reconstruction at all three horizons, gameplay boundary constraints, data label validation (where the monopoly/VP label swap was caught and corrected), and feature engineering validity.

Filtering applied: games where `victory_points_to_win ≠ 10` or `max_players ≠ 4`, `friendly_robber = True`, `karma_active = False`, `card_discard_limit ≠ 7`, any game with a bot player, `gold_income > 0`, two-player games, records where `rolling_income` vs. player resource drawn difference fell outside [0, −3], and anomalous game states identified through snapshot and building constraint violations. Nothing silently dropped — all criteria documented with counts.

Two features engineered during cleaning: `has_port_access_at_50` (bool: port established by 50% mark) and `first_to_city_at_50` (bool: first to build a city and did so by 50%).

---

## Evaluation Metric — Game-Level Accuracy

> Standard accuracy, precision, and recall are the wrong tools here and this is worth stating clearly before any model results.

The class imbalance is structural and unavoidable — there are exactly 3 losers per winner in every game. A model predicting every player as a loser achieves ~75% row-level accuracy while providing zero useful information. Standard binary classification metrics break down in this setting.

**The metric used throughout this project is game-level accuracy.** For every `game_id` in the dataset, the model is forced to make exactly one and only one winner prediction. It does this by assigning a predicted probability of winning to each of the four players in the game, then picking the player with the highest probability as its winner prediction. If that player is the actual winner, the game scores 1. If not, 0. Final accuracy is the share of games called correctly.

This is implemented via a custom `strict_game_top1_scorer` function plugged directly into all `RandomizedSearchCV` and `cross_val_score` calls — the models are tuned against this metric, not row-level accuracy. Row-level precision, recall, and F1 are computed separately for diagnostic purposes only, to understand what the models are doing internally, not to measure their performance.

The models function as **within-game rankers** — the goal is consistently placing the true winner at the top of the probability ordering within each group of four players, not crossing any absolute threshold.

### Confusion Matrices

Because the models almost never assign `winner = 1` at the row level (recall ≈ 0.02 in the 50% model), standard confusion matrices are not particularly informative at the row level. They are included after each model's results section for completeness and make for an interesting diagnostic read — the near-empty true positive cell is expected and does not indicate a broken model, it reflects the ranker nature of how these models actually operate. The real behaviour is captured by the game-level metric above, but the confusion matrix structure reveals something genuine about the probability compression happening internally.

*[Confusion matrix visualisations and detailed discussion to be added after 50% and 75% model results — the recall/precision pattern is worth a dedicated discussion given how unusual it looks compared to standard classifier outputs.]*

---

## Models — Overview Across All Three Horizons

*[Placeholder — this section will include a cross-model summary block with visualisations showing accuracy evolution across 50%, 75%, and 100% horizons, the feature ceiling walls hit at each stage, and overall conclusions on the most consistent feature importance patterns and win drivers across all three models. To be completed once all three notebooks are finished.]*

Key themes to be addressed here:
- Maximum accuracy achieved at each horizon and how it evolves from 50% → 75% → 100%
- Whether the same feature ceiling pattern from the 50% model repeats at 75% or if additional game information breaks through it
- Most consistently important features across all three models
- What the unstealable vs. stealable VP split reveals about the nature of Catan leads
- Overall conclusions on what drives winning in standard Catan, synthesised across all three attribution analyses

---

## 50% Model (`catan_50model.ipynb`)

The working feature set is reduced from 147 to 40 columns — core identifiers, starting position features, 25% and 50% snapshots, and key engineered features including port access and first-to-city flags. Zero missing values. Train-test split via `GroupShuffleSplit` (80/20) by `game_id` — ~6,274 training rows, ~1,569 test rows. `GroupKFold` (5 splits) used throughout cross-validation.

Descriptive statistics and skewness analysis computed for all features. Histograms (50-bin) and per-column bar charts generated across all variables in the working set. Skewness noted as not particularly informative given the discrete integer nature of most features.

### Baselines — 50% Model

Catan has significant inherent variance by game design — positions shift, leaders collapse, come-from-behind wins are common. This makes baselines non-trivial and important to establish carefully before any modelling.

| Baseline | Accuracy |
|---|---|
| Random (1 of 4 players) | 25.00% |
| VP leader at 50% wins the game | 34.04% |
| Any tied max-VP player at 50% wins | 58.21% *(misleading — see note)* |

The 58.21% figure is a misleading benchmark — it counts any tied leader winning as correct, but a model must pick exactly one. Three LLMs were consulted for ceiling estimates: Claude 48%, GPT 62%, Gemini 57%. All three critiqued for anchoring to the 58% metric without accounting for the one-winner-per-game constraint.

*[Placeholder — additional baseline discussion and commentary to be added here. Space reserved for further analysis of what "winner past the post" looks like at the 50% mark and any additional reference points.]*

### Feature Engineering — 50% Model

A `FeatureEngineer` class derives: leader VP at 25% and 50% checkpoints, VP difference from leader at each checkpoint, trajectory deltas between checkpoints (VP gain, settlement gain, city gain, dev VP gain), gap-closing metric, full resource coverage at start, city ratio, city ratio gain, and lead status change between checkpoints.

An additional round of AI-assisted feature engineering was attempted — features suggested by LLMs were implemented and tested and produced no improvement, providing an independent confirmation of the ceiling.

### Models & Tuning — 50% Model

Four classifiers trained: **Random Forest**, **Extra Trees**, **XGBoost**, **Logistic Regression**. Hyperparameter tuning via `RandomizedSearchCV` with the game-level scorer on all four — XGBoost with 120-iteration search over max depth, min child weight, learning rate, n estimators, subsample, colsample by tree, gamma, L1/L2 regularisation; RF and ET with 40-iteration searches over estimators, depth, min samples leaf/split, max features, class weight; LR over C. Isotonic calibration applied post-tuning.

Ensemble strategies: hard voting (majority vote, XGBoost probability for tie-breaking), soft voting (equal weights), weighted soft voting (multiple weight combinations tested), and OOF stacking with a logistic regression meta-learner. All ensembles enforce exactly one predicted winner per game via rank-based selection.

### Results — 50% Model

Initial cross-validation before tuning already clustered all four families around 39–40%, which was the first clear signal of a feature ceiling rather than a tuning opportunity. Post-tuning confirmed this.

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

Best result of **40.48%** is 15.5 pp above random and 6.5 pp above the VP-leader baseline. OOF stacking showed minimal improvement, confirming that base model disagreement was not systematically exploitable signal.

**Row-level diagnostics (not the primary metric — see Evaluation Metric section):**

| Metric | Value |
|---|---|
| Row-level accuracy | 75.01% |
| Precision (winner class) | 0.60 |
| Recall (winner class) | 0.02 |
| F1 (winner class) | 0.04 |

Near-zero recall confirms the models almost never assign `winner = 1` at the row level. Hard thresholds (P > 0.5) produce 0% recall. The models work as rankers, not classifiers.

Mean P(winner) ≈ 0.25, median ≈ 0.24, low standard deviation. ~60–70% of predictions fall in [0.2, 0.3]. Among the 4,811 games the best ensemble called incorrectly:

| True winner ranked | Games | Share |
|---|---|---|
| 2nd by probability | 2,125 | 44.2% |
| 3rd | 1,570 | 32.6% |
| 4th | 1,116 | 23.2% |

Nearly half of all misses had the true winner ranked second. The models capture approximate board state ordering but can't make the final discrimination in close games.

| Coverage rule | Result |
|---|---|
| Top-1 strict game-level accuracy | 40.48% |
| Top-2 (winner in top 2 by probability) | ~70–72% |
| Top-3 | ~85–87% |
| Top-4 | 100% |

*[Placeholder — partial credit scoring results to be added here. A weighted partial credit scheme is being developed to give fractional scores for near-misses by probability rank. Results and methodology to be documented once finalised.]*

`vp_difference_leader_50`, `is_leading_at_50pct`, `vp_gain_25_to_50`, and `gap_closing_25_to_50` rank consistently in the top features across all tree models by both built-in and permutation importance. Starting position features show moderate importance. Special card flags variable by model. After the top 15–20 features, importance drops to near-zero.

### Confusion Matrix — 50% Model

*[Placeholder — confusion matrix visualisation and discussion to be added here. The recall/precision pattern produced by the forced game-level ranking mechanism is worth discussing in detail — the near-zero true positive rate at the row level is structurally expected but striking visually. Key point: this is not a failure of the model but a consequence of how the ranker operates — it suppresses row-level positive predictions and discriminates through probability ordering rather than threshold crossing.]*

### The Feature Ceiling — 50% Model

All four model families, all ensembles, calibration, stacking, and AI-assisted feature engineering converged to 39–40%. An eight-part diagnostic ruled out every non-feature explanation — exhaustive tuning, class weighting, train-test gap (tight, no overfitting), model disagreement (noise not signal), threshold analysis, data quality checks. The 0.6 pp spread across four distinct architectures is the clearest evidence this is a **structural feature ceiling**, not a model problem. Estimated absolute ceiling with current features: **42–43%**. Breaching it requires player skill ratings, real-time resource hand counts, or game information beyond the 50% snapshot.

---

## 75% Model (`catan_75model.ipynb`) *(coming soon)*

The 75% model is a direct re-run of the 50% model framework, adjusted for the new time horizon — same model families, same evaluation methodology, same game-level accuracy metric. The notebook is intentionally similar in structure to the 50% model. The key difference is the feature set, which now uses the 75% snapshot as its primary horizon instead of the 50%, and includes a set of more advanced engineered features that are only meaningful at this later stage of the game.

Since the percentage of leading players at 75% who go on to win is similar to the 50% figure, and the underlying game information structure is the same, the expectation going in is that the same feature ceiling will be hit — possibly later in the tuning process, possibly at a modestly higher accuracy, but the same structural wall. This is the hypothesis the 75% model is testing.

### Baselines — 75% Model

*[Placeholder — baselines to be computed and documented once the notebook is complete. Will follow the same structure as the 50% model baselines: random (25%), VP leader at 75% wins, any tied max-VP player wins, and LLM ceiling estimates. The winner-past-the-post figure at 75% is expected to be meaningfully higher than at 50% given the later game state, and will set the reference point for model performance.]*

### New Engineered Features — 75% Model

In addition to the base snapshot and trajectory features from the 50% model adapted to the 75% horizon, the following new features are introduced:

| Feature | Description |
|---|---|
| `unstealable_vp` | VP that is permanent and cannot be taken away — settlements and cities cannot be lost once built, and VP dev cards cannot be stolen. This represents the hard floor of a player's final score. |
| `stealable_vp` | VP that can be taken away by another player — Longest Road and Largest Army can both be claimed by opponents. This represents the fragile portion of a player's current score. |
| `vp_acceleration` | Whether the player is speeding up or slowing down — computed from the rate of VP gain between snapshots. Positive acceleration means the player is building momentum into the final stretch. |
| `pip_score_imbalance` | How lopsided the two starting settlements are — computed from `starting_pip_score_1` and `starting_pip_score_2`. A very lopsided start means one settlement is doing most of the work and resource diversity is likely suffering. |
| `pip_score_min` | Strength of the weaker starting settlement. A player with a strong overall pip score but a very weak second settlement may be more vulnerable to unlucky dice than their total pip score suggests. |
| `lead_count` | How many of the three snapshots (25%, 50%, 75%) the player was leading — ranges 0 to 3. A player leading consistently across all three is different from a player who surged late. |
| `vp_rank` | Actual rank by VP within the game at the 75% snapshot — not a binary leading flag but the full ordinal position (1st, 2nd, 3rd, 4th). |
| `rank_improvement` | Whether the player improved their VP rank between the 50% and 75% snapshots — captures late-game momentum and whether a player is climbing or falling. |

The `unstealable_vp` and `stealable_vp` split is the most conceptually interesting new addition. The hypothesis is that a high `unstealable_vp` count is a stronger predictor of winning than the same raw VP total where a portion is stealable — a player who has built their score into permanent structures is in a fundamentally different position than a player who holds Longest Road and Largest Army but has fewer buildings. Whether this actually shows up as a meaningful feature is one of the core questions the 75% model is designed to test.

These features are computed at all three snapshot horizons (25%, 50%, 75%) where applicable, giving the model information about how each metric has evolved over the course of the game, not just its current value.

### Models & Tuning — 75% Model

*[Placeholder — same model families and tuning approach as the 50% model, adapted to the 75% feature set. To be documented once the notebook is complete.]*

### Results — 75% Model

*[Placeholder — results to be documented once complete. Will include game-level accuracy across all models and ensembles, comparison against the 50% model results, and analysis of whether the new engineered features (especially unstealable/stealable VP split) add meaningful signal beyond the raw snapshot variables.]*

### Confusion Matrix — 75% Model

*[Placeholder — confusion matrix visualisation and discussion to be added here. Expected to show a similar recall/precision pattern to the 50% model given the same ranker mechanism, but with potential differences given the later game state and more informative features.]*

### Feature Importance — 75% Model

*[Placeholder — feature importance results to be documented once complete. Key question: does `unstealable_vp` rank highly relative to raw VP figures? Does `vp_acceleration` carry signal beyond the snapshot lead flags? Does `lead_count` add anything beyond individual snapshot leading indicators?]*

---

## 100% Model (`catan_100model.ipynb`) *(coming soon)*

### Purpose and Framing

The 100% model is different in nature from the 50% and 75% models and needs to be understood as such.

At game end, you already know who won — the winner variable is right there in the dataset. There is no real-world prediction value in building a model to identify the winner of a finished game whose complete information you already possess. **The purpose of this model is not prediction. It is attribution.** The question is: given all the information about how a game was played from start to finish, which features most strongly characterise and drive a win?

This is the culmination of the project's analytical goals. The 50% and 75% models are about prediction under uncertainty — what can you see coming? The 100% model is about explanation — what actually happened, and why did that player win?

As a direct consequence, **this model is deliberately prone to leakage and overfitting** in ways the 50% and 75% models are designed to avoid. The end-game feature set contains variables that are heavily correlated with winning by construction — that is precisely what makes them informative for attribution. The value extracted from this model comes from the importance rankings and SHAP decomposition, not from the accuracy number.

### Feature Selection and Leakage Decisions

Not all end-game variables are included. The following were identified as direct definitional leaks and excluded — variables that either mathematically equal a VP component or allow a VP component to be back-calculated exactly:

- **`events_cities_built`** — in standard Catan cities cannot be destroyed or lost, so total cities built equals `vp_cities` exactly, the largest single VP component. Removed.
- **`events_settlements_built`** — removed alongside `events_cities_built`. Combined with other variables it can reconstruct `vp_settlements`.
- **`resources_per_city`** — defined as `rolling_income / (vp_cities + 1)`. With `rolling_income` also in the dataset, a tree model can back-calculate `vp_cities` exactly. Removed.

Variables like `vp_at_75pct`, `is_leading_at_75pct`, and the full snapshot cluster are heavily correlated with winning but are not definitional leaks — a player leading at 75% loses a meaningful fraction of games. These are retained because the correlation is the information being studied.

No variable remaining in the feature set is a deterministic component of final VP or reconstructs one exactly. There is real prediction work left for the model to do.

### Baselines — 100% Model

*[Placeholder — baselines to be established once the notebook is built. Given that the model has access to full end-game information, the baselines will be different in character from the 50% and 75% models. The VP-leader baseline at game end is trivially very high since the winner has the highest VP by definition — the interesting baseline here is what a model achieves when VP-adjacent variables are excluded, or what a starting-position-only model achieves as a lower bound on early-game signal.]*

### Methodology — 100% Model

*[Placeholder — methodology to be documented once `catan_100model.ipynb` is complete. Will cover: final feature set used after leakage removals, model families trained (expected: XGBoost/LightGBM as primary for SHAP compatibility), hyperparameter tuning approach, SHAP global and per-player decomposition, and feature importance rankings.]*

### Results — 100% Model

*[Placeholder — results to be documented once complete. Will include game-level accuracy, row-level diagnostic metrics, SHAP summary plots, top features by both built-in importance and SHAP values, and interpretation of which non-VP variables carry independent signal after controlling for board state.]*

### Confusion Matrix — 100% Model

*[Placeholder — confusion matrix visualisation and discussion to be added here. Given the much richer end-game feature set, the recall/precision dynamics may be different from the 50% and 75% models — worth examining whether the ranker compression pattern persists or whether end-game features allow the model to assign more confidently separated probabilities.]*

### Key Questions This Model Is Designed to Answer

- Does starting pip score carry independent signal after controlling for total income — does a good start matter beyond the resources it generates?
- What does trade behaviour look like for winners vs. losers — are winners more self-sufficient or more active traders?
- Does dev card efficiency matter independently of how many cards were bought?
- How much does first-to-city timing explain wins beyond what VP at 75% already captures?
- Do robbing income and robbing loss net out, or does one side of the robber interaction carry more predictive weight than the other?
- What resource mix at game end characterises winners most consistently?
- Does `unstealable_vp` at game end dominate over total VP as a predictor, or does the model treat them equivalently?
- Which of the three snapshot horizons (25%, 50%, 75%) carries the most residual attribution signal after controlling for end-game totals?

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
| `tqdm` | Utility | Progress tracking during extraction loops |
| `ipywidgets` | Utility | Interactive notebook widgets |
| `matplotlib` | Visualisation | Core plotting |
| `seaborn` | Visualisation | Statistical visualisation |
| Claude, GPT-4, Gemini | AI Tools | Baseline ceiling estimation; AI-assisted feature engineering experiments |

---

## Data Citation

Catan-data/dataset (2025). *43,947 anonymized 4-player Catan games.* [https://github.com/Catan-data/dataset](https://github.com/Catan-data/dataset)

---

*An end-to-end data science project — from raw event logs to competitive win prediction and attribution in standard Catan.*
