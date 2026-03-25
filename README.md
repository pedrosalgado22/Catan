# Catan Win Prediction — From Raw JSON to Machine Learning

A full end-to-end data science project extracting, engineering, and modelling competitive patterns from 43,947 online Catan games, with the goal of understanding what drives winning and predicting game outcomes from mid-game state.

---

## Research Question

*What drives winning in Catan — and how accurately can we predict the winner from the game state at the halfway point?*

The project is structured around three interconnected goals:

1. **General data exploration** — understand the basic statistical patterns around winning
2. **Win driver analysis** — identify and quantify which game features most strongly explain a win
3. **Predictive modelling** — build algorithms that predict the winner at 50% of the game (and, as an additional reference point, at game end)

---

## Repository Contents

| File | Description |
|---|---|
| `jsonstructure.ipynb` | Raw JSON schema exploration and mapping |
| `jsonextraction.ipynb` | Full extraction pipeline — 142 variables per player per game |
| `parquetcleaning.ipynb` | Coherence audits, validation, and cleaning |
| `catan_50model.ipynb` | EDA, feature engineering, and winner prediction at 50% game completion |
| `catan_100model.ipynb` | End-game winner attribution and feature importance *(coming soon)* |
| `catan_complete.parquet` | Full extracted dataset — all 142 engineered variables |
| `catan_cleaned.parquet` | Final clean dataset ready for analysis |
| `READMEextractiondata.md` | Complete annotated variable legend — all 142 variables |

---

## Data Source

- **Origin:** [github.com/Catan-data/dataset](https://github.com/Catan-data/dataset) — 43,947 anonymized four-player games from Colonist.io
- **Format:** JSON files, one per game (~6.9 GB uncompressed)
- **Privacy:** Fully anonymised — no usernames, no user IDs, no country codes; player colours, all game events and board states preserved

```bash
tar -xzf games.tar.gz
# produces games/ with 43,947 JSON files
```

This project does not redistribute the raw data. Download from the source and point the notebooks at your local `games/` folder.

Each game JSON contains:
- `playerUserStates` — anonymized player info
- `playOrder` — turn order by player colour
- `gameSettings` — game configuration
- `eventHistory` — full event log, end game state, turn count, and initial board state

---

## Dataset Overview

Each row in the dataset represents **one player in one game**. The final clean dataset contains **163,593 rows across 40,912 games** and **142 variables** per row.

### Variable Categories

| Category | Variables | # |
|---|---|---|
| Game metadata | `game_id`, `start_time`, `total_turns`, `game_duration_ms` | 0–3 |
| Game settings | VP threshold, max players, game speed, bot speed, game type, ranked, discord, friendly robber, discard limit, karma | 4–13 |
| Player info | Player ID, colour, colour name, is bot, icon, play order position | 14–19 |
| End game results | `rank`, `winner` | 20–21 |
| VP breakdown | Settlements, cities, dev VP cards, largest army, longest road | 22–26 |
| Activity stats | Dev cards used/bought, resources used, proposed/successful trades, income blocked | 27–32 |
| Resource stats | Trade loss/income, gold income, dev card loss/income, robbing loss/income, rolling loss/income, total loss/score/income | 33–44 |
| Dice stats | Roll count for each value 2–12 | 45–55 |
| Resource cards drawn | Total brick/wool/grain/ore/lumber drawn from bank | 56–60 |
| Dev cards drawn | Total dev cards + breakdown by type (knights, monopoly, VP, road building, year of plenty) | 61–66 |
| Building & event stats | Settlements, cities, roads built; first city turn; bank/player trades; dev cards played by type; robber moves; discards | 67–79 |
| Starting position | Settlement corner IDs, pip score, resource diversity, per-resource access flags, road resource access, city resource access | 80–90 |
| Engineered features | VP total, largest army / longest road achieved, dev card efficiency, trade success rate, seven ratio, income per turn, VP per turn, resources per city, income rank in game, VP rank in game | 91–101 |
| Per-player resource tracking | Per-resource dice/setup production; per-resource bank/port trades + YoP; per-resource total from bank; first-to longest road / largest army flags | 102–119 |
| Game state snapshots (25%) | Settlements, cities, LR, LA, dev VPs, VP, is leading | 120–126 |
| Game state snapshots (50%) | Same as above at 50% of total turns | 127–133 |
| Game state snapshots (75%) | Same as above at 75% of total turns | 134–140 |
| Port access | Total distinct ports accessed; first port access turn | 141–142 |

Full annotated documentation for all 142 variables — including data sources, event type mappings, validation results, and known data quirks — is in `READMEextractiondata.md`.

---

## Methodology

### Stage 1 — JSON Schema Exploration (`jsonstructure.ipynb`)

Before extraction, the raw JSON structure was mapped and documented. This includes the nested hierarchy of `playerUserStates`, `playOrder`, `gameSettings`, and `eventHistory`, along with all event type codes, piece enums, resource enums, development card enums, board coordinate systems (hex, corner, edge), VP dictionary structure, and pip values for each dice number.

---

### Stage 2 — Feature Extraction (`jsonextraction.ipynb`)

The extraction pipeline parses every game JSON and produces one row per player per game. This stage is entirely event-replay based and produces the 142-variable dataset.

**Lookup tables defined:** resource map, dev card map, dice probability weights, tile type map, pip map, VP multipliers, colour name map.

**Core extraction functions:**

- **`parse_events(events, player_color)`** — event replay parser counting buildings (setup and mid-game separately), dev cards played by type, completed trades (bank and player, distinguishing completed transactions from mere proposals), discard events on 7, and robber move events. Known reliability notes documented: type 22 dev card purchases unreliable — `activityStats.devCardsBought` used instead; types 14/15 are trade offers not completions — types 115/116 used for completed trades.

- **`get_starting_settlements(events, player_color)`** — locates the first two settlements placed by each player in the opening phase.

- **`get_adjacent_tiles(corner, tiles)`** — hex grid geometry function mapping corner coordinates (x, y, z) to adjacent tile objects; z=0 (up corner) and z=1 (down corner) each have distinct adjacency rules.

- **`get_starting_position_features(events, player_color, initial_state)`** — computes total pip score across both starting settlements, unique resource count, per-resource access flags, road resource access (lumber + brick), and city resource access (ore + grain).

- **`extract_game_data(filepath)`** — main extraction function; loads JSON, builds bot/icon maps, extracts dice counts, resource card counts, dev card counts, and iterates over all players to call the above functions and assemble the full row. Includes VP calculation with correct multipliers (settlements ×1, cities ×2, VP cards ×1, largest army ×2, longest road ×2) and computes engineered features: dev card efficiency, trade success rate, seven ratio, income per turn, VP per turn, resources per city.

- **`extract_pip_per_settlement(filepath)`** — recomputes individual pip scores for each starting settlement separately, merged back into the main dataset.

- **`extract_new_features(filepath)`** — per-resource tracking from type 47 (dice/setup production), type 116 (bank/port trades), type 21 (Year of Plenty), and type 66 (first-to achievement flags for longest road and largest army). Also derives `first_to_city` flag from minimum first city turn per game.

- **`edge_to_corners(ex, ey, ez)`** — maps edge coordinates to their two endpoint corners for port access computation (three cases for ez=0, 1, 2).

- **`compute_longest_road(road_segments, blocked_corners)`** — DFS pathfinding on the road adjacency graph implementing the official Catan blocking rule (opponent buildings can be reached but not passed through); returns longest chain length.

- **`extract_snapshots(filepath)`** — full event replay computing game state at 25%, 50%, and 75% of total turns. Tracks: net settlements, cities, road segments per player, knight counts, dev VP cards (from `victoryPointsState`), corner owners, and dynamic Largest Army / Longest Road holders including tie-breaking logic (first to 3+ knights holds LA until someone plays strictly more; type 66 events used for LR tie-breaking). Returns settlements, cities, LR flag, LA flag, dev VPs, total VP, and is-leading status at each of the three horizons.

- **`extract_port_features(filepath)`** — maps port edges to corner IDs via coordinate lookup, replays events to detect when players build on port corners, and records total distinct ports accessed and the turn of first port access.

**Important data note discovered during extraction:** VP dev card enums 12 and 13 are mislabeled in the source data (monopoly and VP card labels are swapped). The standard Catan deck has 5 VP cards and 2 monopoly cards; the raw data had these counts reversed, and `events_monopoly_played` was always 0 (consistent with monopoly being used privately). Column names were swapped to correct this.

**Output:** The loop processes all game files, aggregates rows, adds within-game rankings (`income_rank_in_game`, `vp_rank_in_game`), and saves to `catan_complete.parquet`.

**Validation (Cell 11):** 12+ internal coherence checks run on the extracted data covering: rolling income vs. per-resource drawn totals, per-player resource totals vs. game-level aggregates, VP non-decreasing across snapshots, LR/LA uniqueness per snapshot, pip score identity, building identity constraint, dev card constraints, income identity, winner uniqueness, and winner VP validity.

---

### Stage 3 — Data Cleaning & Validation (`parquetcleaning.ipynb`)

**66 distinct coherence checks** were performed across eight categories: data quality and missingness, resource income and tracking, VP progression and snapshots, achievement validity, building constraints, development card constraints, income breakdown, game completion and winner consistency, game settings consistency, starting position validity, VP snapshot reconstruction, gameplay boundary constraints, data label validation, and feature engineering validity.

**Filtering applied (documented criteria, nothing silently dropped):**

- Removed games where `victory_points_to_win ≠ 10` or `max_players ≠ 4` (non-standard variants)
- Removed games where `friendly_robber = True` (non-standard robber rules)
- Removed games where `karma_active = False` (non-standard variant)
- Removed games where `card_discard_limit ≠ 7` (non-standard hand size)
- Removed all games containing any bot players (human-only games retained)
- Removed games with `gold_income > 0` (non-standard gold tile variant)
- Removed two-player games (unrepresentative of standard gameplay)
- Removed games where rolling income vs. resource drawn difference fell outside the acceptable bounds of [0, −3] (accounting for starting settlement resource inconsistency across server versions)
- Removed records with anomalous game states identified through snapshot and building constraint violations

**Known data quirks documented:**
- `rolling_income` inconsistently includes starting settlement resources in ~12% of games (server version difference, not a code bug)
- Dev card enum 10 never appears — only enum 11 is used for knights; enum-10 branch is dead code but harmless
- `proposed_trades` includes failed/rejected proposals; `successful_trades` counts completed player-to-player trades only and excludes bank trades
- VP dev cards tracked via `victoryPointsState` key "2" at snapshot time (monotonically non-decreasing; validated 100% against end-game values)

**Feature engineering additions in cleaning:**
- `has_port_access_at_50` — boolean: player had established port access by the 50% game mark
- `first_to_city_at_50` — boolean: player was first to build a city and did so by the 50% mark

**Dataset size before and after cleaning:**

| | Before | After |
|---|---|---|
| Rows | 171,402 | 163,593 |
| Games | 43,947 | 40,912 |
| Dropped | — | 7,809 rows / 3,035 games (6.91%) |

---

### Stage 4 — EDA & Win Prediction at 50% (`catan_50model.ipynb`)

#### 4.1 — Data Loading and Exploration

Dataset loaded and explored: shape, column types, missing values (zero nulls in cleaned dataset). Feature selection step reduces scope from 142 to 40 carefully chosen columns focusing on core identifiers, starting position features, snapshots at 25% and 50%, and key engineered features including port access and first-to-city.

Descriptive statistics computed (`.describe().T`) and skewness calculated for all numeric features, categorised into low, moderate, and high skewness levels. Note documented: skewness is not particularly meaningful here since most variables are discrete counts.

#### 4.2 — Baseline Establishment

Before any modelling, two reference baselines were established:
- **VP leader at 50% wins:** ~34% of games
- **One of the tied max-VP players at 50% wins:** 58.21% of games

The 58% figure was identified as a misleading baseline — models can only predict one winner per game, so the effective random baseline is 25% and the VP-leader baseline is 34%. Analysis includes commentary from three LLMs (Claude, GPT, Gemini) estimating model ceiling, with estimates ranging from 48% to 62%, and critical analysis of why those estimates require context.

#### 4.3 — Data Visualisation

Histograms across all variables (50-bin distributions). Detailed per-column bar charts showing value frequency distributions for every feature in the working feature set.

#### 4.4 — Train-Test Split

`GroupShuffleSplit` with 20% test size, grouped by `game_id` to prevent game leakage between train and test sets.

#### 4.5 — Feature Engineering Pipeline

**`FeatureEngineer` class (base version)** computes:
- Leader VP at 25% and 50% checkpoints
- VP difference from leader at each checkpoint
- Trajectory deltas between checkpoints: VP gain, settlement gain, city gain, dev VP gain
- Gap-closing metric
- Full resource coverage at start
- City ratio and city ratio gain
- Lead status change between checkpoints

**`FeatureEngineer` extended version** adds AI-suggested features including:
- Relative VP position (VP vs. game mean, VP rank within game)
- Rank improvement between checkpoints
- Game competitiveness measures (VP standard deviation, number of tied leaders)
- Starting position relative strength (pip vs. game mean, pip rank)
- Momentum calculations (VP momentum, city ratio gain, city conversion rate)
- Board presence metrics (total structures, structure gains, structure rank)
- Special cards tracking (LR and LA holdings and gains between checkpoints)
- Interaction terms: leading × special cards, pip score × city ratio, resource diversity × starting pip score, and others

**Additional preprocessing classes:** `BoolToBinary` (bool → int conversion), `DropColumns`, `ScaleNumerical` (standardisation of numeric features excluding identifiers and binary flags).

#### 4.6 — Cross-Validation Setup

`GroupKFold` with 5 splits on `game_id` to prevent game leakage during cross-validated evaluation.

#### 4.7 — Model Comparison

Four classifier families evaluated:
- **Random Forest** (initial: 300 estimators, max depth 6)
- **Extra Trees** (initial: 300 estimators, max depth 6)
- **XGBoost** (initial: 300 estimators, max depth 4)
- **Logistic Regression**

Initial evaluation used standard row-level accuracy. A critical methodological note: row-level accuracy is not the correct metric — the true task is predicting exactly one winner per game. Game-level accuracy (probability ranking → pick highest → score per game) was established as the primary evaluation metric, revealing a meaningful performance gap compared to row-level accuracy.

#### 4.8 — Hyperparameter Tuning

`RandomizedSearchCV` performed on all four model families using the game-level top-1 accuracy as the scoring function:
- **XGBoost** — 120-iteration search over: max depth, min child weight, learning rate, n estimators, subsample, colsample by tree, gamma, regularisation parameters
- **Logistic Regression** — lighter search over C parameter
- **Extra Trees and Random Forest** — 40-iteration searches over: estimators, tree depth, min samples split/leaf, max features, class weight

#### 4.9 — Calibration

Isotonic calibration applied to best estimators from each model family. Calibrated models evaluated through cross-validation for improved probability estimates.

#### 4.10 — Ensemble Methods

Multiple ensemble strategies implemented and evaluated:
- **Hard voting** (majority vote across model predictions, XGBoost probability tie-breaking)
- **Soft voting** (equal-weight probability averaging)
- **Weighted soft voting** (multiple weight combinations tested, including RF=3/ET=3/XGB=5/LR=4 and RF=3/ET=3/XGB=5/LR=2)
- **OOF stacking** (out-of-fold predictions from base models fed to a logistic regression meta-learner)

All ensemble methods enforce exactly one predicted winner per game via rank-based selection.

#### 4.11 — Diagnostic Analysis ("The Wall")

After all models converged around 39–40% game-level accuracy, an exhaustive diagnostic was conducted across 8 analyses:
1. Best hyperparameter review
2. Class distribution and imbalance (3 losers per winner — severe imbalance)
3. Predicted probability distribution (most predictions cluster 0.2–0.3, low variance)
4. Base model disagreement patterns
5. Feature importance from all three tree-based models (top 10 visualised per model)
6. Permutation importance using game-level accuracy drop as metric
7. Train-test generalisation gap
8. Threshold optimisation attempts

**Conclusion:** All four model families independently converge to 39–40% with different architectures, indicating a **feature ceiling**, not a tuning problem. The estimated absolute ceiling with current features is 42–43%. Improving meaningfully beyond this requires either new data sources (game progression beyond 50%, player skill ratings), or problem reformulation as a ranking task.

#### 4.12 — Additional Diagnostics

- **Confusion matrices** (cross-validation, all three top models): revealed extremely low recall — models almost never predict `winner = 1` at the row level
- **Cumulative correctness analysis:** top-1/2/3/4 by probability coverage; 44% of missed games had the true winner as the second-highest probability prediction
- **Partial credit scoring:** weighted scoring scheme for rank-2 (60%), rank-3 (30%), rank-4 (10%) misses
- **Wall chart:** comprehensive visualisation of all game-level accuracies across the project with reference lines for random baseline (25%), VP leader baseline (34%), and LLM ceiling estimates (48.5%)

---

## Key Findings (So Far)

- All tree-based models and logistic regression independently converge to **~39–40% game-level winner prediction accuracy** at 50% game completion — well above the random (25%) and VP-leader (34%) baselines, but consistently below LLM-estimated ceilings
- The performance ceiling is a **feature ceiling**, not a tuning or architecture problem — it persists across Random Forest, Extra Trees, XGBoost, Logistic Regression, calibration, stacking, and all ensemble variants
- Models assign very low winner probabilities row-by-row (clustering 0.2–0.3) and almost never classify anyone as winner at the row level — the predictive signal is comparative/relative, not absolute
- **44% of incorrect game predictions** had the true winner ranked second by probability
- Increasing model accuracy beyond ~42–43% with current features would require new data sources or a different problem framing

---

## Roadmap

### ✅ Completed
- JSON schema exploration and documentation
- Full extraction pipeline — 142 variables per player per game
- VP key correction (source README had keys 2/3/4 swapped — empirically validated and corrected)
- Per-player resource tracking (dice production, bank trades, Year of Plenty — three separate event streams)
- Event replay engine — game state snapshots at 25/50/75% with DFS road graph and knight tracking
- Port access features from initial board state
- 66-check coherence audit + extensive cleaning (40,912 clean games)
- Exploratory data analysis and visualisation
- Feature engineering pipeline (base + extended with 50+ AI-suggested features)
- Proper group-aware train-test split and cross-validation (no game leakage)
- Model comparison: Random Forest, Extra Trees, XGBoost, Logistic Regression
- Hyperparameter tuning on all four model families
- Probability calibration (isotonic)
- Stacking and ensemble methods (hard voting, soft voting, weighted soft voting, OOF stacking)
- Exhaustive diagnostic analysis of the 40% performance ceiling
- Feature importance (built-in tree importance + permutation importance)
- Confusion matrix, probability distribution, and cumulative coverage analyses

### 🔄 In Progress
- End-game winner attribution (`catan_100model.ipynb`) — full 142-variable classifier with SHAP-based feature attribution to identify non-VP drivers of winning

### 🔭 Planned

**End-Game Win Attribution (Gradient Boosted Trees + SHAP)**
Train on the full 142-variable feature set. Primary goal is not predictive accuracy (VP will dominate trivially) but SHAP decomposition to identify which non-VP variables carry independent signal — what explains winning beyond just having more points. This is the baseline and feature attribution layer for everything that follows.

**Strategic Archetype Discovery (Unsupervised Clustering)**
Cluster winning players to empirically recover viable winning strategies. Working hypothesis: Catan has a small number of stable archetypes — resource engine player (high income per turn, low trade reliance), trader (high trade income, high proposed trades), dev card specialist (high dev card efficiency, first to largest army), road runner (first to longest road, high roads built). Approach: HDBSCAN on normalised winner-only rows, K-Means as baseline, cluster profiles interpreted through the variable legend.

**Dynamic Win Probability Estimation (Sequential Modelling)**
Use the three snapshot vectors (25% → 50% → 75%) as a coarse time series and model win probability as a quantity evolving through the game — analogous to in-game win probability in sports analytics. Logistic regression at each horizon as interpretable baseline; recurrent model on the snapshot sequence as extension. Enables construction of a win probability curve and a momentum metric (probability change between horizons) for any game in the dataset.

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3 | Core language |
| Jupyter Notebook | Interactive development (VS Code + Google Colab) |
| `pandas` | Data manipulation |
| `numpy` | Numerical operations |
| `scikit-learn` | Preprocessing, cross-validation, Logistic Regression, Random Forest, Extra Trees, stacking, calibration |
| `xgboost` | Gradient boosted trees |
| `scipy` | Distance metrics |
| `matplotlib` / `seaborn` | Visualisation |
| `pyarrow` | Parquet file I/O |
| `tqdm` | Progress tracking during extraction |
| `ipywidgets` | Interactive notebook widgets |

---

## Data Source

Catan-data/dataset (2025). *43,947 anonymized 4-player Catan games.* [https://github.com/Catan-data/dataset](https://github.com/Catan-data/dataset)

---

*An end-to-end data science project — extraction, engineering, validation, and modelling of competitive Catan gameplay.*
