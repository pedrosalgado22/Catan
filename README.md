# Catan Win Prediction — From Raw JSON to Machine Learning

An end-to-end data science project that extracts, engineers, cleans, and models competitive patterns from 43,947 online Catan games, with the goal of understanding what drives winning and predicting game outcomes from the mid-game state.

> **Scope:** All analysis targets **standard vanilla 4-player games with a 10 VP win condition** — the canonical competitive format. Non-standard variants (different VP thresholds, player counts, bot players, gold tiles, friendly robber, non-standard karma or discard rules) are identified and excluded during cleaning.

---

## Research Question

*What drives winning in Catan — and how accurately can we predict the winner from the game state at the halfway point?*

The project is structured around three interconnected goals:

1. **General data exploration** — understand the basic statistical patterns around winning
2. **Win driver analysis** — identify and quantify which game features most strongly explain a win
3. **Predictive modelling** — build algorithms that predict the winner at 50% of the game, and separately use the full end-game feature set to decode and classify the main structural drivers of a win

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

Each row represents **one player in one game**. The final clean dataset contains **163,593 rows across 40,912 games** and **142 variables** per row, covering environmental metadata, player actions, starting position quality, resource flows, game state snapshots at three horizons, and engineered performance metrics.

| | Before Cleaning | After Cleaning |
|---|---|---|
| Rows | 171,402 | 163,593 |
| Games | 43,947 | 40,912 |
| Dropped | — | 7,809 rows / 3,035 games (6.91%) |
| Variables | 142 | 142 |

### Variables (142)

| Category | Variables | # |
|---|---|---|
| Game metadata | `game_id`, `start_time`, `total_turns`, `game_duration_ms` | 0–3 |
| Game settings | VP threshold to win, max players, game speed, bot speed, game type, ranked flag, discord flag, friendly robber, card discard limit, karma active | 4–13 |
| Player info | Player ID, colour integer and name, is bot, avatar icon, play order position (1–4) | 14–19 |
| End game results | `rank` (1 = winner), `winner` (bool) | 20–21 |
| VP breakdown | Settlements (×1 VP), cities (×2 VP), VP dev cards (×1 VP), largest army held (×2 VP), longest road held (×2 VP) | 22–26 |
| Activity stats | Dev cards used and bought, resources used, proposed trades (all, including failed), successful player-to-player trades, times robber blocked income | 27–32 |
| Resource stats | Trade loss/income, gold income, dev card loss/income, robbing loss/income, rolling loss/income, total loss, total score, total income | 33–44 |
| Dice stats | Roll count for each value 2–12 — game level | 45–55 |
| Resource cards drawn | Total brick, wool, grain, ore, lumber drawn from bank (dice + bank trades + YoP) — game level | 56–60 |
| Dev cards drawn | Total dev cards + breakdown: knights, monopoly, VP cards, road building, year of plenty — game level | 61–66 |
| Building & event stats | Settlements, cities, roads built; first city turn; bank and player trades completed; dev cards played by type (knights, monopoly, VP, road building, YoP); robber moves (game level); times discarded on 7 | 67–79 |
| Starting position | Corner IDs of both starting settlements, total pip score, resource diversity count, per-resource access booleans (lumber, brick, ore, grain, wool), road resource access (lumber + brick), city resource access (ore + grain) | 80–90 |
| Engineered features | VP total formula, largest army / longest road achieved flags, dev card efficiency ratio, trade success rate, seven ratio, income per turn, VP per turn, resources per city, within-game income rank, within-game VP rank | 91–101 |
| Per-player resource tracking | `first_to_city` flag; per-resource dice/setup production (brick, wool, grain, ore, lumber); per-resource bank/port trades + YoP; per-resource total from bank (verified: sum across all players equals game-level total in all games); first-to longest road and largest army flags | 102–119 |
| Game state snapshots | At 25%, 50%, and 75% of total turns: settlements, cities, longest road held, largest army held, total VP, is-leading flag, VP dev cards held — 7 variables × 3 horizons = 21 variables | 120–140 |
| Port access | Total distinct ports accessed (0–9), turn of first port access (−1 if never) | 141–142 |

**VP formula** across all snapshots and end game: `settlements×1 + cities×2 + longest_road×2 + largest_army×2 + dev_vp_cards×1`.

**Starting position pip scores** follow standard Catan probabilities (6/8 = 5 pips, 5/9 = 4, 4/10 = 3, 3/11 = 2, 2/12 = 1, 7 = 0). Adjacent tile geometry uses hex corner coordinates (x, y, z): z=0 (up corner) adjacent to tiles (x,y), (x+1,y), (x,y+1); z=1 (down corner) adjacent to (x,y), (x−1,y+1), (x,y+1). Individual pip scores per settlement computed separately and merged back.

**Snapshot computation** fires at `completedTurns ≥ floor(totalTurns × pct)` via full event log replay. Longest Road uses DFS on each player's road adjacency graph — opponent settlements block the chain, ≥5 roads required; validated at 99.2% vs end-game (4 mismatches are genuine tie-break edge cases). Largest Army requires ≥3 knights AND strictly more than all other players; first-claimer-retains-on-tie; validated 100% vs end-game. VP dev cards tracked via `victoryPointsState` key "2" per event's `stateChange` — reflects the server-side count as cards are bought (not when revealed), monotonically non-decreasing, validated 100% against end-game values.

**Port access** sourced from `portEdgeStates` in `initialState.mapState`. 9 ports per game: 4× generic 3:1, one each of brick/grain/ore/lumber/wool 2:1. Port edges mapped to 2 endpoint corners via `edge_to_corners` — adjacency rules derived empirically from 895 setup pairs with 0 errors. Validated: 1,188/1,188 port edges map to valid corner IDs. Building on both corners of the same port counts as 1 access; city upgrades on already-accessed corners do not create new accesses.

### Known Data Quirks

- **`rolling_income` inconsistency:** Inconsistently includes/excludes starting settlement resources. 88% of players: diff = +3 vs `player_X_drawn`; 12%: diff = 0. Server-version difference across the source dataset, not a code bug.
- **`player_X_drawn` naming:** Covers only dice production + starting resources (type 47 events). The gap with `total_X_drawn` is fully explained by type 116 (bank/port trades received) + type 21 (Year of Plenty) events.
- **Dev card enum 10:** Never appears in this dataset — only enum 11 is used for knights. The enum-10 mapping is dead code but causes no harm.
- **Dev card label swap:** Enums 12 and 13 are mislabelled in the source data. The standard deck has 5 VP cards and 2 monopoly cards, but raw counts were reversed, and `events_monopoly_played` was always 0 (monopoly used privately, not broadcast). Column names were swapped to correct this.
- **VP key swap:** The source dataset's own README had VP dictionary keys 2/3/4 swapped. Identified empirically — 121/132 winners reach the target with the corrected mapping vs. 0 with the original — corrected during extraction and validated throughout.
- **Game 134353330:** Abandoned during setup (2 events). Both players have `starting_settlement_2 = null` — the only 2 null values in the full dataset.
- **`events_settlements_built` can exceed 5:** Correct per Catan rules — settlements return to supply on city upgrade and can be re-placed. Max observed: 9.
- **Dice rolls vs. total turns:** 4-player games consistently show a diff of −8 (8 setup turns, no dice rolled). Six games show diff = −9, likely a disconnect/reconnect turn. Not a code bug.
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

The extraction pipeline parses every game JSON and produces one row per player per game. The entire pipeline is event-replay based — no outcome data is taken at face value without reconstructing it from the event log. Lookup tables are defined for all enumerations (resources, dev cards, tile types, pip values, VP multipliers, colour names).

The core extraction functions are **`parse_events`**, which counts buildings by phase and piece type, dev cards played by type, completed trades distinguished from proposals using the correct event types (115/116 for completions, not 14/15 which are offers), discard events, and robber moves; **`get_starting_settlements`** and **`get_adjacent_tiles`**, which locate each player's opening settlements and compute pip score and resource access via hex corner adjacency geometry; and **`get_starting_position_features`**, which assembles the full starting position feature block including per-resource flags, road resource access (lumber + brick), and city resource access (ore + grain).

Per-player resource flows are tracked across three independent event streams via **`extract_new_features`**: type 47 (dice and setup production), type 116 (bank and port trades), and type 21 (Year of Plenty). First-to achievement flags for Longest Road and Largest Army are captured from type 66 events. The `first_to_city` flag is derived from the minimum `events_first_city_turn` per game.

Game state snapshots at 25%, 50%, and 75% are computed by **`extract_snapshots`**, which replays the full event log tracking net settlements, cities, road segments as corner-pair tuples, cumulative knight counts, VP dev cards from `victoryPointsState`, corner owners, and dynamic LA/LR holders including tie-breaking logic. Longest Road is computed via **`compute_longest_road`**, a DFS implementation on the road adjacency graph that enforces the official blocking rule — opponent settlements can be reached but not passed through. Edge-to-corner adjacency rules used in both the snapshot engine and port extraction were derived empirically from 895 setup pairs with 0 errors (three cases: ez=0, 1, 2).

Port access is handled by **`extract_port_features`**, which maps port edges from the initial board state to corner IDs and replays events to detect when players build on port corners. Individual pip scores per starting settlement are computed separately by **`extract_pip_per_settlement`** and merged back into the main dataset.

Per-player engineered features — dev card efficiency, trade success rate, seven ratio, income per turn, VP per turn, resources per city — are computed inline during extraction. Within-game income and VP rank columns are added after aggregation. The full dataset is saved to `catan_complete.parquet`.

A 12+ check internal validation is run on the extracted data covering resource accounting identities, VP formula correctness, building event constraints, Catan rule boundaries (cities ≤ 4, roads ≤ 15, dev cards ≤ 25), winner uniqueness, and snapshot reconstruction accuracy.

---

### Stage 3 — Data Cleaning & Validation (`parquetcleaning.ipynb`)

**66 distinct coherence checks** were performed spanning: data quality and missingness, resource income tracking, VP progression and snapshot monotonicity, achievement validity (LA/LR uniqueness per snapshot, knight count minimums, road length minimums), building constraints, dev card constraints, income breakdown identity, game completion and winner consistency, game settings consistency, starting position validity, VP snapshot reconstruction at all three horizons, gameplay boundary constraints, data label validation (where the monopoly/VP label swap was caught and corrected), and feature engineering validity.

Filtering applied across standard-format criteria: games where `victory_points_to_win ≠ 10` or `max_players ≠ 4`, games with `friendly_robber = True`, `karma_active = False`, or `card_discard_limit ≠ 7`, any game containing a bot player, games with `gold_income > 0` (non-standard gold tile variant), two-player games (unrepresentative), and records where `rolling_income` vs. player resource drawn difference fell outside the acceptable bounds of [0, −3]. Anomalous game states identified through snapshot and building violation checks were also removed. Nothing is silently dropped — all removal criteria are documented with counts.

Two additional features were engineered during cleaning: `has_port_access_at_50` (bool: player had established port access by the 50% game mark) and `first_to_city_at_50` (bool: player was the first to build a city and did so by the 50% mark).

---

### Stage 4 — EDA & Winner Prediction at 50% (`catan_50model.ipynb`)

The working feature set is reduced from 142 to 40 columns — core identifiers, starting position features, 25% and 50% snapshots, and key engineered features including port access and first-to-city flags. The dataset contains zero missing values. The train-test split uses `GroupShuffleSplit` (80/20) grouped by `game_id` to guarantee no game is split across train and test (~6,274 training rows, ~1,569 test rows). `GroupKFold` with 5 splits on `game_id` is used throughout cross-validation for the same reason.

Descriptive statistics are computed for all numeric features with skewness categorised into low, moderate, and high. Histograms across all variables (50-bin) and per-column bar charts for every feature in the working set are generated. It is noted that skewness values are not particularly informative here given the discrete integer nature of most variables.

**Baselines established before any modelling:**

| Baseline | Accuracy |
|---|---|
| Random (1 winner per 4 players) | 25.00% |
| VP leader at 50% wins the game | 34.04% |
| Any tied max-VP player at 50% wins | 58.21% *(misleading — see below)* |

The 58.21% figure is explicitly identified as a misleading benchmark: it counts any tied leader winning as correct, but a model is constrained to pick exactly one winner. Three LLMs were consulted for ceiling estimates — Claude at 48%, GPT at 62%, Gemini at 57% — and all three were critiqued for anchoring to the 58% metric without accounting for the one-winner-per-game constraint.

---

#### ⚠️ Metric Design — Game-Level Accuracy

> **This is the central methodological distinction of the modelling work.**
>
> Standard row-level accuracy is the wrong metric. The class imbalance is structural — 3 losers per winner per game. Predicting every player as a loser yields ~75% row accuracy with zero information. The correct metric is **game-level accuracy**: for each game, rank all four players by predicted winner probability, select the top-ranked player as the predicted winner, and score 1 if correct — 0 otherwise. A custom `strict_game_top1_scorer` function implements this and is passed directly into all `RandomizedSearchCV` and `cross_val_score` calls throughout the notebook.
>
> This design means the models operate as **within-game rankers**, not binary classifiers. The goal is consistently placing the true winner at the top of the probability ordering within each group of four players — not crossing any absolute threshold.

---

A `FeatureEngineer` class is built to derive additional features: leader VP at 25% and 50% checkpoints, VP difference from the leader at each checkpoint, trajectory deltas between checkpoints (VP gain, settlement gain, city gain, dev VP gain), a gap-closing metric, full resource coverage at start, city ratio, city ratio gain, and lead status change between checkpoints.

Four classifier families are trained: **Random Forest**, **Extra Trees**, **XGBoost**, and **Logistic Regression**. Hyperparameter tuning is performed on all four via `RandomizedSearchCV` using the game-level scorer: XGBoost with a 120-iteration search over max depth, min child weight, learning rate, n estimators, subsample, colsample by tree, gamma, and L1/L2 regularisation; Random Forest and Extra Trees with 40-iteration searches over estimators, depth, min samples leaf/split, max features, and class weight; Logistic Regression over the regularisation parameter C. Isotonic calibration is applied to the best estimator from each family post-tuning.

Four ensemble strategies are then implemented and evaluated: hard voting (majority vote, XGBoost probability for tie-breaking), soft voting with equal weights, weighted soft voting with multiple weight combinations, and OOF stacking where base models generate out-of-fold predictions and a logistic regression meta-learner trains on those unbiased outputs. All ensembles enforce exactly one predicted winner per game via rank-based selection.

An additional round of AI-assisted feature engineering was attempted — features suggested by LLMs were implemented and tested. This produced no improvement over the base feature set, providing an independent confirmation of the ceiling discussed in the results.

Full diagnostics are then conducted: built-in feature importance from all three tree-based models, permutation importance using game-level accuracy drop as the metric, confusion matrices via cross-validation, probability distribution analysis, cumulative winner-ranking coverage, and a partial-credit scoring scheme.

---

## Results — 50% Model

#### Model Performance

Initial cross-validation before tuning already clustered all four families around 39–40%, which was the first clear signal of a feature ceiling rather than a tuning opportunity. Post-tuning results confirmed this.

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
| **Weighted Soft Voting (RF=3, ET=3, XGB=5, LR=4)** | **40.48%** ← best overall |
| OOF Stacking (meta Logistic Regression) | ~40.00% |

The best result — **40.48%** — is 15.5 pp above random and 6.5 pp above the VP-leader baseline, and falls short of all three LLM ceiling estimates. OOF stacking showed minimal improvement over individual best models, demonstrating that base model disagreement was not systematically exploitable signal.

#### Row-Level Metrics (Diagnostic Only)

| Metric | Value |
|---|---|
| Row-level accuracy | 75.01% |
| Precision (winner class) | 0.60 |
| Recall (winner class) | **0.02** |
| F1 (winner class) | 0.04 |

Near-zero recall confirms the models almost never assign `winner = 1` at the row level. Hard thresholds (P(winner) > 0.5) produce 0% recall — no feature combination reliably pushes any player's probability that high. The models work purely as rankers.

#### Predicted Probability Distribution

Mean P(winner) ≈ 0.25, median ≈ 0.24, low standard deviation. Approximately 60–70% of all predictions fall between 0.2 and 0.3. This compressed, uncertain distribution is consistent with limited discriminative information in the available features at the 50% game mark.

#### True Winner Ranking Among Misses

Among the 4,811 games where the best ensemble made an incorrect prediction:

| True winner ranked by probability | Games | Share |
|---|---|---|
| 2nd | 2,125 | **44.2%** |
| 3rd | 1,570 | 32.6% |
| 4th (worst) | 1,116 | 23.2% |

Nearly half of all misses had the true winner ranked second — the models capture approximate board state ordering but cannot make the final discrimination in close games.

#### Cumulative Coverage and Partial Credit

| Selection rule | Coverage |
|---|---|
| Top-1 (strict game-level accuracy) | 40.48% |
| Top-2 (winner in top 2 by probability) | ~70–72% |
| Top-3 | ~85–87% |
| Top-4 | 100% |

A partial-credit scoring scheme (rank-2 = 0.6 pts, rank-3 = 0.3 pts, rank-4 = 0.1 pts) yields approximately **51–52%**, indicating meaningful ordinal signal even where strict one-winner prediction fails.

#### Feature Importance

`vp_difference_leader_50`, `is_leading_at_50pct`, `vp_gain_25_to_50`, and `gap_closing_25_to_50` rank consistently in the top features across all three tree-based models by both built-in importance and permutation importance. Starting position features (`starting_pip_score`, `starting_resource_diversity`) show moderate importance. Special card flags (LA, LR) show variable importance by model. After approximately the top 15–20 features, importance drops to near-zero across all models — the available signal appears exhausted.

#### The Feature Ceiling

After all models, all ensembles, calibration, stacking, and AI-assisted feature engineering converged independently to 39–40%, an eight-part diagnostic was conducted to systematically rule out alternative explanations: hyperparameter space was exhaustively searched; class weight adjustments did not help; train-test gap is tight (no overfitting); only ~15–20% of games had all four models agreeing on the top-1 player, and that agreement did not correlate with ground truth; no threshold placement recovers meaningful recall; data quality is clean with zero missing values and correct group-level splits. The 0.6 pp spread across four distinct architectures is the clearest possible signal that this is a **structural feature ceiling**, not a model or tuning problem.

**Estimated absolute ceiling with current features: 42–43%.** Breaching this requires new data sources — player skill ratings, real-time resource hand counts, game continuation beyond the 50% snapshot — or a reformulation of the problem as an explicit ranking task.

---

## Planned Next Steps

### `catan_100model.ipynb` — End-Game Feature Attribution

The end-game model trains on the **full 142-variable feature set** at game completion. The goal is not predictive accuracy — VP will trivially dominate — but **SHAP-based decomposition**: which non-VP variables carry independent signal when all end-state information is available? What does winning look like structurally beyond just accumulating points? Gradient Boosted Trees as the base model with SHAP values computed globally and per-player. Features of particular interest: starting pip score contribution after controlling for income, dev card efficiency relative to position quality, trade behaviour differences between winners and losers, first-to-city timing, resource mix at game end, and whether robbing income vs. robbing loss net position is predictive. The output of this analysis directly informs feature selection for trajectory and archetype work.

### Strategic Archetype Discovery (Clustering)

Cluster winning players to empirically recover viable Catan strategies. Working hypothesis: there are a small number of stable archetypes — the resource engine player (high `income_per_turn`, low trade reliance), the trader (high `trade_income`, high `proposed_trades`), the dev card specialist (high `dev_card_efficiency`, `first_to_largest_army`), the road runner (`first_to_longest_road`, high `events_roads_built`). Approach: HDBSCAN on normalised winner-only rows, K-Means as baseline, cluster profiles interpreted against the full variable set. With 40,912 games the sample is sufficient to recover stable archetypes if they exist.

### Dynamic Win Probability Estimation

Use the three snapshot vectors (25% → 50% → 75%) as a coarse time series and model win probability as a quantity that evolves through the game — analogous to in-game win probability in sports analytics. Logistic regression at each horizon as an interpretable baseline; a recurrent model on the snapshot sequence as an extension. This enables construction of a per-game win probability trajectory and a momentum metric (probability delta between horizons) that may carry signal not captured by static snapshot features alone.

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
| `sklearn.ensemble` — `RandomForestClassifier`, `ExtraTreesClassifier`, `VotingClassifier` | ML | Ensemble models |
| `sklearn.model_selection` — `GroupShuffleSplit`, `GroupKFold`, `RandomizedSearchCV`, `cross_val_score`, `cross_val_predict` | ML | Group-aware splitting, tuning, cross-validation |
| `sklearn.preprocessing` — `StandardScaler` | ML | Feature scaling |
| `sklearn.pipeline` — `Pipeline` | ML | Modelling pipelines |
| `sklearn.linear_model` — `LogisticRegression` | ML | Linear classifier and meta-learner |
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

*An end-to-end data science project — from raw event logs to competitive win prediction in standard Catan.*
