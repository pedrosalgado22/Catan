# Catan Win Prediction — From Raw JSON to Machine Learning

An end-to-end data science project that extracts, engineers, and models competitive patterns from 43,947 online Catan games.

---

## Data Source

Raw game data sourced from the public dataset at [github.com/Catan-data/dataset](https://github.com/Catan-data/dataset) — 43,947 anonymized four-player games from Colonist.io in JSON format (~6.9GB uncompressed). Each file contains the full event history, board state, player actions, and end-game result for one game.

```bash
tar -xzf games.tar.gz
# produces games/ with 43,947 JSON files
```

This project does not redistribute the raw data. Download it from the source and point the notebooks at your local `games/` folder.

---

## What This Project Builds On Top Of That

The raw JSONs are rich but completely unstructured. This repository turns them into a flat, analysis-ready dataset through three stages:

### 1. Extraction (`jsonextraction.ipynb`)
Parses every game JSON and produces one row per player per game. The extraction handles:
- VP key correction (the source dataset's own README had keys 2/3/4 swapped — empirically corrected and validated)
- Event replay for per-player building counts, dev card plays, trade events, and discard events
- Starting position features: pip scores, resource diversity, port adjacency
- Per-player resource tracking from three separate event streams (type 47 dice production, type 116 bank trades, type 21 Year of Plenty)
- Game state snapshots at 25%, 50%, and 75% of total turns — settlements, cities, Longest Road, Largest Army, VP dev cards, and lead status — all computed by replaying the full event log with DFS road graph traversal and knight tracking
- Port access features from `portEdgeStates` in `initialState.mapState`

Full variable documentation: [`READMEextractiondata.md`](READMEextractiondata.md) — 142 variables, all named, sourced, and validated.

### 2. Cleaning (`parquetcleaning.ipynb`)
Coherence audits across the full dataset: internal consistency checks on resource stats, VP formula validation, building event identities, Catan rule constraints (cities ≤ 4, roads ≤ 15, army requires ≥ 3 knights), and cross-validation of engineered features. Incomplete games, abandoned sessions, and anomalous records are filtered with documented criteria — nothing is silently dropped.

### 3. Output
- `catan_cleaned.parquet` — clean dataset, ready for analysis
- `catan_complete.parquet` — full dataset including all engineered and snapshot features

---

## Dataset at a Glance

| | Before cleaning | After cleaning |
|---|---|---|
| Rows | 171,402 | 163,593 |
| Games | 43,947 | 40,912 |
| Dropped | — | 7,809 rows / 3,035 games (6.91%) |
| Variables per row | 142 | 142 |

**Known caveats:**
- `rolling_income` inconsistently includes starting settlement resources across ~12% of games (server-version difference in the source data, not a code bug)
- Dev card enum 10 never appears in this dataset — only enum 11 is used for knights. The enum-10 branch is dead code but harmless
- `proposed_trades` counts all proposals including failed/rejected ones; `successful_trades` counts only completed player-to-player trades and excludes bank trades
- VP dev cards are tracked via `victoryPointsState` key `"2"` at snapshot time (reflects cards bought, not revealed — monotonically non-decreasing, validated 100% vs end-game values)

---

## Repository Structure

```
├── jsonextraction.ipynb       # Full extraction pipeline (142 variables)
├── jsonstructure.ipynb        # Raw JSON exploration and schema mapping
├── parquetcleaning.ipynb      # Coherence audits and cleaning
├── catan_cleaned.parquet      # Clean base dataset
├── catan_complete.parquet     # Full dataset with all features
└── READMEextractiondata.md    # Complete variable legend
```

---

## Roadmap

### ✅ Done
- [x] JSON schema mapping and exploration
- [x] Full extraction pipeline with VP key correction (142 variables)
- [x] Per-player resource tracking (dice, bank trades, YoP)
- [x] Event replay engine for game state snapshots at 25/50/75%
- [x] Port access features
- [x] Coherence audit (16 systematic checks + 9 deep dives)
- [x] Cleaned and complete parquet outputs — 40,912 games, 163,593 rows

### 🔄 In Progress
- [ ] Exploratory data analysis on winning patterns

### 🔭 Planned — Winning Pattern Analysis

#### Descriptive Analysis
Establish what a winning player looks like statistically across 40,912 games: pip score distributions by outcome, resource diversity at start vs win rate, first-mover advantages (first city, first Longest Road, first Largest Army), trade behaviour of winners vs losers, and how snapshot features at 25/50/75% correlate with final rank.

#### Machine Learning

**Phase 1 — End-Game Win Attribution (Gradient Boosted Trees + SHAP)**

Train a binary classifier to predict `winner` from the full 142-variable feature set. The goal is not predictive accuracy — VP is in there and it will dominate trivially — but SHAP-based feature attribution to identify which non-VP variables carry independent signal. What explains winning *beyond* just having more points? This is the baseline and feature importance layer for everything that follows.

**Phase 2 — Mid-Game Trajectory Modeling (Horizon-Stratified Classification)**

The substantive question: given only the game state at 25% or 50% of turns — before the outcome is visible — how well can we predict the eventual winner? Three separate classifiers are trained, one per snapshot horizon (25%, 50%, 75%), and predictive accuracy is tracked as more of the game is observed. A starting-position-only model is compared against a full trajectory model to isolate how much early strategic signals (pip score, port access, VP dev card accumulation, snapshot lead status) actually matter vs. what gets decided in the late game.

**Phase 3 — Strategic Archetype Discovery (Unsupervised Clustering)**

Cluster winning players to recover empirically what viable winning strategies look like in practice. The hypothesis is that Catan has a small number of stable strategic archetypes — the resource engine player (high `income_per_turn`, low reliance on trades), the trader (high `trade_income`, high `proposed_trades`), the dev card specialist (high `dev_card_efficiency`, `first_to_largest_army`), the road runner (`first_to_longest_road`, high `events_roads_built`) — and that 40,912 games is more than enough to recover them. Approach: HDBSCAN on normalized winner-only rows, with K-Means as a baseline, cluster profiles interpreted through the variable legend.

**Phase 4 — Dynamic Win Probability Estimation (Sequential Probability Modeling)**

Use the three snapshot vectors (25% → 50% → 75%) as a coarse time series and model win probability as a quantity that evolves through the game — analogous to in-game win probability models in sports analytics. This allows the construction of a win probability curve for any game in the dataset and a measure of momentum (change in predicted probability between horizons). Approach: logistic regression at each horizon as an interpretable baseline, with a recurrent model on the snapshot sequence as an extension.

---

## Variable Reference

See [`READMEextractiondata.md`](READMEextractiondata.md) for the complete annotated legend of all 142 variables, including data sources, event type mappings, validation results, and known quirks.

---

## Citation

Raw data:
```
Catan-data/dataset (2025)
43,947 anonymized 4-player Catan games
https://github.com/Catan-data/dataset
```
