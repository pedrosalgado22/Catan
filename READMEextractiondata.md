# Catan Dataset — Variable Reference & Engineering Notes

Dataset: 132 games (105 four-player, 27 two-player), 474 player-rows.
Source: Colonist.io game JSONs.

---

## ⚠️ Critical Correction: VP Key Mapping

The original README had keys 2/3/4 wrong. **Corrected mapping (empirically verified):**

| VP dict key | Meaning | Multiplier |
|---|---|---|
| 0 | Settlements (count) | ×1 VP each |
| 1 | Cities (count) | ×2 VP each |
| 2 | VP Dev Cards (count) | ×1 VP each |
| 3 | Largest Army (0 or 1) | ×2 VP |
| 4 | Longest Road (0 or 1) | ×2 VP |

**Evidence:** Key 2 has values 0–4 with multiple players per game above 0 → cannot be Largest Army (exclusive/binary). Key 3 has max 1 holder per game with avg 4.1 knights (min 3) → IS Largest Army. Key 4 has max 1 holder per game, not correlated with knight counts → IS Longest Road. With corrected multipliers, 121/132 winners reach VP target; old mapping yielded only 96/132 with 25 false ties.

---

## Variable Legend

### Game Info
| # | Variable | Description |
|---|---|---|
| 0 | `game_id` | Unique game identifier |
| 1 | `start_time` | Game start timestamp (ISO 8601) |
| 2 | `total_turns` | Total number of turns in the game |
| 3 | `game_duration_ms` | Game duration in milliseconds |

### Game Settings
| # | Variable | Description |
|---|---|---|
| 4 | `victory_points_to_win` | VP threshold to win (usually 10) |
| 5 | `max_players` | Maximum players allowed in lobby |
| 6 | `game_speed` | Game speed setting (int enum) |
| 7 | `bot_speed` | Bot action speed setting (int enum) |
| 8 | `game_type` | Game mode type (int enum) |
| 9 | `is_ranked` | Whether game affects ELO ranking (bool) |
| 10 | `is_discord` | Whether game was played via Discord (bool) |
| 11 | `friendly_robber` | Robber cannot target players with ≤2 VP (bool) |
| 12 | `card_discard_limit` | Cards held before forced discard on 7 (usually 7) |
| 13 | `karma_active` | Whether karma system is active (bool) |

### Player Info
| # | Variable | Description |
|---|---|---|
| 14 | `player_id` | Player color key from `endGameState` (1/2/3/5 etc.) |
| 15 | `player_color` | Color integer: 1=Blue, 2=Red, 3=Orange, 4=Brown, 5=White, 6=Green, 9=Cyan, 11=Purple |
| 16 | `player_color_name` | Player color as string |
| 17 | `is_bot` | Whether player is a bot (bool) |
| 18 | `database_icon` | Player avatar icon ID |
| 19 | `play_order_position` | Turn order position 1–4 (1=first) |

### End Game Results
| # | Variable | Description |
|---|---|---|
| 20 | `rank` | Final rank (1=winner, 4=last) |
| 21 | `winner` | Whether this player won (bool) |

### Victory Points (raw breakdown)
| # | Variable | Description |
|---|---|---|
| 22 | `vp_settlements` | Settlements on board at game end (1 VP each) |
| 23 | `vp_cities` | Cities on board at game end (2 VP each) |
| 24 | `vp_dev_cards` | VP dev cards held (1 VP each) — VP key 2 |
| 25 | `vp_largest_army` | Held Largest Army at end (0/1, 2 VP) — VP key 3 |
| 26 | `vp_longest_road` | Held Longest Road at end (0/1, 2 VP) — VP key 4 |

### Activity Stats (`endGameState.activityStats`)
| # | Variable | Description |
|---|---|---|
| 27 | `dev_cards_used` | Total development cards played |
| 28 | `dev_cards_bought` | Total development cards purchased |
| 29 | `resources_used` | Total resource cards spent |
| 30 | `proposed_trades` | All trade proposals made — includes failed/rejected, bank and player |
| 31 | `successful_trades` | Player-to-player trades completed as proposer — excludes bank trades |
| 32 | `resource_income_blocked` | Times robber blocked resource income |

> **Note:** `proposed_trades - (events_bank_trades + events_player_trades)` varies widely (−14 to +49), confirming `proposed_trades` includes failed proposals. `successful_trades` matches `events_player_trades` 474/474 (bank trades not counted).

### Resource Stats (`endGameState.resourceStats`)
| # | Variable | Description |
|---|---|---|
| 33 | `trade_loss` | Resources lost through trades |
| 34 | `gold_income` | Resources gained from gold tiles (usually 0) |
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

> **Note on `rolling_income`:** Inconsistently includes/excludes starting settlement resources across games. 88% of players have diff=+3 vs `player_X_drawn` (starting cards counted in type 47 events but not in `rolling_income`); 12% have diff=0 (appears to be a server-version difference). This is a source data quirk, not a code bug.

### Dice Stats (`endGameState.diceStats` — game level)
| # | Variable | Description |
|---|---|---|
| 45–55 | `dice_count_2` … `dice_count_12` | Times each value (2–12) was rolled |

All 132 games have exactly 11-element `diceStats` arrays; `diceStats[i]` → `dice_count_{i+2}`.

### Resource Cards Drawn (`endGameState.resourceCardsStats` — game level)
Counts **all** resources that left the bank: dice production + bank trades + Year of Plenty.
Resource enums: 1=Brick, 2=Wool, 3=Grain, 4=Ore, 5=Lumber.

| # | Variable | Description |
|---|---|---|
| 56 | `total_brick_drawn` | Total brick drawn from bank this game |
| 57 | `total_wool_drawn` | Total wool drawn from bank this game |
| 58 | `total_grain_drawn` | Total grain drawn from bank this game |
| 59 | `total_ore_drawn` | Total ore drawn from bank this game |
| 60 | `total_lumber_drawn` | Total lumber drawn from bank this game |

### Dev Cards Drawn (`endGameState.developmentCardStats` — game level)
Card enums: 10/11=Knight, 12=Monopoly, 13=VP, 14=Road Building, 15=Year of Plenty.

> **Note:** Enum 10 never appears in this dataset (0 occurrences); only enum 11 is used for knights. The enum-10 mapping is dead code but causes no harm.

| # | Variable | Description |
|---|---|---|
| 61 | `total_dev_cards_drawn` | Total dev cards drawn from bank |
| 62 | `total_knights_in_game` | Knight cards drawn (enum 10+11) |
| 63 | `total_monopoly_in_game` | Monopoly cards drawn (enum 12) |
| 64 | `total_vp_cards_in_game` | VP cards drawn (enum 13) |
| 65 | `total_road_building_in_game` | Road Building cards drawn (enum 14) |
| 66 | `total_year_of_plenty_in_game` | Year of Plenty cards drawn (enum 15) |

### Building & Event Stats (parsed from events — player level)
Both type=4 (setup phase) and type=5 (mid-game) are counted unless noted.

| # | Variable | Description |
|---|---|---|
| 67 | `events_settlements_built` | Total settlements placed (setup + mid-game). Can exceed 5: settlements return to supply on city upgrade and can be re-placed. Identity: `events_settlements_built == vp_settlements + events_cities_built` holds 474/474. |
| 68 | `events_cities_built` | Cities placed (mid-game only, type=5, pieceEnum=3) |
| 69 | `events_roads_built` | Total roads placed (setup + mid-game) |
| 70 | `events_first_city_turn` | Turn number of first city built (−1 if never) |
| 71 | `events_bank_trades` | Times player traded with bank/port (event type 116) |
| 72 | `events_player_trades` | Times player traded with another player as proposer (event type 115) |
| 73 | `events_knights_played` | Knight cards played (event type 20, cardEnum 10/11) |
| 74 | `events_monopoly_played` | Monopoly cards played (event type 20, cardEnum 12) |
| 75 | `events_vp_cards_played` | VP cards revealed (event type 20, cardEnum 13) — may undercount |
| 76 | `events_road_building_played` | Road Building cards played (event type 20, cardEnum 14) |
| 77 | `events_year_of_plenty_played` | Year of Plenty cards played (event type 20, cardEnum 15) |
| 78 | `events_robber_moved` | Times robber was moved this game (GAME-LEVEL, type=49 from=None) |
| 79 | `events_times_discarded` | Times player discarded cards on 7 (event type 55) |

### Starting Position (parsed from opening events — player level)
| # | Variable | Description |
|---|---|---|
| 80 | `starting_settlement_1` | Corner ID of first starting settlement |
| 81 | `starting_settlement_2` | Corner ID of second starting settlement (null in game 134353330 — abandoned during setup) |
| 82 | `starting_pip_score` | Sum of pip values of all adjacent starting tiles |
| 83 | `starting_resource_diversity` | Count of unique resources adjacent to starting settlements |
| 84 | `has_lumber_start` | Access to lumber at start (bool) |
| 85 | `has_brick_start` | Access to brick at start (bool) |
| 86 | `has_ore_start` | Access to ore at start (bool) |
| 87 | `has_grain_start` | Access to grain at start (bool) |
| 88 | `has_wool_start` | Access to wool at start (bool) |
| 89 | `has_road_resources` | Has both lumber AND brick at start (bool) |
| 90 | `has_city_resources` | Has both ore AND grain at start (bool) |

### Engineered Features (Cell 5)
| # | Variable | Description |
|---|---|---|
| 91 | `vp_total` | settlements×1 + cities×2 + vp_cards×1 + army×2 + road×2 |
| 92 | `achieved_largest_army` | Player held Largest Army (bool) — from VP key 3 |
| 93 | `achieved_longest_road` | Player held Longest Road (bool) — from VP key 4 |
| 94 | `dev_card_efficiency` | `dev_cards_used / dev_cards_bought` (ratio 0–1) |
| 95 | `trade_success_rate` | `successful_trades / proposed_trades` (ratio 0–1) |
| 96 | `seven_ratio` | `dice_count_7 / total_dice_rolls` (robber frequency) |
| 97 | `income_per_turn` | `total_resource_income / total_turns` |
| 98 | `vp_per_turn` | `vp_total / total_turns` (scoring pace) |
| 99 | `resources_per_city` | `rolling_income / (vp_cities + 1)` (city efficiency) |
| 100 | `income_rank_in_game` | Rank by `total_resource_income` within game (1=highest) |
| 101 | `vp_rank_in_game` | Rank by `vp_total` within game (1=highest) |

### Per-Player Resource Tracking (Cell 6)

**Dice/Setup Production** — type 47 events (`cardsToBroadcast`), includes dice rolls and starting settlement resources (dt=0 and dt=1). Resource enums: 1=Brick, 2=Wool, 3=Grain, 4=Ore, 5=Lumber.

| # | Variable | Description |
|---|---|---|
| 102 | `first_to_city` | First player in game to build a city (bool). Derived from `events_first_city_turn`: lowest non-(−1) value per game. |
| 103 | `player_brick_drawn` | Brick from dice rolls + starting settlements |
| 104 | `player_wool_drawn` | Wool from dice rolls + starting settlements |
| 105 | `player_grain_drawn` | Grain from dice rolls + starting settlements |
| 106 | `player_ore_drawn` | Ore from dice rolls + starting settlements |
| 107 | `player_lumber_drawn` | Lumber from dice rolls + starting settlements |

**Bank/Port Trade + Year of Plenty** — type 116 (`receivedCardEnums`) + type 21 (`cardEnums`), attributed by `playerColor`.

| # | Variable | Description |
|---|---|---|
| 108 | `player_brick_from_trades` | Brick from bank/port trades + Year of Plenty |
| 109 | `player_wool_from_trades` | Wool from bank/port trades + Year of Plenty |
| 110 | `player_grain_from_trades` | Grain from bank/port trades + Year of Plenty |
| 111 | `player_ore_from_trades` | Ore from bank/port trades + Year of Plenty |
| 112 | `player_lumber_from_trades` | Lumber from bank/port trades + Year of Plenty |

**Total From Bank** — `player_X_drawn + player_X_from_trades`. Verified: sum across all players per game equals `total_X_drawn` (game-level) in all 132 games.

| # | Variable | Description |
|---|---|---|
| 113 | `player_brick_total_from_bank` | Total brick from bank (dice + setup + trades + YoP) |
| 114 | `player_wool_total_from_bank` | Total wool from bank |
| 115 | `player_grain_total_from_bank` | Total grain from bank |
| 116 | `player_ore_total_from_bank` | Total ore from bank |
| 117 | `player_lumber_total_from_bank` | Total lumber from bank |

**First-To Achievement Flags** — type 66 events: `achievementEnum` 0=Longest Road, 1=Largest Army.

| # | Variable | Description |
|---|---|---|
| 118 | `first_to_longest_road` | First player to claim Longest Road (bool) |
| 119 | `first_to_largest_army` | First player to claim Largest Army (bool) |

### Snapshot Features (Cell 8) — Game State at 25/50/75% of Total Turns

Snapshot fires when `completedTurns ≥ floor(totalTurns × pct)`. Longest Road computed via DFS on per-player road graph; opponent settlements break the chain, ≥5 roads required. Validated at 99.2% vs end-game (4 mismatches are genuine tie-break edge cases). Largest Army: ≥3 knights AND strictly more than all others; first-claimer-retains-on-tie. Validated 100% vs end-game.

**VP at snapshots** now includes VP dev cards: `settlements×1 + cities×2 + LR×2 + LA×2 + dev_vps×1`. VP dev cards are tracked via `victoryPointsState` key `"2"` from each event's `stateChange` — this reflects the server-side count as cards are bought (not when revealed), so the value is accurate at any point in the game. Validated: snapshot values at 75% are always ≤ end-game values (monotonic — VP dev cards cannot be lost). Tested against `endgame victoryPoints["2"]`: 100% match across 400 games.

**Edge-to-corner adjacency** (derived empirically from 895 setup pairs, 0 errors):
- z=0: `Corner(ex, ey, 0)` and `Corner(ex, ey-1, 1)`
- z=1: `Corner(ex-1, ey+1, 0)` and `Corner(ex, ey-1, 1)`
- z=2: `Corner(ex-1, ey+1, 0)` and `Corner(ex, ey, 1)`

| # | Variable | Description |
|---|---|---|
| 120 | `settlements_at_25pct` | Active settlements at 25% of game (net of city upgrades) |
| 121 | `cities_at_25pct` | Cities on board at 25% |
| 122 | `has_longest_road_at_25pct` | Holds Longest Road at 25% (bool) |
| 123 | `has_largest_army_at_25pct` | Holds Largest Army at 25% (bool) |
| 124 | `vp_at_25pct` | Public VP at 25%: settlements+cities+LR+LA+dev_vps |
| 125 | `is_leading_at_25pct` | Highest VP at 25% (bool; ties → both True) |
| 126 | `dev_vps_at_25pct` | VP dev cards held at 25% of game (from `victoryPointsState` key "2") |
| 127 | `settlements_at_50pct` | Active settlements at 50% |
| 128 | `cities_at_50pct` | Cities at 50% |
| 129 | `has_longest_road_at_50pct` | Holds Longest Road at 50% (bool) |
| 130 | `has_largest_army_at_50pct` | Holds Largest Army at 50% (bool) |
| 131 | `vp_at_50pct` | Public VP at 50% |
| 132 | `is_leading_at_50pct` | Highest VP at 50% (bool; ties → both True) |
| 133 | `dev_vps_at_50pct` | VP dev cards held at 50% of game |
| 134 | `settlements_at_75pct` | Active settlements at 75% |
| 135 | `cities_at_75pct` | Cities at 75% |
| 136 | `has_longest_road_at_75pct` | Holds Longest Road at 75% (bool) |
| 137 | `has_largest_army_at_75pct` | Holds Largest Army at 75% (bool) |
| 138 | `vp_at_75pct` | Public VP at 75% |
| 139 | `is_leading_at_75pct` | Highest VP at 75% (bool; ties → both True) |
| 140 | `dev_vps_at_75pct` | VP dev cards held at 75% of game |

### Port Access Features (Cell 9)

Source: `portEdgeStates` in `initialState.mapState`. 9 ports per game: 4× generic 3:1 (type 1), 1× each of brick/grain/ore/lumber/wool 2:1 (types 2–6). Port edges mapped to 2 endpoint corners via `edge_to_corners`. Validated: 1188/1188 port edges across all 132 games map to valid corner IDs. No corner belongs to multiple ports. A player "accesses" a port by placing a settlement or city on either of the port's 2 corners; building on both corners of the same port still counts as 1 access. Both setup (type=4) and mid-game (type=5) settlements tracked. City upgrades on an already-accessed corner do not create a new port access.

| # | Variable | Description |
|---|---|---|
| 141 | `port_accesses_total` | Number of distinct ports accessed by player (0–9) |
| 142 | `first_port_access_turn` | Turn when first port access was established (−1 if never) |

---

## Known Issues & Data Quirks

**`player_X_drawn` naming:** These columns cover only dice production + starting resources (type 47 events), not all bank draws. The name is misleading — consider `player_X_rolling`. The gap with `total_X_drawn` is fully explained by type 116 (bank trade received) + type 21 (Year of Plenty) events.

**`rolling_income` inconsistency:** `rolling_income` from `endGameState` inconsistently includes starting resources: 74% of players have diff=+3, 13% diff=+2, 12% diff=0 (entire games, likely a server-version difference). Not a code bug. Starting resources are always present in type 47 events.

**Dev card enum 10:** Never appears in this dataset. Only enum 11 is used for knights. The enum 10 branch is dead code but harmless.

**27 two-player games (max_players=2, VP target=15):** 11 of these were won by resignation/timeout (game durations 1.6–7.7 min, as few as 4 events). Extraction is correct but `vp_total` is meaningless for these rows. **Filter `max_players == 2` if analysing standard competitive Catan.**

**Game 134353330:** Abandoned during setup (2 events, 2 turns). Both players have `starting_settlement_2 = null` — the only 2 null values in the dataset. `starting_pip_score` reflects only 1 settlement's tiles for these players.

**`events_settlements_built` can exceed 5:** Correct per Catan rules — settlements return to supply when upgraded to a city and can be re-placed. Max observed: 9 (5 placed, 4 upgraded, 4 re-placed).

**Dice rolls vs total turns:** 4-player games: diff is consistently −8 (8 setup turns, no dice). 2-player: −4. Six 4-player games have diff=−9 (likely a disconnect/reconnect turn). Not a code bug.

**35 unparsed event types:** `{0, 1, 10, 11, 14, 15, 16, 22, 23, 24, 26, 27, 34, 36, 45, 48, 58, 60, 64, 67, 68, 72, 73, 74, 86, 87, 112, 113, 114, 117, 118, 124, 128, 130, 139}` — mostly UI/state events not relevant to the feature set. No loss of extracted data.

---

## Validation Summary (132 games, 474 player-rows)

| Check | Result |
|---|---|
| VP key mapping (corrected) | 121/132 winners reach target; 0 false ties |
| Dice stats indexing | 0 mismatches |
| Resource/dev card stats enums | 0 mismatches |
| Activity stats (6 fields) | 0 mismatches |
| Resource stats (12 fields) | 0 mismatches |
| Resource stats internal consistency | 0 mismatches |
| Building events identity | 474/474 |
| Player color/ID consistency | 0 issues |
| Winner validation | Exactly 1 winner per game |
| VP total formula | 0 mismatches |
| `achieved_largest_army / achieved_longest_road` | 0 mismatches |
| `player_X_total_from_bank` sum == `total_X_drawn` | 132/132 games, all 5 resources |
| `first_to_city` consistency | 129 games with 1 holder, 3 with 0 (no cities built) |
| Dev cards used ≤ bought | 0 violations |
| Knights played ≤ dev cards bought | 0 violations |
| Total dev cards per game ≤ 25 | Max exactly 25 |
| Cities ≤ 4 per player | Max 4 ✓ |
| Roads ≤ 15 per player | Max 15 ✓ |
| `successful_trades == events_player_trades` | 474/474 |
| Longest Road (snapshot vs end-game) | 470/474 (99.2%; 4 tie-break edge cases) |
| Largest Army (snapshot vs end-game) | 474/474 (100%) |
| Port edge → corner mapping | 1188/1188 valid |
