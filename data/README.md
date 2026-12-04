# Historical data contract

The production dataset covers Counter-Strike 2 matches from Liquipedia S-Tier
and A-Tier events beginning on or after **2023-09-27**, the public CS2 release
date. The bundled `demo_*.csv` files exist only so the dashboard can run before
the historical collection is connected.

## Raw input files

Place source exports in one directory and run:

```bash
python build_dataset.py path/to/raw path/to/processed
```

Required files:

### `events.csv`

| Column | Meaning |
|---|---|
| `event_id` | Stable event identifier |
| `event_name` | Display name |
| `tier` | `S` or `A` |
| `start_date` | ISO date |
| `end_date` | ISO date |
| `game` | `CS2` or `Counter-Strike 2` |

### `matches.csv`

`match_id,event_id,start_time,team_a,team_b,best_of,series_winner`

### `maps.csv`

`match_id,map_number,map_name,team_a_score,team_b_score,map_winner`

Optional normalized files:

- `rosters.csv`: `match_id,team_id,player_id,player_name,roster_start_date`
- `player_match_stats.csv`: rating, ADR, KAST, kills, deaths, KPR, DPR
- `player_map_stats.csv`: the same player measures at map level
- `team_rankings.csv`: timestamped Elo/Glicko/ranking inputs
- `vetoes.csv`: action order, team, action type, map

## Professor-requested score features

For a target map beginning at time `t`, use only maps whose start time is
strictly earlier than `t`. `src/cs2predict/score_features.py` calculates:

- `avg_round_diff`: mean team-perspective score difference;
- `avg_score_spread`: mean absolute score difference;
- `dominating_rate`: proportion of maps won by at least five rounds;
- `close_game_rate`: proportion with an absolute difference of two or fewer;
- `score_volatility`: standard deviation of score difference;
- `round_diff_trend`: slope of recent score differences in chronological order.

The score-regression target is `team_a_round_diff = team_a_score - team_b_score`.
Do not calculate any rolling feature from the target map or later maps.

## Data source boundary

Use Liquipedia's S-Tier and A-Tier tournament catalogs as the event whitelist.
Match, map, roster, and player-stat exports may come from an authorized API or
licensed dataset. The project deliberately does not ship an aggressive HTML
scraper: HLTV does not provide a documented public API, while Liquipedia offers
an official data API with its own access terms.

Useful references:

- https://liquipedia.net/counterstrike/S-Tier_Tournaments
- https://liquipedia.net/counterstrike/A-Tier_Tournaments/Post_2023
- https://liquipedia.net/api

## Roster rules

- Historical training rows use the five players recorded before that match.
- The dashboard's editable roster is a future/scenario input only.
- Player history is keyed by stable `player_id`; handles are display fields.
- A transfer scenario such as adding jL to Vitality must not rewrite old NAVI
  rows or old Vitality rows.

