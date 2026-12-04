# CS2 Match Prediction System

[Read the final report (PDF)](output/pdf/CS2_Match_Prediction_Final_Report.pdf)

This project forecasts the winner and signed round margin of a professional
Counter-Strike 2 map. It includes a historical backtest and a Streamlit dashboard
for exploring map vetoes, BO1/BO3/BO5 series probabilities, and lineup changes.

## Backtest results

The dataset starts at the CS2 release cutoff of 2023-09-27. CS2's MR12 format
and gameplay changes affect the comparability of CS:GO scores and team
histories. After cleaning, the retained sample contains 10,030 maps from
4,041 series, with 1,498 maps in the later evaluation set.

| Target | Model | Benchmark | Later evaluation |
| --- | --- | --- | --- |
| Map win probability | Logistic regression with Elo and score history | Elo-only logistic regression | Log loss 0.665 vs. 0.673 |
| Signed round margin | Ridge regression | Constant zero margin | MAE 5.11 vs. 5.43 rounds |

The expanded model uses 17 inputs: the pre-series Elo gap plus differences
in rolling overall and map-specific history, including score spread, dominant
wins, close games, and margin volatility. Kalshi and Polymarket each had lower
log loss than the model on their respective full matched samples of 316 and
301 maps.

## Dashboard

The app uses fixed prototype weights and illustrative team and player profiles.
It supports editable five-player lineups, map and side matchups, and reference
scores derived from the estimated round margin. Roster features summarize
player ratings, lineup balance, ADR, KAST, kills per round, and deaths per round.
These roster inputs are used for dashboard scenarios. The historical backtest
uses team Elo and score history.

## Run the dashboard

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens with Vitality vs Team Spirit. Try Dust2, BO1, and set Team A to
start on the T side to reproduce the worked-example structure from the design
discussion. The exact number may differ from the written 52% prototype because
the app computes directly from the editable demo CSVs.

## Project layout

```text
cs2_prediction_app/
├── app.py
├── build_dataset.py
├── empirical_backtest.py
├── market_benchmark.py
├── generate_final_report.py
├── data/
│   ├── README.md
│   ├── demo_map_profiles.csv
│   ├── demo_rosters.csv
│   └── demo_team_profiles.csv
├── src/cs2predict/
│   ├── data.py
│   ├── evaluation.py
│   ├── features.py
│   ├── model.py
│   └── series.py
├── tests/
├── train_model.py
├── pytest.ini
└── requirements.txt
```

## Reproduce the empirical results

The public data snapshot comes from `Aokua/csgopred` and is distributed there
under the repository's documented data terms. It is intentionally not copied
into this project archive. Download it with Git LFS:

```bash
git clone --depth 1 https://github.com/Aokua/csgopred.git external/aokua_csgopred
cd external/aokua_csgopred
git lfs install --local
git lfs pull --include='data/csgopred.db'
cd ../..
python empirical_backtest.py
python market_benchmark.py
```

The scripts write metrics, predictions, and figures to `output/empirical/`.
The earlier 70% and next 15% of matches are combined for fitting. The latest
15% are used for evaluation. All maps in a series use the same pre-series
history. The source has date-only test timestamps, and match IDs resolve
same-day ordering, so the exact within-day sequence is uncertain. The retained
sample runs from 2023-10-25 to 2026-10-24. Exact 2026 event names are matched to
Liquipedia S/A catalogs for subgroup analysis. Market prices are matched by
canonical team pair, map order, and date within one day, using the latest
observation at or before the recorded scheduled start.

The repository includes the edited final report. Running
`generate_final_report.py` at the repository root generates an earlier report
layout and overwrites the checked-in PDF path.

## Editable prediction rosters

Open **Prediction roster scenario** above the map selectors. Remove a default
player, then add another player from the global pool. Each side must contain
exactly five unique players, and one player cannot appear for both teams.

The roster editor updates the selected dashboard scenario.

## Build the full CS2 S/A-tier history

The separate dataset builder filters supplied records to Liquipedia-defined
S-Tier and A-Tier CS2 events beginning on or after 2023-09-27. Keep raw tables
normalized (`events`, `matches`, `maps`, `rosters`, `player_match_stats`,
`player_map_stats`, `team_rankings`, and `vetoes`), then construct one
leakage-safe modeling row per map.

```bash
python build_dataset.py data/raw data/processed
```

The builder outputs filtered CSVs plus `scope_metadata.json`, which reports the
number of events, matches, maps, teams, tiers, and the observed date span. See
`data/README.md` for the exact schemas.

Every feature for a match at time `t` must use records with timestamps strictly
before `t`. Do not use a current rolling HLTV summary to reconstruct an older
match if the summary includes later games.

The training CSV must contain:

- `match_start_time`
- `team_a_win` (0 or 1)
- Any subset of the numeric feature names in `FEATURE_NAMES` in
  `src/cs2predict/model.py`

Then run:

```bash
python train_model.py data/modeling_table.csv artifacts
```

The modeling table may also contain `team_a_round_diff` (recommended) or
`round_diff`, calculated as Team A score minus Team B score. Training creates:

- `map_model.joblib`: calibrated win-probability classifier;
- `score_model.joblib`: round-difference regressor;
- `metrics.json`: classification, regression, and direction-consistency metrics.

The dashboard displays a score such as `13-10` by translating the predicted
margin into MR12 form. The trained target remains round difference rather than
exact score because exact-score classes are sparse and unnecessarily fragile.

The dashboard currently defaults to the transparent prototype model so it is usable
without pretending that demo data are training data. A fitted artifact can be
loaded by calling `FittedMapModel.load(...)` in `app.py`.

## Modeling assumptions

1. Map outcomes are conditionally independent after their pre-match map
   probabilities are specified.
2. Starting side is a small modifier because teams swap sides after regulation
   halftime; it is not treated as a permanent advantage.
3. The pre-veto simulator is an MVP approximation, not a full rules-aware veto
   agent. A later version should model action order and team-specific first-ban
   behavior.
4. Tournament prestige, prize pool, media sentiment, and prediction-market
   probability are excluded from the core model.
5. Event tier defines the reported 2026 subgroup and is excluded from the
   backtest model inputs.
6. A dominant win is initially defined as a round margin of at least seven;
   a close game has an absolute margin no greater than two. These thresholds
   should be sensitivity-tested on the real S/A-tier history.

## Tests

```bash
pytest -q
```
