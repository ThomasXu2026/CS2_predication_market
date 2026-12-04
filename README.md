# CS2 Match Prediction System

[Read the final report (PDF)](output/pdf/CS2_Match_Prediction_Final_Report.pdf)

This project turns the two CS2 prediction brainstorms into a runnable Level 2
Streamlit application plus an empirical backtest. The core modeling unit is one map. Map probabilities are
then combined into BO1, BO3, or BO5 series probabilities.

The current version incorporates the professor's main feedback: in addition to
binary win/loss probability, the system predicts map-level round difference and
reports an interpretable reference score. Historical score spread, dominating
rate, close-game rate, score volatility, and score trend are included as
leakage-safe features.

## What is implemented

- Team strength: Elo, Glicko, recent form, and recent round differential.
- Editable five-player prediction rosters: choose players across teams for
  transfer/stand-in scenarios (for example, add jL to Vitality).
- Roster inputs: player rating, ADR, KAST, KPR, DPR, balance, and continuity.
- Map matchup: map win rate, recent map form, experience, pick/ban behavior,
  and T/CT side performance.
- Post-veto prediction from known, ordered maps.
- Pre-veto prediction by simulating likely ordered map sets from pick/ban rates.
- Exact dynamic-programming series engine for BO1, BO3, and BO5.
- A transparent prototype probability model that can be replaced by a fitted
  scikit-learn logistic regression once historical data is collected.
- Chronological training/evaluation script with log loss, Brier score,
  ROC-AUC, accuracy, and calibration output.
- A parallel round-difference regression model evaluated with MAE, RMSE, and
  R-squared, plus a consistency check against the win-probability direction.
- A dataset builder that restricts raw history to every available CS2 S-Tier
  and A-Tier event from 2023-09-27 onward and writes a coverage audit.
- A leakage-safe empirical backtest on 10,030 orientation-validated CS2 maps from 4,041 matches,
  which writes test predictions, metrics, and figures to `output/empirical/`.
- A public-API benchmark against pre-start Polymarket and Kalshi map prices on
  platform-specific identical-map samples.

The included 12-team / 60-player CSV values are **illustrative demo data**, not
a current scraped HLTV dataset and not betting advice. Full-event coverage is
provided by the import pipeline; it is not falsely represented by the demo.

## Run the dashboard

```bash
cd cs2_prediction_app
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
python generate_final_report.py
```

The retained sample covers 10,030 valid maps from 2023-10-25 through
2026-10-24. Series totals are used to detect and correct source rows whose map
score order is reversed relative to Team A/Team B; incomplete or ambiguous
series are excluded. The split is chronological by match: 70% train, 15% validation,
and 15% test. All maps in one BO series use the same pre-series history, so a
later map cannot learn from an earlier map in the same match. The current
test set contains 1,498 maps. Exact 2026 event names are matched to Liquipedia's
S/A catalogs, with qualifiers excluded. Public Polymarket and Kalshi histories
are matched by canonical team pair, date, and map order; the latest price at or
before scheduled start is retained.

## Editable prediction rosters

Open **Prediction roster scenario** above the map selectors. Remove a default
player, then add another player from the global pool. Each side must contain
exactly five unique players, and one player cannot appear for both teams.

The roster editor changes only the current prediction. It never overwrites the
historical roster used for an old training row.

## Build the full CS2 S/A-tier history

The production sample is every available completed map from Liquipedia-defined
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
5. Event tier selects the historical sample but is not itself used as a model
   feature.
6. A dominant win is initially defined as a round margin of at least seven;
   a close game has an absolute margin no greater than two. These thresholds
   should be sensitivity-tested on the real S/A-tier history.

## Tests

```bash
pytest -q
```
