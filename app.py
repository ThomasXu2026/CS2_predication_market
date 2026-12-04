from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from cs2predict.data import available_maps, load_data
from cs2predict.features import build_map_features, map_pool_table, roster_summary
from cs2predict.model import PrototypeMapModel
from cs2predict.score import PrototypeScoreModel
from cs2predict.series import (
    pre_veto_series_probability,
    score_distribution,
    series_win_probability,
)


st.set_page_config(page_title="CS2 Match Predictor", page_icon="🎯", layout="wide")


@st.cache_data
def get_data():
    return load_data(ROOT / "data")


bundle = get_data()
model = PrototypeMapModel()
score_model = PrototypeScoreModel()
teams = sorted(bundle.teams.team.tolist())

st.title("CS2 Match Prediction System")
st.caption(
    "Map win probability + expected score margin → BO1 / BO3 / BO5 prediction. "
    "Included data are illustrative; the default model is transparent prototype logic, not a fitted betting model."
)

with st.sidebar:
    st.header("Match setup")
    default_a = teams.index("Vitality") if "Vitality" in teams else 0
    team_a = st.selectbox("Team A", teams, index=default_a)
    remaining = [team for team in teams if team != team_a]
    default_b = remaining.index("Team Spirit") if "Team Spirit" in remaining else 0
    team_b = st.selectbox("Team B", remaining, index=default_b)
    best_of = int(st.radio("Format", [1, 3, 5], horizontal=True, format_func=lambda x: f"BO{x}"))
    mode = st.radio("Prediction stage", ["Post-veto", "Pre-veto"], horizontal=True)
    st.divider()
    st.caption(
        "Historical scope: CS2 matches from S/A-tier events beginning 2023-09-27. "
        "Market odds and event prestige are excluded from model features."
    )

player_pool = sorted(bundle.rosters.player.unique().tolist())
player_origin = bundle.rosters.drop_duplicates("player").set_index("player").team.to_dict()
default_roster_a = bundle.rosters.loc[bundle.rosters.team == team_a, "player"].tolist()
default_roster_b = bundle.rosters.loc[bundle.rosters.team == team_b, "player"].tolist()

with st.expander("Prediction roster scenario", expanded=False):
    st.caption(
        "These selections change only this prediction. Historical training rows continue to use "
        "the five players who actually played that match."
    )
    roster_columns = st.columns(2)
    with roster_columns[0]:
        roster_a = st.multiselect(
            f"{team_a} — choose exactly five players",
            player_pool,
            default=default_roster_a,
            max_selections=5,
            format_func=lambda player: f"{player} · listed with {player_origin[player]}",
            key=f"roster_a_{team_a}",
        )
    with roster_columns[1]:
        roster_b = st.multiselect(
            f"{team_b} — choose exactly five players",
            player_pool,
            default=default_roster_b,
            max_selections=5,
            format_func=lambda player: f"{player} · listed with {player_origin[player]}",
            key=f"roster_b_{team_b}",
        )

if len(roster_a) != 5 or len(roster_b) != 5:
    st.info("Select exactly five players for each team to calculate a prediction.")
    st.stop()
overlap = set(roster_a).intersection(roster_b)
if overlap:
    st.error(f"The same player cannot play for both teams: {', '.join(sorted(overlap))}")
    st.stop()

maps = available_maps(bundle, team_a, team_b)
if len(maps) < best_of:
    st.error("The two teams do not have enough shared map profiles for this format.")
    st.stop()

selected_maps: list[str] = []
map_probabilities: list[float] = []
map_round_diffs: list[float] = []
map_feature_rows: list[dict[str, float | str]] = []
top_scenarios = None

if mode == "Post-veto":
    st.subheader("Known ordered maps")
    columns = st.columns(best_of)
    choices = maps.copy()
    for index, column in enumerate(columns):
        with column:
            preferred = "Dust2" if index == 0 and "Dust2" in choices else choices[index % len(choices)]
            map_name = st.selectbox(
                f"Map {index + 1}",
                choices,
                index=choices.index(preferred),
                key=f"map_{index}",
            )
            selected_maps.append(map_name)
            side = st.selectbox(
                f"Team A starting side — Map {index + 1}",
                ["Unknown", "T", "CT"],
                key=f"side_{index}",
            )
            features = build_map_features(
                bundle,
                team_a,
                team_b,
                map_name,
                side,
                roster_a=roster_a,
                roster_b=roster_b,
            )
            probability = model.predict_probability(features)
            score_prediction = score_model.predict_score(features)
            map_probabilities.append(probability)
            map_round_diffs.append(score_prediction.expected_round_diff)
            map_feature_rows.append(
                {
                    "Map": map_name,
                    "Team A win probability": probability,
                    "Expected round difference": score_prediction.expected_round_diff,
                    "Reference score": score_prediction.label,
                    **features,
                }
            )
    if len(set(selected_maps)) != len(selected_maps):
        st.warning("A real veto cannot select the same map twice. Choose distinct maps for a realistic result.")
    series_probability = series_win_probability(map_probabilities, best_of)
else:
    st.subheader("Maps unknown: pre-veto simulation")
    simulations = st.slider("Monte Carlo scenarios", 1000, 20000, 5000, 1000)
    pool = map_pool_table(
        bundle, team_a, team_b, model, roster_a, roster_b, score_model
    )
    series_probability, top_scenarios = pre_veto_series_probability(
        pool, best_of, simulations=simulations
    )
    map_probabilities = pool.team_a_probability.tolist()

summary_columns = st.columns(3 if mode == "Post-veto" else 2)
left, right = summary_columns[:2]
with left:
    st.metric(f"{team_a} series win probability", f"{series_probability:.1%}")
with right:
    st.metric(f"{team_b} series win probability", f"{1.0 - series_probability:.1%}")
if mode == "Post-veto":
    with summary_columns[2]:
        average_margin = sum(map_round_diffs) / len(map_round_diffs)
        st.metric(
            f"Average expected map margin ({team_a})",
            f"{average_margin:+.1f} rounds",
        )

gauge = go.Figure(
    go.Indicator(
        mode="gauge+number",
        value=series_probability * 100,
        number={"suffix": "%", "valueformat": ".1f"},
        title={"text": f"{team_a} vs {team_b}"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#ff6b35"},
            "steps": [
                {"range": [0, 50], "color": "#263238"},
                {"range": [50, 100], "color": "#37474f"},
            ],
            "threshold": {"line": {"color": "white", "width": 2}, "value": 50},
        },
    )
)
gauge.update_layout(height=300, margin=dict(l=20, r=20, t=60, b=20))
st.plotly_chart(gauge, width="stretch")

tabs = st.tabs(
    [
        "Map probabilities",
        "Score prediction",
        "Roster comparison",
        "Prediction explanation",
        "Method notes",
    ]
)

with tabs[0]:
    pool = map_pool_table(
        bundle, team_a, team_b, model, roster_a, roster_b, score_model
    )
    display_pool = pool.copy()
    for column in display_pool.columns:
        if column.endswith("probability") or column.endswith("rate"):
            display_pool[column] = display_pool[column].map(lambda x: f"{x:.1%}")
    st.dataframe(display_pool, hide_index=True, width="stretch")
    if mode == "Post-veto":
        chart = pd.DataFrame(
            {
                "Map order": [f"{i + 1}. {name}" for i, name in enumerate(selected_maps)],
                team_a: map_probabilities,
                team_b: [1.0 - value for value in map_probabilities],
            }
        )
        st.bar_chart(chart.set_index("Map order"), y=[team_a, team_b])
        distribution = score_distribution(map_probabilities, best_of)
        st.write("Exact series score distribution")
        st.dataframe(
            pd.DataFrame(
                {"Series score (A-B)": distribution.keys(), "Probability": distribution.values()}
            ).style.format({"Probability": "{:.1%}"}),
            hide_index=True,
            width="stretch",
        )
    else:
        st.write("Most frequently simulated ordered map scenarios")
        st.dataframe(
            top_scenarios.style.format({"simulation_share": "{:.1%}"}),
            hide_index=True,
            width="stretch",
        )

with tabs[1]:
    if mode == "Post-veto":
        score_rows = pd.DataFrame(
            [
                {
                    "Map": row["Map"],
                    f"{team_a} win probability": row["Team A win probability"],
                    f"Expected margin for {team_a}": row["Expected round difference"],
                    "Reference score (A-B)": row["Reference score"],
                    "Model directions agree": (
                        (row["Team A win probability"] >= 0.5)
                        == (row["Expected round difference"] >= 0.0)
                    ),
                }
                for row in map_feature_rows
            ]
        )
        st.dataframe(
            score_rows.style.format(
                {
                    f"{team_a} win probability": "{:.1%}",
                    f"Expected margin for {team_a}": "{:+.2f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        if not score_rows["Model directions agree"].all():
            st.warning(
                "At least one map has conflicting winner and score directions. "
                "Treat that map as high uncertainty and inspect its features."
            )
        st.caption(
            "The reference score translates the expected margin into an MR12-style display. "
            "The regression target is round difference, not exact-score classification."
        )
    else:
        st.dataframe(
            pool[
                ["map_name", "team_a_probability", "expected_round_diff", "reference_score"]
            ].style.format(
                {
                    "team_a_probability": "{:.1%}",
                    "expected_round_diff": "{:+.2f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )

with tabs[2]:
    cols = st.columns(2)
    for column, team, selected_roster in zip(cols, [team_a, team_b], [roster_a, roster_b]):
        with column:
            st.markdown(f"### {team}")
            roster = bundle.rosters.loc[bundle.rosters.player.isin(selected_roster)].rename(
                columns={"team": "listed_team"}
            )
            st.dataframe(
                roster.style.format(
                    {"rating": "{:.2f}", "adr": "{:.1f}", "kast": "{:.1%}", "kpr": "{:.2f}", "dpr": "{:.2f}"}
                ),
                hide_index=True,
                width="stretch",
            )
            summary = roster_summary(bundle.rosters, player_names=selected_roster)
            st.caption(
                f"Average rating {summary['avg_rating']:.2f} · "
                f"Top player {summary['top1_rating']:.2f} · "
                f"Rating spread {summary['rating_std']:.3f}"
            )

with tabs[3]:
    if mode == "Post-veto":
        for row in map_feature_rows:
            map_name = str(row["Map"])
            probability = float(row["Team A win probability"])
            features = {
                k: float(v)
                for k, v in row.items()
                if k
                not in {
                    "Map",
                    "Team A win probability",
                    "Expected round difference",
                    "Reference score",
                }
            }
            contributions = model.score_contributions(features)
            score_contributions = score_model.contribution_breakdown(features)
            explanation = (
                pd.DataFrame({"Signal": contributions.keys(), "Log-odds contribution": contributions.values()})
                .assign(Absolute=lambda x: x["Log-odds contribution"].abs())
                .sort_values("Absolute", ascending=False)
                .drop(columns="Absolute")
                .head(8)
            )
            with st.expander(f"{map_name}: {team_a} {probability:.1%}", expanded=best_of == 1):
                st.dataframe(explanation, hide_index=True, width="stretch")
                st.caption("Positive values favor Team A; negative values favor Team B.")
                st.write("Score-margin contribution (rounds)")
                st.dataframe(
                    pd.DataFrame(
                        {
                            "Signal": score_contributions.keys(),
                            "Expected-margin contribution": score_contributions.values(),
                        }
                    ).sort_values("Expected-margin contribution", key=lambda x: x.abs(), ascending=False),
                    hide_index=True,
                    width="stretch",
                )
    else:
        st.write(
            "The pre-veto result averages the exact series probability across weighted map-order "
            "simulations. A map receives more weight when both teams rarely ban it and at least one "
            "team often picks it. This is an MVP approximation of the real veto process."
        )

with tabs[4]:
    st.markdown(
        """
        - **Map first:** the model estimates `P(Team A wins this map)` before combining maps.
        - **Score alternative:** a separate regression model estimates Team A minus Team B round
          difference; the displayed score is an interpretation of that margin, not exact-score classification.
        - **Professor-requested score features:** recent/map score spread, dominating rate,
          close-game rate, score volatility, and round-difference trend.
        - **BO1:** the series probability equals the one selected map probability.
        - **BO3/BO5:** dynamic programming sums every valid terminal path, including early series endings.
        - **Leakage rule:** production features for time `t` must come only from observations before `t`.
        - **Evaluation:** classify with Log Loss/Brier/AUC/Accuracy; evaluate score regression with
          MAE/RMSE/R²; also report whether the two models agree on the winner direction.
        - **Current limitation:** the built-in probability weights are explainable prototype weights.
          Replace them with the fitted historical model after the full CS2 S/A-tier map dataset is built.
        - **Roster scenarios:** player substitutions affect only the selected prediction; historical
          features must always be reconstructed from the roster available before each old match.
        """
    )
