from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output" / "pdf" / "CS2_Match_Prediction_Final_Report.pdf"
TMP = ROOT / "tmp" / "pdfs"

NAVY = colors.HexColor("#15263C")
BLUE = colors.HexColor("#2878B5")
TEAL = colors.HexColor("#17A2A4")
ORANGE = colors.HexColor("#E67E22")
LIGHT_BLUE = colors.HexColor("#EAF3F9")
LIGHT_TEAL = colors.HexColor("#EAF7F5")
LIGHT_GRAY = colors.HexColor("#F3F5F7")
MID_GRAY = colors.HexColor("#64748B")
DARK = colors.HexColor("#1F2937")


def p(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text, style)


def make_styles():
    base = getSampleStyleSheet()
    styles = {
        "title": ParagraphStyle(
            "Title",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=25,
            leading=30,
            textColor=NAVY,
            alignment=TA_LEFT,
            spaceAfter=14,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=12.5,
            leading=18,
            textColor=MID_GRAY,
            spaceAfter=8,
        ),
        "h1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=17,
            leading=21,
            textColor=NAVY,
            spaceBefore=10,
            spaceAfter=8,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12.5,
            leading=16,
            textColor=BLUE,
            spaceBefore=8,
            spaceAfter=5,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["BodyText"],
            fontName="Times-Roman",
            fontSize=10,
            leading=14,
            textColor=DARK,
            spaceAfter=7,
            alignment=TA_LEFT,
        ),
        "small": ParagraphStyle(
            "Small",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8.2,
            leading=11,
            textColor=DARK,
        ),
        "table": ParagraphStyle(
            "TableText",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=7.6,
            leading=9.6,
            textColor=DARK,
        ),
        "table_head": ParagraphStyle(
            "TableHead",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=7.8,
            leading=10,
            textColor=colors.white,
            alignment=TA_CENTER,
        ),
        "callout": ParagraphStyle(
            "Callout",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9,
            leading=13,
            textColor=NAVY,
        ),
        "equation": ParagraphStyle(
            "Equation",
            parent=base["BodyText"],
            fontName="Courier",
            fontSize=8.6,
            leading=13,
            textColor=NAVY,
            leftIndent=12,
            rightIndent=12,
            spaceBefore=4,
            spaceAfter=7,
        ),
        "caption": ParagraphStyle(
            "Caption",
            parent=base["BodyText"],
            fontName="Helvetica-Oblique",
            fontSize=7.8,
            leading=10,
            textColor=MID_GRAY,
            alignment=TA_CENTER,
            spaceAfter=7,
        ),
        "bullet": ParagraphStyle(
            "Bullet",
            parent=base["BodyText"],
            fontName="Times-Roman",
            fontSize=9.8,
            leading=13.5,
            textColor=DARK,
            leftIndent=15,
            firstLineIndent=-8,
            bulletIndent=4,
            spaceAfter=4,
        ),
    }
    return styles


def doc_table(data, widths, styles, header=True, row_backgrounds=None):
    table = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        commands.extend(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ]
        )
    start = 1 if header else 0
    for row in range(start, len(data)):
        bg = LIGHT_GRAY if row % 2 == 0 else colors.white
        if row_backgrounds and row in row_backgrounds:
            bg = row_backgrounds[row]
        commands.append(("BACKGROUND", (0, row), (-1, row), bg))
    table.setStyle(TableStyle(commands))
    return table


def architecture_diagram():
    width, height = 470, 210
    d = Drawing(width, height)
    boxes = [
        (135, 170, 200, 28, "Leakage-safe pre-match features", BLUE),
        (30, 112, 185, 32, "Win classifier\nP(Team A wins map)", TEAL),
        (255, 112, 185, 32, "Score regressor\nE[Team A rounds - Team B rounds]", ORANGE),
        (30, 53, 185, 32, "BO1 / BO3 / BO5\nseries probability engine", NAVY),
        (255, 53, 185, 32, "Reference score + consistency\ncheck", NAVY),
        (135, 4, 200, 27, "Dashboard and report outputs", BLUE),
    ]
    for x, y, w, h, label, color in boxes:
        d.add(Rect(x, y, w, h, rx=5, ry=5, fillColor=color, strokeColor=color))
        lines = label.split("\n")
        for idx, line in enumerate(lines):
            d.add(
                String(
                    x + w / 2,
                    y + h / 2 + (5 if len(lines) == 2 and idx == 0 else -6 if idx else -2),
                    line,
                    fontName="Helvetica-Bold" if idx == 0 else "Helvetica",
                    fontSize=8.2,
                    fillColor=colors.white,
                    textAnchor="middle",
                )
            )
    arrows = [
        (235, 170, 122, 144),
        (235, 170, 348, 144),
        (122, 112, 122, 85),
        (348, 112, 348, 85),
        (122, 53, 195, 31),
        (348, 53, 275, 31),
    ]
    for x1, y1, x2, y2 in arrows:
        d.add(Line(x1, y1, x2, y2, strokeColor=MID_GRAY, strokeWidth=1.2))
        angle_x = 4 if x2 >= x1 else -4
        d.add(
            Polygon(
                [x2, y2, x2 - angle_x, y2 + 7, x2 + angle_x, y2 + 7],
                fillColor=MID_GRAY,
                strokeColor=MID_GRAY,
            )
        )
    return d


def prototype_chart(path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.0), gridspec_kw={"width_ratios": [1.15, 0.85]})
    fig.patch.set_facecolor("white")
    teams = ["Vitality", "Team Spirit"]
    probs = [52.4, 47.6]
    axes[0].barh(teams[::-1], probs[::-1], color=["#64748B", "#17A2A4"], height=0.55)
    axes[0].set_xlim(0, 100)
    axes[0].set_xlabel("Prototype map-win probability (%)")
    axes[0].grid(axis="x", color="#E2E8F0", linewidth=0.8)
    for i, value in enumerate(probs[::-1]):
        axes[0].text(value + 1.2, i, f"{value:.1f}%", va="center", fontsize=9, weight="bold")
    axes[0].spines[["top", "right", "left"]].set_visible(False)

    axes[1].axvline(0, color="#94A3B8", linewidth=1)
    axes[1].barh(["Expected margin"], [0.3], color="#E67E22", height=0.45)
    axes[1].set_xlim(-3, 3)
    axes[1].set_xlabel("Expected Team A round difference")
    axes[1].grid(axis="x", color="#E2E8F0", linewidth=0.8)
    axes[1].text(0.38, 0, "+0.3", va="center", fontsize=9, weight="bold")
    axes[1].spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle("Worked prototype: Vitality vs Team Spirit, Dust2, Vitality starts T", fontsize=11, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def header_footer(canvas, doc):
    canvas.saveState()
    page = canvas.getPageNumber()
    if page > 1:
        canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
        canvas.setLineWidth(0.5)
        canvas.line(0.65 * inch, 0.52 * inch, 7.85 * inch, 0.52 * inch)
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(MID_GRAY)
        canvas.drawString(0.65 * inch, 0.32 * inch, "CS2 Match Prediction System")
        canvas.drawRightString(7.85 * inch, 0.32 * inch, f"Page {page}")
    canvas.restoreState()


def build_report():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    empirical_dir = ROOT / "output" / "empirical"
    metrics = json.loads((empirical_dir / "metrics.json").read_text(encoding="utf-8"))
    market = json.loads((empirical_dir / "market_benchmark.json").read_text(encoding="utf-8"))
    chart_path = empirical_dir / "empirical_metrics.png"
    score_chart_path = empirical_dir / "score_scatter.png"
    market_chart_path = empirical_dir / "market_comparison.png"
    best_class = metrics["classification"][metrics["best_classifier"]]
    best_reg = metrics["regression"][metrics["best_regressor"]]
    rows = metrics["rows"]
    kalshi = market["sources"]["Kalshi"]
    poly = market["sources"]["Polymarket"]
    styles = make_styles()

    doc = BaseDocTemplate(
        str(OUTPUT),
        pagesize=LETTER,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.7 * inch,
        title="CS2 Match Prediction System - Final Project Report",
        author="Haoye (Thomas) Xu",
        subject="Map-level win probability and score-difference prediction for professional CS2",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=header_footer)])
    story = []

    story.extend(
        [
            Spacer(1, 0.45 * inch),
            p("CS2 Match Prediction System", styles["title"]),
            p(
                "Map-level win probability, score-difference prediction, and BO1/BO3/BO5 series modeling",
                styles["subtitle"],
            ),
            Spacer(1, 0.18 * inch),
            Table(
                [["FINAL PROJECT REPORT", "EMPIRICAL BACKTEST"]],
                colWidths=[2.4 * inch, 2.6 * inch],
                style=TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (0, 0), NAVY),
                        ("BACKGROUND", (1, 0), (1, 0), TEAL),
                        ("TEXTCOLOR", (0, 0), (-1, -1), colors.white),
                        ("FONTNAME", (0, 0), (-1, -1), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, -1), 8),
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("TOPPADDING", (0, 0), (-1, -1), 7),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                    ]
                ),
            ),
            Spacer(1, 0.55 * inch),
            p("Haoye (Thomas) Xu", styles["h1"]),
            p("Duke University - Master in Interdisciplinary Data Science", styles["subtitle"]),
            p("November 2026", styles["subtitle"]),
            Spacer(1, 0.55 * inch),
            Table(
                [
                    [
                        p(
                            f"<b>Submission status.</b> This revision reports an out-of-time empirical backtest "
                            f"on {rows['maps']:,} completed CS2 maps from {rows['matches']:,} matches, "
                            f"{rows['teams']:,} teams, and {rows['events']:,} events. It includes actual map "
                            "scores and instructor-requested score-history features. Exact 2026 S/A event names "
                            "are matched to Liquipedia catalogs. The model is also compared with independently "
                            f"retrieved pre-start Kalshi prices on {kalshi['market']['maps']} maps and Polymarket "
                            f"prices on {poly['market']['maps']} maps.",
                            styles["callout"],
                        )
                    ]
                ],
                colWidths=[6.9 * inch],
                style=TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BLUE),
                        ("BOX", (0, 0), (-1, -1), 0.8, BLUE),
                        ("LEFTPADDING", (0, 0), (-1, -1), 12),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                        ("TOPPADDING", (0, 0), (-1, -1), 10),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                    ]
                ),
            ),
            PageBreak(),
        ]
    )

    story.extend(
        [
            p("Executive Summary", styles["h1"]),
            p(
                "This project develops a probabilistic prediction system for professional Counter-Strike 2 "
                "(CS2) matches. The fundamental unit is a map rather than a series. For each scheduled map, "
                "the system estimates both the probability that Team A wins and the expected round difference "
                "between the teams. Map probabilities are then combined through a reusable series engine for "
                "BO1, BO3, and BO5 formats.",
                styles["body"],
            ),
            p(
                "The empirical model uses leakage-safe dynamic Elo plus rolling overall and map-specific score "
                "history. In response to instructor feedback, it adds average round margin, score spread, "
                "dominating rate, close-game rate, score volatility, and round-difference trend. A separate "
                "regression model predicts Team A rounds minus Team B rounds, while classification models "
                "estimate win probability.",
                styles["body"],
            ),
            p(
                f"The newest 15% of matches form an untouched chronological test set containing "
                f"{rows['test_maps']:,} maps from {metrics['split']['test_start'][:10]} through "
                f"{metrics['split']['test_end'][:10]}. The best probability model achieved "
                f"Log Loss {best_class['log_loss']:.3f}, Brier Score {best_class['brier']:.3f}, "
                f"AUC {best_class['auc']:.3f}, and accuracy {best_class['accuracy']:.1%}. The best score model "
                f"achieved MAE {best_reg['mae']:.2f} rounds and RMSE {best_reg['rmse']:.2f}. These modest "
                "results are important: score history improves the baseline only slightly and does not by "
                "itself produce strong predictive separation. On identical matched maps, Kalshi achieved "
                f"Log Loss {kalshi['market']['log_loss']:.3f} versus the model's "
                f"{kalshi['model_same_maps']['log_loss']:.3f}; Polymarket achieved "
                f"{poly['market']['log_loss']:.3f} versus the model's "
                f"{poly['model_same_maps']['log_loss']:.3f}.",
                styles["body"],
            ),
            p("Contents", styles["h2"]),
            doc_table(
                [
                    [p("Section", styles["table_head"]), p("Focus", styles["table_head"])],
                    [p("1-2", styles["table"]), p("Research objective, scope, and data design", styles["table"])],
                    [p("3-5", styles["table"]), p("Features, dual-model architecture, and series logic", styles["table"])],
                    [p("6-8", styles["table"]), p("Veto settings, evaluation, and empirical results", styles["table"])],
                    [p("9-11", styles["table"]), p("Dashboard, limitations, and next steps", styles["table"])],
                    [p("Appendices", styles["table"]), p("Feature dictionary and reproducibility checklist", styles["table"])],
                ],
                [0.9 * inch, 5.8 * inch],
                styles,
            ),
            Spacer(1, 8),
            p("Primary contributions", styles["h2"]),
            p("- A shared map-level architecture for BO1, BO3, and BO5 prediction.", styles["bullet"]),
            p("- Parallel classification and score-difference regression outputs.", styles["bullet"]),
            p(f"- Leakage-safe reconstruction of {rows['maps']:,} real CS2 map outcomes and scores.", styles["bullet"]),
            p("- Editable roster scenarios for transfers and stand-ins without rewriting history.", styles["bullet"]),
            p("- Matched-time comparison with public Kalshi and Polymarket price histories.", styles["bullet"]),
            PageBreak(),
        ]
    )

    story.extend(
        [
            p("1. Research Objective and Questions", styles["h1"]),
            p(
                "The objective is to estimate professional CS2 outcomes from competitive information that "
                "describes the teams themselves: current strength, roster quality, recent form, map matchup, "
                "side performance, and veto behavior. Tournament prestige, prize pool, narrative importance, "
                "and market prices are excluded from the core training features so the independent value of "
                "performance data can be evaluated.",
                styles["body"],
            ),
            p("The project addresses five questions:", styles["body"]),
            p("1. How accurately can map outcomes be predicted from team, roster, and map information?", styles["bullet"]),
            p("2. How much predictive value is added by the actual post-veto map sequence?", styles["bullet"]),
            p("3. Do player-level measures improve on Elo/Glicko team-strength baselines?", styles["bullet"]),
            p("4. Can score-history features improve both win probability and expected margin?", styles["bullet"]),
            p("5. How does the independent model compare with matched-time prediction-market probabilities?", styles["bullet"]),
            p("2. Scope and Data Design", styles["h1"]),
            p(
                f"The empirical source is the public Aokua/csgopred SQLite snapshot assembled from HLTV, Kaggle, "
                f"Hojlund, and Liquipedia inputs. After restricting to the CS2 era and removing tied, unresolved, "
                "invalid, incomplete, or team-score-ambiguous series, the analysis contains "
                f"{rows['maps']:,} maps from {rows['matches']:,} "
                f"matches between {metrics['source_period']['start'][:10]} and "
                f"{metrics['source_period']['end'][:10]}. It covers {rows['teams']:,} teams and "
                f"{rows['events']:,} named events. All retained rows have a non-tied score and a winning score "
                "of at least 13 rounds.",
                styles["body"],
            ),
            p("2.1 Modeling grain and targets", styles["h2"]),
            doc_table(
                [
                    [p("Element", styles["table_head"]), p("Definition", styles["table_head"]), p("Purpose", styles["table_head"])],
                    [p("Row", styles["table"]), p("One completed map", styles["table"]), p("Unifies all series formats", styles["table"])],
                    [p("Classification target", styles["table"]), p("1 if Team A wins the map; otherwise 0", styles["table"]), p("Calibrated win probability", styles["table"])],
                    [p("Regression target", styles["table"]), p("Team A rounds - Team B rounds", styles["table"]), p("Expected margin and reference score", styles["table"])],
                    [p("Time cutoff", styles["table"]), p("Feature timestamp strictly earlier than target start", styles["table"]), p("Prevents retrospective leakage", styles["table"])],
                ],
                [1.3 * inch, 3.0 * inch, 2.4 * inch],
                styles,
            ),
            p("2.2 Normalized source tables", styles["h2"]),
            p(
                "The snapshot contains matches, map scores, team match statistics, veto actions, odds, and news. "
                "This backtest intentionally uses only match timestamps, team identities, map names, and earlier "
                "map outcomes/scores. Current-match player ratings are excluded because they are measured after "
                "play and would leak the target. The snapshot's demo odds table is excluded. Real market evidence "
                "is collected separately from the public Polymarket Gamma/CLOB APIs and Kalshi market/candlestick "
                "APIs, preserving each market identifier and pre-start price timestamp.",
                styles["body"],
            ),
            PageBreak(),
        ]
    )

    story.extend(
        [
            p("3. Feature Engineering", styles["h1"]),
            p(
                "Most numeric variables are represented as Team A minus Team B differences. This symmetric "
                "representation describes competitive advantage directly and reduces the need for the model to "
                "learn the same relationship twice with reversed team columns.",
                styles["body"],
            ),
            doc_table(
                [
                    [p("Feature group", styles["table_head"]), p("Representative inputs", styles["table_head"]), p("Interpretation", styles["table_head"])],
                    [p("Team strength", styles["table"]), p("Series-updated Elo difference", styles["table"]), p("Dynamic outcome-based quality", styles["table"])],
                    [p("Overall form", styles["table"]), p("Last-10 win rate and margin history", styles["table"]), p("Recent cross-map performance", styles["table"])],
                    [p("Map form", styles["table"]), p("Last-10 results on the selected map", styles["table"]), p("Map-specific matchup strength", styles["table"])],
                    [p("Score shape", styles["table"]), p("Spread, dominance, close rate, volatility", styles["table"]), p("How decisive and stable results are", styles["table"])],
                    [p("Trend/experience", styles["table"]), p("Margin slope and available history count", styles["table"]), p("Direction of form and evidence volume", styles["table"])],
                ],
                [1.15 * inch, 3.2 * inch, 2.35 * inch],
                styles,
            ),
            p("3.1 Instructor-requested score features", styles["h2"]),
            doc_table(
                [
                    [p("Feature", styles["table_head"]), p("Definition", styles["table_head"]), p("Initial rule", styles["table_head"])],
                    [p("Average round difference", styles["table"]), p("Mean team-perspective score difference", styles["table"]), p("Recent and map-specific windows", styles["table"])],
                    [p("Score spread", styles["table"]), p("Mean absolute score difference", styles["table"]), p("Measures typical separation", styles["table"])],
                    [p("Dominating rate", styles["table"]), p("Share of maps won by a large margin", styles["table"]), p("Round difference >= 7", styles["table"])],
                    [p("Close-game rate", styles["table"]), p("Share of maps decided narrowly", styles["table"]), p("Absolute difference <= 2", styles["table"])],
                    [p("Score volatility", styles["table"]), p("Standard deviation of round difference", styles["table"]), p("Higher values imply less stable form", styles["table"])],
                    [p("Round-difference trend", styles["table"]), p("Slope of recent chronological margins", styles["table"]), p("Positive slope indicates improving form", styles["table"])],
                ],
                [1.35 * inch, 3.15 * inch, 2.2 * inch],
                styles,
            ),
            p(
                "For a target match at time t, all score features are calculated from matches with timestamp "
                "strictly less than t. The target map itself is excluded. This rule is enforced in the feature "
                "generator. In addition, every map in the same BO series is featurized before any result from "
                "that series updates team history, preventing within-series leakage.",
                styles["body"],
            ),
            PageBreak(),
        ]
    )

    story.extend(
        [
            p("4. Dual-Model Prediction Architecture", styles["h1"]),
            architecture_diagram(),
            p("Figure 1. Parallel win-probability and score-difference architecture.", styles["caption"]),
            p("4.1 Win-probability model", styles["h2"]),
            p(
                "The classification models estimate P(Team A wins a specific map). The benchmark is logistic "
                "regression using Elo difference only. The two full models add all score-history features: "
                "regularized logistic regression and histogram gradient boosting. Missing early-history values "
                "are median-imputed using the training period only.",
                styles["body"],
            ),
            p("4.2 Score-difference model", styles["h2"]),
            p(
                "The regression models estimate E[Team A rounds - Team B rounds]. Ridge regression provides a "
                "regularized linear benchmark and histogram gradient boosting tests nonlinear effects. Exact "
                "score is not treated as a multiclass target because exact outcomes are sparse and overtime "
                "creates additional categories.",
                styles["body"],
            ),
            p("Classification target:  y_win = 1(Team A wins the map)", styles["equation"]),
            p("Regression target:      y_score = Team A rounds - Team B rounds", styles["equation"]),
            p("4.3 Consistency check", styles["h2"]),
            p(
                "The two outputs remain independent but should usually agree on direction. A classifier above "
                "50% paired with a negative predicted margin is flagged as a conflict. Conflict rate is reported "
                "during backtesting and highlighted in the dashboard as an uncertainty signal rather than being "
                "silently overwritten.",
                styles["body"],
            ),
            p("5. Series Probability Engine", styles["h1"]),
            p(
                "The same map model supports every match format. For BO1, series probability equals the selected "
                "map probability. For BO3 with ordered map probabilities p1, p2, and p3:",
                styles["body"],
            ),
            p("P(A wins BO3) = p1*p2 + p1*(1-p2)*p3 + (1-p1)*p2*p3", styles["equation"]),
            p(
                "For p1=0.60, p2=0.45, and p3=0.55, the resulting BO3 probability is 55.05%. BO5 and arbitrary "
                "best-of formats use dynamic programming with state (A wins, B wins, next map). The initial model "
                "assumes conditional independence between map outcomes once their pre-match probabilities are "
                "specified.",
                styles["body"],
            ),
            PageBreak(),
        ]
    )

    story.extend(
        [
            p("6. Pre-Veto and Post-Veto Settings", styles["h1"]),
            p("6.1 Post-veto", styles["h2"]),
            p(
                "When the ordered maps are known, each map is scored directly and passed to the series engine. "
                "This setting is the most explainable and should be the primary evaluation target.",
                styles["body"],
            ),
            p("Known ordered maps -> map probabilities and margins -> series probability", styles["equation"]),
            p("6.2 Pre-veto", styles["h2"]),
            p(
                "Before the veto, the map sequence is uncertain. The prototype samples ordered map scenarios "
                "without replacement, using historical pick and ban rates as weights, and averages the exact "
                "series probability across simulations. A future rules-aware veto model should explicitly learn "
                "action order, first bans, opponent adjustment, and decider selection.",
                styles["body"],
            ),
            p("P(series win) = sum_v P(veto scenario v) * P(series win | v)", styles["equation"]),
            p("7. Evaluation and Backtesting", styles["h1"]),
            p("7.1 Chronological split", styles["h2"]),
            p(
                "Random splitting is inappropriate because the deployment task always predicts the future from "
                f"the past. The oldest 70% of matches train the model through "
                f"{metrics['split']['train_end'][:10]}; the next 15% validate from "
                f"{metrics['split']['validation_start'][:10]} through "
                f"{metrics['split']['validation_end'][:10]}; and the newest 15% form the final test from "
                f"{metrics['split']['test_start'][:10]} through {metrics['split']['test_end'][:10]}. "
                "Preprocessing is fitted only on the combined training and validation periods after model "
                "choices are fixed.",
                styles["body"],
            ),
            doc_table(
                [
                    [p("Output", styles["table_head"]), p("Primary metrics", styles["table_head"]), p("Why", styles["table_head"])],
                    [p("Win probability", styles["table"]), p("Log Loss, Brier Score", styles["table"]), p("Rewards calibrated probability quality", styles["table"])],
                    [p("Classification", styles["table"]), p("ROC-AUC, Accuracy", styles["table"]), p("Discrimination and secondary summary", styles["table"])],
                    [p("Score difference", styles["table"]), p("MAE, RMSE, R-squared", styles["table"]), p("Typical and large margin errors", styles["table"])],
                    [p("Dual outputs", styles["table"]), p("Direction agreement/conflict rate", styles["table"]), p("Detects contradictory predictions", styles["table"])],
                    [p("Calibration", styles["table"]), p("Reliability curve", styles["table"]), p("Checks whether stated probabilities occur", styles["table"])],
                ],
                [1.25 * inch, 2.45 * inch, 3.0 * inch],
                styles,
            ),
            p("7.2 Ablation sequence", styles["h2"]),
            p(
                "The recommended comparison is: Elo only; Glicko only; team form; plus roster features; plus map "
                "features; plus T/CT decomposition; and finally plus score-history features. This directly tests "
                "whether the instructor-requested variables improve out-of-sample performance.",
                styles["body"],
            ),
            PageBreak(),
        ]
    )

    story.extend(
        [
            p("8. Empirical Backtest Results", styles["h1"]),
            Image(str(chart_path), width=6.75 * inch, height=2.57 * inch),
            p(
                f"Figure 2. Actual out-of-time results on {rows['test_maps']:,} maps. All values come from the "
                "held-out chronological test period; lower Log Loss, Brier, MAE, and RMSE are better.",
                styles["caption"],
            ),
            doc_table(
                [
                    [p("Classifier", styles["table_head"]), p("Accuracy", styles["table_head"]), p("AUC", styles["table_head"]), p("Log Loss", styles["table_head"]), p("Brier", styles["table_head"])],
                    *[
                        [p(name, styles["table"]), p(f"{v['accuracy']:.1%}", styles["table"]), p(f"{v['auc']:.3f}", styles["table"]), p(f"{v['log_loss']:.3f}", styles["table"]), p(f"{v['brier']:.3f}", styles["table"])]
                        for name, v in metrics["classification"].items()
                    ],
                ],
                [2.8 * inch, 0.95 * inch, 0.85 * inch, 1.0 * inch, 0.9 * inch],
                styles,
            ),
            p("8.1 Score-difference results", styles["h2"]),
            doc_table(
                [
                    [p("Regressor", styles["table_head"]), p("MAE", styles["table_head"]), p("RMSE", styles["table_head"]), p("R-squared", styles["table_head"]), p("Direction accuracy", styles["table_head"])],
                    *[
                        [p(name, styles["table"]), p(f"{v['mae']:.2f}", styles["table"]), p(f"{v['rmse']:.2f}", styles["table"]), p(f"{v['r2']:.3f}", styles["table"]), p(f"{v['direction_accuracy']:.1%}", styles["table"])]
                        for name, v in metrics["regression"].items()
                    ],
                ],
                [2.75 * inch, 0.8 * inch, 0.85 * inch, 0.9 * inch, 1.45 * inch],
                styles,
            ),
            p("8.2 Interpretation", styles["h2"]),
            p(
                f"Adding score-history variables reduced Log Loss from "
                f"{metrics['classification']['Elo logistic baseline']['log_loss']:.3f} to "
                f"{best_class['log_loss']:.3f}, but AUC remained only {best_class['auc']:.3f}. The ridge score "
                f"model's R-squared was {best_reg['r2']:.3f}, so historical score shape explains little of the "
                "future margin by itself. The instructor's proposed variables are directionally useful, yet the "
                "results show that roster quality, player form, veto information, and opponent strength are "
                "needed for a practically strong model.",
                styles["body"],
            ),
            PageBreak(),
        ]
    )

    story.extend(
        [
            p("9. Prediction-Market Benchmark", styles["h1"]),
            p(
                "Market-implied probability is an external benchmark, not a training feature. Closed CS2 map "
                "markets were retrieved from each platform's public API. A record was retained only when canonical "
                "team pair, map order, and calendar date matched a held-out model row. The last price timestamp at "
                "or before scheduled start was used; prices observed after start were excluded. Performance is "
                "compared on the identical maps available from each platform.",
                styles["body"],
            ),
            p("Implemented matched-time procedure", styles["h2"]),
            p("1. Record contract ID, source, timestamp, teams, format, and settlement rule.", styles["bullet"]),
            p("2. Match canonical team pair, calendar date within one day, and map number.", styles["bullet"]),
            p("3. Select the latest valid price at or before scheduled start and normalize complementary contracts.", styles["bullet"]),
            p("4. Compare model and market on identical matches using Log Loss and Brier Score.", styles["bullet"]),
            p("5. Report coverage and exclusions; do not silently drop unmatched losses.", styles["bullet"]),
            doc_table(
                [
                    [p("Paired sample", styles["table_head"]), p("Maps", styles["table_head"]), p("Accuracy", styles["table_head"]), p("AUC", styles["table_head"]), p("Log Loss", styles["table_head"]), p("Brier", styles["table_head"])],
                    [p("Our model - Kalshi maps", styles["table"]), p(str(kalshi['model_same_maps']['maps']), styles["table"]), p(f"{kalshi['model_same_maps']['accuracy']:.1%}", styles["table"]), p(f"{kalshi['model_same_maps']['auc']:.3f}", styles["table"]), p(f"{kalshi['model_same_maps']['log_loss']:.3f}", styles["table"]), p(f"{kalshi['model_same_maps']['brier']:.3f}", styles["table"])],
                    [p("Kalshi pre-start price", styles["table"]), p(str(kalshi['market']['maps']), styles["table"]), p(f"{kalshi['market']['accuracy']:.1%}", styles["table"]), p(f"{kalshi['market']['auc']:.3f}", styles["table"]), p(f"{kalshi['market']['log_loss']:.3f}", styles["table"]), p(f"{kalshi['market']['brier']:.3f}", styles["table"])],
                    [p("Our model - Polymarket maps", styles["table"]), p(str(poly['model_same_maps']['maps']), styles["table"]), p(f"{poly['model_same_maps']['accuracy']:.1%}", styles["table"]), p(f"{poly['model_same_maps']['auc']:.3f}", styles["table"]), p(f"{poly['model_same_maps']['log_loss']:.3f}", styles["table"]), p(f"{poly['model_same_maps']['brier']:.3f}", styles["table"])],
                    [p("Polymarket pre-start price", styles["table"]), p(str(poly['market']['maps']), styles["table"]), p(f"{poly['market']['accuracy']:.1%}", styles["table"]), p(f"{poly['market']['auc']:.3f}", styles["table"]), p(f"{poly['market']['log_loss']:.3f}", styles["table"]), p(f"{poly['market']['brier']:.3f}", styles["table"])],
                ],
                [2.05 * inch, 0.55 * inch, 0.85 * inch, 0.65 * inch, 0.85 * inch, 0.8 * inch],
                styles,
            ),
            Spacer(1, 8),
            Image(str(market_chart_path), width=6.4 * inch, height=2.43 * inch),
            p(
                "Figure 3. Model and market probability metrics on platform-specific identical-map samples. "
                f"Kalshi covered {kalshi['coverage_of_test_maps']:.1%} and Polymarket covered "
                f"{poly['coverage_of_test_maps']:.1%} of the {rows['test_maps']:,}-map test set.",
                styles["caption"],
            ),
            p(
                f"Within the exact 2026 Liquipedia S/A subset, Kalshi covered "
                f"{kalshi['liquipedia_sa_subset']['market']['maps']} maps and achieved Log Loss "
                f"{kalshi['liquipedia_sa_subset']['market']['log_loss']:.3f} versus the model's "
                f"{kalshi['liquipedia_sa_subset']['model_same_maps']['log_loss']:.3f}. Polymarket covered "
                f"{poly['liquipedia_sa_subset']['market']['maps']} S/A maps; its Log Loss was "
                f"{poly['liquipedia_sa_subset']['market']['log_loss']:.3f} versus the model's "
                f"{poly['liquipedia_sa_subset']['model_same_maps']['log_loss']:.3f}. Thus Kalshi was clearly "
                "stronger on this subset, while the model narrowly outperformed Polymarket on probability loss.",
                styles["body"],
            ),
            p("10. Interactive Application", styles["h1"]),
            p(
                "The Streamlit dashboard supports Team A/Team B selection, BO1/BO3/BO5 format, pre-veto and "
                "post-veto modes, ordered map selection, starting side, and editable five-player rosters. The five "
                "result tabs are Map Probabilities, Score Prediction, Roster Comparison, Prediction Explanation, "
                "and Method Notes.",
                styles["body"],
            ),
            p(
                "Roster substitutions affect only the scenario prediction. They do not rewrite historical team "
                "records. This supports transfer and stand-in analysis, such as replacing one Vitality player with "
                "jL, while preserving the real roster used in every training map.",
                styles["body"],
            ),
            p("11. Limitations and Threats to Validity", styles["h1"]),
            p("- Exact Liquipedia tier matching is implemented for named 2026 S/A events; older and unmatched events remain unlabeled.", styles["bullet"]),
            p("- Leakage-safe historical rosters and player form are not available in this snapshot, limiting predictive strength.", styles["bullet"]),
            p("- Score thresholds (seven-round dominance, two-round close game) require sensitivity analysis.", styles["bullet"]),
            p("- Conditional map independence ignores momentum, adaptation, fatigue, and psychological effects.", styles["bullet"]),
            p("- Pre-veto sampling is preference-weighted but not yet a full rules-aware veto model.", styles["bullet"]),
            p("- Market coverage is about one fifth of test maps; sparse trading and timestamp granularity can affect the last observed price.", styles["bullet"]),
            PageBreak(),
        ]
    )

    story.extend(
        [
            p("12. Recommended Completion Plan", styles["h1"]),
            doc_table(
                [
                    [p("Priority", styles["table_head"]), p("Task", styles["table_head"]), p("Deliverable", styles["table_head"])],
                    [p("1", styles["table"]), p("Extend Liquipedia tier labels to 2023-2025", styles["table"]), p("Full-period target-scope subset", styles["table"])],
                    [p("2", styles["table"]), p("Reconstruct five-player rosters and pre-match player form", styles["table"]), p("Leakage-audited roster features", styles["table"])],
                    [p("3", styles["table"]), p("Add veto order and starting-side histories", styles["table"]), p("Post-veto feature ablation", styles["table"])],
                    [p("4", styles["table"]), p("Tune and calibrate on validation only", styles["table"]), p("Reliability curve and error analysis", styles["table"])],
                    [p("5", styles["table"]), p("Add liquidity/horizon sensitivity for both markets", styles["table"]), p("Robust market benchmark", styles["table"])],
                    [p("6", styles["table"]), p("Re-run the same chronological protocol", styles["table"]), p("Final expanded comparison", styles["table"])],
                ],
                [0.65 * inch, 3.75 * inch, 2.3 * inch],
                styles,
            ),
            p("13. Conclusion", styles["h1"]),
            p(
                f"This revision converts the project from a demonstration into an empirical map-level backtest. "
                f"It evaluates {rows['test_maps']:,} future maps after training and validation on earlier data, "
                "and it directly implements the instructor's requested score spread, dominance, close-game, "
                "volatility, trend, and score-difference targets. The complete result tables are generated from "
                "saved predictions rather than manually entered examples.",
                styles["body"],
            ),
            p(
                f"The empirical conclusion is conservative. The best classifier reached AUC "
                f"{best_class['auc']:.3f} and Log Loss {best_class['log_loss']:.3f}; the best score regressor "
                f"reached MAE {best_reg['mae']:.2f} rounds and R-squared {best_reg['r2']:.3f}. Historical score "
                "shape adds limited signal beyond Elo. Stronger performance will require time-correct roster, "
                "player, veto, and side features. The market comparison reinforces this conclusion: Kalshi "
                f"substantially outperformed the model on {kalshi['market']['maps']} paired maps, while "
                f"Polymarket produced a smaller overall advantage on {poly['market']['maps']} maps. On the exact "
                "S/A subset, the model narrowly beat Polymarket on Log Loss but remained well behind Kalshi.",
                styles["body"],
            ),
            p("References", styles["h1"]),
            p("[1] Yang, H. (2026). Prediction Market: Soccer 1/2. Course lecture slides, Duke University.", styles["small"]),
            p("[2] Elo, A. E. (1978). The Rating of Chessplayers, Past and Present. Arco.", styles["small"]),
            p("[3] Glickman, M. E. (1999). Parameter estimation in large dynamic paired comparison experiments. Journal of the Royal Statistical Society: Series C, 48(3), 377-394.", styles["small"]),
            p("[4] Dixon, M. J., and Coles, S. G. (1997). Modelling association football scores and inefficiencies in the football betting market. Journal of the Royal Statistical Society: Series C, 46(2), 265-280.", styles["small"]),
            p("[5] Liquipedia Counter-Strike Wiki. S-tier and A-tier tournament catalogs. Accessed 2026.", styles["small"]),
            p("[6] HLTV.org. Counter-Strike match, team, map, roster, and player statistics. Accessed 2026.", styles["small"]),
            p("[7] Instructor feedback on project proposal, 2026. Personal course communication.", styles["small"]),
            p("[8] Aokua. (2026). csgopred: CS2 win-probability model and reproducible SQLite snapshot. GitHub repository.", styles["small"]),
            p("[9] Polymarket. (2026). Gamma market discovery and CLOB price-history API documentation.", styles["small"]),
            p("[10] Kalshi. (2026). Public markets and market-candlestick API documentation.", styles["small"]),
            p("[11] Liquipedia Counter-Strike Wiki. (2026). S-Tier and A-Tier tournament catalogs.", styles["small"]),
            PageBreak(),
        ]
    )

    feature_rows = [
        ("elo_diff", "Difference in series-updated pre-match Elo"),
        ("overall_win_rate_diff", "Difference in last-10 overall map win rate"),
        ("overall_avg_margin_diff", "Difference in last-10 signed round margin"),
        ("overall_score_spread_diff", "Difference in average absolute margin"),
        ("overall_dominance_rate_diff", "Difference in share of wins by 7+ rounds"),
        ("overall_close_rate_diff", "Difference in share decided by 2 or fewer rounds"),
        ("overall_score_volatility_diff", "Difference in margin standard deviation"),
        ("overall_margin_trend_diff", "Difference in chronological margin slope"),
        ("overall_history_n_diff", "Difference in available overall history"),
        ("map_win_rate_diff", "Selected-map last-10 win-rate difference"),
        ("map_avg_margin_diff", "Selected-map signed-margin difference"),
        ("map_score_spread_diff", "Selected-map absolute-margin difference"),
        ("map_dominance_rate_diff", "Selected-map dominating-win-rate difference"),
        ("map_close_rate_diff", "Selected-map close-result-rate difference"),
        ("map_score_volatility_diff", "Selected-map volatility difference"),
        ("map_margin_trend_diff", "Selected-map recent trend difference"),
        ("map_history_n_diff", "Difference in selected-map history count"),
    ]
    story.extend(
        [
            p("Appendix A. Feature Dictionary", styles["h1"]),
            doc_table(
                [[p("Feature", styles["table_head"]), p("Meaning", styles["table_head"])]]
                + [[p(name, styles["table"]), p(desc, styles["table"])] for name, desc in feature_rows],
                [2.8 * inch, 3.9 * inch],
                styles,
            ),
            Spacer(1, 10),
            p("Appendix B. Reproducibility Checklist", styles["h1"]),
            p("- Pin Python dependencies from requirements.txt.", styles["bullet"]),
            p("- Preserve raw source tables and stable identifiers.", styles["bullet"]),
            p("- Record event inclusion rules and data extraction timestamp.", styles["bullet"]),
            p("- Sort all maps chronologically before feature generation.", styles["bullet"]),
            p("- Require feature timestamps strictly before each target map.", styles["bullet"]),
            p("- Fit preprocessing only on the training period.", styles["bullet"]),
            p("- Retain validation for calibration and model selection.", styles["bullet"]),
            p("- Evaluate once on the newest held-out period.", styles["bullet"]),
            p("- Save feature Parquet, test predictions CSV, metrics JSON, and figures.", styles["bullet"]),
            p("- Exclude demo odds and document missing verified market coverage.", styles["bullet"]),
        ]
    )

    doc.build(story)
    return OUTPUT


if __name__ == "__main__":
    print(build_report())
