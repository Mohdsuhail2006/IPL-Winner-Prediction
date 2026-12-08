import html
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="IPL Analytics | Winner Prediction",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "ipl_model.pkl"
MATCHES_PATH = BASE_DIR / "matches.csv"
LOGO_DIR = BASE_DIR / "assets" / "team_logos"


# ---------------------------------------------------------
# NAVY + GOLD THEME
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');

    :root {
        --navy: #080d1a;
        --panel: #111a2c;
        --gold: #f5bd50;
        --muted: #aab5c9;
        --line: rgba(245,189,80,.22);
    }

    .stApp {
        background:
            radial-gradient(ellipse at 50% -18%, rgba(34,65,116,.58), transparent 55%),
            radial-gradient(ellipse at 100% 35%, rgba(245,189,80,.06), transparent 35%),
            var(--navy);
        color: #f4f6fb;
        font-family: 'Inter', sans-serif;
    }

    [data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 1180px; padding-top: 1.5rem; padding-bottom: 3rem; }
    h1, h2, h3, p, label { color: #f4f6fb; }
    h1, h2, h3 { font-family: 'Barlow Condensed', 'Inter', sans-serif; }

    .eyebrow {
        color: var(--gold); font-size: .76rem; letter-spacing: .20em;
        font-weight: 800; text-transform: uppercase;
    }
    .hero-title {
        font-family: 'Barlow Condensed', sans-serif; font-weight: 800;
        font-size: clamp(2.8rem, 6vw, 5.2rem); line-height: .95;
        margin: .35rem 0 .75rem; color: #fff;
    }
    .hero-title span {
        color: var(--gold); text-shadow: 0 0 28px rgba(245,189,80,.18);
    }
    .hero-subtitle {
        color: var(--muted); font-size: 1rem; line-height: 1.65;
        max-width: 720px;
    }
    .topbar {
        display: flex; align-items: center; justify-content: space-between;
        gap: 1rem; padding: .8rem 1rem; margin-bottom: 2rem;
        border: 1px solid var(--line); border-radius: 16px;
        background: rgba(17,26,44,.78);
    }
    .brand { display: flex; align-items: center; gap: .75rem; }
    .brand-mark {
        display: flex; align-items: center; justify-content: center;
        width: 42px; height: 42px; border-radius: 12px;
        background: linear-gradient(135deg,#ffe19a,#d99a27);
        color: #111827; font-size: 1.35rem;
    }
    .brand-name { font-weight: 800; letter-spacing: .08em; }
    .brand-caption {
        color: var(--muted); font-size: .68rem; letter-spacing: .13em;
        margin-top: .15rem;
    }
    .model-pill {
        color: #ffd77a; background: rgba(245,189,80,.08);
        border: 1px solid var(--line); border-radius: 999px;
        padding: .45rem .7rem; font-size: .72rem; font-weight: 700;
        white-space: nowrap;
    }
    .section-label {
        color: var(--gold); text-transform: uppercase; letter-spacing: .14em;
        font-size: .74rem; font-weight: 800; margin: .4rem 0 .9rem;
    }
    .panel {
        background: linear-gradient(145deg,rgba(20,31,52,.96),rgba(12,20,36,.96));
        border: 1px solid rgba(174,192,222,.13); border-radius: 20px;
        padding: 1.2rem 1.25rem; box-shadow: 0 16px 44px rgba(0,0,0,.16);
    }
    .team-card {
        background: linear-gradient(145deg,rgba(28,41,65,.95),rgba(17,27,45,.95));
        border: 1px solid rgba(245,189,80,.18); border-radius: 18px;
        padding: 1.15rem .8rem; text-align: center; min-height: 164px;
    }
    .team-initial {
        width: 76px; height: 76px; border-radius: 50%; margin: .15rem auto .6rem;
        display: flex; align-items: center; justify-content: center;
        background: #25334c; color: var(--gold); font-size: 1.3rem;
        font-weight: 800; border: 1px solid var(--line);
    }
    .team-name { font-weight: 700; font-size: .93rem; line-height: 1.3; }
    .team-tag { color: var(--muted); font-size: .65rem; letter-spacing: .16em; margin-top: .35rem; }
    .versus {
        text-align: center; color: var(--gold);
        font-family: 'Barlow Condensed', sans-serif; font-weight: 800;
        font-size: 1.7rem; padding-top: 4.1rem;
    }
    .result-box {
        background: radial-gradient(ellipse at 50% 0%,rgba(245,189,80,.14),transparent 58%),
                    linear-gradient(145deg,#17243a,#0e1728);
        border: 1px solid rgba(245,189,80,.42); border-radius: 22px;
        padding: 1.7rem; text-align: center;
        box-shadow: 0 0 38px rgba(245,189,80,.07);
    }
    .winner-label { color: var(--gold); font-size: .76rem; font-weight: 800; letter-spacing: .2em; }
    .winner-name {
        color: #fff; font-family: 'Barlow Condensed', sans-serif;
        font-weight: 800; font-size: clamp(2.1rem,5vw,3.8rem);
        line-height: 1.05; margin: .65rem 0;
    }
    .result-note { color: var(--muted); font-size: .86rem; }
    .metric-card {
        background: rgba(17,26,44,.85); border: 1px solid rgba(174,192,222,.13);
        border-radius: 16px; padding: 1rem 1.1rem;
    }
    .metric-title { color: var(--muted); font-size: .75rem; letter-spacing: .08em; text-transform: uppercase; }
    .metric-value { color: #ffd77a; font-size: 1.45rem; font-weight: 800; margin-top: .35rem; }
    .footnote { color: #8e9bb2; font-size: .76rem; line-height: 1.55; }

    div[data-baseweb="select"] > div {
        background-color: #111a2c; border-color: rgba(174,192,222,.2);
        border-radius: 10px;
    }
    div[data-baseweb="select"] * { color: #f4f6fb; }
    div[data-testid="stButton"] > button[kind="primary"] {
        background: linear-gradient(100deg,#f5bd50,#ffda85);
        color: #111827; border: none; border-radius: 12px;
        min-height: 3.1rem; font-weight: 800; letter-spacing: .035em;
        box-shadow: 0 7px 24px rgba(245,189,80,.17);
    }
    div[data-testid="stAlert"] { border-radius: 12px; }

    @media(max-width:700px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; }
        .topbar { align-items: flex-start; }
        .model-pill { font-size: .63rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# LOAD MODEL + ENCODERS
# ---------------------------------------------------------
@st.cache_resource
def load_artifacts(path_string: str):
    return joblib.load(path_string)


if not MODEL_PATH.exists():
    st.error("Model file not found. Put `ipl_model.pkl` in the same folder as `app.py`.")
    st.stop()

try:
    artifacts = load_artifacts(str(MODEL_PATH))
    required_keys = [
        "model", "le_team1", "le_team2", "le_venue",
        "le_toss", "le_decision", "le_winner",
    ]
    missing_keys = [key for key in required_keys if key not in artifacts]
    if missing_keys:
        st.error("The model file is missing: " + ", ".join(missing_keys))
        st.stop()

    model = artifacts["model"]
    le_team1 = artifacts["le_team1"]
    le_team2 = artifacts["le_team2"]
    le_venue = artifacts["le_venue"]
    le_toss = artifacts["le_toss"]
    le_decision = artifacts["le_decision"]
    le_winner = artifacts["le_winner"]

except Exception as exc:
    st.error(f"Could not load `ipl_model.pkl`: {exc}")
    st.stop()


# ---------------------------------------------------------
# OPTIONAL HISTORICAL MATCH DATA FOR DYNAMIC VENUES
# ---------------------------------------------------------
@st.cache_data
def load_matches(path_string: str):
    df = pd.read_csv(path_string)
    # Handle common column-name variations without changing the values.
    df.columns = [str(column).strip().lower() for column in df.columns]
    required_columns = {"team1", "team2", "venue"}
    if not required_columns.issubset(df.columns):
        return None, "CSV must contain team1, team2 and venue columns."
    return df, None


matches_df = None
matches_error = None
if MATCHES_PATH.exists():
    try:
        matches_df, matches_error = load_matches(str(MATCHES_PATH))
    except Exception as exc:
        matches_error = str(exc)


def get_venue_options(team_a: str, team_b: str, all_venues: list[str]) -> tuple[list[str], str | None]:
    """
    Return venues where these two teams have previously played each other.
    If no usable historical pair data is available, use all model venues.
    """
    if matches_df is None:
        return all_venues, "Add `matches.csv` beside `app.py` to enable head-to-head venue filtering."

    if matches_error:
        return all_venues, f"Could not use matches.csv: {matches_error}"

    team1_values = matches_df["team1"].fillna("").astype(str).str.strip().map(canonical_team)
    team2_values = matches_df["team2"].fillna("").astype(str).str.strip().map(canonical_team)
    team_a = canonical_team(team_a)
    team_b = canonical_team(team_b)

    pair_matches = matches_df[
        ((team1_values == team_a) & (team2_values == team_b))
        | ((team1_values == team_b) & (team2_values == team_a))
    ]

    historical_venues = (
        pair_matches["venue"]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )

    # Keep only venues known to the model's venue encoder.
    model_venues = set(all_venues)
    filtered_venues = sorted(
        venue for venue in historical_venues
        if venue in model_venues
    )

    if filtered_venues:
        return filtered_venues, None

    return all_venues, (
        "No matching head-to-head venue records were found for this team pair. "
        "Showing all venues known to the model instead."
    )


# ---------------------------------------------------------
# TEAM LOGOS (LOCAL FILES)
# Put PNG/JPG logo files inside assets/team_logos.
# File names below are examples; adjust if your files differ.
# ---------------------------------------------------------
TEAM_LOGO_FILES = {
    "Chennai Super Kings": "csk",
    "Mumbai Indians": "mi",
    "Royal Challengers Bengaluru": "rcb",
    "Royal Challengers Bangalore": "rcb",
    "Kolkata Knight Riders": "kkr",
    "Rajasthan Royals": "rr",
    "Sunrisers Hyderabad": "srh",
    "Delhi Capitals": "dc",
    "Punjab Kings": "pbks",
    "Kings XI Punjab": "pbks",
    "Gujarat Titans": "gt",
    "Lucknow Super Giants": "lsg",
    "Deccan Chargers": "deccan_chargers",
}

# Different historical names for the same franchise.
TEAM_ALIASES = {
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Kings XI Punjab": "Punjab Kings",
}


def canonical_team(name: str) -> str:
    return TEAM_ALIASES.get(name, name)


def team_initials(name: str) -> str:
    words = [word for word in name.replace("&", " ").split() if word]
    if len(words) >= 2:
        return "".join(word[0] for word in words[:3]).upper()
    return name[:3].upper()


def find_team_logo(name: str):
    """
    Find a local team logo, including files named like csk.png.webp.
    """
    logo_key = TEAM_LOGO_FILES.get(name)

    if not logo_key or not LOGO_DIR.exists():
        return None

    extensions = [".png", ".png.webp", ".jpg", ".jpeg", ".webp"]

    for extension in extensions:
        logo_path = LOGO_DIR / f"{logo_key}{extension}"
        if logo_path.is_file():
            return logo_path

    return None


def render_team_card(name: str, tag: str):
    """
    Use Streamlit containers rather than opening an HTML div around
    st.image(). Streamlit renders components separately, so raw HTML
    wrappers cannot reliably contain them.
    """
    with st.container(border=True):
        logo_path = find_team_logo(name)

        if logo_path:
            image_col1, image_col2, image_col3 = st.columns([1, 2, 1])
            with image_col2:
                st.image(str(logo_path), width=100)
        else:
            st.markdown(
                f'<div class="team-initial">{html.escape(team_initials(name))}</div>',
                unsafe_allow_html=True,
            )
            st.caption(
                f"Logo file not found for {html.escape(name)} "
                f"(expected {TEAM_LOGO_FILES.get(name, 'no mapping')}.*)"
            )

        st.markdown(
            f'<div class="team-name" style="text-align:center">'
            f'{html.escape(name)}</div>'
            f'<div class="team-tag" style="text-align:center">'
            f'{html.escape(tag)}</div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------
st.markdown(
    """
    <div class="topbar">
        <div class="brand">
            <div class="brand-mark">🏏</div>
            <div>
                <div class="brand-name">IPL ANALYTICS</div>
                <div class="brand-caption">MATCH PREDICTION CENTER</div>
            </div>
        </div>
        <div class="model-pill">● RANDOM FOREST MODEL</div>
    </div>

    <div class="eyebrow">Cricket intelligence · Matchday</div>
    <div class="hero-title">IPL MATCH<br><span>WINNER PREDICTION</span></div>
    <div class="hero-subtitle">
        Select two IPL teams, match venue and toss details to generate
        a prediction from your trained machine learning model.
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# INPUT OPTIONS
# ---------------------------------------------------------
team1_options = list(le_team1.classes_)
team2_options = list(le_team2.classes_)
all_venue_options = list(le_venue.classes_)
toss_options = list(le_toss.classes_)
decision_options = list(le_decision.classes_)

if not all([team1_options, team2_options, all_venue_options, toss_options, decision_options]):
    st.error("One or more saved label encoders contain no classes.")
    st.stop()


# ---------------------------------------------------------
# TEAM SELECTION
# ---------------------------------------------------------
st.write("")
st.markdown('<div class="section-label">01 / Choose your matchup</div>', unsafe_allow_html=True)

team_col1, vs_col, team_col2 = st.columns([5, 1, 5], vertical_alignment="center")

with team_col1:
    team1 = st.selectbox("TEAM 01 · FIRST TEAM", team1_options, index=0)
    render_team_card(team1, "TEAM 01")

with vs_col:
    st.markdown('<div class="versus">VS</div>', unsafe_allow_html=True)

with team_col2:
    default_team2_index = 1 if len(team2_options) > 1 else 0
    team2 = st.selectbox("TEAM 02 · OPPOSITION", team2_options, index=default_team2_index)
    render_team_card(team2, "TEAM 02")


# ---------------------------------------------------------
# MATCH CONDITIONS + DYNAMIC VENUE DROPDOWN
# ---------------------------------------------------------
st.write("")
st.markdown('<div class="section-label">02 / Match conditions</div>', unsafe_allow_html=True)

if canonical_team(team1) == canonical_team(team2):
    st.warning("Choose two different teams to see the available head-to-head venues.")
    venue_options = all_venue_options
    venue_message = None
else:
    venue_options, venue_message = get_venue_options(team1, team2, all_venue_options)

if venue_message:
    st.info(venue_message)

conditions_col1, conditions_col2, conditions_col3 = st.columns(3)

with conditions_col1:
    venue = st.selectbox("🏟️ Match venue", venue_options)

with conditions_col2:
    valid_toss_teams = [team for team in [team1, team2] if team in toss_options]
    if not valid_toss_teams:
        st.error("Neither selected team is available in the toss-winner encoder.")
        st.stop()
    toss_winner = st.selectbox("🪙 Toss winner", valid_toss_teams)

with conditions_col3:
    toss_decision = st.selectbox("📋 Toss decision", decision_options)


# ---------------------------------------------------------
# PREDICTION
# ---------------------------------------------------------
st.write("")
predict_clicked = st.button(
    "⚡  PREDICT MATCH WINNER",
    type="primary",
    use_container_width=True,
)

if predict_clicked:
    if canonical_team(team1) == canonical_team(team2):
        st.error("Please choose two different teams.")
        st.stop()

    try:
        # Keep the feature names and order exactly aligned with model training.
        new_match = pd.DataFrame(
            {
                "team1": [le_team1.transform([team1])[0]],
                "team2": [le_team2.transform([team2])[0]],
                "venue": [le_venue.transform([venue])[0]],
                "toss_winner": [le_toss.transform([toss_winner])[0]],
                "toss_decision": [le_decision.transform([toss_decision])[0]],
            },
            columns=["team1", "team2", "venue", "toss_winner", "toss_decision"],
        )

        prediction = model.predict(new_match)
        predicted_winner = str(le_winner.inverse_transform(prediction)[0])

        st.write("")
        st.markdown('<div class="section-label">03 / Prediction result</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="result-box">'
            f'<div class="winner-label">🏆 MODEL PREDICTED WINNER</div>'
            f'<div class="winner-name">{html.escape(predicted_winner)}</div>'
            f'<div class="result-note">{html.escape(team1)} vs '
            f'{html.escape(team2)} · {html.escape(venue)}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.balloons()

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(new_match)[0]
            model_classes = list(model.classes_)

            class_probabilities = {}
            for encoded_class, probability in zip(model_classes, probabilities):
                try:
                    winner_name = str(
                        le_winner.inverse_transform([encoded_class])[0]
                    )
                except (ValueError, TypeError, IndexError):
                    winner_name = str(encoded_class)

                class_probabilities[winner_name] = float(probability) * 100

            # Compare only the two selected teams, then normalize their scores.
            raw_matchup_probabilities = {
                team1: class_probabilities.get(team1, 0.0),
                team2: class_probabilities.get(team2, 0.0),
            }
            matchup_total = sum(raw_matchup_probabilities.values())

            if matchup_total <= 0:
                st.warning(
                    "The model did not assign a probability to either selected team "
                    "as the winner for this input, so a two-team comparison is unavailable."
                )
            else:
                matchup_probabilities = {
                    team: score / matchup_total * 100
                    for team, score in raw_matchup_probabilities.items()
                }

                probability_df = pd.DataFrame(
                    {
                        "Team": [team1, team2],
                        "Head-to-head score (%)": [
                            round(matchup_probabilities[team1], 2),
                            round(matchup_probabilities[team2], 2),
                        ],
                    }
                )

                left, right = st.columns([3, 2])

                with left:
                    st.markdown('<div class="panel">', unsafe_allow_html=True)
                    st.subheader("Head-to-head comparison")
                    st.caption("Relative model scores · normalized across the two selected teams")
                    chart_df = probability_df.set_index("Team")
                    st.bar_chart(
                        chart_df[["Head-to-head score (%)"]],
                        horizontal=True,
                        color="#f5bd50",
                    )
                    st.markdown("</div>", unsafe_allow_html=True)

                with right:
                    st.markdown('<div class="panel">', unsafe_allow_html=True)
                    st.subheader("Matchup breakdown")
                    for team_name in [team1, team2]:
                        st.markdown(
                            f'<div class="metric-card">'
                            f'<div class="metric-title">{html.escape(team_name)}</div>'
                            f'<div class="metric-value">{matchup_probabilities[team_name]:.2f}%</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                        st.write("")

                    st.caption(
                        "These percentages are normalized between the two selected teams. "
                        "They are relative model scores, not calibrated real-world match odds."
                    )
                    st.markdown("</div>", unsafe_allow_html=True)

        else:
            st.info(
                "This model does not support predict_proba, so a probability comparison "
                "cannot be displayed."
            )

        st.markdown(
            '<p class="footnote">Predictions depend on the training data and selected features. '
            'Model scores should not be interpreted as guaranteed match outcomes.</p>',
            unsafe_allow_html=True,
        )

    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.info(
            "Check that the selected values exist in the saved label encoders and that "
            "the model was trained using these five features in this exact order: "
            "team1, team2, venue, toss_winner, toss_decision."
        )


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.write("")
st.markdown(
    '<div style="border-top:1px solid rgba(174,192,222,.13);'
    'padding-top:1rem;margin-top:2rem;">'
    '<div class="footnote">BUILT WITH PYTHON · STREAMLIT · PANDAS · SCIKIT-LEARN<br>'
    'IPL Winner Prediction is a machine-learning project and is not affiliated with the IPL.</div>'
    '</div>',
    unsafe_allow_html=True,
)
