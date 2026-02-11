import streamlit as st
import pandas as pd
import numpy as np
from itertools import combinations

# -----------------------------
# Helpers: parsing + scoring
# -----------------------------
def clean_str(x: str) -> str:
    return str(x).strip()

def parse_interests(cell) -> set[str]:
    """
    Google Forms checkbox answers come in as:
      "Data Science / Analytics, Cybersecurity, Algorithms / Competitive Programming"
    """
    if pd.isna(cell):
        return set()
    parts = [p.strip() for p in str(cell).split(",") if p.strip()]
    return set(parts)

def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)

def work_style_compat(a: str, b: str) -> float:
    """
    Simple compatibility (0..1). "Flexible" pairs well with anyone.
    """
    a, b = clean_str(a), clean_str(b)
    if a == "I’m flexible" or b == "I’m flexible":
        return 0.8
    if a == b:
        return 1.0
    # mild compatibility for different styles
    return 0.5

def goal_match(a: str, b: str) -> float:
    return 1.0 if clean_str(a) == clean_str(b) else 0.0

def comfort_distance(a: str, b: str) -> float:
    """
    Map comfort levels to 0..3 and return normalized distance (0..1).
    """
    mapping = {
        "New to this": 0,
        "Some familiarity": 1,
        "Comfortable": 2,
        "Very comfortable": 3,
    }
    ai = mapping.get(clean_str(a), 1)
    bi = mapping.get(clean_str(b), 1)
    return abs(ai - bi) / 3.0

def compute_similarity_matrix(df: pd.DataFrame) -> np.ndarray:
    """
    Weighted similarity:
      - Interests (Jaccard): strong signal
      - Goal match: medium
      - Work style: medium
      - Comfort: small penalty (prefer not to be wildly mismatched)
      - Fun tie-breaker: tiny boost if same
    """
    interests = df["_interests_set"].tolist()

    n = len(df)
    S = np.zeros((n, n), dtype=float)

    for i in range(n):
        for j in range(i + 1, n):
            inter = jaccard(interests[i], interests[j])
            goal = goal_match(df.loc[i, "Today, I’m here mostly to…"], df.loc[j, "Today, I’m here mostly to…"])
            work = work_style_compat(df.loc[i, "How do you like to work?"], df.loc[j, "How do you like to work?"])
            comfort_penalty = comfort_distance(
                df.loc[i, "Self-rating: comfort with the topic today (Pick 1)"],
                df.loc[j, "Self-rating: comfort with the topic today (Pick 1)"],
            )
            fun = 1.0 if clean_str(df.loc[i, "Pick your favorite activity out of this list"]) == clean_str(df.loc[j, "Pick your favorite activity out of this list"]) else 0.0

            score = (
                0.55 * inter +
                0.18 * goal +
                0.18 * work +
                0.05 * fun +
                0.04 * (1.0 - comfort_penalty)
            )
            S[i, j] = score
            S[j, i] = score

    np.fill_diagonal(S, 0.0)
    return S

def render_group_card(group_number: int, names: list[str]):
    st.markdown(
        f"""
        <div style="
            border: 2px solid #ddd;
            border-radius: 16px;
            padding: 18px 20px;
            margin: 10px 0;
        ">
            <div style="font-size: 28px; font-weight: 800; margin-bottom: 10px;">
                Group {group_number}
            </div>
            <div style="font-size: 22px; line-height: 1.45;">
                {"<br>".join(names)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# -----------------------------
# Group sizing: 3–4
# -----------------------------
def decide_group_sizes(n: int) -> list[int]:
    """
    Prefer groups of 4, but allow 3s to handle remainders cleanly.

    n = 4k + r
      r=0 => k groups of 4
      r=1 => (k-1) groups of 4 + 2 groups of 3
      r=2 => (k-1) groups of 4 + 2 groups of 3
      r=3 => k groups of 4 + 1 group of 3
    """
    if n < 3:
        return [n]

    k, r = divmod(n, 4)
    sizes = []

    if r == 0:
        sizes = [4] * k
    elif r == 1:
        # convert one 4 into two 3s
        if k >= 1:
            sizes = [4] * (k - 1) + [3, 3]
        else:
            sizes = [3]  # n=1..3 edge
    elif r == 2:
        if k >= 1:
            sizes = [4] * (k - 1) + [3, 3]
        else:
            sizes = [3]  # edge
    elif r == 3:
        sizes = [4] * k + [3]

    return sizes

# -----------------------------
# Greedy grouping
# -----------------------------
def group_people(df: pd.DataFrame, S: np.ndarray, sizes: list[int]) -> list[list[int]]:
    """
    Greedy heuristic:
    - pick a "hard-to-place" seed (lowest avg similarity to others)
    - add members that maximize incremental within-group score
    """
    n = len(df)
    unassigned = set(range(n))
    groups: list[list[int]] = []

    avg_sim = S.mean(axis=1) if n > 1 else np.array([0.0])

    for target_size in sizes:
        if not unassigned:
            break

        # seed: lowest average similarity among remaining
        seed = min(unassigned, key=lambda i: avg_sim[i])
        group = [seed]
        unassigned.remove(seed)

        while len(group) < target_size and unassigned:
            # pick candidate that maximizes sum of similarities to current group
            best_candidate = None
            best_gain = -1e9

            for cand in unassigned:
                gain = sum(S[cand, member] for member in group)
                if gain > best_gain:
                    best_gain = gain
                    best_candidate = cand

            group.append(best_candidate)
            unassigned.remove(best_candidate)

        groups.append(group)

    # If anything left (rare edges), tack them onto best-fitting group
    for leftover in list(unassigned):
        best_g = None
        best_gain = -1e9
        for gi, g in enumerate(groups):
            gain = sum(S[leftover, member] for member in g)
            if gain > best_gain and len(g) < 4:  # don't exceed 4
                best_gain = gain
                best_g = gi
        if best_g is None:
            best_g = 0
        groups[best_g].append(leftover)
        unassigned.remove(leftover)

    return groups

def group_score(group: list[int], S: np.ndarray) -> float:
    if len(group) < 2:
        return 0.0
    return sum(S[i, j] for i, j in combinations(group, 2))

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Workshop Group Recommender", layout="wide")
st.title("Workshop Group Recommender (Groups of 3–4)")

tab_setup, tab_groups = st.tabs(["Setup", "Groups (Projector View)"])

with tab_setup:
    st.write("Upload your Google Forms CSV export and generate groups. Then switch to the Groups tab to display names only.")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    use_local = st.checkbox("Use local CSV path instead (for testing)")
    local_path = st.text_input("Local CSV path", value="") if use_local else ""

    if uploaded is None and not (use_local and local_path):
        st.info("Upload a CSV to continue.")
        st.stop()

    try:
        if uploaded is not None:
            df = pd.read_csv(uploaded)
        else:
            df = pd.read_csv(local_path)
    except Exception as e:
        st.error(f"Could not read CSV: {e}")
        st.stop()

    required_cols = [
        "Email Address",
        "What's your full name?",
        "What's your classification?",
        "Whats your major? (4 letter code: CSCE, DAEN, STAT, etc.)",
        "Today, I’m here mostly to…",
        "Pick up to 3 interests (Pick up to 3)",
        "How do you like to work?",
        "Self-rating: comfort with the topic today (Pick 1)",
        "For today’s activity, I’d prefer my group to be… ",
        "Pick your favorite activity out of this list",
    ]

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        st.error("Your CSV is missing these columns (maybe the form question text changed):")
        st.write(missing)
        st.stop()

    # Clean + feature prep
    df = df.copy()
    df["_name"] = df["What's your full name?"].apply(clean_str)
    df["_email"] = df["Email Address"].apply(clean_str)
    df["_major"] = df["Whats your major? (4 letter code: CSCE, DAEN, STAT, etc.)"].apply(clean_str)
    df["_interests_set"] = df["Pick up to 3 interests (Pick up to 3)"].apply(parse_interests)

    n = len(df)

    st.subheader("Preview (Setup Only)")
    st.dataframe(df[["Timestamp", "_name"]].head(30), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        seed = st.number_input("Tie-break seed", min_value=0, value=0, step=1)
    with col2:
        generate = st.button("Generate Groups", type="primary")

    # If they don't click, still allow generation once CSV is loaded
    if "groups_data" not in st.session_state:
        st.session_state["groups_data"] = None

    if generate or st.session_state["groups_data"] is None:
        np.random.seed(int(seed))

        sizes = decide_group_sizes(n)
        S = compute_similarity_matrix(df)
        groups = group_people(df, S, sizes)

        # Store a simple projector-friendly structure in session state
        groups_display = []
        for gi, g in enumerate(groups, start=1):
            names = df.loc[g, "_name"].tolist()
            names = sorted(names, key=lambda x: x.lower())  # easier to scan
            groups_display.append((gi, names))

        st.session_state["groups_data"] = groups_display
        st.session_state["attendee_count"] = n
        st.session_state["group_sizes"] = sizes

        st.success(f"Generated groups for {n} attendees. Switch to the 'Groups (Projector View)' tab.")

with tab_groups:
    st.markdown(
        """
        <style>
        /* Make the tab content more projector-friendly */
        .block-container { padding-top: 1.5rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.header("Groups")

    if st.session_state.get("groups_data") is None:
        st.info("Go to the Setup tab, upload the CSV, and click 'Generate Groups'.")
        st.stop()

    n = st.session_state.get("attendee_count", 0)
    sizes = st.session_state.get("group_sizes", [])
    st.markdown(f"<div style='font-size:18px; margin-bottom: 10px;'>Attendees: <b>{n}</b> &nbsp;|&nbsp; Group sizes: <b>{sizes}</b></div>", unsafe_allow_html=True)

    # Display in 2 columns so it fits nicely on a projector
    cols = st.columns(2, gap="large")

    for idx, (gi, names) in enumerate(st.session_state["groups_data"]):
        with cols[idx % 2]:
            render_group_card(gi, names)
