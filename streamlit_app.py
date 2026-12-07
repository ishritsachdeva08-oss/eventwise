from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeRegressor

BASE = Path(__file__).resolve().parent
DATA_FILE = BASE / "data" / "eventwise_clean.csv"
EXPORT_FILE = BASE / "outputs" / "model_export.json"
SEED = 42
RESOURCE_COLUMNS = {
    "Chairs": ("chairs_required", "chairs", False),
    "Water containers": ("water_containers_required", "20 L containers", True),
    "Water bottles": ("water_bottles_required", "500 ml bottles", True),
    "Tables": ("tables_required", "tables", True),
}
GROUPS = {
    "Chairs": ["Chairs"],
    "Water requirement": ["Water containers", "Water bottles"],
    "Tables": ["Tables"],
}

st.set_page_config(page_title="EventWise | School Event Planner", page_icon="🎓", layout="wide")

st.markdown("""
<style>
/* Explicit light palette: prevents a dark browser/Streamlit preference from
   making labels white on the app's light background. */
:root { color-scheme: light; --ew-green:#16865b; --ew-ink:#18352a; --ew-muted:#526b60; }
html, body, [data-testid="stAppViewContainer"], .stApp,
[data-testid="stMain"], [data-testid="stMainBlockContainer"] {
    background:#f5f8f6 !important;
    color:var(--ew-ink) !important;
}
[data-testid="stHeader"] { background:rgba(245,248,246,.96) !important; }
[data-testid="stToolbar"], [data-testid="stStatusWidget"] { color:#18352a !important; }
h1, h2, h3, h4, h5, h6,
p, span, label, li, small, strong, em,
[data-testid="stMarkdownContainer"],
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
[data-testid="stCaptionContainer"],
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"],
.stMarkdown, .stText, .stCaption {
    color:var(--ew-ink) !important;
}
[data-testid="stCaptionContainer"], .stCaption,
.small-note { color:var(--ew-muted) !important; }
.hero {
    background:linear-gradient(120deg,#0e6045,#16865b) !important;
    color:#ffffff !important; padding:1.5rem 1.8rem; border-radius:18px;
    margin-bottom:1rem;
}
.hero h1, .hero p, .hero span { color:#ffffff !important; }
.hero h1 { margin:0; font-size:2.15rem; }
.hero p { margin:.35rem 0 0 0; }
.metric-card {
    background:#ffffff !important; border:1px solid #dce9e1;
    border-radius:14px; padding:1rem 1.1rem; min-height:108px;
}
.metric-card * { color:#18352a !important; }
/* Make all form controls readable and consistent with the light theme. */
input, textarea,
[data-baseweb="select"] > div,
[data-baseweb="input"] > div,
[data-testid="stNumberInput"] button,
[data-testid="stSelectbox"] [role="combobox"] {
    background:#ffffff !important; color:#18352a !important;
    border-color:#b8cec1 !important;
}
input, textarea { -webkit-text-fill-color:#18352a !important; }
[data-baseweb="select"] *, [role="option"], [role="listbox"] * {
    color:#18352a !important;
}
[data-testid="stSlider"] *, [data-testid="stRadio"] *,
[data-testid="stCheckbox"] *, [data-testid="stToggle"] * {
    color:#18352a !important;
}
div.stButton > button[kind="primary"] {
    background:#16865b !important; border-color:#16865b !important;
    color:#ffffff !important;
}
div.stButton > button[kind="primary"] * { color:#ffffff !important; }
[data-testid="stAlert"] { color:#18352a !important; }
[data-testid="stAlert"] p { color:inherit !important; }
</style>
<div class="hero">
  <h1>🎓 EventWise</h1>
  <p>AI-assisted resource planning for school events · CBSE Class XII AI Capstone</p>
</div>
""", unsafe_allow_html=True)

@st.cache_data
def load_inputs():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Required dataset not found: {DATA_FILE.relative_to(BASE)}")
    if not EXPORT_FILE.exists():
        raise FileNotFoundError(f"Required model metadata not found: {EXPORT_FILE.relative_to(BASE)}")
    df = pd.read_csv(DATA_FILE)
    meta = json.loads(EXPORT_FILE.read_text(encoding="utf-8"))
    return df, meta

def make_feature_frame(frame: pd.DataFrame, feature_names: list[str], event_types: list[str]) -> pd.DataFrame:
    """Build exactly the feature columns declared by the current model export."""
    result = pd.DataFrame(index=frame.index)
    attendance = frame["expected_attendance"].astype(float)
    duration = frame["duration_hours"].astype(float)
    recurring = frame["recurring_annually"].astype(int)
    for name in feature_names:
        if name == "expected_attendance":
            result[name] = attendance
        elif name == "duration_hours":
            result[name] = duration
        elif name == "recurring_annually":
            result[name] = recurring
        elif name == "is_long_event":
            result[name] = (duration >= 4).astype(int)
        elif name.startswith("event_type_"):
            typ = name[len("event_type_"):]
            result[name] = (frame["event_type"].astype(str) == typ).astype(int)
        elif name.startswith("att_x_"):
            typ = name[len("att_x_"):]
            result[name] = attendance * (frame["event_type"].astype(str) == typ).astype(int)
        elif name.startswith("attdur_x_"):
            typ = name[len("attdur_x_"):]
            result[name] = attendance * duration * (frame["event_type"].astype(str) == typ).astype(int)
        else:
            raise ValueError(f"Unsupported feature in model export: {name}")
    return result[feature_names]

@st.cache_resource
def train_models():
    df, meta = load_inputs()
    required = {"event_type", "expected_attendance", "duration_hours", "recurring_annually"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError("Clean dataset is missing required columns: " + ", ".join(sorted(missing)))
    features = list(meta["features"])
    event_types = list(meta["event_types"])
    X = make_feature_frame(df, features, event_types)
    X_train, X_test, _, _ = train_test_split(
        X, df["chairs_required"], test_size=0.2, shuffle=True, random_state=SEED
    )
    train_index, test_index = X_train.index, X_test.index
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    candidates = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=6, min_samples_leaf=2, random_state=SEED),
        "Random Forest": RandomForestRegressor(
            n_estimators=250, max_features=1.0, min_samples_leaf=2,
            random_state=SEED, n_jobs=-1
        ),
    }
    trained = {}
    summary = {}
    for resource, (column, unit, placeholder) in RESOURCE_COLUMNS.items():
        if column not in df.columns:
            continue
        y = pd.to_numeric(df[column], errors="coerce")
        valid = y.notna() & (y >= 0)
        x_valid = X.loc[valid]
        y_valid = y.loc[valid]
        tr_idx = train_index.intersection(x_valid.index)
        te_idx = test_index.intersection(x_valid.index)
        if len(tr_idx) < 25 or len(te_idx) < 5:
            raise ValueError(f"Not enough valid records to train and test {resource}.")
        xtr, xte = x_valid.loc[tr_idx], x_valid.loc[te_idx]
        ytr, yte = y_valid.loc[tr_idx], y_valid.loc[te_idx]
        cv_scores = {}
        for name, estimator in candidates.items():
            scores = -cross_val_score(
                estimator, xtr, ytr, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=None
            )
            cv_scores[name] = float(np.mean(scores))
        selected_name = min(cv_scores, key=cv_scores.get)
        selected = candidates[selected_name]
        selected.fit(xtr, ytr)
        pred = selected.predict(xte)
        mse = mean_squared_error(yte, pred)
        metrics = {
            "MAE": float(mean_absolute_error(yte, pred)),
            "RMSE": float(math.sqrt(mse)),
            "R2": float(r2_score(yte, pred)) if len(yte) > 1 else float("nan"),
            "CV RMSE": cv_scores[selected_name],
            "test_records": int(len(yte)),
        }
        trained[resource] = {
            "model": selected, "model_name": selected_name, "metrics": metrics,
            "unit": unit, "placeholder": placeholder,
            "train_range": {
                "attendance": [float(df.loc[tr_idx, "expected_attendance"].min()),
                               float(df.loc[tr_idx, "expected_attendance"].max())],
                "duration": [float(df.loc[tr_idx, "duration_hours"].min()),
                             float(df.loc[tr_idx, "duration_hours"].max())],
            },
        }
        summary[resource] = {
            "model": selected_name, "CV RMSE": metrics["CV RMSE"],
            "Test RMSE": metrics["RMSE"], "Test MAE": metrics["MAE"],
            "Test R²": metrics["R2"],
        }
    return trained, summary, meta

try:
    df, metadata = load_inputs()
    models, model_summary, metadata = train_models()
except Exception as exc:
    st.error(f"EventWise could not initialise: {exc}")
    st.info("Check that data/eventwise_clean.csv and outputs/model_export.json are present in the GitHub repository.")
    st.stop()

available_types = [t for t in metadata["event_types"]]
st.caption("Plan an event using details known before it takes place. Predictions are estimates for organiser review.")
left, right = st.columns([1.05, 1.35], gap="large")

with left:
    st.subheader("Event details")
    event_type = st.selectbox("Event type", available_types)
    attendance = st.number_input("Expected attendance", min_value=1, max_value=100000, value=300, step=10)
    duration = st.number_input("Duration (hours)", min_value=0.5, max_value=12.0, value=3.0, step=0.5)
    recurring = st.selectbox("Is this event held annually?", ["Yes", "No"])
    buffer_pct = st.slider("Safety buffer (%)", min_value=0, max_value=50, value=5, step=1)
    resource_group = st.selectbox("What do you want to estimate?", list(GROUPS.keys()))
    st.markdown("<p class='small-note'>Water requirement estimates include both 20 L containers and 500 ml bottles.</p>", unsafe_allow_html=True)
    calculate = st.button("✨  Estimate resources", type="primary", use_container_width=True)

with right:
    st.subheader("Resource estimate")
    if calculate:
        input_frame = pd.DataFrame([{
            "event_type": event_type,
            "expected_attendance": float(attendance),
            "duration_hours": float(duration),
            "recurring_annually": 1 if recurring == "Yes" else 0,
        }])
        X_user = make_feature_frame(input_frame, list(metadata["features"]), available_types)
        resource_names = GROUPS[resource_group]
        cols = st.columns(len(resource_names))
        for i, resource in enumerate(resource_names):
            if resource not in models:
                st.warning(f"{resource} is not available in the current dataset.")
                continue
            info = models[resource]
            raw_value = max(0.0, float(info["model"].predict(X_user)[0]))
            final_value = int(math.ceil(raw_value * (1 + buffer_pct / 100)))
            with cols[i]:
                st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
                st.metric(resource, f"{final_value:,} {info['unit']}")
                st.caption(f"Before buffer: {raw_value:,.1f}")
                st.caption(f"Safety buffer: {buffer_pct}%")
                st.markdown("</div>", unsafe_allow_html=True)
            st.write(f"**Model:** {info['model_name']} · **Test RMSE:** {info['metrics']['RMSE']:.2f} {info['unit']}")
            lo, hi = info["train_range"]["attendance"]
            dlo, dhi = info["train_range"]["duration"]
            warnings = []
            if not lo <= attendance <= hi:
                warnings.append(f"Attendance is outside this model's training range ({lo:.0f}–{hi:.0f}).")
            if not dlo <= duration <= dhi:
                warnings.append(f"Duration is outside this model's training range ({dlo:.1f}–{dhi:.1f} hours).")
            for warning in warnings:
                st.warning(warning)
            if info["placeholder"]:
                st.warning(f"{resource} is a synthetic demonstration estimate. It must be replaced and validated with real school data before operational use.")
        st.success("Estimate calculated. A school organiser should review the result before arranging resources.")
    else:
        st.info("Enter the event details, choose a resource category, then click **Estimate resources**.")

st.divider()
st.subheader("Model performance")
st.dataframe(pd.DataFrame(model_summary).T.style.format({
    "CV RMSE": "{:.2f}", "Test RMSE": "{:.2f}", "Test MAE": "{:.2f}", "Test R²": "{:.3f}"
}), use_container_width=True)
st.caption(
    "Model selection uses the lowest 5-fold cross-validation RMSE on the training split. "
    "The held-out test split is used only for reporting performance."
)

with st.expander("About this project and its limitations"):
    st.markdown("""
    **EventWise** is a CBSE Class XII Artificial Intelligence capstone project following the
    10 stages of the Data Science Methodology.

    - The current dataset is synthetic. Reported scores are not evidence of real-school accuracy.
    - Water containers, water bottles and tables are demonstration targets generated from synthetic patterns.
    - `actual_attendance` is not used as a prediction feature because it is only known after an event.
    - Predictions are estimates, not instructions or automatic purchasing decisions. A human organiser must review them.
    - Model quality must be re-evaluated using authorised, representative school event records before real deployment.
    """)
st.caption("EventWise · Synthetic-data demonstration · Human review required")
