# %% [markdown]
# # EventWise - School-Event Chair Demand Predictor
# **CBSE Class XII Artificial Intelligence (843) - Capstone Project**
#
# Follows the 10 stages of the Data Science Methodology (John Rollins, IBM) from the Capstone chapter:
# 1 Business understanding -> 2 Analytic approach -> 3 Data requirements -> 4 Data collection ->
# 5 Data understanding -> 6 Data preparation -> 7 Modelling -> 8 Evaluation -> 9 Deployment -> 10 Feedback.
#
# **DISCLOSURE:** the dataset is SYNTHETIC (made by `src/generate_data.py`). No real school event is
# included, so scores below show how the workflow works - NOT real-school accuracy.
# Works as a Jupyter notebook and as a Spyder script (each `# %%` is a Spyder cell).

# %%
import json, math, warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, plot_tree, export_text
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score, confusion_matrix,
                             accuracy_score, precision_score, recall_score, f1_score,
                             classification_report)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
try:
    BASE = Path(__file__).resolve().parent          # running as a script
except NameError:
    BASE = Path.cwd()                                # Jupyter / Spyder cell mode
DATA, OUT, FIG = BASE / "data", BASE / "outputs", BASE / "outputs" / "figures"
for p in (DATA, OUT, FIG):
    p.mkdir(parents=True, exist_ok=True)
SEED = 42
def savefig(name):
    plt.tight_layout(); plt.savefig(FIG / name, dpi=130); plt.show()

# %% [markdown]
# ## Stage 1 - Business understanding (Problem scoping, 5W1H canvas)
# *What is the problem we are trying to solve?*

# %%
canvas = pd.DataFrame({
    "Question": ["Who", "What", "Where", "When", "Why", "How"],
    "EventWise answer": [
        "School event organisers (teachers, admin staff) who arrange seating",
        "Estimate how many chairs to arrange for a school event",
        "Hall / ground / classrooms of a school",
        "Before the event, when only planned details are known",
        "Too few chairs -> people stand; too many -> wasted set-up effort",
        "Learn the pattern from past (synthetic) events with regression; a human reviews the answer"]})
print(canvas.to_string(index=False))
print("\nProblem statement: Predict chairs_required for a school event from information known BEFORE the event.")

# %% [markdown]
# ## Stage 2 - Analytic approach (*How can we use the data to answer the question?*)
# | Question from the chapter | Our use |
# |---|---|
# | How much / how many? -> **Regression** | Main task: number of chairs |
# | Which category? -> **Classification** | Extra task: seating scale Small / Medium / Large |
#
# Type of analytics: **Predictive** ("what will happen next?"). Algorithms: Linear Regression,
# Decision Tree, Random Forest. Two *baselines* are used so we can check ML is actually better.

# %% [markdown]
# ## Stage 3 - Data requirements (*What data do we need?*)

# %%
schema = pd.DataFrame([
    ["event_id", "Unique ID", "text", "EV001..", "identifier", "yes", "-"],
    ["event_date", "Date of event", "date", "YYYY-MM-DD", "date", "yes", "used only for the time-based check"],
    ["event_type", "Kind of event", "category", "6 types", "FEATURE", "yes", "types seat people differently"],
    ["expected_attendance", "Planned headcount", "number", "people, > 0", "FEATURE", "yes", "main driver of chairs"],
    ["duration_hours", "Planned length", "number", "hours, 0-12", "FEATURE", "yes", "longer events -> more people sit"],
    ["recurring_annually", "Held every year?", "binary", "0 = no, 1 = yes", "FEATURE", "yes", "organisers have experience"],
    ["actual_attendance", "Real headcount AFTER event", "number", "people", "EXCLUDED", "NO", "post-event => data leakage"],
    ["chairs_required", "Chairs actually needed", "number", "chairs, > 0", "TARGET", "no (it is the answer)", "what we predict"],
], columns=["column", "meaning", "type", "unit / values", "role", "known before event?", "why"])
print(schema.to_string(index=False))

# %% [markdown]
# ## Stage 4 - Data collection
# *Secondary / generated source:* a synthetic CSV (`data/eventwise_raw.csv`). It contains 7 deliberately
# injected defects (missing, negative, text, typo, impossible, duplicate) so the cleaning stage is real.

# %%
RAW_FILE = "eventwise_raw.csv"      # <- put your REAL file name here (inside the data folder) when you have it
# keep_default_na=False so text like "N/A" is NOT silently converted - we want to find it ourselves
raw = pd.read_csv(DATA / RAW_FILE, keep_default_na=False, na_values=[""])
print("Rows, columns:", raw.shape)
raw.head()

# %% [markdown]
# ## Stage 5 - Data understanding (*Is the data representative of the problem?*)

# %%
print(raw.dtypes, "\n")
print("Missing values per column:\n", raw.isnull().sum(), "\n")
print("Duplicate rows:", raw.duplicated().sum())
print("Event types found:", sorted(raw["event_type"].dropna().unique()))
bad_text = raw[pd.to_numeric(raw["duration_hours"], errors="coerce").isna()]
print("\nNon-numeric duration rows:\n", bad_text[["event_id", "duration_hours"]])

# %% [markdown]
# ## Stage 6 - Data preparation (cleaning + feature engineering)
# Rules (documented, nothing silently "fixed"): drop duplicates -> convert text to numbers -> correct the
# one known typo using an explicit table -> drop rows with missing / impossible values. Every step is logged.

# %%
log, df = [], raw.copy()
n0 = len(df)
df = df.drop_duplicates(); log.append(("Removed exact duplicate rows", n0 - len(df)))

for c in ["expected_attendance", "duration_hours", "recurring_annually", "actual_attendance", "chairs_required", "water_containers_required", "water_bottles_required", "tables_required"]:
    if c not in df.columns: continue          # real data may not have every resource
    df[c] = pd.to_numeric(df[c], errors="coerce")           # "N/A" -> NaN (made visible, then dropped)

TYPO_FIX = {"Anual Day": "Annual Day"}
fixed = df["event_type"].isin(TYPO_FIX).sum()
df["event_type"] = df["event_type"].replace(TYPO_FIX); log.append(("Corrected spelling (explicit table)", int(fixed)))

n = len(df); df = df.dropna(); log.append(("Dropped rows with missing / non-numeric values", n - len(df)))
n = len(df)
ok = (df.expected_attendance > 0) & df.duration_hours.between(0.5, 12) & df.recurring_annually.isin([0, 1]) & (df.chairs_required > 0)
df = df[ok]; log.append(("Dropped negative / impossible values", n - len(df)))

df["event_date"] = pd.to_datetime(df["event_date"])
df = df.sort_values("event_date").reset_index(drop=True)
print(pd.DataFrame(log, columns=["Cleaning step", "Rows affected"]).to_string(index=False))
print(f"\nRows read: {len(raw)} | usable after cleaning: {len(df)} | removed: {len(raw) - len(df)}")
df.to_csv(DATA / "eventwise_clean.csv", index=False)

# %%
# Feature engineering = selecting / creating features from raw data (chapter 2.1.6)
EVENT_TYPES = sorted(df.event_type.unique())

def make_features(frame):
    """Turn raw event details (known BEFORE the event) into model inputs.
    * is_long_event      : new feature (duration >= 4 hours)
    * event_type_*       : one-hot encoding of the category
    * att_x_<type>       : attendance for that event type only   -> each type gets its OWN chairs-per-person rate
    * attdur_x_<type>    : attendance x duration for that type    -> the rate can grow with duration
    The last two groups are 'interaction features': seating needs are MULTIPLICATIVE
    (more people x a type-specific factor), which a plain straight-line model cannot see."""
    out = pd.DataFrame({"expected_attendance": frame["expected_attendance"].astype(float),
                        "duration_hours": frame["duration_hours"].astype(float),
                        "recurring_annually": frame["recurring_annually"].astype(int)})
    out["is_long_event"] = (out["duration_hours"] >= 4).astype(int)
    for t in EVENT_TYPES: out[f"event_type_{t}"] = (frame["event_type"] == t).astype(int)
    for t in EVENT_TYPES: out[f"att_x_{t}"] = out["expected_attendance"] * out[f"event_type_{t}"]
    for t in EVENT_TYPES: out[f"attdur_x_{t}"] = out["expected_attendance"] * out["duration_hours"] * out[f"event_type_{t}"]
    return out

df["is_long_event"] = (df["duration_hours"] >= 4).astype(int)            # new feature
X = make_features(df)
X_plain = X[[c for c in X.columns if not c.startswith(("att_x_", "attdur_x_"))]]   # same data WITHOUT interaction terms (for comparison)
y = df["chairs_required"]
FEATURES = list(X.columns)
assert "actual_attendance" not in FEATURES and "chairs_required" not in FEATURES   # leakage guard
print("Features used:", FEATURES)

# %% [markdown]
# ### Exploration charts (descriptive modelling: summary statistics + visualisations)

# %%
print(df[["expected_attendance", "duration_hours", "chairs_required"]].describe().round(1))
fig, ax = plt.subplots(2, 3, figsize=(15, 8))
sns.histplot(df.chairs_required, bins=20, kde=True, ax=ax[0, 0]).set_title("Histogram: chairs required")
sns.boxplot(data=df, x="event_type", y="chairs_required", ax=ax[0, 1]).set_title("Box plot by event type")
ax[0, 1].tick_params(axis="x", rotation=40)
sns.scatterplot(data=df, x="expected_attendance", y="chairs_required", hue="event_type", ax=ax[0, 2]).set_title("Scatter: attendance vs chairs")
df.event_type.value_counts().plot.pie(autopct="%1.0f%%", ax=ax[1, 0], ylabel="", title="Pie: share of event types")
df.groupby("event_type").chairs_required.mean().sort_values().plot.barh(ax=ax[1, 1], title="Bar: mean chairs by type")
sns.heatmap(df[["expected_attendance", "duration_hours", "recurring_annually", "chairs_required"]].corr(),
            annot=True, fmt=".2f", cmap="Blues", ax=ax[1, 2]).set_title("Correlation (not causation)")
savefig("01_exploration.png")

# %% [markdown]
# ## Stage 7 - Modelling (*predictive modelling*)
# Train-test split (chapter 2.2.1): 80 % train / 20 % test, `random_state` fixed so results repeat.
# Models learn from the **training set only**.

# %%
X_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=SEED)
print(f"Training records: {len(X_train)} | Test records: {len(x_test)}")

# Hyper-parameter tuning: the tree and the forest try a small grid of settings with 5-fold CV on the TRAINING set only
# (the test set is never used for tuning, so it stays an honest exam).
def tune(estimator, grid):
    gs = GridSearchCV(estimator, grid, cv=KFold(5, shuffle=True, random_state=SEED), scoring="neg_root_mean_squared_error").fit(X_train, y_train)
    return gs.best_estimator_, gs.best_params_
dt_model, dt_params = tune(DecisionTreeRegressor(random_state=SEED), {"max_depth": [3, 4, 5, 6, 7, 8], "min_samples_leaf": [1, 3, 5]})
rf_model, rf_params = tune(RandomForestRegressor(n_estimators=100, random_state=SEED), {"max_depth": [4, 6, 8, None], "min_samples_leaf": [1, 2, 4], "max_features": [1.0, 0.5]})
print("Tuned Decision Tree:", dt_params, "| Tuned Random Forest:", rf_params)
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree (tuned)": dt_model,
    "Random Forest (tuned)": rf_model,
}
for m in models.values():
    m.fit(X_train, y_train)

lr = models["Linear Regression"]
coef = pd.Series(lr.coef_, index=FEATURES).round(3)
print("\nLinear Regression learned: intercept =", round(lr.intercept_, 2)); print(coef.to_string())

# Why interaction features? Compare the SAME Linear Regression with and without them (test set, same split).
Xp_train, Xp_test = X_plain.loc[X_train.index], X_plain.loc[x_test.index]
lr_plain = LinearRegression().fit(Xp_train, y_train)
_pp = lr_plain.predict(Xp_test)
ablation = {"MAE": float(mean_absolute_error(y_test, _pp)), "RMSE": float(math.sqrt(mean_squared_error(y_test, _pp))), "R2": float(r2_score(y_test, _pp))}
print(f"\nLinear Regression WITHOUT interaction features: MAE {ablation['MAE']:.1f}, RMSE {ablation['RMSE']:.1f}")
print("\nDecision Tree rules (first levels):\n", export_text(models["Decision Tree (tuned)"], feature_names=FEATURES, max_depth=2))

# %% [markdown]
# ## Stage 8 - Evaluation (*Does the model answer the question?*)
# Regression metrics (chapter 2.3.2): **MAE, MSE, RMSE, R-squared**. Units of MAE/RMSE = chairs.
# Baseline A = always predict the training mean. Baseline B = one chair per expected attendee (a simple rule, *not* ML).

# %%
def reg_scores(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred), "MSE": mse, "RMSE": math.sqrt(mse), "R2": r2_score(y_true, y_pred)}

preds = {"Baseline A: training mean": np.full(len(y_test), y_train.mean()),
         "Baseline B: 1 chair per attendee (rule)": x_test["expected_attendance"].values}
preds.update({k: m.predict(x_test) for k, m in models.items()})
results = pd.DataFrame({k: reg_scores(y_test, p) for k, p in preds.items()}).T.round(3)
print(f"Evaluated on {len(y_test)} unseen test events\n"); print(results)
best_name = results.loc[list(models), "RMSE"].idxmin()      # lowest test RMSE (for information)
print("Lowest test RMSE:", best_name)

# Over-fitting check: training vs testing score (as in chapter 2.4.3 model.score)
for k, m in models.items():
    print(f"{k:28s} R2 train = {m.score(X_train, y_train):.3f} | R2 test = {m.score(x_test, y_test):.3f}")

# %%
# K-Fold Cross Validation (chapter 2.2.2) - every record is used for testing once
kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
cv = {k: -cross_val_score(m, X, y, cv=kf, scoring="neg_root_mean_squared_error") for k, m in models.items()}
cv_table = pd.DataFrame({k: {"fold RMSEs": np.round(v, 1).tolist(), "mean RMSE": round(v.mean(), 2), "std": round(v.std(), 2)} for k, v in cv.items()}).T
print(cv_table.to_string())

# Time-based check: train on 2021-2024, test on 2025 (future events) - harder and more honest
tr, te = df.event_date.dt.year <= 2024, df.event_date.dt.year == 2025
print(f"\nTime-based check: train {tr.sum()} events (<=2024), test {te.sum()} events (2025)")
time_rmse = {}
for k, m in models.items():
    m2 = type(m)(**m.get_params()).fit(X[tr], y[tr])
    time_rmse[k] = reg_scores(y[te], m2.predict(X[te]))["RMSE"]
    print(f"  {k:28s} RMSE = {time_rmse[k]:.2f} chairs")

# %%
# Manual MSE / RMSE table for 10 test events (chapter 2.4.1) - matches the Excel file made below
final_name = "Linear Regression"                            # model we deploy: transparent and easy to explain
best = models[final_name]
p_best = best.predict(x_test)
manual = pd.DataFrame({"Predicted": np.round(p_best[:10], 1), "Actual": y_test.values[:10]})
manual["Residual (actual - predicted)"] = (manual.Actual - manual.Predicted).round(1)
manual["Squared residual"] = (manual["Residual (actual - predicted)"] ** 2).round(1)
print(manual.to_string(index=False))
print(f"\nSum = {manual['Squared residual'].sum():.1f} | MSE = {manual['Squared residual'].mean():.2f} | RMSE = {math.sqrt(manual['Squared residual'].mean()):.2f}   (10 rows only)")
print("Lowest test RMSE:", best_name, "| Model used for deployment:", final_name)
if best_name != final_name:
    print("NOTE: another model has lower test error than the deployed one - re-think the choice before the viva.")

# %%
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
ax[0].scatter(y_test, p_best, alpha=.7); lim = [y_test.min(), y_test.max()]
ax[0].plot(lim, lim, "r--"); ax[0].set(xlabel="Actual chairs", ylabel="Predicted chairs", title=f"Actual vs predicted - {final_name}")
sns.histplot(y_test.values - p_best, kde=True, ax=ax[1]).set(title="Residuals (actual - predicted)", xlabel="chairs")
(pd.Series(models["Random Forest (tuned)"].feature_importances_, index=FEATURES).sort_values().tail(8)
   .plot.barh(ax=ax[2], title="Random Forest feature importance"))
savefig("02_evaluation.png")
plt.figure(figsize=(16, 6))
plot_tree(models["Decision Tree (tuned)"], feature_names=FEATURES, max_depth=2, filled=True, fontsize=8)
savefig("03_decision_tree.png")

# %% [markdown]
# ### Classification task - seating scale (Small / Medium / Large)
# Chapter 2.3.1 metrics: confusion matrix, accuracy, precision, recall, F1-score.

# %%
band = pd.cut(y, bins=[0, 100, 250, np.inf], labels=["Small", "Medium", "Large"])
print(band.value_counts().to_string())
Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(X, band, test_size=0.2, random_state=SEED, stratify=band)
clf = DecisionTreeClassifier(max_depth=4, random_state=SEED).fit(Xb_tr, yb_tr)
yb_pred = clf.predict(Xb_te)
labels = ["Small", "Medium", "Large"]
cm = confusion_matrix(yb_te, yb_pred, labels=labels)
plt.figure(figsize=(5, 4)); sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion matrix - seating scale"); savefig("04_confusion_matrix.png")
print("Accuracy:", round(accuracy_score(yb_te, yb_pred), 3)); print(classification_report(yb_te, yb_pred, labels=labels, zero_division=0))

# Binary view "Large vs not Large" -> TP, TN, FP, FN with the chapter's formulas (2.4.2)
t, p = (yb_te == "Large").astype(int), (yb_pred == "Large").astype(int)
TN, FP, FN, TP = confusion_matrix(t, p).ravel()
precision = TP / (TP + FP) if TP + FP else 0.0
recall = TP / (TP + FN) if TP + FN else 0.0
f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
accuracy = (TP + TN) / (TP + TN + FP + FN)
print(f"TP={TP} TN={TN} FP={FP} FN={FN}\nPrecision={precision:.3f} Recall={recall:.3f} F1={f1:.3f} Accuracy={accuracy:.3f}")
assert abs(precision - precision_score(t, p, zero_division=0)) < 1e-9 and abs(recall - recall_score(t, p, zero_division=0)) < 1e-9
assert abs(f1 - f1_score(t, p, zero_division=0)) < 1e-9          # hand formulas == sklearn
print("\nNOTE: a very high score here is expected - the synthetic data follows a clean hidden rule. Real data would score lower.")

# %% [markdown]
# ### Excel practical (chapter 2.4.1 / 2.4.2) - MS Excel workbook with live formulas

# %%
wb = Workbook(); ws = wb.active; ws.title = "MSE_RMSE"
hdr = ["Predicted", "Actual", "Residual (actual - predicted)", "Squared residual"]
ws.append(hdr)
for c in ws[1]: c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="1F4E79")
for i in range(10):
    r = i + 2
    ws.append([round(float(p_best[i]), 1), int(y_test.values[i]), f"=B{r}-A{r}", f"=C{r}^2"])
ws["C13"], ws["D13"] = "Total", "=SUM(D2:D11)"
ws["C14"], ws["D14"] = "MSE", "=D13/COUNT(D2:D11)"
ws["C15"], ws["D15"] = "RMSE", "=SQRT(D14)"
ws2 = wb.create_sheet("Confusion_Metrics")
for row in [["TP", int(TP)], ["TN", int(TN)], ["FP", int(FP)], ["FN", int(FN)], [],
            ["Precision", "=B2/(B2+B4)"], ["Recall", "=B2/(B2+B5)"],
            ["F1 score", "=2*B7*B8/(B7+B8)"], ["Accuracy", "=(B2+B3)/(B2+B3+B4+B5)"]]:
    ws2.append(row)
for w in (ws, ws2):
    for col in "ABCD": w.column_dimensions[col].width = 28
wb.save(OUT / "EventWise_Excel_Calculations.xlsx")
print("Saved", OUT / "EventWise_Excel_Calculations.xlsx")

# %% [markdown]
# ### Multi-resource extension (dropdown on the website)
# Same features, one model per resource. **Water containers, water bottles and tables are SYNTHETIC DEMO placeholders** with
# invented patterns - replace them with real school data before making any claim.

# %%
RESOURCES = {"Chairs": ("chairs_required", "chairs", False), "Water containers": ("water_containers_required", "water containers (20 L)", True),
             "Water bottles": ("water_bottles_required", "water bottles (500 ml)", True),
             "Tables": ("tables_required", "tables", True)}
def tree_to_dict(t):
    s = t.tree_
    return {"left": s.children_left.tolist(), "right": s.children_right.tolist(), "feature": s.feature.tolist(),
            "threshold": [round(float(v), 6) for v in s.threshold], "value": [round(float(v[0][0]), 4) for v in s.value]}
RESOURCES = {k: v for k, v in RESOURCES.items() if v[0] in df.columns}   # only resources present in the data
resources_export, extra_rows = {}, []
for rname, (col, unit, placeholder) in RESOURCES.items():
    yr = df[col]; ytr, yte = yr.loc[X_train.index], yr.loc[x_test.index]
    l = LinearRegression().fit(X_train, ytr); d = DecisionTreeRegressor(**dt_params, random_state=SEED).fit(X_train, ytr)
    f = RandomForestRegressor(n_estimators=100, **rf_params, random_state=SEED).fit(X_train, ytr)      # scores only (not exported)
    sc = {"Baseline (training mean)": reg_scores(yte, np.full(len(yte), ytr.mean())),
          "Linear Regression": reg_scores(yte, l.predict(x_test)), "Decision Tree": reg_scores(yte, d.predict(x_test)),
          "Random Forest": reg_scores(yte, f.predict(x_test))}
    for k, v in sc.items(): extra_rows.append([rname, k, round(v["MAE"], 2), round(v["RMSE"], 2), round(v["R2"], 3)])
    resources_export[rname] = {"unit": unit, "placeholder": placeholder, "per_square": 10 if col in ("chairs_required", "water_bottles_required") else 1,
        "rmse": sc["Linear Regression"]["RMSE"], "linear": {"intercept": float(l.intercept_), "coef": dict(zip(FEATURES, map(float, l.coef_)))},
        "tree": tree_to_dict(d), "metrics": {k: {m: round(float(v[m]), 3) for m in ("MAE", "RMSE", "R2")} for k, v in sc.items()}}
print(pd.DataFrame(extra_rows, columns=["Resource", "Model", "MAE", "RMSE", "R2"]).to_string(index=False))

# %% [markdown]
# ## Stage 9 - Deployment (*How does the solution reach the user?*)
# The trained model is saved, the prediction function validates every input, and the model is exported to
# JSON so a website (Google Sites embed / any static host) can run it in the browser without a server.

# %%
final_model = models[final_name]
TRAIN_RANGE = {"expected_attendance": [int(X.expected_attendance.min()), int(X.expected_attendance.max())],
               "duration_hours": [float(X.duration_hours.min()), float(X.duration_hours.max())]}
EVENT_TYPES = sorted(df.event_type.unique())
joblib.dump({"model": final_model, "features": FEATURES, "event_types": EVENT_TYPES}, OUT / "eventwise_model.joblib")

def predict_chairs(attendance, duration_hours, recurring, event_type, buffer_pct=0.0, model=final_model):
    """Validated prediction. Raises ValueError with a clear message for bad input."""
    try:
        attendance, duration_hours, buffer_pct = float(attendance), float(duration_hours), float(buffer_pct)
    except (TypeError, ValueError):
        raise ValueError("Attendance, duration and buffer must be numbers.")
    if not all(math.isfinite(v) for v in (attendance, duration_hours, buffer_pct)):
        raise ValueError("NaN / infinity is not allowed.")
    if attendance <= 0: raise ValueError("Expected attendance must be greater than 0.")
    if not 0.5 <= duration_hours <= 12: raise ValueError("Duration must be between 0.5 and 12 hours.")
    if recurring not in (0, 1, True, False): raise ValueError("Recurring must be 0 (no) or 1 (yes).")
    if event_type not in EVENT_TYPES: raise ValueError(f"Event type must be one of: {EVENT_TYPES}")
    if not 0 <= buffer_pct <= 50: raise ValueError("Safety buffer must be between 0 and 50 percent.")
    row = make_features(pd.DataFrame([{"expected_attendance": attendance, "duration_hours": duration_hours,
                                       "recurring_annually": int(recurring), "event_type": event_type}]))[FEATURES]
    raw_est = max(0.0, float(model.predict(row)[0]))                                # never negative
    final = math.ceil(raw_est * (1 + buffer_pct / 100))                             # round UP, buffer shown
    warn = []
    lo, hi = TRAIN_RANGE["expected_attendance"]
    if not lo <= attendance <= hi: warn.append(f"Attendance is outside the training range {lo}-{hi}: extrapolation, treat with caution.")
    d0, d1 = TRAIN_RANGE["duration_hours"]
    if not d0 <= duration_hours <= d1: warn.append(f"Duration is outside the training range {d0}-{d1} h.")
    rmse = results.loc[final_name, "RMSE"]
    return {"method": f"Machine-learning model: {final_name}", "raw_estimate": round(raw_est, 1), "buffer_percent": buffer_pct,
            "chairs_to_arrange": final, "typical_error_chairs": round(rmse, 1), "warnings": warn,
            "note": "Estimate from SYNTHETIC data. A human organiser must review it."}

print(json.dumps(predict_chairs(450, 3, 1, "Annual Day", buffer_pct=5), indent=2))
for bad in [(-5, 2, 1, "Assembly"), ("abc", 2, 1, "Assembly"), (200, 2, 1, "Disco")]:
    try: predict_chairs(*bad)
    except ValueError as e: print("Rejected", bad, "->", e)

# %%
# Export for the website (Stage 2 of the build): Linear Regression + Decision Tree as plain JSON
GROUPS = {"Chairs": ["Chairs"], "Water requirement": ["Water containers", "Water bottles"], "Tables": ["Tables"]}   # dropdown groups
GROUPS = {g: [n for n in ns if n in resources_export] for g, ns in GROUPS.items()}
GROUPS = {g: ns for g, ns in GROUPS.items() if ns}
export = {"project": "EventWise", "data_is_synthetic": True, "features": FEATURES, "event_types": EVENT_TYPES,
          "train_range": TRAIN_RANGE, "n_train": int(len(X_train)), "n_test": int(len(x_test)),
          "metrics_test": results.loc[list(models)].to_dict("index"),
          "linear": {"intercept": float(lr.intercept_), "coef": dict(zip(FEATURES, map(float, lr.coef_)))},
          "tree": tree_to_dict(models["Decision Tree (tuned)"]), "final_model": final_name, "resources": resources_export, "groups": GROUPS}
(OUT / "model_export.json").write_text(json.dumps(export))
print("Exported model_export.json (", (OUT / "model_export.json").stat().st_size, "bytes )")

# %%
# Readable view of what the deployed Linear Regression learned: chairs per expected attendee, by event type
def _chairs(att, dur, typ, rec=1):
    r = make_features(pd.DataFrame([{"expected_attendance": att, "duration_hours": dur, "recurring_annually": rec, "event_type": typ}]))[FEATURES]
    return float(lr.predict(r)[0])
chairs_per_person = {t: {f"{d} h": round((_chairs(500, d, t) - _chairs(100, d, t)) / 400, 2) for d in (1, 3, 6)} for t in EVENT_TYPES}
print(pd.DataFrame(chairs_per_person).T.rename_axis("chairs per extra person").to_string())

# %%
# Save every real number used in the report / logbook so documents never contain invented results
summary = {"rows_raw": int(len(raw)), "rows_clean": int(len(df)), "cleaning_log": [[a, int(b)] for a, b in log],
           "n_train": int(len(X_train)), "n_test": int(len(x_test)), "metrics": results.round(3).to_dict("index"),
           "cv": {k: {"mean": float(v.mean()), "std": float(v.std())} for k, v in cv.items()},
           "time_split": {"n_train": int(tr.sum()), "n_test": int(te.sum()), "rmse": time_rmse},
           "classification": {"accuracy": float(accuracy_score(yb_te, yb_pred)), "cm": cm.tolist(), "labels": labels,
                              "TP": int(TP), "TN": int(TN), "FP": int(FP), "FN": int(FN)},
           "lr_coef": coef.to_dict(), "lr_intercept": float(lr.intercept_), "final_model": final_name,
           "extra_rows": extra_rows, "type_counts": df.event_type.value_counts().to_dict(),
           "best_model": best_name, "dt_params": dt_params, "rf_params": rf_params, "ablation_plain_lr": ablation, "chairs_per_person": chairs_per_person,
           "n_features": len(FEATURES), "manual_10": manual.values.tolist()}
(OUT / "results_summary.json").write_text(json.dumps(summary, indent=1))

# %% [markdown]
# ## Stage 10 - Feedback (*Is the problem solved?*)
# Real feedback is collected from real users (teachers / organisers testing the website). The function below
# only **records** feedback - this project does not contain invented feedback.

# %%
def log_feedback(role, usefulness_1_to_5, comment=""):
    f = OUT / "feedback_log.csv"
    new = pd.DataFrame([[datetime.now().isoformat(timespec="seconds"), role, int(usefulness_1_to_5), comment]],
                       columns=["timestamp", "user_role", "usefulness_1_to_5", "comment"])
    new.to_csv(f, mode="a", header=not f.exists(), index=False)
# Example (run only with REAL feedback):  log_feedback("Teacher", 4, "Add a food-portion estimate")

# %% [markdown]
# ## Responsible AI and limitations
# * **Synthetic data:** scores show the workflow works; they say nothing about real schools.
# * **Hidden rule:** the data was generated from a formula, so a linear model fits easily - real data would be messier.
# * **Small test set:** metrics rest on ~48 events; small differences between models are not meaningful.
# * **Correlation is not causation:** a longer duration does not *cause* extra chairs; it is a pattern in the data.
# * **Human in the loop:** the output is an estimate to help an organiser, not an automatic decision.
# * **Privacy:** only event-level numbers are used - no names or personal data.
# * **Model choice:** Linear Regression (with interaction features) is exported for the website because it is transparent
#   and, on this data, also had the lowest error. On real data compare it again with the tree and forest before deciding.
