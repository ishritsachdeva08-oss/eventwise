"""EventWise - synthetic dataset generator (EDUCATIONAL, ARTIFICIAL DATA).
Every record is made up by this script. None is a real school event.
Run:  python src/generate_data.py   (fixed seed => same file every time)
"""
import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(2026)
OUT = Path(__file__).resolve().parent.parent / "data" / "eventwise_raw.csv"

# type: (seating_factor, mean_attendance, sd_attendance, P(recurring), duration_range_hours, weight)
TYPES = {
    "Assembly":            (1.00, 400, 120, 0.90, (1, 2), 0.20),
    "Annual Day":          (1.10, 600, 150, 1.00, (3, 5), 0.10),
    "Sports Day":          (0.55, 500, 130, 1.00, (4, 8), 0.12),
    "Parent-Teacher Meet": (0.95, 250,  80, 0.90, (2, 4), 0.18),
    "Workshop":            (1.00,  80,  30, 0.30, (2, 6), 0.20),
    "Exhibition":          (0.45, 350, 100, 0.70, (3, 6), 0.20),
}
N = 240
names = list(TYPES)
etype = rng.choice(names, size=N, p=[TYPES[t][5] for t in names])
rows = []
for t in etype:
    f, mu, sd, pr, (d0, d1), _ = TYPES[t]
    att = int(max(20, round(rng.normal(mu, sd))))
    dur = round(rng.uniform(d0, d1) * 2) / 2
    rec = int(rng.random() < pr)
    actual = int(round(att * rng.normal(0.97, 0.08)))          # post-event value (NOT a feature)
    base = att * f * (0.90 + 0.04 * dur)                          # hidden generating rule
    chairs = int(max(10, round(base + rng.normal(0, 0.05 * base + 3))))
    rows.append([t, att, dur, rec, actual, chairs])

df = pd.DataFrame(rows, columns=["event_type", "expected_attendance", "duration_hours",
                                 "recurring_annually", "actual_attendance", "chairs_required"])
# --- DEMO resources (SYNTHETIC PLACEHOLDERS, invented patterns; replace with real data) ---
r2 = np.random.default_rng(99)
OUTDOOR = {"Assembly": .35, "Annual Day": .30, "Sports Day": 1.0, "Parent-Teacher Meet": .30, "Workshop": .35, "Exhibition": .45}
TABLES = {"Assembly": 1, "Annual Day": 2, "Sports Day": 3, "Parent-Teacher Meet": 6, "Workshop": 8, "Exhibition": 12}   # per 100 people
litres = df.expected_attendance * (0.3 + 0.25 * df.duration_hours * df.event_type.map(OUTDOOR))
df["water_containers_required"] = np.maximum(1, np.round(litres / 20 * r2.normal(1, 0.08, N))).astype(int)   # 20-litre containers
df["tables_required"] = np.maximum(1, np.round(df.expected_attendance / 100 * df.event_type.map(TABLES) * (1 + 0.03 * df.duration_hours) + r2.normal(0, 0.7, N))).astype(int)
df["water_bottles_required"] = np.maximum(5, np.round(litres / 0.5 * r2.normal(1, 0.10, N))).astype(int)   # 500 ml bottles (drawn last: other columns unchanged)
dates = pd.to_datetime("2021-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 365 * 5, N)), unit="D")
df.insert(0, "event_date", dates.strftime("%Y-%m-%d"))
df.insert(0, "event_id", [f"EV{i:03d}" for i in range(1, N + 1)])

# ---- deliberately inject 7 documented data defects (for the Data Preparation stage) ----
def defect(i, **chg):
    r = df.iloc[i].copy(); r["event_id"] = f"EV{900 + i}"
    for k, v in chg.items(): r[k] = v
    return r
extra = [
    defect(10, expected_attendance=np.nan),     # 1 missing numeric
    defect(25, event_type=np.nan),              # 2 missing category
    defect(40, expected_attendance=-150),       # 3 negative value
    defect(55, duration_hours="N/A"),           # 4 text where number expected
    defect(70, event_type="Anual Day"),         # 5 spelling mistake
    defect(85, duration_hours=40),              # 6 impossible duration
]
raw = pd.concat([df.astype({"duration_hours": object}), pd.DataFrame(extra)], ignore_index=True)
raw = pd.concat([raw, raw.iloc[[100]]], ignore_index=True)      # 7 exact duplicate row
raw = raw.sort_values(["event_date", "event_id"]).reset_index(drop=True)
raw.to_csv(OUT, index=False)
print(f"Wrote {OUT}  ({len(raw)} rows incl. 7 injected defects)")
