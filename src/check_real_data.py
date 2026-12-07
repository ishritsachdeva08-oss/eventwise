"""Check a REAL data file before using it.  Usage:  python src/check_real_data.py data/real_events.csv
Does not change the file; just prints problems to fix."""
import sys, pandas as pd
f = sys.argv[1] if len(sys.argv) > 1 else "data/real_data_template.csv"
df = pd.read_csv(f, keep_default_na=False, na_values=[""])
need = ["event_id", "event_date", "event_type", "expected_attendance", "duration_hours", "recurring_annually", "chairs_required"]
extra = ["water_containers_required", "water_bottles_required", "tables_required"]
print(f"File: {f} | rows: {len(df)} | columns: {list(df.columns)}")
print("MISSING required columns:", [c for c in need if c not in df.columns] or "none")
print("Resources found:", [c for c in extra if c in df.columns] or "none (only chairs will be modelled)")
print("Missing values per column:\n", df.isnull().sum().to_string())
for c in [c for c in need[3:] + extra if c in df.columns]:
    bad = pd.to_numeric(df[c], errors="coerce").isna() & df[c].notna()
    if bad.any(): print(f"Text in numeric column {c}: rows {list(df.index[bad][:10])}")
    num = pd.to_numeric(df[c], errors="coerce")
    if (num <= 0).any() and c != "recurring_annually": print(f"Zero/negative values in {c}: {int((num <= 0).sum())} rows")
print("Duplicate rows:", int(df.duplicated().sum()))
if "event_type" in df.columns: print("Event types:", df.event_type.value_counts().to_dict())
if len(df) < 30: print("WARNING: fewer than 30 events - results will be unreliable; say so in the report.")
if "actual_attendance" in df.columns: print("NOTE: actual_attendance is post-event; it is never used as an input.")
print("Remove names / personal details and get permission before using this data.")
