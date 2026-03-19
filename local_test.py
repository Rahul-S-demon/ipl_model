import pandas as pd
import numpy as np
import time
import os
import mymodelfile

# ── Point to YOUR local CSV files (Windows path) ──────────────────────────
BASE = r"C:\Users\rahul\OneDrive\Desktop\ipl_model"

mymodelfile.DELIVERIES_PATH = os.path.join(BASE, "deliveries_updated_ipl_upto_2025.csv")
mymodelfile.MATCHES_PATH    = os.path.join(BASE, "matches_updated_ipl_upto_2025.csv")

# ── Verify files exist before running ─────────────────────────────────────
print("=" * 55)
print("CHECKING FILES")
print("=" * 55)

for label, path in [
    ("Deliveries CSV", mymodelfile.DELIVERIES_PATH),
    ("Matches CSV",    mymodelfile.MATCHES_PATH),
    ("test_file.csv",  os.path.join(BASE, "test_file.csv")),
]:
    exists = os.path.isfile(path)
    size   = f"{os.path.getsize(path)/1024/1024:.1f} MB" if exists else "MISSING"
    status = "✅" if exists else "❌"
    print(f"  {status}  {label}: {size}")

print()

# ── Import model AFTER setting paths ──────────────────────────────────────
from mymodelfile import MyModel

# ── Dummy fit call (model reads CSV internally) ────────────────────────────
X_dummy = pd.DataFrame({
    'id':           [1],
    'venue':        ['MA Chidambaram Stadium'],
    'innings':      [1],
    'batting_team': ['Mumbai Indians'],
    'bowling_team': ['Kolkata Knight Riders'],
    'toss_winner':  ['Mumbai Indians'],
    'toss_decision':['bat']
})
y_dummy = pd.Series([50.0])

# ── Train ──────────────────────────────────────────────────────────────────
print("=" * 55)
print("TRAINING")
print("=" * 55)
t0    = time.time()
model = MyModel()
model.fit(X_dummy, y_dummy)
elapsed = time.time() - t0

print()
print(f"  Time taken     : {elapsed:.2f}s  (limit: 20s)")
print(f"  Venues learned : {len(model.venue_pp_stats)}")
print(f"  Teams learned  : {len(model.bat_pp_stats)}")
print(f"  Head-to-heads  : {len(model.h2h_pp_stats)}")
print(f"  Venue x team   : {len(model.venue_bat_pp)}")
print(f"  Seasons        : {len(model.season_pp_stats)}")
print(f"  Blend weights  : m1={model.blend_w[0]:.2f}  m2={model.blend_w[1]:.2f}  m3={model.blend_w[2]:.2f}")

# ── Load and predict test file ─────────────────────────────────────────────
print()
print("=" * 55)
print("PREDICTING")
print("=" * 55)

test_path = os.path.join(BASE, "test_file.csv")
test_df   = pd.read_csv(test_path)
print("Test file loaded:")
print(test_df.to_string())
print()

t1     = time.time()
output = model.predict(test_df)
print(f"  Prediction time: {time.time()-t1:.4f}s")

# ── Show results ───────────────────────────────────────────────────────────
print()
print("=" * 55)
print("RESULTS — submission.csv")
print("=" * 55)
print(output.to_string(index=False))

# ── Save submission ────────────────────────────────────────────────────────
out_path = os.path.join(BASE, "submission.csv")
output.to_csv(out_path, index=False)
print()
print(f"✅ submission.csv saved to: {out_path}")
print()

# ── Quick MAE check against known values ──────────────────────────────────
if len(output) == 2:
    expected = [55, 48]
    preds    = output['predicted_score'].tolist()
    mae      = np.mean([abs(p - a) for p, a in zip(preds, expected)])
    print(f"  MAE vs sample expected (55, 48): {mae:.1f} runs")
    print()
    print(f"  Row 1 — predicted: {preds[0]}  expected: 55  error: {abs(preds[0]-55)}")
    print(f"  Row 2 — predicted: {preds[1]}  expected: 48  error: {abs(preds[1]-48)}")
