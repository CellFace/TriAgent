#!/usr/bin/env python3
from pathlib import Path
import h2o
import pandas as pd

# Initialize H2O
h2o.init()

# Load data
data_path = "str(Path(__file__).parent.parent.parent / "data" / "automl")/full_production_balanced_data.csv"
data = pd.read_csv(data_path)

# Convert to H2O frame
h2o_data = h2o.H2OFrame(data)

# Set target column
target_col = "infection_type"

# Run simple AutoML
from h2o.automl import H2OAutoML

aml = H2OAutoML(max_models=3, seed=42, max_runtime_secs=60)
aml.train(x=[col for col in h2o_data.columns if col != target_col], y=target_col, training_frame=h2o_data)

print("=== H2O AutoML Object Analysis ===")
print(f"Type: {type(aml)}")

print("\n=== Available Attributes ===")
for attr in dir(aml):
    if not attr.startswith('_'):
        try:
            value = getattr(aml, attr)
            print(f"{attr}: {type(value)}")
        except Exception as e:
            print(f"{attr}: ERROR: {e}")

print("\n=== Leaderboard Analysis ===")
if hasattr(aml, 'leaderboard'):
    print("Leaderboard type:", type(aml.leaderboard))
    lb_df = aml.leaderboard.as_data_frame()
    print("Leaderboard shape:", lb_df.shape)
    print("First few rows:")
    print(lb_df.head())

print("\n=== Leader Analysis ===")
if hasattr(aml, 'leader'):
    print("Leader type:", type(aml.leader))
    print("Leader model_id:", aml.leader.model_id)

h2o.cluster().shutdown()
