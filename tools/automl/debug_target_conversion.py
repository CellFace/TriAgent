#!/usr/bin/env python3
"""
Debug script to test target column conversion
"""

from pathlib import Path
import h2o
import pandas as pd

# Initialize H2O
h2o.init()

# Load data
data_path = "str(Path(__file__).parent.parent.parent / "data" / "raw" / "data.csv")"
data = pd.read_csv(data_path)

print("=== Original Data ===")
print(f"infection_type dtype: {data['infection_type'].dtype}")
print(f"infection_type unique values: {sorted(data['infection_type'].unique())}")

# Test target conversion like in model_trainer.py
target_column = "infection_type"
data_copy = data.copy()

if target_column and target_column in data_copy.columns:
    target_series = data_copy[target_column]
    
    # Check if this is a classification task with numeric target
    if target_series.dtype in ['int64', 'float64'] and target_series.nunique() <= 20:
        # Convert numeric classification targets to categorical strings
        data_copy[target_column] = data_copy[target_column].astype(str).astype('category')
        print(f"🔧 Converted numeric classification target '{target_column}' to categorical strings")

print("=== After Conversion ===")
print(f"infection_type dtype: {data_copy['infection_type'].dtype}")
print(f"infection_type unique values: {sorted(data_copy['infection_type'].unique())}")
print(f"infection_type sample values: {data_copy['infection_type'].head()}")

# Convert to H2O frame
h2o_data = h2o.H2OFrame(data_copy)

# Check how H2O interprets the target column
print("=== H2O Frame ===")
print(f"H2O frame shape: {h2o_data.shape}")
print(f"H2O infection_type column type: {h2o_data[target_column].type}")
print(f"H2O infection_type levels: {h2o_data[target_column].levels()}")

# Convert to factor explicitly
h2o_data[target_column] = h2o_data[target_column].asfactor()
print(f"After asfactor() - H2O infection_type column type: {h2o_data[target_column].type}")
print(f"After asfactor() - H2O infection_type levels: {h2o_data[target_column].levels()}")

# Try a simple AutoML with this converted data
from h2o.automl import H2OAutoML

print("=== Testing AutoML ===")
aml = H2OAutoML(max_models=1, seed=42, max_runtime_secs=30)
try:
    aml.train(x=[col for col in h2o_data.columns if col != target_column], y=target_column, training_frame=h2o_data)
    print("✅ AutoML training succeeded!")
    print(f"Leader model: {aml.leader}")
    print(f"Leader algorithm: {aml.leader.algo}")
except Exception as e:
    print(f"❌ AutoML training failed: {e}")

h2o.cluster().shutdown()
