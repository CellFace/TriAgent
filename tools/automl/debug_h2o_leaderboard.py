#!/usr/bin/env python3
"""
Debug script to inspect H2O leaderboard columns and metrics
"""

from pathlib import Path
import h2o
import pandas as pd
import os

# Initialize H2O
h2o.init()

# Load data
data_path = "str(Path(__file__).parent.parent.parent / "data" / "raw" / "data.csv")"
data = pd.read_csv(data_path)

# Convert to H2O frame
h2o_data = h2o.H2OFrame(data)

# Set target column
target_col = "infection_type"

# Run simple AutoML
from h2o.automl import H2OAutoML

aml = H2OAutoML(max_models=3, seed=42, max_runtime_secs=60)
aml.train(x=[col for col in h2o_data.columns if col != target_col], y=target_col, training_frame=h2o_data)

print("=== H2O Leaderboard Columns ===")
if hasattr(aml, 'leaderboard'):
    leaderboard = aml.leaderboard
    print(f"Leaderboard type: {type(leaderboard)}")
    
    # Convert to pandas DataFrame to see all columns
    leaderboard_df = leaderboard.as_data_frame()
    print(f"Leaderboard shape: {leaderboard_df.shape}")
    print(f"Available columns: {list(leaderboard_df.columns)}")
    
    print("\n=== First Model Metrics ===")
    if len(leaderboard_df) > 0:
        first_row = leaderboard_df.iloc[0]
        for col in leaderboard_df.columns:
            print(f"{col}: {first_row[col]} (type: {type(first_row[col])})")
    
    print("\n=== All Models Summary ===")
    print(leaderboard_df.to_string())

print("\n=== Leader Model Analysis ===")
if hasattr(aml, 'leader'):
    leader = aml.leader
    print(f"Leader model ID: {leader.model_id}")
    print(f"Leader model type: {type(leader)}")
    
    # Try to get model performance
    try:
        perf = leader.model_performance(test_data=h2o_data)
        print(f"Model performance type: {type(perf)}")
        print(f"Available methods: {[m for m in dir(perf) if m.startswith('auc') or m.startswith('accuracy') or m.startswith('f1') or m.startswith('gini') or m.startswith('mcc') or m.startswith('logloss')]}")
        
        # Try to get metrics
        if hasattr(perf, 'auc'):
            print(f"AUC: {perf.auc()}")
        if hasattr(perf, 'accuracy'):
            print(f"Accuracy: {perf.auc()}")
        if hasattr(perf, 'f1'):
            print(f"F1: {perf.f1()}")
        if hasattr(perf, 'gini'):
            print(f"Gini: {perf.gini()}")
        if hasattr(perf, 'mcc'):
            print(f"MCC: {perf.mcc()}")
        if hasattr(perf, 'logloss'):
            print(f"Logloss: {perf.logloss()}")
            
    except Exception as e:
        print(f"Error getting model performance: {e}")

h2o.cluster().shutdown()
