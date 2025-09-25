#!/usr/bin/env python3
"""
Debug script to test model extraction and metrics from saved H2O model
"""

import h2o
import pandas as pd
import os

# Initialize H2O
h2o.init()

# Load the saved model - use the directory path
model_path = "/Users/keremdelikoyun/Desktop/TriAgent/framework/triagent_framework/data/automl/automl_run_0ac33b38-911f-4202-b2c2-f50cc1cd81f9_20250822_212203/models/DRF_1_AutoML_1_20250822_212208/DRF_1_AutoML_1_20250822_212208.h2o"

print("=== Testing Model Loading ===")
try:
    model = h2o.load_model(model_path)
    print(f"✅ Model loaded successfully: {type(model)}")
    print(f"Model ID: {model.model_id}")
    print(f"Model type: {model.__class__.__name__}")
    
    # Check available methods
    print(f"\nAvailable methods: {[m for m in dir(model) if not m.startswith('_')]}")
    
    # Check if it's a classification model
    print(f"\nModel family: {getattr(model, 'family', 'Unknown')}")
    print(f"Model type: {getattr(model, 'type', 'Unknown')}")
    
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    exit(1)

# Load some test data
print("\n=== Testing Model Performance ===")
try:
    # Load the original data
    data_path = "/Users/keremdelikoyun/Desktop/TriAgent/framework/triagent_framework/data/raw/data.csv"
    data = pd.read_csv(data_path)
    
    # Convert to H2O frame
    h2o_data = h2o.H2OFrame(data)
    print(f"✅ Data loaded: {h2o_data.shape}")
    
    # Get model performance
    perf = model.model_performance(test_data=h2o_data)
    print(f"✅ Performance object created: {type(perf)}")
    
    # Check available metrics
    print(f"\nAvailable performance methods: {[m for m in dir(perf) if not m.startswith('_')]}")
    
    # Try to extract specific metrics
    print("\n=== Extracting Metrics ===")
    
    if hasattr(perf, 'auc') and callable(perf.auc):
        try:
            auc_val = perf.auc()
            print(f"AUC: {auc_val}")
        except Exception as e:
            print(f"AUC failed: {e}")
    
    if hasattr(perf, 'gini') and callable(perf.gini):
        try:
            gini_val = perf.gini()
            print(f"Gini: {gini_val}")
        except Exception as e:
            print(f"Gini failed: {e}")
    
    if hasattr(perf, 'F1') and callable(perf.F1):
        try:
            f1_val = perf.F1()
            print(f"F1: {f1_val}")
        except Exception as e:
            print(f"F1 failed: {e}")
    
    if hasattr(perf, 'accuracy') and callable(perf.accuracy):
        try:
            acc_val = perf.accuracy()
            print(f"Accuracy: {acc_val}")
        except Exception as e:
            print(f"Accuracy failed: {e}")
    
    if hasattr(perf, 'mcc') and callable(perf.mcc):
        try:
            mcc_val = perf.mcc()
            print(f"MCC: {mcc_val}")
        except Exception as e:
            print(f"MCC failed: {e}")
    
    if hasattr(perf, 'logloss') and callable(perf.logloss):
        try:
            logloss_val = perf.logloss()
            print(f"LogLoss: {logloss_val}")
        except Exception as e:
            print(f"LogLoss failed: {e}")
    
    # Check what's actually in the performance object
    print(f"\n=== Performance Object Details ===")
    print(f"Performance type: {type(perf)}")
    print(f"Performance attributes: {[attr for attr in dir(perf) if not attr.startswith('_')]}")
    
except Exception as e:
    print(f"❌ Failed to test model performance: {e}")

h2o.cluster().shutdown()
