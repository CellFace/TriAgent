# Enhanced AutoML Framework

A comprehensive, modular AutoML framework built with H2O, providing end-to-end machine learning automation with advanced features including explainability, visualization, and comprehensive tracking.

## 🏗️ Architecture Overview

The framework is organized into specialized, modular components:

```
automl/
├── config.py                 # Configuration management
├── main.py                   # Main pipeline orchestrator
├── data/                     # Data preprocessing modules
│   ├── __init__.py
│   ├── data.py              # Main data orchestrator
│   ├── data_loader.py       # Data loading and validation
│   ├── data_quality.py      # Data quality assessment
│   ├── data_preprocessing.py # Data preprocessing operations
│   ├── data_encoding.py     # Categorical encoding
│   └── data_validation.py   # Data validation
├── hyper/                    # Hyperparameter tuning
│   ├── __init__.py
│   └── hyper.py             # H2O hyperparameter optimization
├── train/                    # Model training modules
│   ├── __init__.py
│   ├── train.py             # Main training orchestrator
│   ├── model_trainer.py     # H2O AutoML training
│   ├── cross_validation.py  # Cross-validation strategies
│   ├── model_evaluator.py   # Model evaluation and comparison
│   └── model_verifier.py    # Model verification and validation
├── explain/                  # Model explainability
│   ├── __init__.py
│   ├── orchestrator.py      # Main explainability orchestrator
│   ├── h2o_explainer.py     # H2O explanation wrapper
│   ├── permutation.py       # Permutation importance
│   └── pdp_ice.py          # Partial dependence plots
├── plot/                     # Visualization modules
│   ├── __init__.py
│   ├── orchestrator.py      # Main plotting orchestrator
│   ├── leaderboard_plotter.py # Leaderboard visualizations
│   ├── metrics_plotter.py   # Performance metrics plots
│   └── importance_plotter.py # Feature importance plots
└── tracking/                 # Experiment tracking
    ├── __init__.py
    ├── orchestrator.py      # Main tracking orchestrator
    ├── experiment_tracker.py # Experiment metadata tracking
    ├── model_artifact_manager.py # Model artifact management
    ├── performance_logger.py # Performance logging
    └── README.md            # Tracking documentation
```

## 🚀 Quick Start

### 1. Basic Usage

```python
from main import AutoMLPipeline

# Initialize pipeline
pipeline = AutoMLPipeline()

# Run complete pipeline
results = pipeline.run_complete_pipeline(
    data_path="data.csv",
    target_column="target",
    task_type="classification"
)
```

### 2. Command Line Usage

```bash
# Run complete pipeline
python main.py --data_path data.csv --target_column target --task_type classification

# Run specific steps only
python main.py --data_path data.csv --target_column target --data_only
python main.py --data_path data.csv --target_column target --hyper_only
python main.py --data_path data.csv --target_column target --train_only

# Custom configuration
python main.py --data_path data.csv --target_column target --config config.yaml
```

### 3. Step-by-Step Usage

```python
from main import AutoMLPipeline

pipeline = AutoMLPipeline()

# Step 1: Data preparation
data_results = pipeline.run_data_preparation_only("data.csv", "target")

# Step 2: Hyperparameter tuning
hyper_results = pipeline.run_hyperparameter_tuning_only("data.csv", "target")

# Step 3: Model training
training_results = pipeline.run_training_only("data.csv", "target", hyperparameter_results=hyper_results)
```

## 📊 Core Components

### Configuration Management (`config.py`)

Centralized configuration management with sensible defaults:

```python
from config import EnhancedAutoMLConfig

config = EnhancedAutoMLConfig(
    max_runtime_secs=3600,
    max_models=50,
    seed=42,
    output_dir="./automl_results"
)
```

### Data Preprocessing (`data/`)

Comprehensive data preparation pipeline:

```python
from data.data import DataPreprocessor

preprocessor = DataPreprocessor(config)
data_results = preprocessor.prepare_data(
    data_path="data.csv",
    target_column="target",
    task_type="classification"
)
```

**Features:**
- Automatic data type detection and optimization
- Missing value handling strategies
- Outlier detection and treatment
- Feature engineering and selection
- Categorical encoding
- Data quality assessment
- Train/validation/test splitting

### Hyperparameter Tuning (`hyper/`)

Intelligent hyperparameter optimization:

```python
from hyper.hyper import HyperparameterTuner

tuner = HyperparameterTuner(config)
hyper_results = tuner.tune_hyperparameters(
    train_frame, val_frame, feature_columns, target_column
)
```

**Features:**
- Algorithm-specific parameter grids
- Random grid search with H2O
- Cross-validation integration
- Adaptive search strategies
- Fallback mechanisms

### Model Training (`train/`)

Comprehensive model training pipeline:

```python
from train.train import AutoMLTrainer

trainer = AutoMLTrainer(config)
training_results = trainer.execute_training_pipeline(
    train_frame, val_frame, test_frame,
    feature_columns, target_column,
    enable_cv=True,
    enable_verification=True,
    enable_explain=True,
    enable_plotting=True
)
```

**Features:**
- H2O AutoML integration
- Multiple cross-validation strategies
- Model evaluation and comparison
- Model verification and validation
- Performance metrics extraction

### Model Explainability (`explain/`)

Advanced model interpretation:

```python
from explain import ModelExplainer

explainer = ModelExplainer(config)
explain_results = explainer.explain(
    model, test_frame, feature_columns, target_column
)
```

**Features:**
- H2O global explanations
- TreeSHAP contributions
- Permutation importance
- Partial dependence plots
- ICE plots support

### Visualization (`plot/`)

Comprehensive plotting capabilities:

```python
from plot import PlotManager

plotter = PlotManager(config)
plotting_results = plotter.plot_all(
    aml, leaderboard, best_model, test_frame,
    feature_columns, target_column, explain_results
)
```

**Features:**
- Leaderboard visualizations
- Performance metrics plots
- Feature importance plots
- Classification/regression specific plots
- Automated plot saving

### Experiment Tracking (`tracking/`)

Comprehensive experiment management:

```python
from tracking import TrackingOrchestrator

tracker = TrackingOrchestrator(config)
tracker.start_tracking("experiment_name", ["classification"])

# Log training steps
tracker.log_training_step("data_preprocessing", "completed", duration=12.5)
tracker.log_model_performance("model_1", "GBM", {"auc": 0.88})

# Save models and complete
tracker.save_models(models_dict, output_dir)
tracker.complete_tracking("completed")
tracker.save_tracking_results(output_dir)
```

**Features:**
- Experiment metadata tracking
- Model artifact management
- Performance logging and trends
- Unified tracking interface
- Comprehensive result persistence

## 🔧 Configuration

### Basic Configuration

```python
config = EnhancedAutoMLConfig(
    # H2O AutoML settings
    max_runtime_secs=3600,
    max_models=50,
    seed=42,
    
    # Data preprocessing
    test_size=0.2,
    validation_size=0.2,
    random_state=42,
    
    # Output settings
    output_dir="./automl_results",
    save_models=True,
    save_reports=True
)
```

### Configuration File (YAML)

```yaml
# config.yaml
max_runtime_secs: 3600
max_models: 50
seed: 42
test_size: 0.2
validation_size: 0.2
random_state: 42
output_dir: "./automl_results"
save_models: true
save_reports: true
```

## 📈 Output Structure

The framework generates a comprehensive output structure:

```
output_dir/
├── data/                     # Data preprocessing artifacts
│   ├── data_report.json
│   ├── preprocessing_pipeline.json
│   └── data_summary.json
├── hyper/                    # Hyperparameter tuning results
│   ├── hyperparameter_results.json
│   └── tuning_summary.json
├── train/                    # Training results
│   ├── training_results.json
│   ├── cv_results.json
│   ├── evaluation_results.json
│   └── verification_results.json
├── explain/                  # Explainability results
│   ├── explain_report.json
│   └── explain_summary.json
├── plots/                    # Generated visualizations
│   ├── leaderboard.png
│   ├── metrics/
│   └── importance/
├── models/                    # Saved H2O models
│   ├── model_1/
│   └── model_2/
├── tracking/                  # Experiment tracking
│   ├── experiment_tracking.json
│   ├── performance_report.json
│   └── tracking_summary.json
└── final_report.json          # Complete pipeline summary
```

## 🎯 Use Cases

### 1. Quick Prototyping
```python
# Minimal configuration for quick results
pipeline = AutoMLPipeline()
results = pipeline.run_complete_pipeline("data.csv", "target")
```

### 2. Production Training
```python
# Full configuration for production use
config = EnhancedAutoMLConfig(
    max_runtime_secs=7200,
    max_models=100,
    enable_tracking=True,
    enable_explain=True,
    enable_plotting=True
)
pipeline = AutoMLPipeline(config)
results = pipeline.run_complete_pipeline("data.csv", "target")
```

### 3. Research and Experimentation
```python
# Step-by-step execution for research
pipeline = AutoMLPipeline()

# Analyze data quality
data_results = pipeline.run_data_preparation_only("data.csv", "target")

# Optimize hyperparameters
hyper_results = pipeline.run_hyperparameter_tuning_only("data.csv", "target")

# Train with custom parameters
training_results = pipeline.run_training_only("data.csv", "target", hyper_results)
```

## 🔍 Advanced Features

### Custom Data Preprocessing
```python
from data.data_preprocessing import DataPreprocessor

preprocessor = DataPreprocessor(config)
preprocessor.set_missing_value_strategy("median")
preprocessor.set_outlier_detection_method("iqr")
preprocessor.set_feature_selection_method("variance_threshold")
```

### Custom Hyperparameter Grids
```python
from hyper.hyper import HyperparameterTuner

tuner = HyperparameterTuner(config)
tuner.add_custom_grid("GBM", {
    "max_depth": [3, 5, 7],
    "learning_rate": [0.01, 0.1, 0.3]
})
```

### Custom Evaluation Metrics
```python
from train.model_evaluator import ModelEvaluator

evaluator = ModelEvaluator(config)
evaluator.add_custom_metric("custom_metric", custom_metric_function)
```

## 🚨 Error Handling

The framework includes comprehensive error handling:

- **Graceful Degradation**: Continues execution when non-critical components fail
- **Detailed Logging**: Comprehensive logging for debugging and monitoring
- **Fallback Mechanisms**: Automatic fallbacks for failed operations
- **Safe State Management**: Prevents data corruption during failures

## 📊 Performance Monitoring

### Training Progress
```python
# Monitor training progress
trainer.print_training_summary()
trainer.get_pipeline_status()
```

### Performance Tracking
```python
# Track performance over time
tracker.get_tracking_summary()
tracker.get_performance_logger().generate_performance_report()
```

## 🔧 Troubleshooting

### Common Issues

1. **H2O Connection Issues**
   ```python
   import h2o
   h2o.init(max_mem_size="8G")
   ```

2. **Memory Issues**
   ```python
   config = EnhancedAutoMLConfig(
       max_runtime_secs=1800,  # Reduce runtime
       max_models=25           # Reduce model count
   )
   ```

3. **Data Loading Issues**
   ```python
   # Check data format
   import pandas as pd
   df = pd.read_csv("data.csv")
   print(df.info())
   ```

### Debug Mode
```python
import logging
logging.basicConfig(level=logging.DEBUG)

# Enable detailed logging
config = EnhancedAutoMLConfig(debug_mode=True)
```

## 🚀 Future Enhancements

- **Database Integration**: Support for database-backed tracking
- **Real-time Monitoring**: Live experiment monitoring and alerts
- **Advanced Analytics**: Statistical analysis and visualization
- **Collaboration**: Multi-user experiment sharing and comparison
- **API Integration**: REST API for external tool integration
- **Cloud Storage**: Support for cloud-based artifact storage
- **Distributed Training**: Multi-node training support
- **AutoML Ensembles**: Advanced ensemble methods

## 📚 Additional Resources

- [H2O Documentation](https://docs.h2o.ai/)
- [H2O AutoML Guide](https://docs.h2o.ai/h2o/latest-stable/h2o-docs/automl.html)
- [Framework Examples](./examples/)
- [API Reference](./docs/api_reference.md)

## 🤝 Contributing

Contributions are welcome! Please see our contributing guidelines for details on:

- Code style and standards
- Testing requirements
- Documentation standards
- Issue reporting

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details. 