# Early-Season Crop Type Mapping

Deep learning-based crop classification using multi-temporal satellite imagery.

## Project Structure

- `config/`: Configuration files and constants
- `data/`: Data loading, preprocessing, and export utilities
- `models/`: Deep learning model architectures (TFT, ViT)
- `training/`: Training pipeline, callbacks, losses, metrics
- `evaluation/`: Model evaluation and metrics calculation
- `visualization/`: Visualization code (Python and R)
- `exports/`: Exported CSV files for R visualization
- `outputs/`: Model checkpoints, logs, and figures
- `scripts/`: Executable scripts for pipeline stages
- `tests/`: Unit tests

## Setup

1. Create virtual environment:
```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Data preparation:
```bash
python scripts/run_data_preparation.py
```

2. Model training:
```bash
python scripts/run_training.py
```

3. Generate visualizations in R:
```R
source("visualization/r/scripts/01_data_exploration.R")
```
