"""
Project path configurations.
"""
from pathlib import Path

# Base directory
BASE_DIR = Path(__file__).parent.parent  # E:\xAI\Early-Season

# Main directories
DATASET_DIR = BASE_DIR / "Dataset"
EXPORTS_DIR = BASE_DIR / "exports"
OUTPUTS_DIR = BASE_DIR / "outputs"
DATA_EXPORTS = EXPORTS_DIR / "data"
METADATA_EXPORTS = EXPORTS_DIR / "metadata"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = OUTPUTS_DIR / "models"
LOGS_DIR = OUTPUTS_DIR / "logs"
RESULTS_DIR = OUTPUTS_DIR / "results"

# PATHS dictionary (این قسمت اضافه شد)
PATHS = {
    # Raw data
    'dataset_dir': DATASET_DIR,
    'csv_2020': DATASET_DIR / '2020.csv',
    'csv_2021': DATASET_DIR / '2021.csv',
    'csv_2022': DATASET_DIR / '2022.csv',
    'csv_2023': DATASET_DIR / '2023.csv',
    'csv_2024': DATASET_DIR / '2024.csv',
    
    # Processed data
    'preprocessed_data': OUTPUTS_DIR / 'preprocessed_data.pkl',
    
    # Models
    'models_dir': MODELS_DIR,
    'trained_models': RESULTS_DIR / 'trained_models.pkl',
    
    # Results
    'results_dir': RESULTS_DIR,
    'training_results': RESULTS_DIR / 'training_results.pkl',
    'evaluation_results': RESULTS_DIR / 'evaluation_results.pkl',
    
    # Exports
    'exports_dir': EXPORTS_DIR,
    'exports_data': DATA_EXPORTS,
    'exports_eval': DATA_EXPORTS / 'evaluation',
    'exports_xai': DATA_EXPORTS / 'explainability',
    'exports_training': DATA_EXPORTS / 'training',
    
    # Figures
    'figures_dir': FIGURES_DIR,
    
    # Metadata
    'metadata_exports': METADATA_EXPORTS,
}

# Create directories automatically
def setup_directories():
    """Create all necessary directories"""
    for key, path in PATHS.items():
        if isinstance(path, Path) and ('dir' in key or 'exports' in key):
            path.mkdir(parents=True, exist_ok=True)

# Auto-setup on import
setup_directories()

print("✓ Paths configured and directories created")