"""
Model configuration and hyperparameters.
"""

class DataConfig:
    """Configuration for dataset structure and features."""
    YEARS = [2020, 2021, 2022, 2023, 2024]
    TRAIN_YEARS = [2020, 2021, 2022]
    VAL_YEAR = 2023
    TEST_YEAR = 2024
    SPECTRAL_BANDS = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B11', 'B12']
    VEGETATION_INDICES = ['NDVI', 'NDMI', 'NDWI', 'SAVI', 'BSI']
    WEEKS = ['W1', 'W2', 'W3', 'W4']
    FEATURES_PER_WEEK = 14
    CROP_MAPPING = {
        0: 'Maize',
        1: 'Onion',
        2: 'Potato',
        3: 'Sugar Beet',
        4: 'Winter Cereals'
    }
    SCENARIOS = {
        'S1': {'name': 'W1 Only (Apr-May)', 'weeks': 1},
        'S2': {'name': 'W1-W2 (Apr-Jun)', 'weeks': 2},
        'S3': {'name': 'W1-W3 (Apr-Jul)', 'weeks': 3},
        'S4': {'name': 'W1-W4 (Apr-Aug)', 'weeks': 4}
    }

class ModelConfig:
    """Configuration for model architecture."""
    N_CLASSES = 5
    D_MODEL = 64
    NUM_HEADS = 4
    LSTM_UNITS = 64
    NUM_LAYERS = 3
    FF_DIM = 128
    DROPOUT_RATE = 0.3

class TrainingConfig:
    """Configuration for training process."""
    BATCH_SIZE = 64
    INITIAL_EPOCHS = 100
    INITIAL_LR = 0.001
    MIN_LR = 1e-6
    BETA_1 = 0.9
    BETA_2 = 0.999
    EPSILON = 1e-7
    PATIENCE_EARLY_STOP = 15
    PATIENCE_REDUCE_LR = 7
    REDUCE_LR_FACTOR = 0.5
    MIN_DELTA = 0.0001
    RANDOM_SEED = 42


# ============================================================
# MODEL_CONFIG Dictionary (این قسمت اضافه شد)
# ============================================================

# Feature names (all 14 features)
FEATURE_NAMES = [
    'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A',  # Spectral bands
    'B11', 'B12',  # SWIR bands
    'NDVI', 'EVI', 'SAVI', 'MSAVI'  # Vegetation indices
]

# Combined MODEL_CONFIG dictionary for evaluation/XAI scripts
MODEL_CONFIG = {
    # From DataConfig
    'crop_mapping': DataConfig.CROP_MAPPING,
    'scenarios': DataConfig.SCENARIOS,
    'feature_names': FEATURE_NAMES,
    
    # From ModelConfig
    'n_classes': ModelConfig.N_CLASSES,
    'd_model': ModelConfig.D_MODEL,
    'num_heads': ModelConfig.NUM_HEADS,
    'lstm_units': ModelConfig.LSTM_UNITS,
    'num_layers': ModelConfig.NUM_LAYERS,
    'ff_dim': ModelConfig.FF_DIM,
    'dropout_rate': ModelConfig.DROPOUT_RATE,
    
    # From TrainingConfig
    'batch_size': TrainingConfig.BATCH_SIZE,
    'epochs': TrainingConfig.INITIAL_EPOCHS,
    'learning_rate': TrainingConfig.INITIAL_LR,
    
    # MC Dropout config (for uncertainty quantification)
    'mc_iterations': 50,
    'confidence_threshold': 0.8,
    'entropy_threshold': 0.5
}

print("✓ Model config loaded")