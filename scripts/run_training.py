"""
Execute model training pipeline.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import joblib
from training.trainer import execute_training_pipeline


def main():
    """Execute complete training pipeline."""
    
    print("\n" + "=" * 70)
    print("EARLY-SEASON CROP MAPPING - MODEL TRAINING")
    print("=" * 70)
    
    # Load preprocessed data
    print("\nLoading preprocessed data...")
    data_path = Path("outputs/preprocessed_data.pkl")
    
    if not data_path.exists():
        print("\nError: Preprocessed data not found!")
        print("Please run data preparation first:")
        print("  python scripts/run_data_preparation.py")
        return
    
    data_dict = joblib.load(data_path)
    print("Data loaded successfully")
    
    # Execute training
    base_dir = Path(__file__).parent.parent
    training_results = execute_training_pipeline(
        train_sequences=data_dict['train_sequences'],
        val_sequences=data_dict['val_sequences'],
        y_train=data_dict['y_train'],
        y_val=data_dict['y_val'],
        base_dir=str(base_dir)
    )
    
    print("\n" + "=" * 70)
    print("MODEL TRAINING COMPLETED")
    print("=" * 70)
    print("\nNext step: Run evaluation")
    print("  python scripts/run_evaluation.py")
    
    return training_results


if __name__ == "__main__":
    result = main()