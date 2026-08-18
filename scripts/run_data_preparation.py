"""
Execute data preparation pipeline.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.loader import load_annual_datasets, check_data_quality, combine_datasets
from data.splitter import create_temporal_splits, analyze_split_distributions
from data.preprocessor import (
    extract_features_and_labels,
    normalize_features,
    build_multi_scenario_sequences,
    verify_temporal_ordering,
    print_scenario_summary
)
from data.exporter import DataExporter
import pickle  # تغییر از joblib به pickle


def main():
    """Execute complete data preparation pipeline."""
    
    print("\n" + "=" * 70)
    print("EARLY-SEASON CROP MAPPING - DATA PREPARATION")
    print("=" * 70)
    
    # Phase 1: Load datasets
    print("\n[PHASE 1] Loading datasets...")
    datasets = load_annual_datasets()
    check_data_quality(datasets)
    all_data = combine_datasets(datasets)
    
    # Phase 2: Temporal splitting
    print("\n[PHASE 2] Creating temporal splits...")
    train_data, val_data, test_data = create_temporal_splits(all_data)
    analyze_split_distributions(train_data, val_data, test_data)
    
    # Phase 3: Feature extraction and normalization
    print("\n[PHASE 3] Feature extraction and normalization...")
    X_train, y_train, X_val, y_val, X_test, y_test, feature_cols = \
        extract_features_and_labels(train_data, val_data, test_data)
    
    X_train_scaled, X_val_scaled, X_test_scaled, scaler = \
        normalize_features(X_train, X_val, X_test)
    
    # Phase 4: Multi-scenario sequence construction
    print("\n[PHASE 4] Building multi-scenario sequences...")
    train_sequences, val_sequences, test_sequences = \
        build_multi_scenario_sequences(X_train_scaled, X_val_scaled, X_test_scaled)
    
    verify_temporal_ordering(train_sequences, y_train, feature_cols)
    print_scenario_summary(train_sequences, val_sequences, test_sequences)
    
    # Phase 5: Export for R visualization
    print("\n[PHASE 5] Exporting data for R visualization...")
    exporter = DataExporter()
    exporter.export_class_distribution(datasets)
    exporter.export_ndvi_temporal(all_data)
    exporter.export_vegetation_indices(all_data)
    exporter.export_spectral_signatures(all_data)
    exporter.export_split_distribution(train_data, val_data, test_data)
    exporter.export_correlation_matrix(all_data, 'W1')
    exporter.save_manifest()
    
    # Phase 6: Save preprocessed data
    print("\n[PHASE 6] Saving preprocessed data...")
    output_path = Path("outputs/preprocessed_data.pkl")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    data_dict = {
        'X_train_sequences': train_sequences,  # نام‌گذاری consistent
        'X_val_sequences': val_sequences,
        'X_test_sequences': test_sequences,
        'y_train': y_train,
        'y_val': y_val,
        'y_test': y_test,
        'scaler': scaler,
        'feature_cols': feature_cols
    }
    
    with open(output_path, 'wb') as f:
        pickle.dump(data_dict, f)
    
    print(f"Preprocessed data saved to: {output_path}")
    
    print("\n" + "=" * 70)
    print("DATA PREPARATION COMPLETED")
    print("=" * 70)
    print("\nNext step: Run model training")
    print("  python scripts/run_training.py")
    
    return data_dict


if __name__ == "__main__":
    result = main()