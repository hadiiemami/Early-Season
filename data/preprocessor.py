"""
Feature preprocessing and sequence construction.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, List
from sklearn.preprocessing import StandardScaler

from config.model_config import DataConfig


def extract_features_and_labels(train_data: pd.DataFrame,
                                val_data: pd.DataFrame,
                                test_data: pd.DataFrame) -> Tuple:
    """
    Extract feature matrices and label vectors from split datasets.
    
    Parameters
    ----------
    train_data : pd.DataFrame
        Training split
    val_data : pd.DataFrame
        Validation split
    test_data : pd.DataFrame
        Test split
    
    Returns
    -------
    tuple
        (X_train, y_train, X_val, y_val, X_test, y_test, feature_cols)
    """
    feature_cols = [col for col in train_data.columns
                   if col not in ['crop', 'crop_class', 'jaar', 'x', 'y', '.geo']]
    
    print(f"\nFeature extraction: {len(feature_cols)} features identified")
    
    X_train = train_data[feature_cols].values
    y_train = train_data['crop'].values
    
    X_val = val_data[feature_cols].values
    y_val = val_data['crop'].values
    
    X_test = test_data[feature_cols].values
    y_test = test_data['crop'].values
    
    print(f"  X_train: {X_train.shape}")
    print(f"  X_val:   {X_val.shape}")
    print(f"  X_test:  {X_test.shape}")
    
    return X_train, y_train, X_val, y_val, X_test, y_test, feature_cols


def normalize_features(X_train: np.ndarray,
                       X_val: np.ndarray,
                       X_test: np.ndarray) -> Tuple:
    """
    Apply StandardScaler normalization fitted on training data only.
    
    Parameters
    ----------
    X_train : np.ndarray
        Training features
    X_val : np.ndarray
        Validation features
    X_test : np.ndarray
        Test features
    
    Returns
    -------
    tuple
        (X_train_scaled, X_val_scaled, X_test_scaled, scaler)
    """
    print("\n" + "=" * 60)
    print("FEATURE NORMALIZATION")
    print("=" * 60)
    
    scaler = StandardScaler()
    scaler.fit(X_train)
    
    X_train_scaled = scaler.transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    print("Scaler fitted on training data")
    print(f"  Mean parameters: {scaler.mean_.shape}")
    print(f"  Scale parameters: {scaler.scale_.shape}")
    
    print("\nVerification on training set:")
    print(f"  Mean: {X_train_scaled.mean():.6f}")
    print(f"  Std:  {X_train_scaled.std():.6f}")
    
    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


def create_sequences(X_scaled: np.ndarray, scenario_weeks: int) -> np.ndarray:
    """
    Reshape normalized features into temporal sequences.
    
    Parameters
    ----------
    X_scaled : np.ndarray
        Normalized feature matrix (samples, 56)
    scenario_weeks : int
        Number of weeks to include (1-4)
    
    Returns
    -------
    np.ndarray
        Sequence array (samples, timesteps, features_per_timestep)
    """
    n_samples = X_scaled.shape[0]
    
    X_full = X_scaled.reshape(n_samples, len(DataConfig.WEEKS), 
                              DataConfig.FEATURES_PER_WEEK)
    
    X_seq = X_full[:, :scenario_weeks, :]
    
    return X_seq


def build_multi_scenario_sequences(X_train_scaled: np.ndarray,
                                   X_val_scaled: np.ndarray,
                                   X_test_scaled: np.ndarray) -> Tuple[Dict, Dict, Dict]:
    """
    Create sequences for all four temporal scenarios.
    
    Parameters
    ----------
    X_train_scaled : np.ndarray
        Normalized training features
    X_val_scaled : np.ndarray
        Normalized validation features
    X_test_scaled : np.ndarray
        Normalized test features
    
    Returns
    -------
    tuple
        (train_sequences, val_sequences, test_sequences) - each is a dict
    """
    print("\n" + "=" * 60)
    print("MULTI-SCENARIO SEQUENCE CONSTRUCTION")
    print("=" * 60)
    
    train_sequences = {}
    val_sequences = {}
    test_sequences = {}
    
    for scenario_id, config in DataConfig.SCENARIOS.items():
        weeks = config['weeks']
        
        train_sequences[scenario_id] = create_sequences(X_train_scaled, weeks)
        val_sequences[scenario_id] = create_sequences(X_val_scaled, weeks)
        test_sequences[scenario_id] = create_sequences(X_test_scaled, weeks)
        
        print(f"{scenario_id} ({config['name']}):")
        print(f"  Train: {train_sequences[scenario_id].shape}")
        print(f"  Val:   {val_sequences[scenario_id].shape}")
        print(f"  Test:  {test_sequences[scenario_id].shape}")
    
    return train_sequences, val_sequences, test_sequences


def verify_temporal_ordering(sequences: Dict[str, np.ndarray],
                            y_labels: np.ndarray,
                            feature_cols: List[str]) -> None:
    """
    Verify that temporal ordering is preserved in sequences.
    
    Parameters
    ----------
    sequences : dict
        Dictionary of scenario to sequence arrays
    y_labels : np.ndarray
        Label array
    feature_cols : list
        List of feature names
    """
    print("\n" + "=" * 60)
    print("TEMPORAL ORDERING VERIFICATION")
    print("=" * 60)
    print("Checking NDVI progression:")
    
    ndvi_idx = 11
    sample_idx = 100
    
    for scenario_id in ['S2', 'S3', 'S4']:
        seq = sequences[scenario_id][sample_idx]
        ndvi_values = [seq[t, ndvi_idx] for t in range(seq.shape[0])]
        
        print(f"\n{scenario_id} - Sample {sample_idx} "
              f"(Crop: {DataConfig.CROP_MAPPING[y_labels[sample_idx]]}):")
        for t, ndvi in enumerate(ndvi_values):
            print(f"  Week {t+1}: NDVI = {ndvi:.4f}")


def print_scenario_summary(train_seq: Dict,
                          val_seq: Dict,
                          test_seq: Dict) -> None:
    """
    Print comprehensive summary table of all scenarios.
    
    Parameters
    ----------
    train_seq : dict
        Training sequences
    val_seq : dict
        Validation sequences
    test_seq : dict
        Test sequences
    """
    summary_data = []
    
    for scenario_id, config in DataConfig.SCENARIOS.items():
        summary_data.append({
            'Scenario': scenario_id,
            'Period': config['name'],
            'Timesteps': config['weeks'],
            'Features/Step': DataConfig.FEATURES_PER_WEEK,
            'Total Features': config['weeks'] * DataConfig.FEATURES_PER_WEEK,
            'Train Shape': str(train_seq[scenario_id].shape),
            'Val Shape': str(val_seq[scenario_id].shape),
            'Test Shape': str(test_seq[scenario_id].shape)
        })
    
    summary_df = pd.DataFrame(summary_data)
    print("\n" + "=" * 60)
    print("MULTI-SCENARIO SUMMARY")
    print("=" * 60)
    print(summary_df.to_string(index=False))