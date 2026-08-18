"""
Temporal data splitting utilities.
"""

import pandas as pd
import numpy as np
from typing import Tuple
from scipy.stats import chi2_contingency

from config.model_config import DataConfig


def create_temporal_splits(data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data temporally to prevent data leakage.
    Train on 2020-2022, validate on 2023, test on 2024.
    
    Parameters
    ----------
    data : pd.DataFrame
        Combined dataframe with all years
    
    Returns
    -------
    tuple
        (train_data, val_data, test_data)
    """
    train_data = data[data['jaar'].isin(DataConfig.TRAIN_YEARS)].copy()
    val_data = data[data['jaar'] == DataConfig.VAL_YEAR].copy()
    test_data = data[data['jaar'] == DataConfig.TEST_YEAR].copy()
    
    print("\n" + "=" * 60)
    print("TEMPORAL DATA SPLITTING")
    print("=" * 60)
    print(f"Training:   {len(train_data):>6,} samples "
          f"({len(train_data)/len(data)*100:>5.1f}%)  "
          f"Years: {DataConfig.TRAIN_YEARS}")
    print(f"Validation: {len(val_data):>6,} samples "
          f"({len(val_data)/len(data)*100:>5.1f}%)  "
          f"Year:  [{DataConfig.VAL_YEAR}]")
    print(f"Test:       {len(test_data):>6,} samples "
          f"({len(test_data)/len(data)*100:>5.1f}%)  "
          f"Year:  [{DataConfig.TEST_YEAR}]")
    print(f"Total:      {len(data):>6,} samples")
    
    verify_split_integrity(train_data, val_data, test_data)
    
    return train_data, val_data, test_data


def verify_split_integrity(train_data: pd.DataFrame, 
                          val_data: pd.DataFrame,
                          test_data: pd.DataFrame) -> None:
    """
    Verify that temporal splits have no year overlap.
    
    Parameters
    ----------
    train_data : pd.DataFrame
        Training split
    val_data : pd.DataFrame
        Validation split
    test_data : pd.DataFrame
        Test split
    """
    train_years = set(train_data['jaar'].unique())
    val_years = set(val_data['jaar'].unique())
    test_years = set(test_data['jaar'].unique())
    
    overlap = (train_years & val_years) | (train_years & test_years) | (val_years & test_years)
    
    if not overlap:
        print("\nNo temporal overlap detected between splits")
    else:
        print(f"\nWARNING: Temporal overlap detected: {overlap}")


def analyze_split_distributions(train_data: pd.DataFrame,
                               val_data: pd.DataFrame,
                               test_data: pd.DataFrame) -> pd.DataFrame:
    """
    Compare class distributions across splits and test for statistical similarity.
    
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
    pd.DataFrame
        Summary table of distributions
    """
    train_dist = train_data['crop'].value_counts().sort_index()
    val_dist = val_data['crop'].value_counts().sort_index()
    test_dist = test_data['crop'].value_counts().sort_index()
    
    summary = pd.DataFrame({
        'Crop Type': [DataConfig.CROP_MAPPING[i] for i in range(5)],
        'Train Count': [train_dist.get(i, 0) for i in range(5)],
        'Train %': [train_dist.get(i, 0)/len(train_data)*100 for i in range(5)],
        'Val Count': [val_dist.get(i, 0) for i in range(5)],
        'Val %': [val_dist.get(i, 0)/len(val_data)*100 for i in range(5)],
        'Test Count': [test_dist.get(i, 0) for i in range(5)],
        'Test %': [test_dist.get(i, 0)/len(test_data)*100 for i in range(5)]
    })
    
    print("\nClass Distribution Across Splits:")
    print(summary.to_string(index=False))
    
    contingency_table = np.array([
        [train_dist.get(i, 0) for i in range(5)],
        [val_dist.get(i, 0) for i in range(5)],
        [test_dist.get(i, 0) for i in range(5)]
    ])
    
    chi2, p_value, dof, _ = chi2_contingency(contingency_table)
    
    print(f"\nChi-square Test: chi2 = {chi2:.4f}, p = {p_value:.4f}")
    if p_value > 0.05:
        print("Distributions are statistically similar (p > 0.05)")
    else:
        print("Distributions differ significantly (p < 0.05)")
    
    return summary