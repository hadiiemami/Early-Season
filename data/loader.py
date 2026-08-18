"""
Data loading utilities for multi-year crop datasets.
"""

import pandas as pd
from pathlib import Path
from typing import Dict

from config.paths import DATASET_DIR
from config.model_config import DataConfig


def load_annual_datasets() -> Dict[int, pd.DataFrame]:
    """
    Load all yearly datasets and verify consistency.
    
    Returns
    -------
    dict
        Dictionary mapping years to dataframes
    """
    datasets = {}
    first_year_cols = None
    
    print("Loading annual datasets...")
    for year in DataConfig.YEARS:
        file_path = Path(DATASET_DIR) / f"{year}.csv"
        
        if not file_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {file_path}")
        
        datasets[year] = pd.read_csv(file_path)
        
        print(f"  {year}: {datasets[year].shape[0]:,} samples, "
              f"{datasets[year].shape[1]} features")
        
        if first_year_cols is None:
            first_year_cols = set(datasets[year].columns)
        else:
            if first_year_cols != set(datasets[year].columns):
                print(f"  Warning: Column mismatch detected in {year}")
    
    return datasets


def check_data_quality(datasets: Dict[int, pd.DataFrame]) -> None:
    """
    Perform basic quality checks across all datasets.
    
    Parameters
    ----------
    datasets : dict
        Dictionary of year to dataframe mappings
    """
    print("\n" + "=" * 60)
    print("DATA QUALITY ASSESSMENT")
    print("=" * 60)
    
    for year, df in datasets.items():
        missing = df.isnull().sum().sum()
        duplicates = df.duplicated().sum()
        print(f"{year}:")
        print(f"  Missing values: {missing}")
        print(f"  Duplicate rows: {duplicates}")


def analyze_class_distribution(datasets: Dict[int, pd.DataFrame]) -> Dict[int, pd.Series]:
    """
    Calculate class distribution across all years.
    
    Parameters
    ----------
    datasets : dict
        Dictionary of year to dataframe mappings
    
    Returns
    -------
    dict
        Class counts per year
    """
    distribution = {}
    for year, df in datasets.items():
        distribution[year] = df['crop'].value_counts().sort_index()
    return distribution


def combine_datasets(datasets: Dict[int, pd.DataFrame]) -> pd.DataFrame:
    """
    Combine all yearly datasets into single dataframe.
    
    Parameters
    ----------
    datasets : dict
        Dictionary of year to dataframe mappings
    
    Returns
    -------
    pd.DataFrame
        Combined dataset
    """
    all_data = pd.concat([datasets[year] for year in DataConfig.YEARS], 
                         ignore_index=True)
    print(f"\nCombined dataset: {all_data.shape[0]:,} samples, "
          f"{all_data.shape[1]} features")
    return all_data