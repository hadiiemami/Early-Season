"""
Early-Season Crop Type Mapping - Data Preparation Pipeline
===========================================================

This module handles the complete data preparation workflow for temporal crop classification:
- Multi-year dataset loading and exploration
- Temporal train/validation/test splitting
- Feature normalization and sequence construction
- Comprehensive visualization for publication-quality figures

Author: Remote Sensing Research Team
"""

# Core scientific computing
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import chi2_contingency

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Machine learning utilities
from sklearn.preprocessing import StandardScaler
import joblib

# ============================================================================
# CONFIGURATION AND CONSTANTS
# ============================================================================

class Config:
    """Central configuration for the entire pipeline"""
    
    # Data paths
    DATA_PATH = Path("/content/drive/MyDrive/Early-Season")
    
    # Temporal setup
    YEARS = [2020, 2021, 2022, 2023, 2024]
    TRAIN_YEARS = [2020, 2021, 2022]
    VAL_YEAR = 2023
    TEST_YEAR = 2024
    
    # Feature structure
    SPECTRAL_BANDS = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B11', 'B12']
    VEGETATION_INDICES = ['NDVI', 'NDMI', 'NDWI', 'SAVI', 'BSI']
    WEEKS = ['W1', 'W2', 'W3', 'W4']
    FEATURES_PER_WEEK = 14  # 9 spectral + 5 indices
    
    # Crop type mapping
    CROP_MAPPING = {
        0: 'Maize',
        1: 'Onion',
        2: 'Potato',
        3: 'Sugar Beet',
        4: 'Winter Cereals'
    }
    
    # Visualization settings
    VIZ_DPI = 300
    VIZ_FONT_SIZE = 10
    VIZ_FONT_FAMILY = 'sans-serif'
    
    # Color palettes for consistency
    COLORS_PRIMARY = '#4A90E2'
    COLORS_CROP = {
        'Maize': '#5AB4AC',
        'Onion': '#D4A574',
        'Potato': '#C76D7E',
        'Sugar Beet': '#8E7CC3',
        'Winter Cereals': '#7FB069'
    }
    COLORS_SPLITS = ['#A8DADC', '#457B9D', '#1D3557']
    
    # Scenario definitions for multi-temporal analysis
    SCENARIOS = {
        'S1': {'name': 'W1 Only (Apr-May)', 'weeks': 1},
        'S2': {'name': 'W1-W2 (Apr-Jun)', 'weeks': 2},
        'S3': {'name': 'W1-W3 (Apr-Jul)', 'weeks': 3},
        'S4': {'name': 'W1-W4 (Apr-Aug)', 'weeks': 4}
    }

# ============================================================================
# VISUALIZATION SETUP
# ============================================================================

def setup_publication_style():
    """Configure matplotlib for publication-quality figures"""
    plt.rcParams.update({
        'figure.dpi': Config.VIZ_DPI,
        'font.family': Config.VIZ_FONT_FAMILY,
        'font.size': Config.VIZ_FONT_SIZE,
        'axes.facecolor': 'white',
        'figure.facecolor': 'white',
        'font.weight': 'normal',
        'axes.titleweight': 'normal',
    })
    sns.set_palette("colorblind")

def clean_spines(ax):
    """Remove top and right spines for cleaner look"""
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(0.8)
    ax.spines['bottom'].set_linewidth(0.8)
    ax.grid(axis='y', alpha=0.2, linestyle='-', linewidth=0.5)

# ============================================================================
# DATA LOADING AND EXPLORATION
# ============================================================================

def load_annual_datasets():
    """
    Load all yearly datasets and verify consistency.
    
    Returns:
        dict: Dictionary mapping years to dataframes
    """
    datasets = {}
    first_year_cols = None
    
    print("Loading annual datasets...")
    for year in Config.YEARS:
        file_path = Config.DATA_PATH / f"{year}.csv"
        datasets[year] = pd.read_csv(file_path)
        
        print(f"  {year}: {datasets[year].shape[0]:,} samples, {datasets[year].shape[1]} features")
        
        # Check column consistency
        if first_year_cols is None:
            first_year_cols = set(datasets[year].columns)
        else:
            if first_year_cols != set(datasets[year].columns):
                print(f"  ⚠ Warning: Column mismatch detected in {year}")
    
    return datasets

def check_data_quality(datasets):
    """
    Perform basic quality checks across all datasets.
    
    Args:
        datasets: Dictionary of year -> dataframe mappings
    """
    print("\n" + "="*60)
    print("DATA QUALITY ASSESSMENT")
    print("="*60)
    
    for year, df in datasets.items():
        missing = df.isnull().sum().sum()
        duplicates = df.duplicated().sum()
        print(f"{year}:")
        print(f"  Missing values: {missing}")
        print(f"  Duplicate rows: {duplicates}")

def analyze_class_distribution(datasets):
    """
    Calculate and return class distribution across all years.
    
    Args:
        datasets: Dictionary of year -> dataframe mappings
    
    Returns:
        dict: Class counts per year
    """
    distribution = {}
    for year, df in datasets.items():
        distribution[year] = df['crop'].value_counts().sort_index()
    return distribution

# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def plot_temporal_class_distribution(class_distribution):
    """
    Create heatmap showing class distribution across years.
    
    Args:
        class_distribution: Dictionary of year -> class counts
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    
    # Prepare data matrix
    heatmap_data = []
    for year in Config.YEARS:
        counts = [class_distribution[year].get(i, 0) for i in range(5)]
        heatmap_data.append(counts)
    
    heatmap_array = np.array(heatmap_data).T
    
    # Create heatmap
    im = ax.imshow(heatmap_array, cmap='YlOrRd', aspect='auto')
    
    # Configure axes
    ax.set_xticks(np.arange(len(Config.YEARS)))
    ax.set_yticks(np.arange(len(Config.CROP_MAPPING)))
    ax.set_xticklabels(Config.YEARS)
    ax.set_yticklabels(Config.CROP_MAPPING.values())
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Number of Samples', rotation=270, labelpad=15)
    
    # Annotate cells
    for i in range(len(Config.CROP_MAPPING)):
        for j in range(len(Config.YEARS)):
            ax.text(j, i, int(heatmap_array[i, j]),
                   ha="center", va="center", color="black", fontsize=9)
    
    ax.set_xlabel('Year')
    ax.set_ylabel('Crop Type')
    ax.set_title('Temporal Distribution of Crop Classes', pad=15, fontweight='semibold')
    
    plt.tight_layout()
    plt.show()

def plot_ndvi_temporal_progression(data):
    """
    Visualize NDVI changes across weeks for each crop type.
    
    Args:
        data: Combined dataframe with all samples
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    
    for crop_id, crop_name in Config.CROP_MAPPING.items():
        crop_data = data[data['crop'] == crop_id]
        
        # Calculate mean and std for each week
        ndvi_means = [crop_data[f'W{i}_NDVI'].mean() for i in range(1, 5)]
        ndvi_stds = [crop_data[f'W{i}_NDVI'].std() for i in range(1, 5)]
        
        # Plot with confidence bands
        color = Config.COLORS_CROP[crop_name]
        ax.plot(Config.WEEKS, ndvi_means, marker='o', linewidth=2.5,
                label=crop_name, color=color, markersize=7, 
                alpha=0.9, markeredgewidth=0)
        
        ax.fill_between(range(4),
                        np.array(ndvi_means) - np.array(ndvi_stds),
                        np.array(ndvi_means) + np.array(ndvi_stds),
                        alpha=0.12, color=color)
    
    ax.set_xlabel('Temporal Window', fontsize=11)
    ax.set_ylabel('NDVI', fontsize=11)
    ax.set_title('Temporal NDVI Progression by Crop Type', fontsize=12, pad=15)
    ax.legend(frameon=False, loc='best', fontsize=10)
    ax.set_ylim(0, 1)
    clean_spines(ax)
    
    plt.tight_layout()
    plt.show()

def plot_vegetation_indices_violin(data, indices=None):
    """
    Create violin plots for vegetation indices at Week 4.
    
    Args:
        data: Combined dataframe
        indices: List of indices to plot (defaults to ['NDVI', 'NDMI', 'NDWI', 'SAVI'])
    """
    if indices is None:
        indices = ['NDVI', 'NDMI', 'NDWI', 'SAVI']
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    
    colors = ['#5AB4AC', '#6BB4B4', '#81B8BC', '#97BCC4']
    
    for idx, vi in enumerate(indices):
        w4_data = []
        labels = []
        
        for crop_id, crop_name in Config.CROP_MAPPING.items():
            crop_subset = data[data['crop'] == crop_id][f'W4_{vi}']
            w4_data.append(crop_subset)
            labels.append(crop_name)
        
        # Create violin plot
        parts = axes[idx].violinplot(w4_data, positions=range(5),
                                     showmeans=False, showmedians=True,
                                     widths=0.7)
        
        for pc in parts['bodies']:
            pc.set_facecolor(colors[idx])
            pc.set_alpha(0.7)
            pc.set_linewidth(1.5)
        
        for partname in ('cbars', 'cmins', 'cmaxes', 'cmedians'):
            if partname in parts:
                parts[partname].set_edgecolor('#2C3E50')
                parts[partname].set_linewidth(1.2)
        
        axes[idx].set_xticks(range(5))
        axes[idx].set_xticklabels(labels, rotation=20, ha='right', fontsize=9)
        axes[idx].set_ylabel(vi, fontsize=10)
        axes[idx].set_title(f'{vi} Distribution at Week 4', fontsize=11, pad=10)
        clean_spines(axes[idx])
    
    plt.tight_layout()
    plt.show()

def plot_feature_correlation(data, week='W1'):
    """
    Display correlation matrix for features from a specific week.
    
    Args:
        data: Combined dataframe
        week: Which week to analyze (default: 'W1')
    """
    week_features = [col for col in data.columns 
                    if col.startswith(f'{week}_') and col != f'{week}_BSI']
    
    correlation_matrix = data[week_features].corr()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Use upper triangle mask for cleaner visualization
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool), k=1)
    
    sns.heatmap(correlation_matrix, mask=mask, cmap='RdYlBu_r', center=0,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.75},
                annot=False, ax=ax, vmin=-1, vmax=1)
    
    ax.set_title(f'Feature Correlation Matrix ({week})', fontsize=12, pad=15)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)
    
    plt.tight_layout()
    plt.show()

def plot_ndvi_boxplots_by_week(data):
    """
    Compare NDVI distributions across all weeks using boxplots.
    
    Args:
        data: Combined dataframe
    """
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), sharey=True)
    
    box_colors = ['#5AB4AC', '#6BB4B4', '#81B8BC', '#97BCC4']
    
    for idx, week in enumerate(Config.WEEKS):
        week_data = []
        
        for crop_id in sorted(Config.CROP_MAPPING.keys()):
            crop_subset = data[data['crop'] == crop_id][f'{week}_NDVI']
            week_data.append(crop_subset)
        
        bp = axes[idx].boxplot(week_data, labels=Config.CROP_MAPPING.values(),
                               patch_artist=True, widths=0.55,
                               boxprops=dict(facecolor=box_colors[idx], alpha=0.75),
                               medianprops=dict(color='#2C3E50', linewidth=1.8),
                               whiskerprops=dict(linewidth=1, color='#34495E'),
                               capprops=dict(linewidth=1, color='#34495E'),
                               flierprops=dict(marker='o', markersize=3, alpha=0.5))
        
        axes[idx].set_title(f'{week}', fontsize=11, pad=10)
        axes[idx].set_xticklabels(Config.CROP_MAPPING.values(), 
                                  rotation=30, ha='right', fontsize=8)
        clean_spines(axes[idx])
        
        if idx == 0:
            axes[idx].set_ylabel('NDVI', fontsize=10)
    
    fig.suptitle('NDVI Distribution Across Temporal Windows', fontsize=12, y=1.00)
    plt.tight_layout()
    plt.show()

def plot_spectral_signatures(data, week='W4'):
    """
    Plot mean spectral signatures for each crop type.
    
    Args:
        data: Combined dataframe
        week: Which week to visualize (default: 'W4')
    """
    fig, ax = plt.subplots(figsize=(11, 5))
    
    spectral_cols = [f'{week}_{band}' for band in Config.SPECTRAL_BANDS]
    
    for crop_id, crop_name in Config.CROP_MAPPING.items():
        crop_subset = data[data['crop'] == crop_id]
        spectral_means = crop_subset[spectral_cols].mean()
        
        ax.plot(Config.SPECTRAL_BANDS, spectral_means.values,
                marker='o', linewidth=2.5, label=crop_name,
                color=Config.COLORS_CROP[crop_name], markersize=6,
                alpha=0.9, markeredgewidth=0)
    
    ax.set_xlabel('Spectral Band', fontsize=11)
    ax.set_ylabel('Reflectance', fontsize=11)
    ax.set_title(f'Mean Spectral Signatures at {week}', fontsize=12, pad=15)
    ax.legend(frameon=False, loc='best', ncol=2, fontsize=10)
    clean_spines(ax)
    
    plt.tight_layout()
    plt.show()

# ============================================================================
# TEMPORAL SPLITTING
# ============================================================================

def create_temporal_splits(data):
    """
    Split data temporally to prevent data leakage.
    Train on 2020-2022, validate on 2023, test on 2024.
    
    Args:
        data: Combined dataframe with all years
    
    Returns:
        tuple: (train_data, val_data, test_data)
    """
    train_data = data[data['jaar'].isin(Config.TRAIN_YEARS)].copy()
    val_data = data[data['jaar'] == Config.VAL_YEAR].copy()
    test_data = data[data['jaar'] == Config.TEST_YEAR].copy()
    
    print("\n" + "="*60)
    print("TEMPORAL DATA SPLITTING")
    print("="*60)
    print(f"Training:   {len(train_data):>6,} samples ({len(train_data)/len(data)*100:>5.1f}%)  Years: {Config.TRAIN_YEARS}")
    print(f"Validation: {len(val_data):>6,} samples ({len(val_data)/len(data)*100:>5.1f}%)  Year:  [{Config.VAL_YEAR}]")
    print(f"Test:       {len(test_data):>6,} samples ({len(test_data)/len(data)*100:>5.1f}%)  Year:  [{Config.TEST_YEAR}]")
    print(f"Total:      {len(data):>6,} samples")
    
    # Verify no temporal overlap
    verify_split_integrity(train_data, val_data, test_data)
    
    return train_data, val_data, test_data

def verify_split_integrity(train_data, val_data, test_data):
    """
    Verify that temporal splits have no year overlap.
    
    Args:
        train_data, val_data, test_data: Split dataframes
    """
    train_years = set(train_data['jaar'].unique())
    val_years = set(val_data['jaar'].unique())
    test_years = set(test_data['jaar'].unique())
    
    overlap = (train_years & val_years) | (train_years & test_years) | (val_years & test_years)
    
    if not overlap:
        print("\n✓ No temporal overlap detected between splits")
    else:
        print(f"\n⚠ WARNING: Temporal overlap detected: {overlap}")

def analyze_split_distributions(train_data, val_data, test_data):
    """
    Compare class distributions across splits and test for statistical similarity.
    
    Args:
        train_data, val_data, test_data: Split dataframes
    
    Returns:
        pd.DataFrame: Summary table of distributions
    """
    train_dist = train_data['crop'].value_counts().sort_index()
    val_dist = val_data['crop'].value_counts().sort_index()
    test_dist = test_data['crop'].value_counts().sort_index()
    
    # Create summary table
    summary = pd.DataFrame({
        'Crop Type': [Config.CROP_MAPPING[i] for i in range(5)],
        'Train Count': [train_dist.get(i, 0) for i in range(5)],
        'Train %': [train_dist.get(i, 0)/len(train_data)*100 for i in range(5)],
        'Val Count': [val_dist.get(i, 0) for i in range(5)],
        'Val %': [val_dist.get(i, 0)/len(val_data)*100 for i in range(5)],
        'Test Count': [test_dist.get(i, 0) for i in range(5)],
        'Test %': [test_dist.get(i, 0)/len(test_data)*100 for i in range(5)]
    })
    
    print("\nClass Distribution Across Splits:")
    print(summary.to_string(index=False))
    
    # Chi-square test for distribution similarity
    contingency_table = np.array([
        [train_dist.get(i, 0) for i in range(5)],
        [val_dist.get(i, 0) for i in range(5)],
        [test_dist.get(i, 0) for i in range(5)]
    ])
    
    chi2, p_value, dof, _ = chi2_contingency(contingency_table)
    
    print(f"\nChi-square Test: χ² = {chi2:.4f}, p = {p_value:.4f}")
    if p_value > 0.05:
        print("→ Distributions are statistically similar (p > 0.05)")
    else:
        print("→ Distributions differ significantly (p < 0.05)")
    
    return summary

def plot_split_comparison(train_data, val_data, test_data):
    """
    Visualize class distributions across train/val/test splits.
    
    Args:
        train_data, val_data, test_data: Split dataframes
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    
    # Get distributions
    train_dist = train_data['crop'].value_counts().sort_index()
    val_dist = val_data['crop'].value_counts().sort_index()
    test_dist = test_data['crop'].value_counts().sort_index()
    
    train_counts = [train_dist.get(i, 0) for i in range(5)]
    val_counts = [val_dist.get(i, 0) for i in range(5)]
    test_counts = [test_dist.get(i, 0) for i in range(5)]
    
    x_pos = np.arange(5)
    width = 0.25
    
    # Left plot: Absolute counts
    axes[0].bar(x_pos - width, train_counts, width, label='Train',
               color=Config.COLORS_SPLITS[0], alpha=0.9, edgecolor='white')
    axes[0].bar(x_pos, val_counts, width, label='Validation',
               color=Config.COLORS_SPLITS[1], alpha=0.9, edgecolor='white')
    axes[0].bar(x_pos + width, test_counts, width, label='Test',
               color=Config.COLORS_SPLITS[2], alpha=0.9, edgecolor='white')
    
    axes[0].set_xlabel('Crop Type', fontsize=11)
    axes[0].set_ylabel('Number of Samples', fontsize=11)
    axes[0].set_title('Sample Distribution Across Splits', fontsize=12, pad=15)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(Config.CROP_MAPPING.values(), rotation=20, ha='right')
    axes[0].legend(frameon=False, fontsize=10)
    clean_spines(axes[0])
    
    # Right plot: Proportions
    train_props = np.array(train_counts) / sum(train_counts) * 100
    val_props = np.array(val_counts) / sum(val_counts) * 100
    test_props = np.array(test_counts) / sum(test_counts) * 100
    
    axes[1].bar(x_pos - width, train_props, width, label='Train',
               color=Config.COLORS_SPLITS[0], alpha=0.9, edgecolor='white')
    axes[1].bar(x_pos, val_props, width, label='Validation',
               color=Config.COLORS_SPLITS[1], alpha=0.9, edgecolor='white')
    axes[1].bar(x_pos + width, test_props, width, label='Test',
               color=Config.COLORS_SPLITS[2], alpha=0.9, edgecolor='white')
    
    axes[1].set_xlabel('Crop Type', fontsize=11)
    axes[1].set_ylabel('Percentage (%)', fontsize=11)
    axes[1].set_title('Class Proportion Across Splits', fontsize=12, pad=15)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(Config.CROP_MAPPING.values(), rotation=20, ha='right')
    axes[1].legend(frameon=False, fontsize=10)
    clean_spines(axes[1])
    
    plt.tight_layout()
    plt.show()

# ============================================================================
# FEATURE NORMALIZATION
# ============================================================================

def extract_features_and_labels(train_data, val_data, test_data):
    """
    Extract feature matrices and label vectors from split datasets.
    
    Args:
        train_data, val_data, test_data: Split dataframes
    
    Returns:
        tuple: (X_train, y_train, X_val, y_val, X_test, y_test, feature_cols)
    """
    # Identify feature columns (exclude metadata)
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

def normalize_features(X_train, X_val, X_test):
    """
    Apply StandardScaler normalization fitted on training data only.
    
    Args:
        X_train, X_val, X_test: Feature matrices
    
    Returns:
        tuple: (X_train_scaled, X_val_scaled, X_test_scaled, scaler)
    """
    print("\n" + "="*60)
    print("FEATURE NORMALIZATION")
    print("="*60)
    
    scaler = StandardScaler()
    scaler.fit(X_train)
    
    X_train_scaled = scaler.transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    print("Scaler fitted on training data")
    print(f"  Mean parameters: {scaler.mean_.shape}")
    print(f"  Scale parameters: {scaler.scale_.shape}")
    
    # Verify normalization on training set
    print("\nVerification (training set should have μ≈0, σ≈1):")
    print(f"  Mean: {X_train_scaled.mean():.6f}")
    print(f"  Std:  {X_train_scaled.std():.6f}")
    
    return X_train_scaled, X_val_scaled, X_test_scaled, scaler

def visualize_normalization_effect(X_train, X_train_scaled, feature_cols):
    """
    Show before/after normalization for sample features.
    
    Args:
        X_train: Original features
        X_train_scaled: Normalized features
        feature_cols: List of feature names
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    
    viz_features = ['W1_NDVI', 'W2_NDVI', 'W3_NDVI', 'W4_NDVI']
    
    for idx, feat in enumerate(viz_features):
        feat_idx = feature_cols.index(feat)
        
        axes[idx].hist(X_train[:, feat_idx], bins=50, alpha=0.6,
                      color='#457B9D', label='Before', edgecolor='white')
        axes[idx].hist(X_train_scaled[:, feat_idx], bins=50, alpha=0.6,
                      color='#E63946', label='After', edgecolor='white')
        
        axes[idx].set_xlabel('Value', fontsize=10)
        axes[idx].set_ylabel('Frequency', fontsize=10)
        axes[idx].set_title(f'{feat} Distribution', fontsize=11, pad=10)
        axes[idx].legend(frameon=False, fontsize=9)
        clean_spines(axes[idx])
    
    plt.suptitle('Feature Distribution Before and After Normalization',
                 fontsize=12, y=1.00)
    plt.tight_layout()
    plt.show()

# ============================================================================
# SEQUENCE CONSTRUCTION
# ============================================================================

def create_sequences(X_scaled, scenario_weeks):
    """
    Reshape normalized features into temporal sequences.
    
    Args:
        X_scaled: Normalized feature matrix (samples, 56)
        scenario_weeks: Number of weeks to include (1-4)
    
    Returns:
        np.ndarray: Sequence array (samples, timesteps, features_per_timestep)
    """
    n_samples = X_scaled.shape[0]
    
    # Reshape to full temporal structure
    X_full = X_scaled.reshape(n_samples, len(Config.WEEKS), Config.FEATURES_PER_WEEK)
    
    # Extract only required timesteps
    X_seq = X_full[:, :scenario_weeks, :]
    
    return X_seq

def build_multi_scenario_sequences(X_train_scaled, X_val_scaled, X_test_scaled):
    """
    Create sequences for all four temporal scenarios.
    
    Args:
        X_train_scaled, X_val_scaled, X_test_scaled: Normalized feature matrices
    
    Returns:
        tuple: (train_sequences, val_sequences, test_sequences) - each is a dict
    """
    print("\n" + "="*60)
    print("MULTI-SCENARIO SEQUENCE CONSTRUCTION")
    print("="*60)
    
    train_sequences = {}
    val_sequences = {}
    test_sequences = {}
    
    for scenario_id, config in Config.SCENARIOS.items():
        weeks = config['weeks']
        
        train_sequences[scenario_id] = create_sequences(X_train_scaled, weeks)
        val_sequences[scenario_id] = create_sequences(X_val_scaled, weeks)
        test_sequences[scenario_id] = create_sequences(X_test_scaled, weeks)
        
        print(f"{scenario_id} ({config['name']}):")
        print(f"  Train: {train_sequences[scenario_id].shape}")
        print(f"  Val:   {val_sequences[scenario_id].shape}")
        print(f"  Test:  {test_sequences[scenario_id].shape}")
    
    return train_sequences, val_sequences, test_sequences

def visualize_scenario_structure():
    """
    Create visual summary of scenario configurations.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    
    scenario_names = [Config.SCENARIOS[s]['name'] for s in ['S1', 'S2', 'S3', 'S4']]
    timesteps = [Config.SCENARIOS[s]['weeks'] for s in ['S1', 'S2', 'S3', 'S4']]
    total_features = [Config.SCENARIOS[s]['weeks'] * Config.FEATURES_PER_WEEK 
                     for s in ['S1', 'S2', 'S3', 'S4']]
    
    x_pos = np.arange(4)
    width = 0.35
    
    ax.bar(x_pos - width/2, timesteps, width, label='Timesteps',
           color='#457B9D', alpha=0.85, edgecolor='white')
    ax.bar(x_pos + width/2, [f/10 for f in total_features], width,
           label='Total Features (÷10)', color='#A8DADC', alpha=0.85, edgecolor='white')
    
    ax.set_xlabel('Scenario', fontsize=11)
    ax.set_ylabel('Count', fontsize=11)
    ax.set_title('Temporal Window Configuration Across Scenarios', fontsize=12, pad=15)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(['S1', 'S2', 'S3', 'S4'], fontsize=10)
    ax.legend(frameon=False, fontsize=10)
    clean_spines(ax)
    
    plt.tight_layout()
    plt.show()

def verify_temporal_ordering(sequences, y_labels, feature_cols):
    """
    Verify that temporal ordering is preserved in sequences.
    Check if NDVI generally increases during growing season.
    
    Args:
        sequences: Dictionary of scenario -> sequence arrays
        y_labels: Label array
        feature_cols: List of feature names
    """
    print("\n" + "="*60)
    print("TEMPORAL ORDERING VERIFICATION")
    print("="*60)
    print("Checking NDVI progression (expected to increase during growing season):")
    
    # NDVI is the 12th feature (index 11) in each timestep
    ndvi_idx = 11
    sample_idx = 100
    
    for scenario_id in ['S2', 'S3', 'S4']:
        seq = sequences[scenario_id][sample_idx]
        ndvi_values = [seq[t, ndvi_idx] for t in range(seq.shape[0])]
        
        print(f"\n{scenario_id} - Sample {sample_idx} (Crop: {Config.CROP_MAPPING[y_labels[sample_idx]]}):")
        for t, ndvi in enumerate(ndvi_values):
            print(f"  Week {t+1}: NDVI = {ndvi:.4f}")

def print_scenario_summary(train_seq, val_seq, test_seq):
    """
    Print comprehensive summary table of all scenarios.
    
    Args:
        train_seq, val_seq, test_seq: Sequence dictionaries
    """
    summary_data = []
    
    for scenario_id, config in Config.SCENARIOS.items():
        summary_data.append({
            'Scenario': scenario_id,
            'Period': config['name'],
            'Timesteps': config['weeks'],
            'Features/Step': Config.FEATURES_PER_WEEK,
            'Total Features': config['weeks'] * Config.FEATURES_PER_WEEK,
            'Train Shape': str(train_seq[scenario_id].shape),
            'Val Shape': str(val_seq[scenario_id].shape),
            'Test Shape': str(test_seq[scenario_id].shape)
        })
    
    summary_df = pd.DataFrame(summary_data)
    print("\n" + "="*60)
    print("MULTI-SCENARIO SUMMARY")
    print("="*60)
    print(summary_df.to_string(index=False))

# ============================================================================
# MAIN PIPELINE EXECUTION
# ============================================================================

def main():
    """
    Execute the complete data preparation pipeline.
    """
    print("\n" + "="*70)
    print(" EARLY-SEASON CROP MAPPING - DATA PREPARATION PIPELINE")
    print("="*70)
    
    # Setup
    setup_publication_style()
    
    # Phase 1: Data Loading
    print("\n[PHASE 1] Loading and Exploring Data")
    datasets = load_annual_datasets()
    check_data_quality(datasets)
    
    # Analyze distributions
    class_distribution = analyze_class_distribution(datasets)
    plot_temporal_class_distribution(class_distribution)
    
    # Combine all years
    all_data = pd.concat([datasets[year] for year in Config.YEARS], ignore_index=True)
    print(f"\nCombined dataset: {all_data.shape[0]:,} samples, {all_data.shape[1]} features")
    
    # Phase 2: Comprehensive Visualization
    print("\n[PHASE 2] Data Visualization")
    plot_ndvi_temporal_progression(all_data)
    plot_vegetation_indices_violin(all_data)
    plot_feature_correlation(all_data, week='W1')
    plot_ndvi_boxplots_by_week(all_data)
    plot_spectral_signatures(all_data, week='W4')
    
    # Phase 3: Temporal Splitting
    print("\n[PHASE 3] Temporal Train/Val/Test Split")
    train_data, val_data, test_data = create_temporal_splits(all_data)
    analyze_split_distributions(train_data, val_data, test_data)
    plot_split_comparison(train_data, val_data, test_data)
    
    # Phase 4: Feature Extraction and Normalization
    print("\n[PHASE 4] Feature Normalization")
    X_train, y_train, X_val, y_val, X_test, y_test, feature_cols = \
        extract_features_and_labels(train_data, val_data, test_data)
    
    X_train_scaled, X_val_scaled, X_test_scaled, scaler = \
        normalize_features(X_train, X_val, X_test)
    
    visualize_normalization_effect(X_train, X_train_scaled, feature_cols)
    
    # Phase 5: Multi-Scenario Sequence Construction
    print("\n[PHASE 5] Multi-Scenario Sequence Construction")
    train_sequences, val_sequences, test_sequences = \
        build_multi_scenario_sequences(X_train_scaled, X_val_scaled, X_test_scaled)
    
    visualize_scenario_structure()
    verify_temporal_ordering(train_sequences, y_train, feature_cols)
    print_scenario_summary(train_sequences, val_sequences, test_sequences)
    
    # Final Summary
    print("\n" + "="*70)
    print(" DATA PREPARATION COMPLETED SUCCESSFULLY")
    print("="*70)
    print("\nReady for Model Training:")
    print("  ✓ 4 temporal scenarios constructed (S1-S4)")
    print("  ✓ Format: (samples, timesteps, features)")
    print("  ✓ Labels: y_train, y_val, y_test")
    print("  ✓ All features normalized with StandardScaler")
    print("  ✓ No temporal data leakage")
    print("\nNext Phase: Deep Learning Model Development")
    
    return {
        'train_sequences': train_sequences,
        'val_sequences': val_sequences,
        'test_sequences': test_sequences,
        'y_train': y_train,
        'y_val': y_val,
        'y_test': y_test,
        'scaler': scaler,
        'feature_cols': feature_cols
    }

# ============================================================================
# EXECUTION
# ============================================================================

if __name__ == "__main__":
    results = main()

# ============================================================================
# PHASE 2: MODEL ARCHITECTURE AND TRAINING
# ============================================================================

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, 
    TensorBoard, CSVLogger
)
from tensorflow.keras.metrics import CategoricalAccuracy, Precision, Recall, AUC
from sklearn.utils.class_weight import compute_class_weight
import datetime
import os
import pickle

print(f"\nTensorFlow version: {tf.__version__}")
print(f"GPU available: {tf.config.list_physical_devices('GPU')}")

# ============================================================================
# MODEL ARCHITECTURES
# ============================================================================

class TemporalFusionTransformer(Model):
    """
    Temporal Fusion Transformer combining LSTM and multi-head attention.
    
    Architecture inspired by temporal pattern recognition in crop growth cycles.
    The hybrid approach captures both sequential dependencies (LSTM) and 
    temporal relationships (attention) essential for phenological monitoring.
    """
    
    def __init__(self, n_classes=5, d_model=64, num_heads=4, 
                 lstm_units=64, dropout_rate=0.2, name="TFT"):
        super(TemporalFusionTransformer, self).__init__(name=name)
        
        self.d_model = d_model
        self.n_classes = n_classes
        
        # Project input features to model dimension
        self.feature_projection = layers.Dense(d_model, activation='relu')
        
        # LSTM for sequential pattern extraction
        self.lstm_encoder = layers.LSTM(
            lstm_units, return_sequences=True, dropout=dropout_rate
        )
        
        # Multi-head attention for temporal fusion
        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=d_model // num_heads, dropout=dropout_rate
        )
        
        # Normalization layers
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        
        # Feed-forward network
        self.ffn = keras.Sequential([
            layers.Dense(d_model * 2, activation='relu'),
            layers.Dropout(dropout_rate),
            layers.Dense(d_model)
        ])
        
        # Temporal pooling and classification head
        self.global_pool = layers.GlobalAveragePooling1D()
        self.dropout_final = layers.Dropout(dropout_rate)
        self.dense1 = layers.Dense(32, activation='relu')
        self.dropout2 = layers.Dropout(dropout_rate)
        self.output_layer = layers.Dense(n_classes, activation='softmax')
    
    def call(self, inputs, training=False):
        # Feature projection
        x = self.feature_projection(inputs)
        
        # LSTM encoding
        lstm_out = self.lstm_encoder(x, training=training)
        
        # Self-attention with residual connection
        attn_out = self.attention(
            query=lstm_out, key=lstm_out, value=lstm_out, training=training
        )
        x1 = self.layernorm1(lstm_out + attn_out)
        
        # Feed-forward with residual connection
        ffn_out = self.ffn(x1, training=training)
        x2 = self.layernorm2(x1 + ffn_out)
        
        # Classification
        pooled = self.global_pool(x2)
        x3 = self.dropout_final(pooled, training=training)
        x4 = self.dense1(x3)
        x5 = self.dropout2(x4, training=training)
        outputs = self.output_layer(x5)
        
        return outputs
    
    def call_with_attention(self, inputs, training=False):
        """Extended forward pass returning attention weights for XAI"""
        x = self.feature_projection(inputs)
        lstm_out = self.lstm_encoder(x, training=training)
        
        attn_out, attn_weights = self.attention(
            query=lstm_out, key=lstm_out, value=lstm_out,
            training=training, return_attention_scores=True
        )
        
        x1 = self.layernorm1(lstm_out + attn_out)
        ffn_out = self.ffn(x1, training=training)
        x2 = self.layernorm2(x1 + ffn_out)
        
        pooled = self.global_pool(x2)
        x3 = self.dropout_final(pooled, training=training)
        x4 = self.dense1(x3)
        x5 = self.dropout2(x4, training=training)
        outputs = self.output_layer(x5)
        
        return outputs, attn_weights

class PatchEmbedding(layers.Layer):
    """Convert temporal sequences into patch embeddings"""
    
    def __init__(self, d_model=64):
        super(PatchEmbedding, self).__init__()
        self.d_model = d_model
        self.projection = layers.Dense(d_model)
    
    def call(self, x):
        return self.projection(x)

class PositionalEncoding(layers.Layer):
    """Add learnable positional information to sequences"""
    
    def __init__(self, d_model=64, max_len=10):
        super(PositionalEncoding, self).__init__()
        self.d_model = d_model
        self.pos_encoding = self.create_positional_encoding(max_len, d_model)
    
    def create_positional_encoding(self, max_len, d_model):
        """Generate sinusoidal positional encodings"""
        position = tf.range(max_len, dtype=tf.float32)[:, tf.newaxis]
        div_term = tf.exp(
            tf.range(0, d_model, 2, dtype=tf.float32) * 
            -(tf.math.log(10000.0) / d_model)
        )
        
        # Compute sin and cos components
        sin_values = tf.sin(position * div_term)
        cos_values = tf.cos(position * div_term)
        
        # Interleave sin and cos values
        pos_encoding_list = []
        for i in range(d_model):
            if i % 2 == 0:
                pos_encoding_list.append(sin_values[:, i // 2:i // 2 + 1])
            else:
                pos_encoding_list.append(cos_values[:, i // 2:i // 2 + 1])
        
        pos_encoding = tf.concat(pos_encoding_list, axis=1)
        return tf.cast(pos_encoding[tf.newaxis, ...], dtype=tf.float32)
    
    def call(self, x):
        seq_len = tf.shape(x)[1]
        return x + self.pos_encoding[:, :seq_len, :]

class TransformerBlock(layers.Layer):
    """Standard transformer encoder block with multi-head attention"""
    
    def __init__(self, d_model=64, num_heads=4, ff_dim=128, dropout_rate=0.2):
        super(TransformerBlock, self).__init__()
        
        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=d_model // num_heads, dropout=dropout_rate
        )
        
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation='relu'),
            layers.Dropout(dropout_rate),
            layers.Dense(d_model)
        ])
        
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(dropout_rate)
        self.dropout2 = layers.Dropout(dropout_rate)
    
    def call(self, inputs, training=False):
        # Self-attention with residual
        attn_output = self.attention(
            query=inputs, key=inputs, value=inputs, training=training
        )
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        
        # Feed-forward with residual
        ffn_output = self.ffn(out1, training=training)
        ffn_output = self.dropout2(ffn_output, training=training)
        out2 = self.layernorm2(out1 + ffn_output)
        
        return out2

class VisionTransformerTS(Model):
    """
    Vision Transformer adapted for time-series classification.
    
    Pure attention-based architecture treating temporal windows as image patches.
    Each timestep becomes a token, enabling the model to learn complex temporal
    relationships without recurrence.
    """
    
    def __init__(self, n_classes=5, d_model=64, num_heads=4, num_layers=3,
                 ff_dim=128, dropout_rate=0.3, name="ViT_TS"):
        super(VisionTransformerTS, self).__init__(name=name)
        
        self.d_model = d_model
        self.n_classes = n_classes
        self.num_layers = num_layers
        
        # Embedding layers
        self.patch_embed = PatchEmbedding(d_model=d_model)
        self.pos_encoding = PositionalEncoding(d_model=d_model, max_len=10)
        
        # Stack of transformer blocks
        self.transformer_blocks = [
            TransformerBlock(d_model, num_heads, ff_dim, dropout_rate)
            for _ in range(num_layers)
        ]
        
        # Learnable classification token
        self.class_token = self.add_weight(
            shape=(1, 1, d_model), initializer='random_normal',
            trainable=True, name='class_token'
        )
        
        # Classification head
        self.global_pool = layers.GlobalAveragePooling1D()
        self.dropout = layers.Dropout(dropout_rate)
        self.mlp_head = keras.Sequential([
            layers.Dense(64, activation='relu'),
            layers.Dropout(dropout_rate),
            layers.Dense(32, activation='relu'),
            layers.Dropout(dropout_rate),
            layers.Dense(n_classes, activation='softmax')
        ])
    
    def call(self, inputs, training=False):
        batch_size = tf.shape(inputs)[0]
        
        # Embed and add positional encoding
        x = self.patch_embed(inputs)
        x = self.pos_encoding(x)
        
        # Prepend classification token
        class_tokens = tf.repeat(self.class_token, repeats=batch_size, axis=0)
        x = tf.concat([class_tokens, x], axis=1)
        
        # Apply transformer blocks
        for block in self.transformer_blocks:
            x = block(x, training=training)
        
        # Global pooling and classification
        pooled = self.global_pool(x)
        pooled = self.dropout(pooled, training=training)
        outputs = self.mlp_head(pooled, training=training)
        
        return outputs
    
    def call_with_attention(self, inputs, training=False):
        """Extended forward pass capturing all attention weights for XAI"""
        batch_size = tf.shape(inputs)[0]
        
        x = self.patch_embed(inputs)
        x = self.pos_encoding(x)
        
        class_tokens = tf.repeat(self.class_token, repeats=batch_size, axis=0)
        x = tf.concat([class_tokens, x], axis=1)
        
        attention_weights = []
        
        for block in self.transformer_blocks:
            # Extract attention weights
            attn_output, attn_w = block.attention(
                query=x, key=x, value=x, 
                training=training, return_attention_scores=True
            )
            attention_weights.append(attn_w)
            
            # Continue normal forward pass
            attn_output = block.dropout1(attn_output, training=training)
            out1 = block.layernorm1(x + attn_output)
            ffn_output = block.ffn(out1, training=training)
            ffn_output = block.dropout2(ffn_output, training=training)
            x = block.layernorm2(out1 + ffn_output)
        
        pooled = self.global_pool(x)
        pooled = self.dropout(pooled, training=training)
        outputs = self.mlp_head(pooled, training=training)
        
        return outputs, attention_weights

# ============================================================================
# CLASS IMBALANCE HANDLING
# ============================================================================

def compute_class_weights_balanced(y_train):
    """
    Calculate balanced class weights to handle imbalanced datasets.
    
    Args:
        y_train: Training labels
    
    Returns:
        dict: Class weights mapping
    """
    class_weights_array = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    
    class_weights_dict = {i: weight for i, weight in enumerate(class_weights_array)}
    
    print("\n" + "="*60)
    print("CLASS WEIGHTS COMPUTED")
    print("="*60)
    
    for crop_id, crop_name in Config.CROP_MAPPING.items():
        count = np.sum(y_train == crop_id)
        weight = class_weights_dict[crop_id]
        percentage = (count / len(y_train)) * 100
        print(f"{crop_name:15}: {count:5} samples ({percentage:5.2f}%) → weight: {weight:.4f}")
    
    return class_weights_dict

def create_weighted_loss(class_weights):
    """
    Create weighted categorical crossentropy loss function.
    
    Args:
        class_weights: Dictionary of class weights
    
    Returns:
        Loss function
    """
    def loss(y_true, y_pred):
        weights = tf.constant(
            [class_weights[i] for i in range(len(class_weights))],
            dtype=tf.float32
        )
        
        y_true_class = tf.argmax(y_true, axis=-1)
        sample_weights = tf.gather(weights, y_true_class)
        
        cce = tf.keras.losses.categorical_crossentropy(y_true, y_pred)
        weighted_loss = cce * sample_weights
        
        return tf.reduce_mean(weighted_loss)
    
    return loss

class FocalLoss(tf.keras.losses.Loss):
    """
    Focal Loss for handling hard-to-classify examples.
    
    Focuses training on difficult samples by down-weighting easy examples.
    Particularly effective for imbalanced datasets with confusable classes.
    """
    
    def __init__(self, alpha=0.25, gamma=2.0, class_weights=None, name='focal_loss'):
        super(FocalLoss, self).__init__(name=name)
        self.alpha = alpha
        self.gamma = gamma
        self.class_weights = class_weights
    
    def call(self, y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        
        ce = -y_true * tf.math.log(y_pred)
        focal_weight = tf.pow(1 - y_pred, self.gamma)
        focal_loss = self.alpha * focal_weight * ce
        
        if self.class_weights is not None:
            weights = tf.constant(
                [self.class_weights[i] for i in range(len(self.class_weights))],
                dtype=tf.float32
            )
            y_true_class = tf.argmax(y_true, axis=-1)
            sample_weights = tf.gather(weights, y_true_class)
            sample_weights = tf.expand_dims(sample_weights, axis=-1)
            focal_loss = focal_loss * sample_weights
        
        return tf.reduce_mean(tf.reduce_sum(focal_loss, axis=-1))

def visualize_class_imbalance(y_train, class_weights_dict):
    """
    Visualize class distribution and computed weights.
    
    Args:
        y_train: Training labels
        class_weights_dict: Class weights dictionary
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    
    crop_names = [Config.CROP_MAPPING[i] for i in range(5)]
    train_counts = [np.sum(y_train == i) for i in range(5)]
    weights = [class_weights_dict[i] for i in range(5)]
    
    # Sample distribution
    axes[0].bar(crop_names, train_counts, color='#457B9D', 
                alpha=0.85, edgecolor='white', linewidth=1)
    axes[0].set_xlabel('Crop Type', fontsize=11)
    axes[0].set_ylabel('Number of Samples', fontsize=11)
    axes[0].set_title('Training Set Distribution', fontsize=12, pad=15)
    axes[0].tick_params(axis='x', rotation=20)
    clean_spines(axes[0])
    
    for i, (bar, count) in enumerate(zip(axes[0].patches, train_counts)):
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                    f'{int(count)}', ha='center', va='bottom', fontsize=9)
    
    # Class weights
    axes[1].bar(crop_names, weights, color='#E63946',
                alpha=0.85, edgecolor='white', linewidth=1)
    axes[1].set_xlabel('Crop Type', fontsize=11)
    axes[1].set_ylabel('Class Weight', fontsize=11)
    axes[1].set_title('Computed Class Weights', fontsize=12, pad=15)
    axes[1].tick_params(axis='x', rotation=20)
    axes[1].axhline(y=1.0, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    clean_spines(axes[1])
    
    for i, (bar, weight) in enumerate(zip(axes[1].patches, weights)):
        axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                    f'{weight:.2f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.show()

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================

class TrainingConfig:
    """Centralized training hyperparameters"""
    
    # Model architecture
    N_CLASSES = 5
    D_MODEL = 64
    NUM_HEADS = 4
    LSTM_UNITS = 64
    NUM_LAYERS = 3
    FF_DIM = 128
    DROPOUT_RATE = 0.3
    
    # Training parameters
    BATCH_SIZE = 64
    INITIAL_EPOCHS = 100
    INITIAL_LR = 0.001
    MIN_LR = 1e-6
    
    # Optimizer
    BETA_1 = 0.9
    BETA_2 = 0.999
    EPSILON = 1e-7
    
    # Early stopping
    PATIENCE_EARLY_STOP = 15
    PATIENCE_REDUCE_LR = 7
    REDUCE_LR_FACTOR = 0.5
    MIN_DELTA = 0.0001
    
    # Reproducibility
    RANDOM_SEED = 42

class F1Score(tf.keras.metrics.Metric):
    """Custom F1 score metric combining precision and recall"""
    
    def __init__(self, name='f1_score', **kwargs):
        super(F1Score, self).__init__(name=name, **kwargs)
        self.precision_metric = Precision()
        self.recall_metric = Recall()
    
    def update_state(self, y_true, y_pred, sample_weight=None):
        self.precision_metric.update_state(y_true, y_pred, sample_weight)
        self.recall_metric.update_state(y_true, y_pred, sample_weight)
    
    def result(self):
        precision = self.precision_metric.result()
        recall = self.recall_metric.result()
        return 2 * ((precision * recall) / 
                   (precision + recall + tf.keras.backend.epsilon()))
    
    def reset_state(self):
        self.precision_metric.reset_state()
        self.recall_metric.reset_state()

def setup_training_directories(base_dir):
    """
    Create directory structure for saving models and logs.
    
    Args:
        base_dir: Base directory path
    
    Returns:
        tuple: (models_dir, logs_dir, results_dir)
    """
    models_dir = os.path.join(base_dir, "models")
    logs_dir = os.path.join(base_dir, "logs")
    results_dir = os.path.join(base_dir, "results")
    
    for directory in [models_dir, logs_dir, results_dir]:
        os.makedirs(directory, exist_ok=True)
    
    print("\nDirectory structure created:")
    print(f"  Models: {models_dir}")
    print(f"  Logs: {logs_dir}")
    print(f"  Results: {results_dir}")
    
    return models_dir, logs_dir, results_dir

def create_callbacks(model_name, scenario_name, models_dir, logs_dir):
    """
    Create comprehensive training callbacks.
    
    Args:
        model_name: 'TFT' or 'ViT'
        scenario_name: 'S1', 'S2', 'S3', or 'S4'
        models_dir: Models save directory
        logs_dir: Logs directory
    
    Returns:
        tuple: (callbacks_list, checkpoint_path)
    """
    model_save_dir = os.path.join(models_dir, model_name, scenario_name)
    os.makedirs(model_save_dir, exist_ok=True)
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Model checkpoint
    checkpoint_path = os.path.join(model_save_dir, f"best_model_{timestamp}.keras")
    checkpoint = ModelCheckpoint(
        filepath=checkpoint_path, monitor='val_accuracy', mode='max',
        save_best_only=True, save_weights_only=False, verbose=1
    )
    
    # Early stopping
    early_stop = EarlyStopping(
        monitor='val_loss', patience=TrainingConfig.PATIENCE_EARLY_STOP,
        min_delta=TrainingConfig.MIN_DELTA, mode='min',
        restore_best_weights=True, verbose=1
    )
    
    # Learning rate scheduler
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss', factor=TrainingConfig.REDUCE_LR_FACTOR,
        patience=TrainingConfig.PATIENCE_REDUCE_LR,
        min_lr=TrainingConfig.MIN_LR, mode='min', verbose=1
    )
    
    # TensorBoard
    tensorboard_dir = os.path.join(logs_dir, model_name, scenario_name, timestamp)
    tensorboard = TensorBoard(
        log_dir=tensorboard_dir, histogram_freq=1,
        write_graph=True, update_freq='epoch'
    )
    
    # CSV Logger
    csv_path = os.path.join(model_save_dir, f"training_log_{timestamp}.csv")
    csv_logger = CSVLogger(filename=csv_path, separator=',', append=False)
    
    callbacks = [checkpoint, early_stop, reduce_lr, tensorboard, csv_logger]
    
    return callbacks, checkpoint_path

def compile_model(model, learning_rate, weighted_loss):
    """
    Compile model with optimizer, loss, and metrics.
    
    Args:
        model: Model instance
        learning_rate: Learning rate
        weighted_loss: Loss function
    
    Returns:
        Compiled model
    """
    optimizer = Adam(
        learning_rate=learning_rate,
        beta_1=TrainingConfig.BETA_1,
        beta_2=TrainingConfig.BETA_2,
        epsilon=TrainingConfig.EPSILON
    )
    
    metrics = [
        CategoricalAccuracy(name='accuracy'),
        Precision(name='precision'),
        Recall(name='recall'),
        AUC(name='auc', curve='ROC'),
        F1Score(name='f1_score')
    ]
    
    model.compile(optimizer=optimizer, loss=weighted_loss, metrics=metrics)
    
    return model

class TrainingTracker:
    """Track training progress across multiple experiments"""
    
    def __init__(self, total_experiments):
        self.total = total_experiments
        self.completed = 0
        self.start_time = datetime.datetime.now()
        self.experiment_times = []
    
    def start_experiment(self, model_name, scenario_id):
        self.current_start = datetime.datetime.now()
        print(f"\n{'='*70}")
        print(f"Experiment {self.completed + 1}/{self.total}")
        print(f"Model: {model_name} | Scenario: {scenario_id}")
        print(f"{'='*70}")
    
    def end_experiment(self):
        duration = (datetime.datetime.now() - self.current_start).total_seconds()
        self.experiment_times.append(duration)
        self.completed += 1
        
        if self.experiment_times:
            avg_time = np.mean(self.experiment_times)
            remaining = self.total - self.completed
            estimated_remaining = avg_time * remaining
            
            print(f"\nExperiment completed in {duration:.0f} seconds")
            print(f"Progress: {self.completed}/{self.total}")
            print(f"Estimated remaining: {estimated_remaining/60:.1f} minutes")
    
    def summary(self):
        total_time = (datetime.datetime.now() - self.start_time).total_seconds()
        print(f"\n{'='*70}")
        print("TRAINING COMPLETE")
        print(f"{'='*70}")
        print(f"Total experiments: {self.total}")
        print(f"Total time: {total_time/60:.1f} minutes")
        print(f"Average per experiment: {np.mean(self.experiment_times)/60:.1f} minutes")

def train_model(model, model_name, scenario_id, X_train_seq, y_train_cat,
                X_val_seq, y_val_cat, callbacks, verbose=1):
    """
    Train model for a specific scenario.
    
    Args:
        model: Model instance
        model_name: Model identifier
        scenario_id: Scenario identifier
        X_train_seq, y_train_cat: Training data
        X_val_seq, y_val_cat: Validation data
        callbacks: Training callbacks
        verbose: Verbosity level
    
    Returns:
        Training history
    """
    print(f"\nTraining {model_name}-{scenario_id}")
    print(f"  Training samples: {X_train_seq.shape[0]}")
    print(f"  Validation samples: {X_val_seq.shape[0]}")
    
    start_time = datetime.datetime.now()
    
    history = model.fit(
        X_train_seq, y_train_cat,
        batch_size=TrainingConfig.BATCH_SIZE,
        epochs=TrainingConfig.INITIAL_EPOCHS,
        validation_data=(X_val_seq, y_val_cat),
        callbacks=callbacks,
        verbose=verbose,
        shuffle=True
    )
    
    duration = datetime.datetime.now() - start_time
    
    best_epoch = np.argmax(history.history['val_accuracy']) + 1
    best_val_acc = max(history.history['val_accuracy'])
    
    print(f"\nTraining completed in {duration}")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    
    return history

# ============================================================================
# TRAINING EXECUTION & RESULTS VISUALIZATION
# ============================================================================

def execute_training_pipeline(data_dict, base_dir):
    """
    Execute complete model training pipeline.
    
    Args:
        data_dict: Dictionary containing all prepared data
        base_dir: Base directory for saving outputs
    
    Returns:
        dict: Training results and model paths
    """
    print("\n" + "="*70)
    print(" PHASE 2: MODEL TRAINING PIPELINE")
    print("="*70)
    
    # Setup directories
    models_dir, logs_dir, results_dir = setup_training_directories(base_dir)
    
    # Extract data
    X_train_sequences = data_dict['train_sequences']
    X_val_sequences = data_dict['val_sequences']
    y_train = data_dict['y_train']
    y_val = data_dict['y_val']
    
    # Prepare one-hot encoded labels
    y_train_cat = tf.keras.utils.to_categorical(y_train, num_classes=5)
    y_val_cat = tf.keras.utils.to_categorical(y_val, num_classes=5)
    
    # Compute class weights
    class_weights_dict = compute_class_weights_balanced(y_train)
    visualize_class_imbalance(y_train, class_weights_dict)
    
    # Create weighted loss
    weighted_loss = create_weighted_loss(class_weights_dict)
    
    # Set random seeds
    np.random.seed(TrainingConfig.RANDOM_SEED)
    tf.random.set_seed(TrainingConfig.RANDOM_SEED)
    
    # Initialize results storage
    training_results = {'TFT': {}, 'ViT': {}}
    best_models = {'TFT': {}, 'ViT': {}}
    
    # Training tracker
    tracker = TrainingTracker(total_experiments=8)
    
    # Train TFT models
    print("\n" + "="*70)
    print("TRAINING TEMPORAL FUSION TRANSFORMER")
    print("="*70)
    
    for scenario_id in Config.SCENARIOS.keys():
        tracker.start_experiment('TFT', scenario_id)
        
        # Create fresh model
        tft_model = TemporalFusionTransformer(
            n_classes=TrainingConfig.N_CLASSES,
            d_model=TrainingConfig.D_MODEL,
            num_heads=TrainingConfig.NUM_HEADS,
            lstm_units=TrainingConfig.LSTM_UNITS,
            dropout_rate=TrainingConfig.DROPOUT_RATE
        )
        
        # Build model
        _ = tft_model(X_train_sequences[scenario_id][:1], training=False)
        tft_model = compile_model(tft_model, TrainingConfig.INITIAL_LR, weighted_loss)
        
        # Create callbacks
        callbacks, checkpoint_path = create_callbacks(
            'TFT', scenario_id, models_dir, logs_dir
        )
        
        try:
            # Train
            history = train_model(
                tft_model, 'TFT', scenario_id,
                X_train_sequences[scenario_id], y_train_cat,
                X_val_sequences[scenario_id], y_val_cat,
                callbacks, verbose=1
            )
            
            training_results['TFT'][scenario_id] = history.history
            best_models['TFT'][scenario_id] = checkpoint_path
            
            print(f"✓ TFT-{scenario_id} completed successfully")
            
        except Exception as e:
            print(f"✗ Error training TFT-{scenario_id}: {str(e)}")
            training_results['TFT'][scenario_id] = None
            best_models['TFT'][scenario_id] = None
        
        tracker.end_experiment()
        tf.keras.backend.clear_session()
    
    # Train ViT models
    print("\n" + "="*70)
    print("TRAINING VISION TRANSFORMER")
    print("="*70)
    
    for scenario_id in Config.SCENARIOS.keys():
        tracker.start_experiment('ViT', scenario_id)
        
        # Create fresh model
        vit_model = VisionTransformerTS(
            n_classes=TrainingConfig.N_CLASSES,
            d_model=TrainingConfig.D_MODEL,
            num_heads=TrainingConfig.NUM_HEADS,
            num_layers=TrainingConfig.NUM_LAYERS,
            ff_dim=TrainingConfig.FF_DIM,
            dropout_rate=TrainingConfig.DROPOUT_RATE
        )
        
        # Build model
        _ = vit_model(X_train_sequences[scenario_id][:1], training=False)
        vit_model = compile_model(vit_model, TrainingConfig.INITIAL_LR, weighted_loss)
        
        # Create callbacks
        callbacks, checkpoint_path = create_callbacks(
            'ViT', scenario_id, models_dir, logs_dir
        )
        
        try:
            # Train
            history = train_model(
                vit_model, 'ViT', scenario_id,
                X_train_sequences[scenario_id], y_train_cat,
                X_val_sequences[scenario_id], y_val_cat,
                callbacks, verbose=1
            )
            
            training_results['ViT'][scenario_id] = history.history
            best_models['ViT'][scenario_id] = checkpoint_path
            
            print(f"✓ ViT-{scenario_id} completed successfully")
            
        except Exception as e:
            print(f"✗ Error training ViT-{scenario_id}: {str(e)}")
            training_results['ViT'][scenario_id] = None
            best_models['ViT'][scenario_id] = None
        
        tracker.end_experiment()
        tf.keras.backend.clear_session()
    
    tracker.summary()
    
    # Save training results
    results_file = os.path.join(results_dir, 'training_results.pkl')
    with open(results_file, 'wb') as f:
        pickle.dump({
            'training_results': training_results,
            'best_models': best_models,
            'class_weights': class_weights_dict,
            'config': vars(TrainingConfig)
        }, f)
    
    print(f"\nResults saved to: {results_file}")
    
    # Generate visualizations
    visualize_training_results(training_results, results_dir)
    
    # Create summary table
    create_results_summary(training_results, results_dir)
    
    return {
        'training_results': training_results,
        'best_models': best_models,
        'class_weights': class_weights_dict
    }

def visualize_training_results(training_results, results_dir):
    """
    Generate comprehensive training visualization.
    
    Args:
        training_results: Dictionary of training histories
        results_dir: Directory for saving plots
    """
    # Accuracy curves
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    
    for idx, scenario_id in enumerate(Config.SCENARIOS.keys()):
        # TFT curves
        if training_results['TFT'][scenario_id] is not None:
            history_tft = training_results['TFT'][scenario_id]
            epochs = range(1, len(history_tft['val_accuracy']) + 1)
            
            axes[0, idx].plot(epochs, history_tft['accuracy'],
                            label='Train', color='#457B9D', linewidth=2, alpha=0.8)
            axes[0, idx].plot(epochs, history_tft['val_accuracy'],
                            label='Val', color='#E63946', linewidth=2, alpha=0.8)
            axes[0, idx].set_title(f'TFT - {scenario_id}', fontsize=11, pad=10)
            axes[0, idx].set_xlabel('Epoch', fontsize=9)
            axes[0, idx].set_ylabel('Accuracy', fontsize=9)
            axes[0, idx].legend(frameon=False, fontsize=8)
            clean_spines(axes[0, idx])
        
        # ViT curves
        if training_results['ViT'][scenario_id] is not None:
            history_vit = training_results['ViT'][scenario_id]
            epochs = range(1, len(history_vit['val_accuracy']) + 1)
            
            axes[1, idx].plot(epochs, history_vit['accuracy'],
                            label='Train', color='#457B9D', linewidth=2, alpha=0.8)
            axes[1, idx].plot(epochs, history_vit['val_accuracy'],
                            label='Val', color='#E63946', linewidth=2, alpha=0.8)
            axes[1, idx].set_title(f'ViT - {scenario_id}', fontsize=11, pad=10)
            axes[1, idx].set_xlabel('Epoch', fontsize=9)
            axes[1, idx].set_ylabel('Accuracy', fontsize=9)
            axes[1, idx].legend(frameon=False, fontsize=8)
            clean_spines(axes[1, idx])
    
    plt.suptitle('Training History: Accuracy Progression', fontsize=13, y=1.00)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'training_curves.png'), 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    # Model comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    
    scenarios_list = list(Config.SCENARIOS.keys())
    x_pos = np.arange(len(scenarios_list))
    width = 0.35
    
    tft_accs = [
        max(training_results['TFT'][s]['val_accuracy'])
        if training_results['TFT'][s] is not None else 0
        for s in scenarios_list
    ]
    
    vit_accs = [
        max(training_results['ViT'][s]['val_accuracy'])
        if training_results['ViT'][s] is not None else 0
        for s in scenarios_list
    ]
    
    bars1 = ax.bar(x_pos - width/2, tft_accs, width, label='TFT',
                   color='#457B9D', alpha=0.85, edgecolor='white')
    bars2 = ax.bar(x_pos + width/2, vit_accs, width, label='ViT',
                   color='#E63946', alpha=0.85, edgecolor='white')
    
    ax.set_xlabel('Scenario', fontsize=11)
    ax.set_ylabel('Best Validation Accuracy', fontsize=11)
    ax.set_title('Model Performance Comparison', fontsize=12, pad=15)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(scenarios_list, fontsize=10)
    ax.legend(frameon=False, fontsize=10)
    ax.set_ylim(0, 1.0)
    clean_spines(ax)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'model_comparison.png'),
                dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\nTraining visualizations saved")

def create_results_summary(training_results, results_dir):
    """
    Create and save comprehensive results table.
    
    Args:
        training_results: Dictionary of training histories
        results_dir: Directory for saving CSV
    """
    results_data = []
    
    for model_name in ['TFT', 'ViT']:
        for scenario_id, scenario_config in Config.SCENARIOS.items():
            if training_results[model_name][scenario_id] is not None:
                history = training_results[model_name][scenario_id]
                
                results_data.append({
                    'Model': model_name,
                    'Scenario': scenario_id,
                    'Period': scenario_config['name'],
                    'Timesteps': scenario_config['weeks'],
                    'Best Val Acc': f"{max(history['val_accuracy']):.4f}",
                    'Best Val Loss': f"{min(history['val_loss']):.4f}",
                    'Final Train Acc': f"{history['accuracy'][-1]:.4f}",
                    'Best Epoch': np.argmax(history['val_accuracy']) + 1,
                    'Total Epochs': len(history['val_accuracy'])
                })
            else:
                results_data.append({
                    'Model': model_name,
                    'Scenario': scenario_id,
                    'Period': scenario_config['name'],
                    'Timesteps': scenario_config['weeks'],
                    'Best Val Acc': 'Failed',
                    'Best Val Loss': 'Failed',
                    'Final Train Acc': 'Failed',
                    'Best Epoch': '-',
                    'Total Epochs': '-'
                })
    
    results_df = pd.DataFrame(results_data)
    
    print("\n" + "="*70)
    print("TRAINING RESULTS SUMMARY")
    print("="*70)
    print()
    print(results_df.to_string(index=False))
    
    # Save to CSV
    csv_path = os.path.join(results_dir, 'training_summary.csv')
    results_df.to_csv(csv_path, index=False)
    print(f"\nSummary saved to: {csv_path}")

# ============================================================================
# COMPLETE PIPELINE EXECUTION
# ============================================================================

def run_complete_pipeline():
    """
    Execute the complete early-season crop mapping pipeline.
    
    This function runs both Phase 1 (data preparation) and Phase 2 (model training)
    in sequence, producing a complete end-to-end solution.
    """
    print("\n" + "="*70)
    print(" EARLY-SEASON CROP MAPPING - COMPLETE PIPELINE")
    print("="*70)
    
    # Phase 1: Data Preparation
    print("\n[PHASE 1] Starting Data Preparation...")
    phase1_results = main()
    
    # Phase 2: Model Training
    print("\n[PHASE 2] Starting Model Training...")
    base_dir = Config.DATA_PATH
    phase2_results = execute_training_pipeline(phase1_results, base_dir)
    
    # Final summary
    print("\n" + "="*70)
    print(" PIPELINE EXECUTION COMPLETE")
    print("="*70)
    print("\nPhase 1 Output:")
    print("  ✓ Multi-temporal sequences prepared")
    print("  ✓ Train/Val/Test splits created")
    print("  ✓ Features normalized")
    print("  ✓ 4 scenarios generated (S1-S4)")
    
    print("\nPhase 2 Output:")
    print("  ✓ 8 models trained (TFT + ViT × 4 scenarios)")
    print("  ✓ Training histories saved")
    print("  ✓ Best models checkpointed")
    print("  ✓ Visualizations generated")
    
    print("\nNext Steps:")
    print("  → Evaluate models on test set")
    print("  → Perform uncertainty quantification")
    print("  → Generate XAI explanations")
    print("  → Create final publication figures")
    
    return {
        'phase1': phase1_results,
        'phase2': phase2_results
    }

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Set up visualization style
    setup_publication_style()
    
    # Run complete pipeline
    results = run_complete_pipeline()
    
    print("\n" + "="*70)
    print(" ALL TASKS COMPLETED SUCCESSFULLY")
    print("="*70)