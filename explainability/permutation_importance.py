"""
Permutation Feature Importance
Calculate feature importance by permutation
Exports data for R visualization
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import tensorflow as tf
from sklearn.metrics import accuracy_score


class PermutationImportanceAnalyzer:
    """
    Permutation-based feature importance analysis
    
    Analyzes:
    - Feature importance by permutation
    - Temporal feature importance
    - Per-scenario importance patterns
    - Feature importance rankings
    
    All results exported to CSV for R visualization
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize permutation importance analyzer
        
        Parameters:
        - config: Configuration dictionary
        """
        self.config = config
        self.feature_names = config['feature_names']
        self.scenarios = config['scenarios']
        self.n_features = len(self.feature_names)
        self.results = {}
    
    def calculate_importance(
        self,
        model: tf.keras.Model,
        X: np.ndarray,
        y: np.ndarray,
        model_name: str,
        scenario_id: str,
        n_repeats: int = 10,
        sample_size: Optional[int] = 1000
    ) -> pd.DataFrame:
        """
        Calculate permutation importance for all features
        
        Parameters:
        - model: Trained model
        - X: Input data (samples, timesteps, features)
        - y: True labels
        - model_name: Model identifier
        - scenario_id: Scenario identifier
        - n_repeats: Number of permutation repeats
        - sample_size: Number of samples to use (for speed)
        
        Returns:
        - DataFrame with feature importance scores
        """
        
        print(f"  Calculating permutation importance...")
        
        # Sample data if needed
        if sample_size and sample_size < len(y):
            indices = np.random.choice(len(y), sample_size, replace=False)
            X = X[indices]
            y = y[indices]
        
        # Baseline accuracy
        baseline_pred = model.predict(X, verbose=0)
        baseline_acc = accuracy_score(y, np.argmax(baseline_pred, axis=1))
        
        print(f"    Baseline accuracy: {baseline_acc:.4f}")
        print(f"    Testing {self.n_features} features with {n_repeats} repeats...")
        
        importance_data = []
        
        for feature_idx in range(self.n_features):
            feature_importance_scores = []
            
            for repeat in range(n_repeats):
                # Permute this feature across all timesteps
                X_permuted = X.copy()
                
                for t in range(X.shape[1]):
                    np.random.shuffle(X_permuted[:, t, feature_idx])
                
                # Calculate new accuracy
                permuted_pred = model.predict(X_permuted, verbose=0)
                permuted_acc = accuracy_score(y, np.argmax(permuted_pred, axis=1))
                
                # Importance = drop in accuracy
                importance = baseline_acc - permuted_acc
                feature_importance_scores.append(importance)
            
            # Store results
            importance_data.append({
                'model': model_name,
                'scenario': scenario_id,
                'feature_idx': feature_idx,
                'feature_name': self.feature_names[feature_idx],
                'mean_importance': float(np.mean(feature_importance_scores)),
                'std_importance': float(np.std(feature_importance_scores)),
                'min_importance': float(np.min(feature_importance_scores)),
                'max_importance': float(np.max(feature_importance_scores)),
                'baseline_accuracy': float(baseline_acc),
                'n_repeats': n_repeats
            })
            
            if (feature_idx + 1) % 3 == 0:
                print(f"      Processed {feature_idx + 1}/{self.n_features} features")
        
        df = pd.DataFrame(importance_data)
        
        # Add ranking
        df = df.sort_values('mean_importance', ascending=False).reset_index(drop=True)
        df['rank'] = range(1, len(df) + 1)
        
        print(f"    ✓ Permutation importance calculated")
        
        return df
    
    def calculate_temporal_importance(
        self,
        model: tf.keras.Model,
        X: np.ndarray,
        y: np.ndarray,
        model_name: str,
        scenario_id: str,
        sample_size: Optional[int] = 1000
    ) -> pd.DataFrame:
        """
        Calculate importance of each temporal window by ablation
        
        Parameters:
        - model: Trained model
        - X: Input data
        - y: True labels
        - model_name: Model identifier
        - scenario_id: Scenario identifier
        - sample_size: Number of samples to use
        
        Returns:
        - DataFrame with temporal importance scores
        """
        
        print(f"  Calculating temporal window importance...")
        
        # Sample data if needed
        if sample_size and sample_size < len(y):
            indices = np.random.choice(len(y), sample_size, replace=False)
            X = X[indices]
            y = y[indices]
        
        n_timesteps = X.shape[1]
        
        # Baseline accuracy
        baseline_pred = model.predict(X, verbose=0)
        baseline_acc = accuracy_score(y, np.argmax(baseline_pred, axis=1))
        
        print(f"    Baseline accuracy: {baseline_acc:.4f}")
        
        temporal_data = []
        
        for t in range(n_timesteps):
            # Ablate this timestep (set to zero)
            X_ablated = X.copy()
            X_ablated[:, t, :] = 0
            
            # Calculate accuracy
            ablated_pred = model.predict(X_ablated, verbose=0)
            ablated_acc = accuracy_score(y, np.argmax(ablated_pred, axis=1))
            
            # Importance = drop in accuracy
            importance = baseline_acc - ablated_acc
            
            temporal_data.append({
                'model': model_name,
                'scenario': scenario_id,
                'timestep': t + 1,
                'timestep_label': f'W{t+1}',
                'importance': float(importance),
                'ablated_accuracy': float(ablated_acc),
                'baseline_accuracy': float(baseline_acc)
            })
            
            print(f"      Window {t+1}: Importance = {importance:.4f}")
        
        return pd.DataFrame(temporal_data)
    
    def compare_importance_across_scenarios(
        self,
        results: Dict[str, pd.DataFrame]
    ) -> pd.DataFrame:
        """
        Compare feature importance across scenarios
        
        Parameters:
        - results: Dictionary mapping scenario_id to importance DataFrame
        
        Returns:
        - DataFrame with cross-scenario comparison
        """
        
        comparison_data = []
        
        for feature_name in self.feature_names:
            feature_comparison = {
                'feature_name': feature_name
            }
            
            for scenario_id, df in results.items():
                feature_row = df[df['feature_name'] == feature_name]
                if not feature_row.empty:
                    model = feature_row['model'].iloc[0]
                    feature_comparison['model'] = model
                    feature_comparison[f'importance_{scenario_id}'] = feature_row['mean_importance'].iloc[0]
                    feature_comparison[f'rank_{scenario_id}'] = int(feature_row['rank'].iloc[0])
            
            comparison_data.append(feature_comparison)
        
        return pd.DataFrame(comparison_data)
    
    def identify_stable_features(
        self,
        results: Dict[str, pd.DataFrame],
        top_n: int = 5
    ) -> pd.DataFrame:
        """
        Identify features that are consistently important across scenarios
        
        Parameters:
        - results: Dictionary with importance results
        - top_n: Consider top N features in each scenario
        
        Returns:
        - DataFrame with stability analysis
        """
        
        feature_appearances = {name: 0 for name in self.feature_names}
        feature_avg_rank = {name: [] for name in self.feature_names}
        
        for scenario_id, df in results.items():
            top_features = df.nsmallest(top_n, 'rank')
            
            for _, row in top_features.iterrows():
                feature_name = row['feature_name']
                feature_appearances[feature_name] += 1
                feature_avg_rank[feature_name].append(row['rank'])
        
        stability_data = []
        
        for feature_name in self.feature_names:
            stability_data.append({
                'feature_name': feature_name,
                'appearances_in_top': feature_appearances[feature_name],
                'stability_score': feature_appearances[feature_name] / len(results),
                'avg_rank': np.mean(feature_avg_rank[feature_name]) if feature_avg_rank[feature_name] else self.n_features,
                'rank_std': np.std(feature_avg_rank[feature_name]) if len(feature_avg_rank[feature_name]) > 1 else 0
            })
        
        df = pd.DataFrame(stability_data)
        df = df.sort_values('stability_score', ascending=False).reset_index(drop=True)
        
        return df
    
    def export_to_csv(self, output_dir: Path, results: Dict[str, Any]):
        """
        Export permutation importance to CSV files
        
        Parameters:
        - output_dir: Output directory
        - results: Dictionary with all importance results
        """
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nExporting permutation importance to: {output_dir}")
        
        # 1. Feature importance (all scenarios)
        if 'feature_importance' in results:
            all_importance = []
            for key, df in results['feature_importance'].items():
                all_importance.append(df)
            
            importance_df = pd.concat(all_importance, ignore_index=True)
            importance_path = output_dir / 'permutation_feature_importance.csv'
            importance_df.to_csv(importance_path, index=False)
            print(f"  ✓ Saved: permutation_feature_importance.csv")
        
        # 2. Temporal importance
        if 'temporal_importance' in results:
            all_temporal = []
            for key, df in results['temporal_importance'].items():
                all_temporal.append(df)
            
            temporal_df = pd.concat(all_temporal, ignore_index=True)
            temporal_path = output_dir / 'permutation_temporal_importance.csv'
            temporal_df.to_csv(temporal_path, index=False)
            print(f"  ✓ Saved: permutation_temporal_importance.csv")
        
        # 3. Cross-scenario comparison
        if 'scenario_comparison' in results:
            comparison_df = results['scenario_comparison']
            comparison_path = output_dir / 'permutation_scenario_comparison.csv'
            comparison_df.to_csv(comparison_path, index=False)
            print(f"  ✓ Saved: permutation_scenario_comparison.csv")
        
        # 4. Stable features
        if 'stable_features' in results:
            stable_df = results['stable_features']
            stable_path = output_dir / 'permutation_stable_features.csv'
            stable_df.to_csv(stable_path, index=False)
            print(f"  ✓ Saved: permutation_stable_features.csv")
        
        print(f"\n✓ Permutation importance exported successfully")