"""
Temporal Window Analysis
Analyzes importance and contribution of temporal windows
Exports data for R visualization
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import tensorflow as tf
from sklearn.metrics import accuracy_score


class TemporalAnalyzer:
    """
    Temporal window importance analysis
    
    Analyzes:
    - Temporal window importance by ablation
    - Progressive accuracy (adding windows sequentially)
    - Critical windows identification
    - Temporal patterns across scenarios
    
    All results exported to CSV for R visualization
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize temporal analyzer
        
        Parameters:
        - config: Configuration dictionary
        """
        self.config = config
        self.crop_mapping = config['crop_mapping']
        self.scenarios = config['scenarios']
        self.n_classes = len(self.crop_mapping)
        self.results = {}
    
    def calculate_window_importance_ablation(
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
        
        Sets each window to zero and measures accuracy drop
        
        Parameters:
        - model: Trained model
        - X: Input data (samples, timesteps, features)
        - y: True labels
        - model_name: Model identifier
        - scenario_id: Scenario identifier
        - sample_size: Number of samples to use
        
        Returns:
        - DataFrame with window importance
        """
        
        print(f"  Calculating temporal window importance (ablation)...")
        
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
        
        importance_data = []
        
        for t in range(n_timesteps):
            # Ablate this timestep (set to zero)
            X_ablated = X.copy()
            X_ablated[:, t, :] = 0
            
            # Calculate accuracy
            ablated_pred = model.predict(X_ablated, verbose=0)
            ablated_acc = accuracy_score(y, np.argmax(ablated_pred, axis=1))
            
            # Importance = drop in accuracy
            importance = baseline_acc - ablated_acc
            
            importance_data.append({
                'model': model_name,
                'scenario': scenario_id,
                'timestep': t + 1,
                'timestep_label': f'W{t+1}',
                'method': 'ablation',
                'importance': float(importance),
                'ablated_accuracy': float(ablated_acc),
                'baseline_accuracy': float(baseline_acc),
                'relative_importance': float(importance / baseline_acc) if baseline_acc > 0 else 0
            })
            
            print(f"      Window {t+1}: Importance = {importance:.4f} (Acc: {ablated_acc:.4f})")
        
        return pd.DataFrame(importance_data)
    
    def calculate_progressive_accuracy(
        self,
        model: tf.keras.Model,
        X: np.ndarray,
        y: np.ndarray,
        model_name: str,
        scenario_id: str,
        sample_size: Optional[int] = 1000
    ) -> pd.DataFrame:
        """
        Calculate accuracy when progressively adding temporal windows
        
        Tests: W1 only, W1+W2, W1+W2+W3, etc.
        
        Parameters:
        - model: Trained model
        - X: Input data
        - y: True labels
        - model_name: Model identifier
        - scenario_id: Scenario identifier
        - sample_size: Number of samples to use
        
        Returns:
        - DataFrame with progressive accuracy
        """
        
        print(f"  Calculating progressive accuracy (cumulative windows)...")
        
        # Sample data if needed
        if sample_size and sample_size < len(y):
            indices = np.random.choice(len(y), sample_size, replace=False)
            X = X[indices]
            y = y[indices]
        
        n_timesteps = X.shape[1]
        
        progressive_data = []
        
        for n_windows in range(1, n_timesteps + 1):
            # Use only first n_windows
            X_progressive = X.copy()
            X_progressive[:, n_windows:, :] = 0  # Zero out later windows
            
            # Calculate accuracy
            prog_pred = model.predict(X_progressive, verbose=0)
            prog_acc = accuracy_score(y, np.argmax(prog_pred, axis=1))
            
            # Calculate improvement from previous
            if n_windows > 1:
                prev_acc = progressive_data[-1]['accuracy']
                improvement = prog_acc - prev_acc
            else:
                improvement = 0
            
            progressive_data.append({
                'model': model_name,
                'scenario': scenario_id,
                'n_windows': n_windows,
                'windows_used': ', '.join([f'W{i+1}' for i in range(n_windows)]),
                'accuracy': float(prog_acc),
                'improvement': float(improvement) if n_windows > 1 else None,
                'relative_to_full': float(prog_acc / max(p['accuracy'] for p in progressive_data + [{'accuracy': prog_acc}]))
            })
            
            print(f"      Using W1-W{n_windows}: Accuracy = {prog_acc:.4f}")
        
        return pd.DataFrame(progressive_data)
    
    def calculate_window_importance_permutation(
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
        Calculate window importance by permutation
        
        Permutes temporal order and measures impact
        
        Parameters:
        - model: Trained model
        - X: Input data
        - y: True labels
        - model_name: Model identifier
        - scenario_id: Scenario identifier
        - n_repeats: Number of permutation repeats
        - sample_size: Number of samples to use
        
        Returns:
        - DataFrame with permutation importance
        """
        
        print(f"  Calculating temporal window importance (permutation)...")
        
        # Sample data
        if sample_size and sample_size < len(y):
            indices = np.random.choice(len(y), sample_size, replace=False)
            X = X[indices]
            y = y[indices]
        
        n_timesteps = X.shape[1]
        
        # Baseline accuracy
        baseline_pred = model.predict(X, verbose=0)
        baseline_acc = accuracy_score(y, np.argmax(baseline_pred, axis=1))
        
        print(f"    Baseline accuracy: {baseline_acc:.4f}")
        
        permutation_data = []
        
        for t in range(n_timesteps):
            importance_scores = []
            
            for repeat in range(n_repeats):
                # Permute this window across samples
                X_permuted = X.copy()
                np.random.shuffle(X_permuted[:, t, :])
                
                # Calculate accuracy
                perm_pred = model.predict(X_permuted, verbose=0)
                perm_acc = accuracy_score(y, np.argmax(perm_pred, axis=1))
                
                # Importance
                importance = baseline_acc - perm_acc
                importance_scores.append(importance)
            
            permutation_data.append({
                'model': model_name,
                'scenario': scenario_id,
                'timestep': t + 1,
                'timestep_label': f'W{t+1}',
                'method': 'permutation',
                'mean_importance': float(np.mean(importance_scores)),
                'std_importance': float(np.std(importance_scores)),
                'min_importance': float(np.min(importance_scores)),
                'max_importance': float(np.max(importance_scores)),
                'baseline_accuracy': float(baseline_acc),
                'n_repeats': n_repeats
            })
            
            print(f"      Window {t+1}: Mean importance = {np.mean(importance_scores):.4f}")
        
        return pd.DataFrame(permutation_data)
    
    def identify_critical_windows(
        self,
        ablation_df: pd.DataFrame,
        threshold_percentile: float = 75
    ) -> pd.DataFrame:
        """
        Identify critical windows (high importance)
        
        Parameters:
        - ablation_df: DataFrame with ablation importance
        - threshold_percentile: Percentile threshold for "critical"
        
        Returns:
        - DataFrame with critical window identification
        """
        
        critical_data = []
        
        for (model, scenario), group in ablation_df.groupby(['model', 'scenario']):
            threshold = np.percentile(group['importance'], threshold_percentile)
            
            for _, row in group.iterrows():
                is_critical = row['importance'] >= threshold
                
                critical_data.append({
                    'model': model,
                    'scenario': scenario,
                    'timestep': row['timestep'],
                    'timestep_label': row['timestep_label'],
                    'importance': row['importance'],
                    'is_critical': is_critical,
                    'threshold': float(threshold),
                    'rank': None  # Will be added later
                })
        
        # Convert to DataFrame
        critical_df = pd.DataFrame(critical_data)
        
        # Add ranking within each scenario
        critical_df['rank'] = critical_df.groupby(['model', 'scenario'])['importance'].rank(
            ascending=False, method='dense'
        ).astype(int)
        
        return critical_df
    
    def compare_temporal_importance_across_scenarios(
        self,
        results: Dict[str, pd.DataFrame]
    ) -> pd.DataFrame:
        """
        Compare temporal importance patterns across scenarios
        
        Parameters:
        - results: Dictionary mapping scenario_id to importance DataFrame
        
        Returns:
        - DataFrame with cross-scenario comparison
        """
        
        comparison_data = []
        
        # Get all unique timesteps (1 to max)
        max_timesteps = max([self.scenarios[s]['weeks'] for s in self.scenarios.keys()])
        
        for t in range(1, max_timesteps + 1):
            window_comparison = {
                'timestep': t,
                'timestep_label': f'W{t}'
            }
            
            for scenario_id, df in results.items():
                window_row = df[df['timestep'] == t]
                
                if not window_row.empty:
                    model = window_row['model'].iloc[0]
                    window_comparison['model'] = model
                    window_comparison[f'importance_{scenario_id}'] = window_row['importance'].iloc[0]
                    window_comparison[f'rank_{scenario_id}'] = int(window_row.get('rank', 0))
            
            comparison_data.append(window_comparison)
        
        return pd.DataFrame(comparison_data)
    
    def calculate_temporal_consistency(
        self,
        results: Dict[str, pd.DataFrame]
    ) -> pd.DataFrame:
        """
        Calculate consistency of temporal importance across scenarios
        
        Windows that are consistently important get high scores
        
        Parameters:
        - results: Dictionary with temporal importance results
        
        Returns:
        - DataFrame with consistency metrics
        """
        
        consistency_data = []
        
        max_timesteps = max([self.scenarios[s]['weeks'] for s in self.scenarios.keys()])
        
        for t in range(1, max_timesteps + 1):
            importance_scores = []
            ranks = []
            
            for scenario_id, df in results.items():
                window_row = df[df['timestep'] == t]
                
                if not window_row.empty:
                    importance_scores.append(window_row['importance'].iloc[0])
                    if 'rank' in window_row.columns:
                        ranks.append(window_row['rank'].iloc[0])
            
            if importance_scores:
                consistency_data.append({
                    'timestep': t,
                    'timestep_label': f'W{t}',
                    'n_scenarios': len(importance_scores),
                    'mean_importance': float(np.mean(importance_scores)),
                    'std_importance': float(np.std(importance_scores)),
                    'cv_importance': float(np.std(importance_scores) / np.mean(importance_scores)) if np.mean(importance_scores) > 0 else 0,
                    'mean_rank': float(np.mean(ranks)) if ranks else None,
                    'consistency_score': float(1 - np.std(importance_scores) / (np.mean(importance_scores) + 1e-10))
                })
        
        df = pd.DataFrame(consistency_data)
        df = df.sort_values('consistency_score', ascending=False).reset_index(drop=True)
        
        return df
    
    def analyze_temporal_patterns_per_crop(
        self,
        model: tf.keras.Model,
        X: np.ndarray,
        y: np.ndarray,
        model_name: str,
        scenario_id: str,
        sample_size: Optional[int] = 200
    ) -> pd.DataFrame:
        """
        Analyze temporal importance patterns per crop type
        
        Parameters:
        - model: Trained model
        - X: Input data
        - y: True labels
        - model_name: Model identifier
        - scenario_id: Scenario identifier
        - sample_size: Samples per crop
        
        Returns:
        - DataFrame with per-crop temporal importance
        """
        
        print(f"  Analyzing temporal patterns per crop...")
        
        n_timesteps = X.shape[1]
        per_crop_data = []
        
        for class_id in range(self.n_classes):
            # Get samples for this class
            class_mask = y == class_id
            class_indices = np.where(class_mask)[0]
            
            # Sample
            sample_size_actual = min(sample_size, len(class_indices))
            sampled_indices = np.random.choice(class_indices, sample_size_actual, replace=False)
            
            X_class = X[sampled_indices]
            y_class = y[sampled_indices]
            
            # Baseline accuracy for this crop
            baseline_pred = model.predict(X_class, verbose=0)
            baseline_acc = accuracy_score(y_class, np.argmax(baseline_pred, axis=1))
            
            # Test each window
            for t in range(n_timesteps):
                X_ablated = X_class.copy()
                X_ablated[:, t, :] = 0
                
                ablated_pred = model.predict(X_ablated, verbose=0)
                ablated_acc = accuracy_score(y_class, np.argmax(ablated_pred, axis=1))
                
                importance = baseline_acc - ablated_acc
                
                per_crop_data.append({
                    'model': model_name,
                    'scenario': scenario_id,
                    'crop_id': class_id,
                    'crop_name': self.crop_mapping[class_id],
                    'timestep': t + 1,
                    'timestep_label': f'W{t+1}',
                    'importance': float(importance),
                    'baseline_accuracy': float(baseline_acc),
                    'ablated_accuracy': float(ablated_acc),
                    'n_samples': sample_size_actual
                })
            
            print(f"    {self.crop_mapping[class_id]}: Baseline accuracy = {baseline_acc:.4f}")
        
        return pd.DataFrame(per_crop_data)
    
    def export_to_csv(self, output_dir: Path, results: Dict[str, Any]):
        """
        Export temporal analysis to CSV files
        
        Parameters:
        - output_dir: Output directory
        - results: Dictionary with all temporal results
        """
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nExporting temporal analysis to: {output_dir}")
        
        # 1. Window importance (ablation)
        if 'ablation_importance' in results:
            all_ablation = []
            for key, df in results['ablation_importance'].items():
                all_ablation.append(df)
            
            ablation_df = pd.concat(all_ablation, ignore_index=True)
            ablation_path = output_dir / 'temporal_ablation_importance.csv'
            ablation_df.to_csv(ablation_path, index=False)
            print(f"  ✓ Saved: temporal_ablation_importance.csv")
        
        # 2. Progressive accuracy
        if 'progressive_accuracy' in results:
            all_progressive = []
            for key, df in results['progressive_accuracy'].items():
                all_progressive.append(df)
            
            progressive_df = pd.concat(all_progressive, ignore_index=True)
            progressive_path = output_dir / 'temporal_progressive_accuracy.csv'
            progressive_df.to_csv(progressive_path, index=False)
            print(f"  ✓ Saved: temporal_progressive_accuracy.csv")
        
        # 3. Permutation importance
        if 'permutation_importance' in results:
            all_permutation = []
            for key, df in results['permutation_importance'].items():
                all_permutation.append(df)
            
            permutation_df = pd.concat(all_permutation, ignore_index=True)
            permutation_path = output_dir / 'temporal_permutation_importance.csv'
            permutation_df.to_csv(permutation_path, index=False)
            print(f"  ✓ Saved: temporal_permutation_importance.csv")
        
        # 4. Critical windows
        if 'critical_windows' in results:
            critical_df = results['critical_windows']
            critical_path = output_dir / 'temporal_critical_windows.csv'
            critical_df.to_csv(critical_path, index=False)
            print(f"  ✓ Saved: temporal_critical_windows.csv")
        
        # 5. Cross-scenario comparison
        if 'scenario_comparison' in results:
            comparison_df = results['scenario_comparison']
            comparison_path = output_dir / 'temporal_scenario_comparison.csv'
            comparison_df.to_csv(comparison_path, index=False)
            print(f"  ✓ Saved: temporal_scenario_comparison.csv")
        
        # 6. Consistency analysis
        if 'consistency' in results:
            consistency_df = results['consistency']
            consistency_path = output_dir / 'temporal_consistency.csv'
            consistency_df.to_csv(consistency_path, index=False)
            print(f"  ✓ Saved: temporal_consistency.csv")
        
        # 7. Per-crop temporal patterns
        if 'per_crop_temporal' in results:
            all_per_crop = []
            for key, df in results['per_crop_temporal'].items():
                all_per_crop.append(df)
            
            per_crop_df = pd.concat(all_per_crop, ignore_index=True)
            per_crop_path = output_dir / 'temporal_per_crop_patterns.csv'
            per_crop_df.to_csv(per_crop_path, index=False)
            print(f"  ✓ Saved: temporal_per_crop_patterns.csv")
        
        print(f"\n✓ Temporal analysis exported successfully")