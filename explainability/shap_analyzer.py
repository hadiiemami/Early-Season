"""
SHAP (SHapley Additive exPlanations) Analysis
Model-agnostic feature attribution using SHAP values
Exports data for R visualization
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import tensorflow as tf


class ShapAnalyzer:
    """
    SHAP analysis for feature attribution
    
    Analyzes:
    - SHAP values for feature importance
    - Per-class SHAP patterns
    - Feature interactions
    - Temporal-feature SHAP values
    
    All results exported to CSV for R visualization
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize SHAP analyzer
        
        Parameters:
        - config: Configuration dictionary
        """
        self.config = config
        self.crop_mapping = config['crop_mapping']
        self.feature_names = config['feature_names']
        self.scenarios = config['scenarios']
        self.n_classes = len(self.crop_mapping)
        self.n_features = len(self.feature_names)
        self.results = {}
        
        # Try to import SHAP
        try:
            import shap
            self.shap = shap
            self.shap_available = True
            print("  SHAP library available")
        except ImportError:
            self.shap_available = False
            print("  ⚠️  SHAP library not available. Install with: pip install shap")
    
    def create_explainer(
        self,
        model: tf.keras.Model,
        background_data: np.ndarray,
        n_background: int = 100
    ):
        """
        Create SHAP explainer
        
        Parameters:
        - model: Trained model
        - background_data: Background dataset for SHAP
        - n_background: Number of background samples
        
        Returns:
        - SHAP explainer object
        """
        
        if not self.shap_available:
            raise ImportError("SHAP library not available")
        
        # Sample background data
        if len(background_data) > n_background:
            indices = np.random.choice(len(background_data), n_background, replace=False)
            background_data = background_data[indices]
        
        print(f"  Using {len(background_data)} background samples")
        
        # Flatten for SHAP
        background_flat = background_data.reshape(len(background_data), -1)
        
        # Create prediction function
        def predict_fn(X):
            # Reshape back to (samples, timesteps, features)
            n_samples = X.shape[0]
            n_timesteps = background_data.shape[1]
            n_features = background_data.shape[2]
            X_reshaped = X.reshape(n_samples, n_timesteps, n_features)
            
            return model.predict(X_reshaped, verbose=0)
        
        # Try different SHAP explainers based on version
        print("  Creating SHAP explainer...")
        
        try:
            # Try new SHAP API first (v0.42+)
            explainer = self.shap.Explainer(predict_fn, background_flat)
            print("  ✓ Using SHAP Explainer (new API)")
            return explainer
        except:
            pass
        
        try:
            # Try KernelExplainer (old API)
            explainer = self.shap.KernelExplainer(predict_fn, background_flat)
            print("  ✓ Using KernelExplainer (old API)")
            return explainer
        except:
            pass
        
        try:
            # Try Permutation as fallback
            explainer = self.shap.explainers.Permutation(predict_fn, background_flat)
            print("  ✓ Using PermutationExplainer (fallback)")
            return explainer
        except Exception as e:
            raise RuntimeError(f"Failed to create SHAP explainer: {str(e)}")
    
    def calculate_shap_values(
        self,
        explainer,
        X_explain: np.ndarray,
        n_samples: int = 50
    ) -> np.ndarray:
        """
        Calculate SHAP values for samples
        
        Parameters:
        - explainer: SHAP explainer object
        - X_explain: Samples to explain
        - n_samples: Number of samples to explain
        
        Returns:
        - SHAP values array
        """
        
        if not self.shap_available:
            raise ImportError("SHAP library not available")
        
        # Limit samples
        if len(X_explain) > n_samples:
            X_explain = X_explain[:n_samples]
        
        # Flatten
        X_explain_flat = X_explain.reshape(len(X_explain), -1)
        
        print(f"  Calculating SHAP values for {len(X_explain)} samples...")
        print(f"  This may take 15-30 minutes...")
        
        # Calculate SHAP values
        try:
            # New API (returns Explanation object)
            shap_explanation = explainer(X_explain_flat)
            
            # Extract values
            if hasattr(shap_explanation, 'values'):
                shap_values = shap_explanation.values
            else:
                shap_values = shap_explanation
                
            print("  ✓ SHAP values calculated (new API)")
            
        except Exception as e1:
            try:
                # Old API (returns array directly)
                shap_values = explainer.shap_values(X_explain_flat)
                print("  ✓ SHAP values calculated (old API)")
                
            except Exception as e2:
                raise RuntimeError(f"Failed to calculate SHAP values. New API error: {str(e1)}, Old API error: {str(e2)}")
        
        return shap_values
    
    def format_shap_values_for_export(
        self,
        shap_values: np.ndarray,
        X_explain: np.ndarray,
        y_explain: np.ndarray,
        model_name: str,
        scenario_id: str
    ) -> pd.DataFrame:
        """
        Format SHAP values for CSV export
        
        Parameters:
        - shap_values: SHAP values (can be list for multi-class)
        - X_explain: Input samples
        - y_explain: True labels
        - model_name: Model identifier
        - scenario_id: Scenario identifier
        
        Returns:
        - DataFrame with formatted SHAP values
        """
        
        shap_data = []
        
        n_timesteps = X_explain.shape[1]
        n_samples = len(y_explain)
        
        print(f"  SHAP values shape: {shap_values.shape if hasattr(shap_values, 'shape') else 'list'}")
        print(f"  Expected per sample: ({n_timesteps}, {self.n_features})")
        print(f"  X_explain shape: {X_explain.shape}")
        
        # Handle multi-class SHAP values (list of arrays)
        if isinstance(shap_values, list):
            print(f"  Formatting multi-class SHAP values (list of {len(shap_values)} classes)...")
            
            # SHAP values per class
            for class_id in range(len(shap_values)):
                shap_class = shap_values[class_id]
                
                # Reshape to (samples, timesteps, features)
                shap_reshaped = shap_class.reshape(n_samples, n_timesteps, self.n_features)
                
                for sample_idx in range(n_samples):
                    for t in range(n_timesteps):
                        for f in range(self.n_features):
                            shap_data.append({
                                'model': model_name,
                                'scenario': scenario_id,
                                'target_class_id': class_id,
                                'target_class': self.crop_mapping[class_id],
                                'sample_id': sample_idx,
                                'true_class': self.crop_mapping[y_explain[sample_idx]],
                                'timestep': t + 1,
                                'timestep_label': f'W{t+1}',
                                'feature_idx': f,
                                'feature_name': self.feature_names[f],
                                'shap_value': float(shap_reshaped[sample_idx, t, f]),
                                'abs_shap_value': float(np.abs(shap_reshaped[sample_idx, t, f])),
                                'feature_value': float(X_explain[sample_idx, t, f])
                            })
        
        else:
            # Single array - need to figure out shape
            print("  Formatting SHAP values (single array)...")
            
            # Check dimensions
            total_elements = shap_values.size
            expected_single = n_samples * n_timesteps * self.n_features
            expected_multi = n_samples * n_timesteps * self.n_features * self.n_classes
            
            print(f"  Total elements: {total_elements}")
            print(f"  Expected (single): {expected_single}")
            print(f"  Expected (multi): {expected_multi}")
            
            if total_elements == expected_multi:
                # Multi-class: reshape to (samples, timesteps, features, classes)
                print(f"  → Detected multi-class SHAP output")
                shap_reshaped = shap_values.reshape(n_samples, n_timesteps, self.n_features, self.n_classes)
                
                # Process each class
                for class_id in range(self.n_classes):
                    for sample_idx in range(n_samples):
                        for t in range(n_timesteps):
                            for f in range(self.n_features):
                                shap_data.append({
                                    'model': model_name,
                                    'scenario': scenario_id,
                                    'target_class_id': class_id,
                                    'target_class': self.crop_mapping[class_id],
                                    'sample_id': sample_idx,
                                    'true_class': self.crop_mapping[y_explain[sample_idx]],
                                    'timestep': t + 1,
                                    'timestep_label': f'W{t+1}',
                                    'feature_idx': f,
                                    'feature_name': self.feature_names[f],
                                    'shap_value': float(shap_reshaped[sample_idx, t, f, class_id]),
                                    'abs_shap_value': float(np.abs(shap_reshaped[sample_idx, t, f, class_id])),
                                    'feature_value': float(X_explain[sample_idx, t, f])
                                })
            
            elif total_elements == expected_single:
                # Single output: reshape to (samples, timesteps, features)
                print(f"  → Detected single-output SHAP")
                shap_reshaped = shap_values.reshape(n_samples, n_timesteps, self.n_features)
                
                for sample_idx in range(n_samples):
                    for t in range(n_timesteps):
                        for f in range(self.n_features):
                            shap_data.append({
                                'model': model_name,
                                'scenario': scenario_id,
                                'sample_id': sample_idx,
                                'true_class': self.crop_mapping[y_explain[sample_idx]],
                                'timestep': t + 1,
                                'timestep_label': f'W{t+1}',
                                'feature_idx': f,
                                'feature_name': self.feature_names[f],
                                'shap_value': float(shap_reshaped[sample_idx, t, f]),
                                'abs_shap_value': float(np.abs(shap_reshaped[sample_idx, t, f])),
                                'feature_value': float(X_explain[sample_idx, t, f])
                            })
            
            else:
                raise ValueError(
                    f"Cannot determine SHAP shape. Got {total_elements} elements, "
                    f"expected {expected_single} (single) or {expected_multi} (multi-class)"
                )
        
        print(f"  ✓ Formatted {len(shap_data)} SHAP records")
        
        return pd.DataFrame(shap_data)
    
    def aggregate_shap_by_feature(
        self,
        shap_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Aggregate SHAP values by feature (sum across timesteps and samples)
        
        Parameters:
        - shap_df: DataFrame with SHAP values
        
        Returns:
        - DataFrame with feature-level aggregation
        """
        
        if 'target_class_id' in shap_df.columns:
            # Multi-class: aggregate per target class
            feature_agg = shap_df.groupby(
                ['model', 'scenario', 'target_class_id', 'target_class', 'feature_name']
            ).agg({
                'abs_shap_value': ['sum', 'mean', 'std']
            }).reset_index()
            
            feature_agg.columns = [
                'model', 'scenario', 'target_class_id', 'target_class', 'feature_name',
                'total_shap', 'mean_shap', 'std_shap'
            ]
            
            # Add ranking per class
            feature_agg['rank'] = feature_agg.groupby(
                ['model', 'scenario', 'target_class_id']
            )['total_shap'].rank(ascending=False, method='dense').astype(int)
            
        else:
            # Single output: aggregate overall
            feature_agg = shap_df.groupby(
                ['model', 'scenario', 'feature_name']
            ).agg({
                'abs_shap_value': ['sum', 'mean', 'std']
            }).reset_index()
            
            feature_agg.columns = [
                'model', 'scenario', 'feature_name',
                'total_shap', 'mean_shap', 'std_shap'
            ]
            
            # Add ranking
            feature_agg['rank'] = feature_agg.groupby(
                ['model', 'scenario']
            )['total_shap'].rank(ascending=False, method='dense').astype(int)
        
        return feature_agg
    
    def aggregate_shap_temporal_feature(
        self,
        shap_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Aggregate SHAP for temporal-feature heatmap
        
        Parameters:
        - shap_df: DataFrame with SHAP values
        
        Returns:
        - DataFrame for heatmap visualization
        """
        
        # Average across samples (optionally per class)
        if 'target_class_id' in shap_df.columns:
            heatmap_data = shap_df.groupby(
                ['model', 'scenario', 'target_class', 'timestep', 'feature_name']
            ).agg({
                'abs_shap_value': 'mean'
            }).reset_index()
            
            heatmap_data.columns = [
                'model', 'scenario', 'target_class', 'timestep', 'feature_name',
                'mean_abs_shap'
            ]
        else:
            heatmap_data = shap_df.groupby(
                ['model', 'scenario', 'timestep', 'feature_name']
            ).agg({
                'abs_shap_value': 'mean'
            }).reset_index()
            
            heatmap_data.columns = [
                'model', 'scenario', 'timestep', 'feature_name',
                'mean_abs_shap'
            ]
        
        return heatmap_data
    
    def calculate_shap_statistics(
        self,
        shap_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Calculate summary statistics for SHAP values
        
        Parameters:
        - shap_df: DataFrame with SHAP values
        
        Returns:
        - DataFrame with statistics
        """
        
        stats_data = []
        
        group_cols = ['model', 'scenario']
        if 'target_class_id' in shap_df.columns:
            group_cols.extend(['target_class_id', 'target_class'])
        
        for group_keys, group in shap_df.groupby(group_cols):
            if len(group_cols) == 2:
                model, scenario = group_keys
                class_info = {}
            else:
                model, scenario, class_id, class_name = group_keys
                class_info = {'target_class_id': class_id, 'target_class': class_name}
            
            # Top features
            top_features = group.groupby('feature_name')['abs_shap_value'].sum().nlargest(5)
            
            stats = {
                'model': model,
                'scenario': scenario,
                **class_info,
                'total_abs_shap': float(group['abs_shap_value'].sum()),
                'mean_abs_shap': float(group['abs_shap_value'].mean()),
                'std_abs_shap': float(group['abs_shap_value'].std()),
                'max_abs_shap': float(group['abs_shap_value'].max()),
                'top_feature_1': top_features.index[0] if len(top_features) > 0 else None,
                'top_feature_1_shap': float(top_features.iloc[0]) if len(top_features) > 0 else 0
            }
            
            stats_data.append(stats)
        
        return pd.DataFrame(stats_data)
    
    def export_to_csv(self, output_dir: Path, results: Dict[str, Any]):
        """
        Export SHAP analysis to CSV files
        
        Parameters:
        - output_dir: Output directory
        - results: Dictionary with all SHAP results
        """
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nExporting SHAP analysis to: {output_dir}")
        
        # 1. Sample-level SHAP values
        if 'sample_shap' in results and results['sample_shap']:
            all_samples = []
            for key, df in results['sample_shap'].items():
                if df is not None and not df.empty:
                    all_samples.append(df)
            
            if all_samples:
                samples_df = pd.concat(all_samples, ignore_index=True)
                samples_path = output_dir / 'shap_sample_values.csv'
                samples_df.to_csv(samples_path, index=False)
                print(f"  ✓ Saved: shap_sample_values.csv ({len(samples_df)} rows)")
        
        # 2. Feature-level aggregation
        if 'feature_aggregation' in results and results['feature_aggregation']:
            all_features = []
            for key, df in results['feature_aggregation'].items():
                if df is not None and not df.empty:
                    all_features.append(df)
            
            if all_features:
                features_df = pd.concat(all_features, ignore_index=True)
                features_path = output_dir / 'shap_feature_importance.csv'
                features_df.to_csv(features_path, index=False)
                print(f"  ✓ Saved: shap_feature_importance.csv")
        
        # 3. Temporal-feature heatmap
        if 'temporal_feature_heatmap' in results and results['temporal_feature_heatmap']:
            all_heatmap = []
            for key, df in results['temporal_feature_heatmap'].items():
                if df is not None and not df.empty:
                    all_heatmap.append(df)
            
            if all_heatmap:
                heatmap_df = pd.concat(all_heatmap, ignore_index=True)
                heatmap_path = output_dir / 'shap_temporal_feature_heatmap.csv'
                heatmap_df.to_csv(heatmap_path, index=False)
                print(f"  ✓ Saved: shap_temporal_feature_heatmap.csv")
        
        # 4. Statistics
        if 'statistics' in results and results['statistics']:
            all_stats = []
            for key, df in results['statistics'].items():
                if df is not None and not df.empty:
                    all_stats.append(df)
            
            if all_stats:
                stats_df = pd.concat(all_stats, ignore_index=True)
                stats_path = output_dir / 'shap_statistics.csv'
                stats_df.to_csv(stats_path, index=False)
                print(f"  ✓ Saved: shap_statistics.csv")
        
        print(f"\n✓ SHAP analysis exported successfully")