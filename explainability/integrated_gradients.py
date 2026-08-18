"""
Integrated Gradients
Gradient-based feature attribution method
Exports data for R visualization
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import tensorflow as tf


class IntegratedGradientsAnalyzer:
    """
    Integrated Gradients for feature attribution
    
    Analyzes:
    - Feature attributions using IG
    - Temporal-feature attribution patterns
    - Per-class attribution differences
    - Attribution magnitudes
    
    All results exported to CSV for R visualization
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize IG analyzer
        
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
    
    def get_gradients(
        self,
        model: tf.keras.Model,
        inputs: tf.Tensor,
        target_class: int
    ) -> np.ndarray:
        """
        Calculate gradients of target class w.r.t inputs
        
        Parameters:
        - model: Trained model
        - inputs: Input tensor
        - target_class: Target class index
        
        Returns:
        - Gradients array
        """
        
        inputs = tf.convert_to_tensor(inputs, dtype=tf.float32)
        
        with tf.GradientTape() as tape:
            tape.watch(inputs)
            predictions = model(inputs, training=False)
            target_output = predictions[:, target_class]
        
        gradients = tape.gradient(target_output, inputs)
        
        return gradients.numpy()
    
    def integrated_gradients(
        self,
        model: tf.keras.Model,
        inputs: np.ndarray,
        baseline: Optional[np.ndarray] = None,
        target_class: Optional[int] = None,
        num_steps: int = 50
    ) -> Tuple[np.ndarray, int]:
        """
        Calculate integrated gradients
        
        Parameters:
        - model: Trained model
        - inputs: Input sample (1, timesteps, features)
        - baseline: Baseline (usually zeros)
        - target_class: Target class index (if None, use predicted)
        - num_steps: Number of interpolation steps
        
        Returns:
        - attributions: Feature attributions
        - target_class: The target class used
        """
        
        if baseline is None:
            baseline = np.zeros_like(inputs)
        
        # If no target class, use predicted class
        if target_class is None:
            predictions = model.predict(inputs, verbose=0)
            target_class = np.argmax(predictions[0])
        
        # Generate alphas for interpolation
        alphas = np.linspace(0, 1, num_steps)
        
        # Initialize gradients
        integrated_grads = np.zeros_like(inputs)
        
        for alpha in alphas:
            # Interpolate between baseline and input
            interpolated = baseline + alpha * (inputs - baseline)
            
            # Get gradients
            grads = self.get_gradients(model, interpolated, target_class)
            
            # Accumulate gradients
            integrated_grads += grads
        
        # Average and scale by input difference
        integrated_grads = integrated_grads / num_steps
        attributions = (inputs - baseline) * integrated_grads
        
        return attributions[0], target_class
    
    def calculate_attributions_batch(
        self,
        model: tf.keras.Model,
        X: np.ndarray,
        y: np.ndarray,
        model_name: str,
        scenario_id: str,
        n_samples_per_class: int = 20,
        num_steps: int = 30
    ) -> pd.DataFrame:
        """
        Calculate IG attributions for multiple samples
        
        Parameters:
        - model: Trained model
        - X: Input data
        - y: True labels
        - model_name: Model identifier
        - scenario_id: Scenario identifier
        - n_samples_per_class: Samples to analyze per class
        - num_steps: IG interpolation steps
        
        Returns:
        - DataFrame with attributions
        """
        
        print(f"  Calculating Integrated Gradients...")
        
        attribution_data = []
        n_timesteps = X.shape[1]
        
        for class_id in range(self.n_classes):
            # Get correctly predicted samples for this class
            class_mask = y == class_id
            class_indices = np.where(class_mask)[0]
            
            # Filter to correctly predicted
            correct_samples = []
            for idx in class_indices:
                sample = X[idx:idx+1]
                pred = model.predict(sample, verbose=0)
                pred_class = np.argmax(pred[0])
                
                if pred_class == class_id:
                    correct_samples.append(idx)
                
                if len(correct_samples) >= n_samples_per_class:
                    break
            
            print(f"    Processing {self.crop_mapping[class_id]}: {len(correct_samples)} samples")
            
            for sample_idx in correct_samples:
                sample = X[sample_idx:sample_idx+1]
                
                # Calculate IG
                attributions, _ = self.integrated_gradients(
                    model, sample, target_class=class_id, num_steps=num_steps
                )
                
                # Store attributions for each timestep and feature
                for t in range(n_timesteps):
                    for f in range(self.n_features):
                        attribution_data.append({
                            'model': model_name,
                            'scenario': scenario_id,
                            'crop_id': class_id,
                            'crop_name': self.crop_mapping[class_id],
                            'sample_id': int(sample_idx),
                            'timestep': t + 1,
                            'timestep_label': f'W{t+1}',
                            'feature_idx': f,
                            'feature_name': self.feature_names[f],
                            'attribution': float(attributions[t, f]),
                            'abs_attribution': float(np.abs(attributions[t, f]))
                        })
        
        print(f"    ✓ IG attributions calculated")
        
        return pd.DataFrame(attribution_data)
    
    def aggregate_attributions_by_feature(
        self,
        attribution_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Aggregate attributions by feature (sum across timesteps)
        
        Parameters:
        - attribution_df: DataFrame with sample-level attributions
        
        Returns:
        - DataFrame with feature-level aggregation
        """
        
        # Sum absolute attributions across timesteps
        feature_agg = attribution_df.groupby(
            ['model', 'scenario', 'crop_id', 'crop_name', 'feature_idx', 'feature_name']
        ).agg({
            'abs_attribution': ['sum', 'mean', 'std']
        }).reset_index()
        
        # Flatten column names
        feature_agg.columns = [
            'model', 'scenario', 'crop_id', 'crop_name', 'feature_idx', 'feature_name',
            'total_attribution', 'mean_attribution', 'std_attribution'
        ]
        
        # Add ranking per scenario
        feature_agg['rank'] = feature_agg.groupby(['model', 'scenario'])['total_attribution'].rank(
            ascending=False, method='dense'
        ).astype(int)
        
        return feature_agg
    
    def aggregate_attributions_temporal_feature(
        self,
        attribution_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Aggregate for temporal-feature heatmap
        
        Parameters:
        - attribution_df: DataFrame with sample-level attributions
        
        Returns:
        - DataFrame suitable for heatmap visualization
        """
        
        # Average across samples and crops
        heatmap_data = attribution_df.groupby(
            ['model', 'scenario', 'timestep', 'timestep_label', 'feature_idx', 'feature_name']
        ).agg({
            'abs_attribution': 'mean'
        }).reset_index()
        
        heatmap_data.columns = [
            'model', 'scenario', 'timestep', 'timestep_label', 
            'feature_idx', 'feature_name', 'mean_abs_attribution'
        ]
        
        return heatmap_data
    
    def compare_attributions_across_crops(
        self,
        attribution_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Compare attribution patterns across crop types
        
        Parameters:
        - attribution_df: DataFrame with attributions
        
        Returns:
        - DataFrame with per-crop feature importance
        """
        
        crop_comparison = attribution_df.groupby(
            ['model', 'scenario', 'crop_id', 'crop_name', 'feature_name']
        ).agg({
            'abs_attribution': ['mean', 'sum']
        }).reset_index()
        
        crop_comparison.columns = [
            'model', 'scenario', 'crop_id', 'crop_name', 'feature_name',
            'mean_attribution', 'total_attribution'
        ]
        
        # Rank features per crop
        crop_comparison['rank_in_crop'] = crop_comparison.groupby(
            ['model', 'scenario', 'crop_id']
        )['total_attribution'].rank(ascending=False, method='dense').astype(int)
        
        return crop_comparison
    
    def calculate_attribution_statistics(
        self,
        attribution_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Calculate summary statistics for attributions
        
        Parameters:
        - attribution_df: DataFrame with attributions
        
        Returns:
        - DataFrame with statistics
        """
        
        stats_data = []
        
        for (model, scenario), group in attribution_df.groupby(['model', 'scenario']):
            # Overall statistics
            total_abs_attr = group['abs_attribution'].sum()
            mean_abs_attr = group['abs_attribution'].mean()
            
            # Top features (top 5 by total attribution)
            top_features = group.groupby('feature_name')['abs_attribution'].sum().nlargest(5)
            
            stats_data.append({
                'model': model,
                'scenario': scenario,
                'total_attribution': float(total_abs_attr),
                'mean_attribution': float(mean_abs_attr),
                'std_attribution': float(group['abs_attribution'].std()),
                'max_attribution': float(group['abs_attribution'].max()),
                'top_feature_1': top_features.index[0] if len(top_features) > 0 else None,
                'top_feature_1_attr': float(top_features.iloc[0]) if len(top_features) > 0 else 0,
                'top_feature_2': top_features.index[1] if len(top_features) > 1 else None,
                'top_feature_2_attr': float(top_features.iloc[1]) if len(top_features) > 1 else 0,
                'top_feature_3': top_features.index[2] if len(top_features) > 2 else None,
                'top_feature_3_attr': float(top_features.iloc[2]) if len(top_features) > 2 else 0
            })
        
        return pd.DataFrame(stats_data)
    
    def export_to_csv(self, output_dir: Path, results: Dict[str, Any]):
        """
        Export IG analysis to CSV files
        
        Parameters:
        - output_dir: Output directory
        - results: Dictionary with all IG results
        """
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nExporting Integrated Gradients analysis to: {output_dir}")
        
        # 1. Sample-level attributions
        if 'sample_attributions' in results:
            all_samples = []
            for key, df in results['sample_attributions'].items():
                all_samples.append(df)
            
            samples_df = pd.concat(all_samples, ignore_index=True)
            samples_path = output_dir / 'ig_sample_attributions.csv'
            samples_df.to_csv(samples_path, index=False)
            print(f"  ✓ Saved: ig_sample_attributions.csv")
        
        # 2. Feature-level aggregation
        if 'feature_aggregation' in results:
            all_features = []
            for key, df in results['feature_aggregation'].items():
                all_features.append(df)
            
            features_df = pd.concat(all_features, ignore_index=True)
            features_path = output_dir / 'ig_feature_importance.csv'
            features_df.to_csv(features_path, index=False)
            print(f"  ✓ Saved: ig_feature_importance.csv")
        
        # 3. Temporal-feature heatmap data
        if 'temporal_feature_heatmap' in results:
            all_heatmap = []
            for key, df in results['temporal_feature_heatmap'].items():
                all_heatmap.append(df)
            
            heatmap_df = pd.concat(all_heatmap, ignore_index=True)
            heatmap_path = output_dir / 'ig_temporal_feature_heatmap.csv'
            heatmap_df.to_csv(heatmap_path, index=False)
            print(f"  ✓ Saved: ig_temporal_feature_heatmap.csv")
        
        # 4. Per-crop comparison
        if 'crop_comparison' in results:
            all_crops = []
            for key, df in results['crop_comparison'].items():
                all_crops.append(df)
            
            crops_df = pd.concat(all_crops, ignore_index=True)
            crops_path = output_dir / 'ig_per_crop_attribution.csv'
            crops_df.to_csv(crops_path, index=False)
            print(f"  ✓ Saved: ig_per_crop_attribution.csv")
        
        # 5. Summary statistics
        if 'statistics' in results:
            all_stats = []
            for key, df in results['statistics'].items():
                all_stats.append(df)
            
            stats_df = pd.concat(all_stats, ignore_index=True)
            stats_path = output_dir / 'ig_statistics.csv'
            stats_df.to_csv(stats_path, index=False)
            print(f"  ✓ Saved: ig_statistics.csv")
        
        print(f"\n✓ Integrated Gradients analysis exported successfully")