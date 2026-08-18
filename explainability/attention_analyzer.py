"""
Attention mechanism analysis for Vision Transformer
Analyzes temporal attention patterns and exports to CSV
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import tensorflow as tf


class AttentionAnalyzer:
    """
    Analyze attention mechanisms in Vision Transformer
    
    Analyzes:
    - Temporal attention weights across timesteps
    - Per-crop attention patterns
    - Attention entropy (focus vs diffusion)
    - Cross-scenario attention comparison
    
    All results exported to CSV for R visualization
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize attention analyzer
        
        Parameters:
        - config: Configuration dictionary
        """
        self.config = config
        self.crop_mapping = config['crop_mapping']
        self.scenarios = config['scenarios']
        self.n_classes = len(self.crop_mapping)
        self.results = {}
    
    def extract_attention_weights(
        self,
        model,
        inputs: np.ndarray,
        layer_idx: int = -1
    ) -> np.ndarray:
        """
        Extract attention weights from ViT model
        
        Parameters:
        - model: Vision Transformer model
        - inputs: Input data (batch_size, timesteps, features)
        - layer_idx: Which transformer layer to extract (-1 = last)
        
        Returns:
        - Attention weights (batch_size, num_heads, seq_len, seq_len)
        """
        
        # Get predictions with attention
        outputs, attention_weights = model.call_with_attention(inputs, training=False)
        
        # Get specified layer's attention
        attn = attention_weights[layer_idx]
        
        return attn.numpy()
    
    def analyze_temporal_attention(
        self,
        model,
        X: np.ndarray,
        y: np.ndarray,
        model_name: str,
        scenario_id: str,
        n_samples_per_class: int = 50
    ) -> pd.DataFrame:
        """
        Analyze temporal attention patterns
        
        Parameters:
        - model: Trained ViT model
        - X: Input data
        - y: True labels
        - model_name: Model identifier
        - scenario_id: Scenario identifier
        - n_samples_per_class: Samples to analyze per class
        
        Returns:
        - DataFrame with attention weights
        """
        
        print(f"  Analyzing temporal attention patterns...")
        
        attention_data = []
        
        for class_id in range(self.n_classes):
            # Get samples for this class
            class_mask = y == class_id
            class_indices = np.where(class_mask)[0]
            
            # Sample
            n_samples = min(n_samples_per_class, len(class_indices))
            sampled_indices = np.random.choice(class_indices, n_samples, replace=False)
            
            print(f"    Processing {self.crop_mapping[class_id]}: {n_samples} samples")
            
            for idx in sampled_indices:
                sample = X[idx:idx+1]
                
                try:
                    # Extract attention weights
                    attn_weights = self.extract_attention_weights(model, sample)
                    
                    # Average across heads and exclude class token
                    # Shape: (1, num_heads, seq_len, seq_len)
                    # We want attention TO each timestep (from class token)
                    class_token_attn = attn_weights[0, :, 0, 1:]  # (num_heads, timesteps)
                    avg_attn = np.mean(class_token_attn, axis=0)  # (timesteps,)
                    
                    # Store for each timestep
                    for t, weight in enumerate(avg_attn):
                        attention_data.append({
                            'model': model_name,
                            'scenario': scenario_id,
                            'crop_id': class_id,
                            'crop_name': self.crop_mapping[class_id],
                            'sample_id': int(idx),
                            'timestep': t + 1,
                            'timestep_label': f'W{t+1}',
                            'attention_weight': float(weight)
                        })
                
                except Exception as e:
                    print(f"      Warning: Failed to extract attention for sample {idx}: {str(e)}")
                    continue
        
        return pd.DataFrame(attention_data)
    
    def aggregate_attention_by_crop(
        self,
        temporal_attention_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Aggregate attention weights by crop type
        
        Parameters:
        - temporal_attention_df: DataFrame with sample-level attention
        
        Returns:
        - DataFrame with aggregated attention per crop
        """
        
        aggregated = temporal_attention_df.groupby(
            ['model', 'scenario', 'crop_id', 'crop_name', 'timestep', 'timestep_label']
        ).agg({
            'attention_weight': ['mean', 'std', 'min', 'max']
        }).reset_index()
        
        # Flatten column names
        aggregated.columns = [
            'model', 'scenario', 'crop_id', 'crop_name', 'timestep', 'timestep_label',
            'mean_attention', 'std_attention', 'min_attention', 'max_attention'
        ]
        
        return aggregated
    
    def compare_attention_across_scenarios(
        self,
        results: Dict[str, pd.DataFrame]
    ) -> pd.DataFrame:
        """
        Compare attention patterns across scenarios
        
        Parameters:
        - results: Dictionary mapping key (e.g., 'ViT_S1') to attention DataFrame
        
        Returns:
        - DataFrame with cross-scenario comparison
        """
        
        comparison_data = []
        
        for key, df in results.items():
            # Extract scenario from key (e.g., 'ViT_S1' -> 'S1')
            parts = key.split('_')
            scenario_id = parts[-1]  # Get 'S1', 'S2', 'S3', or 'S4'
            
            # Check if scenario_id is valid
            if scenario_id not in self.scenarios:
                print(f"  ⚠️  Warning: Unknown scenario '{scenario_id}' in key '{key}', skipping...")
                continue
            
            # Average attention per timestep (across all crops and samples)
            try:
                scenario_avg = df.groupby(['model', 'scenario', 'timestep']).agg({
                    'attention_weight': 'mean'
                }).reset_index()
                
                for _, row in scenario_avg.iterrows():
                    comparison_data.append({
                        'model': row['model'],
                        'scenario': row['scenario'],
                        'timestep': int(row['timestep']),
                        'avg_attention': float(row['attention_weight']),
                        'n_timesteps': self.scenarios[scenario_id]['weeks']
                    })
            except Exception as e:
                print(f"  ✗ Error processing {key}: {str(e)}")
                continue
        
        # Return empty DataFrame if no data
        if not comparison_data:
            print("  ⚠️  No comparison data generated")
            return pd.DataFrame(columns=['model', 'scenario', 'timestep', 'avg_attention', 'n_timesteps'])
        
        return pd.DataFrame(comparison_data)
    
    def analyze_attention_entropy(
        self,
        temporal_attention_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Calculate attention entropy (measure of focus vs diffusion)
        
        Parameters:
        - temporal_attention_df: DataFrame with temporal attention
        
        Returns:
        - DataFrame with entropy metrics
        """
        
        entropy_data = []
        
        # Group by sample
        for (model, scenario, crop_id, crop_name, sample_id), group in temporal_attention_df.groupby(
            ['model', 'scenario', 'crop_id', 'crop_name', 'sample_id']
        ):
            attention = group['attention_weight'].values
            
            # Normalize to probability distribution
            attention_norm = attention / (attention.sum() + 1e-10)
            
            # Calculate entropy
            entropy = -np.sum(attention_norm * np.log(attention_norm + 1e-10))
            
            # Max entropy (uniform distribution)
            max_entropy = np.log(len(attention))
            
            # Normalized entropy (0 = focused, 1 = uniform)
            norm_entropy = entropy / max_entropy if max_entropy > 0 else 0
            
            entropy_data.append({
                'model': model,
                'scenario': scenario,
                'crop_id': crop_id,
                'crop_name': crop_name,
                'sample_id': sample_id,
                'entropy': float(entropy),
                'max_entropy': float(max_entropy),
                'normalized_entropy': float(norm_entropy),
                'focus_score': float(1 - norm_entropy)  # Higher = more focused
            })
        
        return pd.DataFrame(entropy_data)
    
    def export_to_csv(self, output_dir: Path, results: Dict[str, Any]):
        """
        Export attention analysis to CSV files
        
        Parameters:
        - output_dir: Output directory
        - results: Dictionary with all attention results
        """
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nExporting attention analysis to: {output_dir}")
        
        # 1. Temporal attention (sample-level)
        if 'temporal_attention' in results and results['temporal_attention']:
            all_temporal = []
            for key, df in results['temporal_attention'].items():
                if df is not None and not df.empty:
                    all_temporal.append(df)
            
            if all_temporal:
                temporal_df = pd.concat(all_temporal, ignore_index=True)
                temporal_path = output_dir / 'attention_temporal_samples.csv'
                temporal_df.to_csv(temporal_path, index=False)
                print(f"  ✓ Saved: attention_temporal_samples.csv")
        
        # 2. Aggregated attention by crop
        if 'aggregated_attention' in results and results['aggregated_attention']:
            all_agg = []
            for key, df in results['aggregated_attention'].items():
                if df is not None and not df.empty:
                    all_agg.append(df)
            
            if all_agg:
                agg_df = pd.concat(all_agg, ignore_index=True)
                agg_path = output_dir / 'attention_aggregated_by_crop.csv'
                agg_df.to_csv(agg_path, index=False)
                print(f"  ✓ Saved: attention_aggregated_by_crop.csv")
        
        # 3. Cross-scenario comparison
        if 'scenario_comparison' in results:
            comparison_df = results['scenario_comparison']
            if comparison_df is not None and not comparison_df.empty:
                comparison_path = output_dir / 'attention_scenario_comparison.csv'
                comparison_df.to_csv(comparison_path, index=False)
                print(f"  ✓ Saved: attention_scenario_comparison.csv")
        
        # 4. Attention entropy
        if 'attention_entropy' in results and results['attention_entropy']:
            all_entropy = []
            for key, df in results['attention_entropy'].items():
                if df is not None and not df.empty:
                    all_entropy.append(df)
            
            if all_entropy:
                entropy_df = pd.concat(all_entropy, ignore_index=True)
                entropy_path = output_dir / 'attention_entropy.csv'
                entropy_df.to_csv(entropy_path, index=False)
                print(f"  ✓ Saved: attention_entropy.csv")
        
        print(f"\n✓ Attention analysis exported successfully")