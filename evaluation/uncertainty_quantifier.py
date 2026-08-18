"""
Uncertainty Quantification using Monte Carlo Dropout
Quantifies prediction confidence and identifies uncertain samples
Exports data for R visualization
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import tensorflow as tf
from sklearn.metrics import accuracy_score
from scipy.stats import entropy


class UncertaintyQuantifier:
    """
    Monte Carlo Dropout for uncertainty quantification
    
    Analyzes:
    - Prediction confidence and uncertainty
    - Predictive entropy
    - Confident vs confused predictions
    - Calibration analysis
    - Per-class uncertainty patterns
    
    All results exported to CSV for R visualization
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize uncertainty quantifier
        
        Parameters:
        - config: Configuration dictionary with MC dropout settings
        """
        self.config = config
        self.crop_mapping = config['crop_mapping']
        self.scenarios = config['scenarios']
        self.n_classes = len(self.crop_mapping)
        
        # MC Dropout configuration
        self.n_iterations = config.get('mc_iterations', 50)
        self.confidence_threshold = config.get('confidence_threshold', 0.8)
        self.entropy_threshold = config.get('entropy_threshold', 0.5)
        
        self.results = {}
    
    def mc_dropout_predict(
        self,
        model: tf.keras.Model,
        X: np.ndarray,
        n_iterations: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Perform Monte Carlo Dropout prediction
        
        Parameters:
        - model: Trained model
        - X: Input data
        - n_iterations: Number of forward passes (default: self.n_iterations)
        
        Returns:
        - mean_predictions: Average prediction across iterations
        - std_predictions: Standard deviation (uncertainty)
        - all_predictions: All predictions for analysis
        """
        
        if n_iterations is None:
            n_iterations = self.n_iterations
        
        predictions = []
        
        print(f"  Running {n_iterations} forward passes with dropout enabled...")
        
        for i in range(n_iterations):
            # Forward pass with dropout enabled (training=True)
            pred = model(X, training=True)
            predictions.append(pred.numpy())
            
            if (i + 1) % 10 == 0:
                print(f"    Completed {i + 1}/{n_iterations} iterations")
        
        predictions = np.array(predictions)  # Shape: (n_iterations, n_samples, n_classes)
        
        # Calculate statistics
        mean_pred = np.mean(predictions, axis=0)
        std_pred = np.std(predictions, axis=0)
        
        return mean_pred, std_pred, predictions
    
    def calculate_uncertainty_metrics(
        self,
        mean_pred: np.ndarray,
        std_pred: np.ndarray,
        y_true: np.ndarray,
        model_name: str,
        scenario_id: str
    ) -> pd.DataFrame:
        """
        Calculate comprehensive uncertainty metrics
        
        Parameters:
        - mean_pred: Mean predictions (n_samples, n_classes)
        - std_pred: Std predictions (n_samples, n_classes)
        - y_true: True labels
        - model_name: Model identifier
        - scenario_id: Scenario identifier
        
        Returns:
        - DataFrame with uncertainty metrics per sample
        """
        
        # Predicted class and confidence
        pred_class = np.argmax(mean_pred, axis=1)
        pred_confidence = np.max(mean_pred, axis=1)
        
        # Uncertainty for predicted class
        pred_uncertainty = std_pred[np.arange(len(pred_class)), pred_class]
        
        # Predictive entropy
        epsilon = 1e-10
        pred_entropy = -np.sum(mean_pred * np.log(mean_pred + epsilon), axis=1)
        
        # Maximum std across all classes
        max_std = np.max(std_pred, axis=1)
        
        # Coefficient of variation
        cv = pred_uncertainty / (pred_confidence + epsilon)
        
        # Correctness
        is_correct = (pred_class == y_true).astype(int)
        
        # Create DataFrame
        data = []
        
        for i in range(len(y_true)):
            data.append({
                'model': model_name,
                'scenario': scenario_id,
                'sample_id': i,
                'true_class': self.crop_mapping[y_true[i]],
                'pred_class': self.crop_mapping[pred_class[i]],
                'is_correct': is_correct[i],
                'confidence': float(pred_confidence[i]),
                'uncertainty': float(pred_uncertainty[i]),
                'entropy': float(pred_entropy[i]),
                'max_std': float(max_std[i]),
                'cv': float(cv[i])
            })
        
        return pd.DataFrame(data)
    
    def categorize_predictions(
        self,
        uncertainty_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Categorize predictions as confident/uncertain/confused
        
        Parameters:
        - uncertainty_df: DataFrame with uncertainty metrics
        
        Returns:
        - DataFrame with categories added
        """
        
        df = uncertainty_df.copy()
        
        # Confident: high confidence, low entropy
        confident_mask = (df['confidence'] > self.confidence_threshold) & \
                        (df['entropy'] < self.entropy_threshold)
        
        # Confused: low confidence OR high entropy
        confused_mask = (df['confidence'] < (1 - self.confidence_threshold)) | \
                       (df['entropy'] > self.entropy_threshold)
        
        # Uncertain: everything else
        uncertain_mask = ~(confident_mask | confused_mask)
        
        # Add category
        df['category'] = 'uncertain'
        df.loc[confident_mask, 'category'] = 'confident'
        df.loc[confused_mask, 'category'] = 'confused'
        
        return df
    
    def analyze_confidence_distribution(
        self,
        uncertainty_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Analyze confidence distribution by category and correctness
        
        Parameters:
        - uncertainty_df: DataFrame with uncertainty metrics and categories
        
        Returns:
        - DataFrame with distribution summary
        """
        
        summary_data = []
        
        model = uncertainty_df['model'].iloc[0]
        scenario = uncertainty_df['scenario'].iloc[0]
        
        # Overall statistics
        for category in ['confident', 'uncertain', 'confused']:
            cat_df = uncertainty_df[uncertainty_df['category'] == category]
            
            if len(cat_df) > 0:
                # Split by correctness
                correct_df = cat_df[cat_df['is_correct'] == 1]
                incorrect_df = cat_df[cat_df['is_correct'] == 0]
                
                summary_data.append({
                    'model': model,
                    'scenario': scenario,
                    'category': category,
                    'correctness': 'correct',
                    'count': len(correct_df),
                    'percentage': len(correct_df) / len(uncertainty_df) * 100,
                    'mean_confidence': float(correct_df['confidence'].mean()) if len(correct_df) > 0 else 0,
                    'mean_entropy': float(correct_df['entropy'].mean()) if len(correct_df) > 0 else 0,
                    'accuracy': len(correct_df) / len(cat_df) * 100 if len(cat_df) > 0 else 0
                })
                
                summary_data.append({
                    'model': model,
                    'scenario': scenario,
                    'category': category,
                    'correctness': 'incorrect',
                    'count': len(incorrect_df),
                    'percentage': len(incorrect_df) / len(uncertainty_df) * 100,
                    'mean_confidence': float(incorrect_df['confidence'].mean()) if len(incorrect_df) > 0 else 0,
                    'mean_entropy': float(incorrect_df['entropy'].mean()) if len(incorrect_df) > 0 else 0,
                    'accuracy': 0
                })
        
        return pd.DataFrame(summary_data)
    
    def calibration_analysis(
        self,
        uncertainty_df: pd.DataFrame,
        n_bins: int = 10
    ) -> pd.DataFrame:
        """
        Analyze model calibration (confidence vs accuracy)
        
        Parameters:
        - uncertainty_df: DataFrame with uncertainty metrics
        - n_bins: Number of confidence bins
        
        Returns:
        - DataFrame with calibration data
        """
        
        model = uncertainty_df['model'].iloc[0]
        scenario = uncertainty_df['scenario'].iloc[0]
        
        # Create confidence bins
        bins = np.linspace(0, 1, n_bins + 1)
        bin_indices = np.digitize(uncertainty_df['confidence'], bins)
        
        calibration_data = []
        
        for bin_idx in range(1, n_bins + 1):
            mask = bin_indices == bin_idx
            bin_df = uncertainty_df[mask]
            
            if len(bin_df) > 0:
                mean_confidence = bin_df['confidence'].mean()
                accuracy = bin_df['is_correct'].mean()
                count = len(bin_df)
                
                calibration_data.append({
                    'model': model,
                    'scenario': scenario,
                    'bin': bin_idx,
                    'bin_lower': bins[bin_idx - 1],
                    'bin_upper': bins[bin_idx],
                    'mean_confidence': float(mean_confidence),
                    'accuracy': float(accuracy),
                    'count': int(count),
                    'calibration_error': float(abs(mean_confidence - accuracy))
                })
        
        return pd.DataFrame(calibration_data)
    
    def per_class_uncertainty(
        self,
        uncertainty_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Analyze uncertainty patterns per class
        
        Parameters:
        - uncertainty_df: DataFrame with uncertainty metrics
        
        Returns:
        - DataFrame with per-class uncertainty summary
        """
        
        model = uncertainty_df['model'].iloc[0]
        scenario = uncertainty_df['scenario'].iloc[0]
        
        per_class_data = []
        
        for class_id in range(self.n_classes):
            crop_name = self.crop_mapping[class_id]
            class_df = uncertainty_df[uncertainty_df['true_class'] == crop_name]
            
            if len(class_df) > 0:
                per_class_data.append({
                    'model': model,
                    'scenario': scenario,
                    'crop_id': class_id,
                    'crop_name': crop_name,
                    'n_samples': len(class_df),
                    'mean_confidence': float(class_df['confidence'].mean()),
                    'std_confidence': float(class_df['confidence'].std()),
                    'mean_uncertainty': float(class_df['uncertainty'].mean()),
                    'std_uncertainty': float(class_df['uncertainty'].std()),
                    'mean_entropy': float(class_df['entropy'].mean()),
                    'std_entropy': float(class_df['entropy'].std()),
                    'accuracy': float(class_df['is_correct'].mean())
                })
        
        return pd.DataFrame(per_class_data)
    
    def export_to_csv(self, output_dir: Path, results: Dict[str, Any]):
        """
        Export uncertainty analysis to CSV files
        
        Parameters:
        - output_dir: Output directory
        - results: Dictionary with all uncertainty results
        """
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nExporting uncertainty analysis to: {output_dir}")
        
        # 1. Sample-level uncertainty metrics
        if 'sample_metrics' in results:
            all_samples = []
            for key, df in results['sample_metrics'].items():
                all_samples.append(df)
            
            samples_df = pd.concat(all_samples, ignore_index=True)
            samples_path = output_dir / 'uncertainty_sample_level.csv'
            samples_df.to_csv(samples_path, index=False)
            print(f"  ✓ Saved: uncertainty_sample_level.csv")
        
        # 2. Confidence distribution summary
        if 'confidence_distribution' in results:
            all_dist = []
            for key, df in results['confidence_distribution'].items():
                all_dist.append(df)
            
            dist_df = pd.concat(all_dist, ignore_index=True)
            dist_path = output_dir / 'confidence_distribution.csv'
            dist_df.to_csv(dist_path, index=False)
            print(f"  ✓ Saved: confidence_distribution.csv")
        
        # 3. Calibration analysis
        if 'calibration' in results:
            all_calib = []
            for key, df in results['calibration'].items():
                all_calib.append(df)
            
            calib_df = pd.concat(all_calib, ignore_index=True)
            calib_path = output_dir / 'calibration_analysis.csv'
            calib_df.to_csv(calib_path, index=False)
            print(f"  ✓ Saved: calibration_analysis.csv")
        
        # 4. Per-class uncertainty
        if 'per_class_uncertainty' in results:
            all_per_class = []
            for key, df in results['per_class_uncertainty'].items():
                all_per_class.append(df)
            
            per_class_df = pd.concat(all_per_class, ignore_index=True)
            per_class_path = output_dir / 'per_class_uncertainty.csv'
            per_class_df.to_csv(per_class_path, index=False)
            print(f"  ✓ Saved: per_class_uncertainty.csv")
        
        print(f"\n✓ Uncertainty analysis exported successfully")