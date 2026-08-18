"""
Metrics calculation and export to CSV
Computes comprehensive evaluation metrics and exports for R visualization
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    cohen_kappa_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


class MetricsCalculator:
    """
    Calculate comprehensive evaluation metrics and export to CSV
    
    Computes:
    - Overall metrics (accuracy, precision, recall, F1, kappa, AUC)
    - Per-class metrics
    - Confusion matrices
    - Confidence intervals
    
    All results exported to CSV for R visualization
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize metrics calculator
        
        Parameters:
        - config: Configuration dictionary with crop_mapping, scenarios
        """
        self.config = config
        self.crop_mapping = config['crop_mapping']
        self.scenarios = config['scenarios']
        self.n_classes = len(self.crop_mapping)
        self.results = {}
        
    def calculate_overall_metrics(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray, 
        y_pred_proba: np.ndarray,
        model_name: str,
        scenario_id: str
    ) -> Dict[str, float]:
        """
        Calculate overall classification metrics
        
        Parameters:
        - y_true: True labels (n_samples,)
        - y_pred: Predicted labels (n_samples,)
        - y_pred_proba: Prediction probabilities (n_samples, n_classes)
        - model_name: Model identifier (TFT/ViT)
        - scenario_id: Scenario identifier (S1/S2/S3/S4)
        
        Returns:
        - Dictionary of metrics
        """
        
        # Basic metrics
        accuracy = accuracy_score(y_true, y_pred)
        
        # Precision, Recall, F1
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            y_true, y_pred, average='macro', zero_division=0
        )
        
        precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
            y_true, y_pred, average='weighted', zero_division=0
        )
        
        # Cohen's Kappa
        kappa = cohen_kappa_score(y_true, y_pred)
        
        # AUC-ROC
        try:
            y_true_onehot = tf.keras.utils.to_categorical(y_true, num_classes=self.n_classes)
            auc_macro = roc_auc_score(y_true_onehot, y_pred_proba, average='macro')
            auc_weighted = roc_auc_score(y_true_onehot, y_pred_proba, average='weighted')
        except:
            auc_macro = 0.0
            auc_weighted = 0.0
        
        return {
            'model': model_name,
            'scenario': scenario_id,
            'accuracy': accuracy,
            'precision_macro': precision_macro,
            'recall_macro': recall_macro,
            'f1_macro': f1_macro,
            'precision_weighted': precision_weighted,
            'recall_weighted': recall_weighted,
            'f1_weighted': f1_weighted,
            'kappa': kappa,
            'auc_macro': auc_macro,
            'auc_weighted': auc_weighted
        }
    
    def calculate_per_class_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray,
        model_name: str,
        scenario_id: str
    ) -> pd.DataFrame:
        """
        Calculate per-class detailed metrics
        
        Parameters:
        - y_true: True labels
        - y_pred: Predicted labels
        - y_pred_proba: Prediction probabilities
        - model_name: Model identifier
        - scenario_id: Scenario identifier
        
        Returns:
        - DataFrame with per-class metrics
        """
        
        per_class_data = []
        
        for class_id in range(self.n_classes):
            # Binary classification for this class
            y_true_binary = (y_true == class_id).astype(int)
            y_pred_binary = (y_pred == class_id).astype(int)
            y_proba_class = y_pred_proba[:, class_id]
            
            # Calculate confusion matrix elements
            tp = np.sum((y_true_binary == 1) & (y_pred_binary == 1))
            fp = np.sum((y_true_binary == 0) & (y_pred_binary == 1))
            fn = np.sum((y_true_binary == 1) & (y_pred_binary == 0))
            tn = np.sum((y_true_binary == 0) & (y_pred_binary == 0))
            
            # Calculate metrics
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            
            # Matthews Correlation Coefficient
            mcc_denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            mcc = ((tp * tn) - (fp * fn)) / mcc_denominator if mcc_denominator > 0 else 0
            
            # AUC for this class
            try:
                from sklearn.metrics import roc_auc_score
                auc = roc_auc_score(y_true_binary, y_proba_class)
            except:
                auc = 0.0
            
            # Support
            support = np.sum(y_true == class_id)
            
            per_class_data.append({
                'model': model_name,
                'scenario': scenario_id,
                'crop_id': class_id,
                'crop_name': self.crop_mapping[class_id],
                'support': int(support),
                'tp': int(tp),
                'fp': int(fp),
                'fn': int(fn),
                'tn': int(tn),
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'specificity': specificity,
                'mcc': mcc,
                'auc': auc
            })
        
        return pd.DataFrame(per_class_data)
    
    def calculate_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str,
        scenario_id: str,
        normalize: bool = True
    ) -> Tuple[np.ndarray, pd.DataFrame]:
        """
        Calculate confusion matrix and format for export
        
        Parameters:
        - y_true: True labels
        - y_pred: Predicted labels
        - model_name: Model identifier
        - scenario_id: Scenario identifier
        - normalize: Whether to normalize by row
        
        Returns:
        - Raw confusion matrix
        - DataFrame formatted for CSV export
        """
        
        # Calculate confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Normalize if requested
        if normalize:
            cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        else:
            cm_normalized = cm
        
        # Create long-format DataFrame for R
        cm_data = []
        
        for i in range(self.n_classes):
            for j in range(self.n_classes):
                cm_data.append({
                    'model': model_name,
                    'scenario': scenario_id,
                    'true_class': self.crop_mapping[i],
                    'true_class_id': i,
                    'pred_class': self.crop_mapping[j],
                    'pred_class_id': j,
                    'count': int(cm[i, j]),
                    'rate': cm_normalized[i, j] if normalize else cm[i, j],
                    'normalized': normalize
                })
        
        return cm, pd.DataFrame(cm_data)
    
    def calculate_confidence_intervals(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str,
        scenario_id: str,
        confidence: float = 0.95
    ) -> Dict[str, float]:
        """
        Calculate confidence intervals for accuracy using Wilson score interval
        
        Parameters:
        - y_true: True labels
        - y_pred: Predicted labels
        - model_name: Model identifier
        - scenario_id: Scenario identifier
        - confidence: Confidence level (default 0.95)
        
        Returns:
        - Dictionary with CI bounds
        """
        
        from scipy.stats import norm
        
        accuracy = accuracy_score(y_true, y_pred)
        n_samples = len(y_true)
        z = norm.ppf((1 + confidence) / 2)
        
        denominator = 1 + z**2 / n_samples
        center = (accuracy + z**2 / (2 * n_samples)) / denominator
        margin = z * np.sqrt((accuracy * (1 - accuracy) / n_samples + 
                             z**2 / (4 * n_samples**2))) / denominator
        
        ci_lower = max(0, center - margin)
        ci_upper = min(1, center + margin)
        
        return {
            'model': model_name,
            'scenario': scenario_id,
            'accuracy': accuracy,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'ci_width': ci_upper - ci_lower,
            'confidence_level': confidence,
            'n_samples': n_samples
        }
    
    def export_to_csv(self, output_dir: Path, results: Dict[str, Any]):
        """
        Export all metrics to CSV files
        
        Parameters:
        - output_dir: Output directory for CSV files
        - results: Dictionary containing all computed metrics
        """
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nExporting metrics to: {output_dir}")
        
        # 1. Overall metrics summary
        if 'overall_metrics' in results:
            overall_df = pd.DataFrame(results['overall_metrics'])
            overall_path = output_dir / 'overall_metrics.csv'
            overall_df.to_csv(overall_path, index=False)
            print(f"  ✓ Saved: overall_metrics.csv")
        
        # 2. Per-class metrics
        if 'per_class_metrics' in results:
            per_class_df = pd.concat(results['per_class_metrics'], ignore_index=True)
            per_class_path = output_dir / 'per_class_metrics.csv'
            per_class_df.to_csv(per_class_path, index=False)
            print(f"  ✓ Saved: per_class_metrics.csv")
        
        # 3. Confusion matrices
        if 'confusion_matrices' in results:
            cm_df = pd.concat(results['confusion_matrices'], ignore_index=True)
            cm_path = output_dir / 'confusion_matrices.csv'
            cm_df.to_csv(cm_path, index=False)
            print(f"  ✓ Saved: confusion_matrices.csv")
        
        # 4. Confidence intervals
        if 'confidence_intervals' in results:
            ci_df = pd.DataFrame(results['confidence_intervals'])
            ci_path = output_dir / 'confidence_intervals.csv'
            ci_df.to_csv(ci_path, index=False)
            print(f"  ✓ Saved: confidence_intervals.csv")
        
        print(f"\n✓ All metrics exported successfully")