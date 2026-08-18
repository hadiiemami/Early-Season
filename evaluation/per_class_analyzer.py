"""
Per-Class Detailed Analysis
Comprehensive per-class metrics and analysis
Exports data for R visualization
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score


class PerClassAnalyzer:
    """
    Detailed per-class performance analysis
    
    Analyzes:
    - Per-class metrics (precision, recall, F1, specificity, MCC, AUC)
    - Performance progression across scenarios
    - Best/worst performing classes
    - Improvement analysis (S1 → S4)
    
    All results exported to CSV for R visualization
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize per-class analyzer
        
        Parameters:
        - config: Configuration dictionary
        """
        self.config = config
        self.crop_mapping = config['crop_mapping']
        self.scenarios = config['scenarios']
        self.n_classes = len(self.crop_mapping)
        self.results = {}
    
    def calculate_detailed_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray,
        model_name: str,
        scenario_id: str
    ) -> pd.DataFrame:
        """
        Calculate comprehensive per-class metrics
        
        Parameters:
        - y_true: True labels
        - y_pred: Predicted labels
        - y_pred_proba: Prediction probabilities
        - model_name: Model identifier
        - scenario_id: Scenario identifier
        
        Returns:
        - DataFrame with detailed per-class metrics
        """
        
        metrics_data = []
        
        for class_id in range(self.n_classes):
            metrics = self._calculate_single_class_metrics(
                y_true, y_pred, y_pred_proba, class_id
            )
            
            metrics['model'] = model_name
            metrics['scenario'] = scenario_id
            metrics['crop_id'] = class_id
            metrics['crop_name'] = self.crop_mapping[class_id]
            
            metrics_data.append(metrics)
        
        return pd.DataFrame(metrics_data)
    
    def _calculate_single_class_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray,
        class_id: int
    ) -> Dict[str, float]:
        """
        Calculate metrics for a single class
        
        Returns:
        - Dictionary with all metrics for this class
        """
        
        # Binary classification for this class
        y_true_binary = (y_true == class_id).astype(int)
        y_pred_binary = (y_pred == class_id).astype(int)
        y_proba_class = y_pred_proba[:, class_id]
        
        # Confusion matrix elements
        tp = np.sum((y_true_binary == 1) & (y_pred_binary == 1))
        fp = np.sum((y_true_binary == 0) & (y_pred_binary == 1))
        fn = np.sum((y_true_binary == 1) & (y_pred_binary == 0))
        tn = np.sum((y_true_binary == 0) & (y_pred_binary == 0))
        
        # Basic metrics
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        # Accuracy for this class (binary)
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
        
        # Matthews Correlation Coefficient
        mcc_denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = ((tp * tn) - (fp * fn)) / mcc_denominator if mcc_denominator > 0 else 0
        
        # F-beta scores (F0.5 and F2)
        beta_05 = 0.5
        f05_score = ((1 + beta_05**2) * precision * recall) / ((beta_05**2 * precision) + recall) if (precision + recall) > 0 else 0
        
        beta_2 = 2
        f2_score = ((1 + beta_2**2) * precision * recall) / ((beta_2**2 * precision) + recall) if (precision + recall) > 0 else 0
        
        # AUC
        try:
            auc = roc_auc_score(y_true_binary, y_proba_class)
        except:
            auc = 0.0
        
        # Support
        support = np.sum(y_true == class_id)
        
        # Balanced accuracy
        balanced_acc = (recall + specificity) / 2
        
        return {
            'support': int(support),
            'tp': int(tp),
            'fp': int(fp),
            'fn': int(fn),
            'tn': int(tn),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1_score),
            'f05_score': float(f05_score),
            'f2_score': float(f2_score),
            'specificity': float(specificity),
            'accuracy': float(accuracy),
            'balanced_accuracy': float(balanced_acc),
            'mcc': float(mcc),
            'auc': float(auc)
        }
    
    def analyze_progression(
        self,
        results: Dict[str, pd.DataFrame],
        model_name: str
    ) -> pd.DataFrame:
        """
        Analyze performance progression across scenarios
        
        Parameters:
        - results: Dictionary mapping scenario_id to metrics DataFrame
        - model_name: Model to analyze
        
        Returns:
        - DataFrame with progression analysis
        """
        
        progression_data = []
        
        for class_id in range(self.n_classes):
            class_progression = {
                'model': model_name,
                'crop_id': class_id,
                'crop_name': self.crop_mapping[class_id]
            }
            
            # Get F1 scores across scenarios
            for scenario_id in ['S1', 'S2', 'S3', 'S4']:
                key = f"{model_name}_{scenario_id}"
                if key in results:
                    df = results[key]
                    class_row = df[df['crop_id'] == class_id]
                    if not class_row.empty:
                        class_progression[f'f1_{scenario_id}'] = float(class_row['f1_score'].values[0])
            
            # Calculate improvement S1 → S4
            if 'f1_S1' in class_progression and 'f1_S4' in class_progression:
                f1_s1 = class_progression['f1_S1']
                f1_s4 = class_progression['f1_S4']
                
                class_progression['absolute_gain'] = f1_s4 - f1_s1
                class_progression['relative_gain'] = ((f1_s4 - f1_s1) / f1_s1 * 100) if f1_s1 > 0 else 0
            
            progression_data.append(class_progression)
        
        return pd.DataFrame(progression_data)
    
    def identify_best_worst_classes(
        self,
        results: Dict[str, pd.DataFrame],
        metric: str = 'f1_score'
    ) -> pd.DataFrame:
        """
        Identify best and worst performing classes
        
        Parameters:
        - results: Dictionary with per-class results
        - metric: Metric to use for ranking
        
        Returns:
        - DataFrame with rankings
        """
        
        ranking_data = []
        
        for key, df in results.items():
            model_name, scenario_id = key.split('_')
            
            # Sort by metric
            df_sorted = df.sort_values(metric, ascending=False).reset_index(drop=True)
            
            for idx, row in df_sorted.iterrows():
                ranking_data.append({
                    'model': model_name,
                    'scenario': scenario_id,
                    'crop_name': row['crop_name'],
                    'rank': idx + 1,
                    'metric': metric,
                    'value': row[metric],
                    'category': 'best' if idx < 2 else ('worst' if idx >= len(df_sorted) - 2 else 'middle')
                })
        
        return pd.DataFrame(ranking_data)
    
    def export_to_csv(self, output_dir: Path, results: Dict[str, Any]):
        """
        Export per-class analysis to CSV files
        
        Parameters:
        - output_dir: Output directory
        - results: Dictionary with all per-class results
        """
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nExporting per-class analysis to: {output_dir}")
        
        # 1. Detailed metrics (all models and scenarios)
        if 'detailed_metrics' in results:
            all_metrics = []
            for key, df in results['detailed_metrics'].items():
                all_metrics.append(df)
            
            metrics_df = pd.concat(all_metrics, ignore_index=True)
            metrics_path = output_dir / 'per_class_detailed_metrics.csv'
            metrics_df.to_csv(metrics_path, index=False)
            print(f"  ✓ Saved: per_class_detailed_metrics.csv")
        
        # 2. Progression analysis
        if 'progression' in results:
            progression_df = pd.concat(results['progression'].values(), ignore_index=True)
            progression_path = output_dir / 'per_class_progression.csv'
            progression_df.to_csv(progression_path, index=False)
            print(f"  ✓ Saved: per_class_progression.csv")
        
        # 3. Best/worst rankings
        if 'rankings' in results:
            rankings_df = results['rankings']
            rankings_path = output_dir / 'per_class_rankings.csv'
            rankings_df.to_csv(rankings_path, index=False)
            print(f"  ✓ Saved: per_class_rankings.csv")
        
        print(f"\n✓ Per-class analysis exported successfully")