"""
Confusion Matrix Analysis
Detailed confusion matrix analysis and error pattern detection
Exports data for R visualization
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from sklearn.metrics import confusion_matrix


class ConfusionMatrixAnalyzer:
    """
    Confusion matrix analysis and error pattern detection
    
    Analyzes:
    - Confusion matrices (normalized and counts)
    - Error patterns (most confused pairs)
    - Diagonal strength (correct classification rates)
    - Per-class error analysis
    
    All results exported to CSV for R visualization
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize confusion matrix analyzer
        
        Parameters:
        - config: Configuration dictionary
        """
        self.config = config
        self.crop_mapping = config['crop_mapping']
        self.scenarios = config['scenarios']
        self.n_classes = len(self.crop_mapping)
        self.results = {}
    
    def analyze_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str,
        scenario_id: str
    ) -> Dict[str, Any]:
        """
        Complete confusion matrix analysis
        
        Parameters:
        - y_true: True labels
        - y_pred: Predicted labels
        - model_name: Model identifier
        - scenario_id: Scenario identifier
        
        Returns:
        - Dictionary with all confusion matrix data
        """
        
        # Calculate confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        # Export formatted matrices
        cm_long = self._format_confusion_matrix_long(
            cm, cm_normalized, model_name, scenario_id
        )
        
        # Find most confused pairs
        confused_pairs = self._find_confused_pairs(
            cm, cm_normalized, model_name, scenario_id
        )
        
        # Diagonal strength analysis
        diagonal_analysis = self._analyze_diagonal_strength(
            cm_normalized, model_name, scenario_id
        )
        
        # Error analysis per class
        error_analysis = self._analyze_errors_per_class(
            cm, cm_normalized, model_name, scenario_id
        )
        
        return {
            'cm_raw': cm,
            'cm_normalized': cm_normalized,
            'cm_long': cm_long,
            'confused_pairs': confused_pairs,
            'diagonal_analysis': diagonal_analysis,
            'error_analysis': error_analysis
        }
    
    def _format_confusion_matrix_long(
        self,
        cm: np.ndarray,
        cm_normalized: np.ndarray,
        model_name: str,
        scenario_id: str
    ) -> pd.DataFrame:
        """
        Format confusion matrix in long format for R
        
        Returns:
        - DataFrame in long format
        """
        
        data = []
        
        for i in range(self.n_classes):
            for j in range(self.n_classes):
                data.append({
                    'model': model_name,
                    'scenario': scenario_id,
                    'true_class_id': i,
                    'true_class': self.crop_mapping[i],
                    'pred_class_id': j,
                    'pred_class': self.crop_mapping[j],
                    'count': int(cm[i, j]),
                    'rate': float(cm_normalized[i, j]),
                    'is_diagonal': i == j
                })
        
        return pd.DataFrame(data)
    
    def _find_confused_pairs(
        self,
        cm: np.ndarray,
        cm_normalized: np.ndarray,
        model_name: str,
        scenario_id: str,
        top_n: int = 5
    ) -> pd.DataFrame:
        """
        Find most confused crop pairs (excluding diagonal)
        
        Parameters:
        - cm: Raw confusion matrix
        - cm_normalized: Normalized confusion matrix
        - model_name: Model identifier
        - scenario_id: Scenario identifier
        - top_n: Number of top confusions to return
        
        Returns:
        - DataFrame with top confused pairs
        """
        
        confusions = []
        
        for i in range(self.n_classes):
            for j in range(self.n_classes):
                if i != j:  # Exclude diagonal
                    confusions.append({
                        'model': model_name,
                        'scenario': scenario_id,
                        'true_class': self.crop_mapping[i],
                        'pred_class': self.crop_mapping[j],
                        'count': int(cm[i, j]),
                        'rate': float(cm_normalized[i, j]),
                        'error_type': f"{self.crop_mapping[i]}_as_{self.crop_mapping[j]}"
                    })
        
        # Sort by count and take top N
        df = pd.DataFrame(confusions)
        df = df.sort_values('count', ascending=False).head(top_n).reset_index(drop=True)
        df['rank'] = range(1, len(df) + 1)
        
        return df
    
    def _analyze_diagonal_strength(
        self,
        cm_normalized: np.ndarray,
        model_name: str,
        scenario_id: str
    ) -> pd.DataFrame:
        """
        Analyze diagonal strength (correct classification rates)
        
        Returns:
        - DataFrame with per-class correct rates
        """
        
        data = []
        
        for class_id in range(self.n_classes):
            correct_rate = cm_normalized[class_id, class_id]
            error_rate = 1 - correct_rate
            
            data.append({
                'model': model_name,
                'scenario': scenario_id,
                'class_id': class_id,
                'crop_name': self.crop_mapping[class_id],
                'correct_rate': float(correct_rate),
                'error_rate': float(error_rate)
            })
        
        return pd.DataFrame(data)
    
    def _analyze_errors_per_class(
        self,
        cm: np.ndarray,
        cm_normalized: np.ndarray,
        model_name: str,
        scenario_id: str
    ) -> pd.DataFrame:
        """
        Detailed error analysis per class
        
        For each class, identify where errors go
        
        Returns:
        - DataFrame with error distribution per class
        """
        
        data = []
        
        for true_class in range(self.n_classes):
            # Get row (where this class was predicted as)
            row = cm_normalized[true_class, :]
            
            # Total errors
            total_errors = 1 - row[true_class]
            
            # Distribution of errors
            for pred_class in range(self.n_classes):
                if true_class != pred_class:  # Only errors
                    data.append({
                        'model': model_name,
                        'scenario': scenario_id,
                        'true_class': self.crop_mapping[true_class],
                        'predicted_as': self.crop_mapping[pred_class],
                        'error_count': int(cm[true_class, pred_class]),
                        'error_rate': float(row[pred_class]),
                        'error_proportion': float(row[pred_class] / total_errors) if total_errors > 0 else 0
                    })
        
        return pd.DataFrame(data)
    
    def compare_confusion_matrices(
        self,
        results: Dict[str, Dict[str, Any]]
    ) -> pd.DataFrame:
        """
        Compare confusion patterns across models/scenarios
        
        Parameters:
        - results: Dictionary with confusion matrix results
        
        Returns:
        - DataFrame with comparison data
        """
        
        comparison_data = []
        
        for key, result in results.items():
            model_name, scenario_id = key.split('_')
            cm_norm = result['cm_normalized']
            
            # Overall diagonal strength
            diagonal_mean = np.mean(np.diag(cm_norm))
            
            # Off-diagonal strength (confusion level)
            mask = ~np.eye(self.n_classes, dtype=bool)
            off_diagonal_mean = np.mean(cm_norm[mask])
            
            comparison_data.append({
                'model': model_name,
                'scenario': scenario_id,
                'diagonal_strength': float(diagonal_mean),
                'confusion_level': float(off_diagonal_mean),
                'clarity_score': float(diagonal_mean - off_diagonal_mean)
            })
        
        return pd.DataFrame(comparison_data)
    
    def export_to_csv(self, output_dir: Path, results: Dict[str, Any]):
        """
        Export confusion matrix analysis to CSV files
        
        Parameters:
        - output_dir: Output directory
        - results: Dictionary with all confusion matrix results
        """
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nExporting confusion matrix analysis to: {output_dir}")
        
        # Combine all results
        all_cm_long = []
        all_confused_pairs = []
        all_diagonal = []
        all_errors = []
        
        for key, result in results.items():
            all_cm_long.append(result['cm_long'])
            all_confused_pairs.append(result['confused_pairs'])
            all_diagonal.append(result['diagonal_analysis'])
            all_errors.append(result['error_analysis'])
        
        # 1. Confusion matrices (long format)
        cm_long_df = pd.concat(all_cm_long, ignore_index=True)
        cm_long_path = output_dir / 'confusion_matrices_long.csv'
        cm_long_df.to_csv(cm_long_path, index=False)
        print(f"  ✓ Saved: confusion_matrices_long.csv")
        
        # 2. Most confused pairs
        confused_df = pd.concat(all_confused_pairs, ignore_index=True)
        confused_path = output_dir / 'confused_pairs.csv'
        confused_df.to_csv(confused_path, index=False)
        print(f"  ✓ Saved: confused_pairs.csv")
        
        # 3. Diagonal strength
        diagonal_df = pd.concat(all_diagonal, ignore_index=True)
        diagonal_path = output_dir / 'diagonal_strength.csv'
        diagonal_df.to_csv(diagonal_path, index=False)
        print(f"  ✓ Saved: diagonal_strength.csv")
        
        # 4. Error analysis per class
        errors_df = pd.concat(all_errors, ignore_index=True)
        errors_path = output_dir / 'error_analysis_per_class.csv'
        errors_df.to_csv(errors_path, index=False)
        print(f"  ✓ Saved: error_analysis_per_class.csv")
        
        # 5. Comparison across models/scenarios
        comparison_df = self.compare_confusion_matrices(results)
        comparison_path = output_dir / 'confusion_comparison.csv'
        comparison_df.to_csv(comparison_path, index=False)
        print(f"  ✓ Saved: confusion_comparison.csv")
        
        print(f"\n✓ Confusion matrix analysis exported successfully")