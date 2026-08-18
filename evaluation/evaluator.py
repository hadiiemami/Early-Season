"""
Main Evaluation Orchestrator
Coordinates all evaluation components and exports results
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import tensorflow as tf
import pickle

from evaluation.metrics_calculator import MetricsCalculator
from evaluation.confusion_matrix import ConfusionMatrixAnalyzer
from evaluation.per_class_analyzer import PerClassAnalyzer
from evaluation.uncertainty_quantifier import UncertaintyQuantifier


class Evaluator:
    """
    Main evaluation orchestrator
    
    Coordinates:
    - Test set evaluation
    - Confusion matrix analysis
    - Per-class detailed analysis
    - Uncertainty quantification
    
    Exports all results to CSV for R visualization
    """
    
    def __init__(
        self,
        models: Dict[str, Dict[str, tf.keras.Model]],
        test_data: Dict[str, Any],
        config: Dict[str, Any]
    ):
        """
        Initialize evaluator
        
        Parameters:
        - models: Dictionary of trained models {'TFT': {...}, 'ViT': {...}}
        - test_data: Dictionary with test sequences and labels
        - config: Configuration dictionary
        """
        self.models = models
        self.test_data = test_data
        self.config = config
        
        # Initialize component analyzers
        self.metrics_calculator = MetricsCalculator(config)
        self.cm_analyzer = ConfusionMatrixAnalyzer(config)
        self.per_class_analyzer = PerClassAnalyzer(config)
        self.uncertainty_quantifier = UncertaintyQuantifier(config)
        
        self.results = {
            'overall_metrics': [],
            'per_class_metrics': [],
            'confusion_matrices': [],
            'confidence_intervals': [],
            'cm_analysis': {},
            'per_class_detailed': {},
            'uncertainty': {}
        }
    
    def evaluate_model(
        self,
        model: tf.keras.Model,
        X_test: np.ndarray,
        y_test: np.ndarray,
        model_name: str,
        scenario_id: str,
        run_uncertainty: bool = True
    ) -> Dict[str, Any]:
        """
        Complete evaluation for a single model-scenario combination
        
        Parameters:
        - model: Trained model
        - X_test: Test sequences
        - y_test: Test labels
        - model_name: Model identifier
        - scenario_id: Scenario identifier
        - run_uncertainty: Whether to run MC Dropout (slow)
        
        Returns:
        - Dictionary with all evaluation results
        """
        
        print(f"\n{'='*70}")
        print(f"Evaluating: {model_name} - {scenario_id}")
        print(f"{'='*70}")
        
        # Get predictions
        print("  Getting predictions...")
        y_pred_proba = model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        results = {}
        
        # 1. Overall metrics
        print("  Calculating overall metrics...")
        overall_metrics = self.metrics_calculator.calculate_overall_metrics(
            y_test, y_pred, y_pred_proba, model_name, scenario_id
        )
        results['overall_metrics'] = overall_metrics
        self.results['overall_metrics'].append(overall_metrics)
        
        print(f"    Accuracy: {overall_metrics['accuracy']:.4f}")
        print(f"    F1 (weighted): {overall_metrics['f1_weighted']:.4f}")
        print(f"    Kappa: {overall_metrics['kappa']:.4f}")
        
        # 2. Per-class metrics
        print("  Calculating per-class metrics...")
        per_class_metrics = self.metrics_calculator.calculate_per_class_metrics(
            y_test, y_pred, y_pred_proba, model_name, scenario_id
        )
        results['per_class_metrics'] = per_class_metrics
        self.results['per_class_metrics'].append(per_class_metrics)
        
        # 3. Confusion matrix
        print("  Analyzing confusion matrix...")
        cm, cm_df = self.metrics_calculator.calculate_confusion_matrix(
            y_test, y_pred, model_name, scenario_id, normalize=True
        )
        results['confusion_matrix'] = cm
        self.results['confusion_matrices'].append(cm_df)
        
        # 4. Detailed confusion matrix analysis
        print("  Performing detailed confusion matrix analysis...")
        cm_analysis = self.cm_analyzer.analyze_confusion_matrix(
            y_test, y_pred, model_name, scenario_id
        )
        key = f"{model_name}_{scenario_id}"
        self.results['cm_analysis'][key] = cm_analysis
        results['cm_analysis'] = cm_analysis
        
        # 5. Confidence intervals
        print("  Calculating confidence intervals...")
        ci = self.metrics_calculator.calculate_confidence_intervals(
            y_test, y_pred, model_name, scenario_id
        )
        results['confidence_intervals'] = ci
        self.results['confidence_intervals'].append(ci)
        
        # 6. Detailed per-class analysis
        print("  Performing detailed per-class analysis...")
        detailed_per_class = self.per_class_analyzer.calculate_detailed_metrics(
            y_test, y_pred, y_pred_proba, model_name, scenario_id
        )
        self.results['per_class_detailed'][key] = detailed_per_class
        results['per_class_detailed'] = detailed_per_class
        
        # 7. Uncertainty quantification (optional - slow)
        if run_uncertainty:
            print("  Running uncertainty quantification (MC Dropout)...")
            mean_pred, std_pred, all_pred = self.uncertainty_quantifier.mc_dropout_predict(
                model, X_test
            )
            
            uncertainty_metrics = self.uncertainty_quantifier.calculate_uncertainty_metrics(
                mean_pred, std_pred, y_test, model_name, scenario_id
            )
            
            uncertainty_metrics = self.uncertainty_quantifier.categorize_predictions(
                uncertainty_metrics
            )
            
            self.results['uncertainty'][key] = {
                'sample_metrics': uncertainty_metrics,
                'confidence_distribution': self.uncertainty_quantifier.analyze_confidence_distribution(
                    uncertainty_metrics
                ),
                'calibration': self.uncertainty_quantifier.calibration_analysis(
                    uncertainty_metrics
                ),
                'per_class_uncertainty': self.uncertainty_quantifier.per_class_uncertainty(
                    uncertainty_metrics
                )
            }
            results['uncertainty'] = self.results['uncertainty'][key]
        
        print(f"  ✓ Evaluation completed for {model_name}-{scenario_id}")
        
        return results
    
    def evaluate_all(
        self,
        models_to_eval: Optional[List[str]] = None,
        scenarios_to_eval: Optional[List[str]] = None,
        run_uncertainty: bool = True
    ) -> Dict[str, Any]:
        """
        Evaluate all models and scenarios
        
        Parameters:
        - models_to_eval: List of model names to evaluate (default: all)
        - scenarios_to_eval: List of scenarios to evaluate (default: all)
        - run_uncertainty: Whether to run MC Dropout
        
        Returns:
        - Complete results dictionary
        """
        
        if models_to_eval is None:
            models_to_eval = ['TFT', 'ViT']
        
        if scenarios_to_eval is None:
            scenarios_to_eval = list(self.config['scenarios'].keys())
        
        print("\n" + "="*70)
        print("STARTING FULL EVALUATION")
        print("="*70)
        print(f"\nModels: {models_to_eval}")
        print(f"Scenarios: {scenarios_to_eval}")
        print(f"Uncertainty quantification: {'Enabled' if run_uncertainty else 'Disabled'}")
        
        for model_name in models_to_eval:
            for scenario_id in scenarios_to_eval:
                if scenario_id in self.models[model_name]:
                    model = self.models[model_name][scenario_id]
                    X_test = self.test_data['sequences'][scenario_id]
                    y_test = self.test_data['labels']
                    
                    self.evaluate_model(
                        model, X_test, y_test,
                        model_name, scenario_id,
                        run_uncertainty=run_uncertainty
                    )
                else:
                    print(f"\n⚠️  Model {model_name}-{scenario_id} not found, skipping...")
        
        # Additional analyses
        print("\n" + "="*70)
        print("PERFORMING CROSS-MODEL ANALYSES")
        print("="*70)
        
        # Per-class progression analysis
        print("\nAnalyzing per-class progression...")
        for model_name in models_to_eval:
            progression = self.per_class_analyzer.analyze_progression(
                self.results['per_class_detailed'],
                model_name
            )
            self.results.setdefault('per_class_progression', {})[model_name] = progression
        
        # Best/worst classes
        print("Identifying best/worst performing classes...")
        rankings = self.per_class_analyzer.identify_best_worst_classes(
            self.results['per_class_detailed']
        )
        self.results['per_class_rankings'] = rankings
        
        print("\n✓ All evaluations completed successfully")
        
        return self.results
    
    def export_results(self, output_dir: Path):
        """
        Export all results to CSV files
        
        Parameters:
        - output_dir: Base output directory
        """
        
        output_dir = Path(output_dir)
        
        print("\n" + "="*70)
        print("EXPORTING RESULTS TO CSV")
        print("="*70)
        
        # 1. Overall metrics
        metrics_results = {
            'overall_metrics': self.results['overall_metrics'],
            'per_class_metrics': self.results['per_class_metrics'],
            'confusion_matrices': self.results['confusion_matrices'],
            'confidence_intervals': self.results['confidence_intervals']
        }
        self.metrics_calculator.export_to_csv(output_dir, metrics_results)
        
        # 2. Confusion matrix analysis
        if self.results['cm_analysis']:
            self.cm_analyzer.export_to_csv(output_dir, self.results['cm_analysis'])
        
        # 3. Per-class detailed analysis
        per_class_export = {
            'detailed_metrics': self.results['per_class_detailed'],
            'progression': self.results.get('per_class_progression', {}),
            'rankings': self.results.get('per_class_rankings', pd.DataFrame())
        }
        self.per_class_analyzer.export_to_csv(output_dir, per_class_export)
        
        # 4. Uncertainty analysis
        if self.results['uncertainty']:
            uncertainty_export = {
                'sample_metrics': {k: v['sample_metrics'] for k, v in self.results['uncertainty'].items()},
                'confidence_distribution': {k: v['confidence_distribution'] for k, v in self.results['uncertainty'].items()},
                'calibration': {k: v['calibration'] for k, v in self.results['uncertainty'].items()},
                'per_class_uncertainty': {k: v['per_class_uncertainty'] for k, v in self.results['uncertainty'].items()}
            }
            self.uncertainty_quantifier.export_to_csv(output_dir, uncertainty_export)
        
        # 5. Save complete results as pickle
        pickle_path = output_dir / 'evaluation_results_complete.pkl'
        with open(pickle_path, 'wb') as f:
            pickle.dump(self.results, f)
        print(f"\n  ✓ Saved complete results: evaluation_results_complete.pkl")
        
        print("\n" + "="*70)
        print("✅ ALL RESULTS EXPORTED SUCCESSFULLY")
        print("="*70)
    
    def print_summary(self):
        """Print evaluation summary"""
        
        print("\n" + "="*70)
        print("EVALUATION SUMMARY")
        print("="*70)
        
        if self.results['overall_metrics']:
            df = pd.DataFrame(self.results['overall_metrics'])
            print("\nOverall Performance:")
            print(df[['model', 'scenario', 'accuracy', 'f1_weighted', 'kappa']].to_string(index=False))
        
        print(f"\nTotal evaluations: {len(self.results['overall_metrics'])}")
        print(f"CSV files ready for R visualization")