"""
Execute model evaluation on test set.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import joblib
import pickle
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    confusion_matrix, classification_report, 
    accuracy_score, precision_recall_fscore_support
)

from models.tft import TemporalFusionTransformer
from models.vit import VisionTransformerTS
from models.layers.embedding import PatchEmbedding
from models.layers.positional import PositionalEncoding
from models.layers.attention import TransformerBlock

from config.paths import DATA_EXPORTS
from config.model_config import DataConfig, ModelConfig


def load_and_evaluate_model(model_path, X_test, y_test, model_type, scenario_id):
    """
    Recreate model, load weights, and evaluate.
    
    Parameters
    ----------
    model_path : str
        Path to saved model
    X_test : np.ndarray
        Test sequences
    y_test : np.ndarray
        Test labels
    model_type : str
        'TFT' or 'ViT'
    scenario_id : str
        Scenario identifier
    
    Returns
    -------
    dict
        Evaluation metrics
    """
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    # Recreate model architecture
    if model_type == 'TFT':
        model = TemporalFusionTransformer(
            n_classes=ModelConfig.N_CLASSES,
            d_model=ModelConfig.D_MODEL,
            num_heads=ModelConfig.NUM_HEADS,
            lstm_units=ModelConfig.LSTM_UNITS,
            dropout_rate=ModelConfig.DROPOUT_RATE
        )
    else:
        model = VisionTransformerTS(
            n_classes=ModelConfig.N_CLASSES,
            d_model=ModelConfig.D_MODEL,
            num_heads=ModelConfig.NUM_HEADS,
            num_layers=ModelConfig.NUM_LAYERS,
            ff_dim=ModelConfig.FF_DIM,
            dropout_rate=ModelConfig.DROPOUT_RATE
        )
    
    # Build model with correct input shape
    _ = model(X_test[:1], training=False)
    
    # Load weights
    try:
        loaded_model = tf.keras.models.load_model(model_path, compile=False)
        model.set_weights(loaded_model.get_weights())
        del loaded_model
    except Exception as e:
        raise Exception(f"Could not load weights: {str(e)}")
    
    # Get predictions
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average='weighted'
    )
    
    cm = confusion_matrix(y_test, y_pred)
    
    class_report = classification_report(
        y_test, y_pred, 
        target_names=[DataConfig.CROP_MAPPING[i] for i in range(5)],
        output_dict=True
    )
    
    results = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm,
        'classification_report': class_report,
        'predictions': y_pred,
        'probabilities': y_pred_proba
    }
    
    return results


def export_confusion_matrix(cm, model_name, scenario_id, output_dir):
    """
    Export confusion matrix to CSV.
    
    Parameters
    ----------
    cm : np.ndarray
        Confusion matrix
    model_name : str
        Model identifier
    scenario_id : str
        Scenario identifier
    output_dir : Path
        Output directory
    
    Returns
    -------
    Path
        Path to exported file
    """
    records = []
    
    for true_class in range(5):
        for pred_class in range(5):
            records.append({
                'model': model_name,
                'scenario': scenario_id,
                'true_class': DataConfig.CROP_MAPPING[true_class],
                'predicted_class': DataConfig.CROP_MAPPING[pred_class],
                'count': int(cm[true_class, pred_class])
            })
    
    df = pd.DataFrame(records)
    output_path = output_dir / f"confusion_matrix_{model_name}_{scenario_id}.csv"
    df.to_csv(output_path, index=False)
    
    return output_path


def export_evaluation_summary(all_results, output_dir):
    """
    Export evaluation summary for all models.
    
    Parameters
    ----------
    all_results : dict
        Dictionary containing all evaluation results
    output_dir : Path
        Output directory
    
    Returns
    -------
    Path
        Path to exported file
    """
    records = []
    
    for model_name in ['TFT', 'ViT']:
        for scenario_id in DataConfig.SCENARIOS.keys():
            if all_results[model_name][scenario_id] is not None:
                result = all_results[model_name][scenario_id]
                
                records.append({
                    'model': model_name,
                    'scenario': scenario_id,
                    'scenario_name': DataConfig.SCENARIOS[scenario_id]['name'],
                    'accuracy': result['accuracy'],
                    'precision': result['precision'],
                    'recall': result['recall'],
                    'f1_score': result['f1_score']
                })
    
    df = pd.DataFrame(records)
    output_path = output_dir / "evaluation_summary.csv"
    df.to_csv(output_path, index=False)
    print(f"Exported: {output_path}")
    
    return output_path


def export_per_class_metrics(all_results, output_dir):
    """
    Export per-class evaluation metrics.
    
    Parameters
    ----------
    all_results : dict
        Dictionary containing all evaluation results
    output_dir : Path
        Output directory
    
    Returns
    -------
    Path
        Path to exported file
    """
    records = []
    
    for model_name in ['TFT', 'ViT']:
        for scenario_id in DataConfig.SCENARIOS.keys():
            if all_results[model_name][scenario_id] is not None:
                result = all_results[model_name][scenario_id]
                class_report = result['classification_report']
                
                for class_name in [DataConfig.CROP_MAPPING[i] for i in range(5)]:
                    if class_name in class_report:
                        metrics = class_report[class_name]
                        records.append({
                            'model': model_name,
                            'scenario': scenario_id,
                            'crop_type': class_name,
                            'precision': metrics['precision'],
                            'recall': metrics['recall'],
                            'f1_score': metrics['f1-score'],
                            'support': int(metrics['support'])
                        })
    
    df = pd.DataFrame(records)
    output_path = output_dir / "per_class_metrics.csv"
    df.to_csv(output_path, index=False)
    print(f"Exported: {output_path}")
    
    return output_path


def main():
    """Execute complete evaluation pipeline."""
    
    print("\n" + "=" * 70)
    print("EARLY-SEASON CROP MAPPING - MODEL EVALUATION")
    print("=" * 70)
    
    # Load preprocessed data
    print("\nLoading test data...")
    data_path = Path("outputs/preprocessed_data.pkl")
    
    if not data_path.exists():
        print("\nError: Preprocessed data not found!")
        return
    
    data_dict = joblib.load(data_path)
    test_sequences = data_dict['test_sequences']
    y_test = data_dict['y_test']
    
    # Load training results
    results_path = Path("outputs/results/training_results.pkl")
    
    if not results_path.exists():
        print("\nError: Training results not found!")
        return
    
    with open(results_path, 'rb') as f:
        training_results = pickle.load(f)
    
    best_models = training_results['best_models']
    
    # Evaluate all models
    print("\nEvaluating models on test set...")
    all_results = {'TFT': {}, 'ViT': {}}
    
    for model_name in ['TFT', 'ViT']:
        print(f"\n{model_name} Models:")
        print("=" * 50)
        
        for scenario_id in DataConfig.SCENARIOS.keys():
            model_path = best_models[model_name][scenario_id]
            
            if model_path is None or not Path(model_path).exists():
                print(f"  {scenario_id}: Model not found")
                all_results[model_name][scenario_id] = None
                continue
            
            try:
                print(f"  {scenario_id}: Evaluating...")
                
                results = load_and_evaluate_model(
                    model_path,
                    test_sequences[scenario_id],
                    y_test,
                    model_name,
                    scenario_id
                )
                
                all_results[model_name][scenario_id] = results
                
                print(f"    Accuracy: {results['accuracy']:.4f}")
                print(f"    F1-Score: {results['f1_score']:.4f}")
                
                tf.keras.backend.clear_session()
                
            except Exception as e:
                print(f"    Error: {str(e)}")
                all_results[model_name][scenario_id] = None
    
    # Export results
    print("\nExporting evaluation results...")
    output_dir = DATA_EXPORTS / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Export confusion matrices
    for model_name in ['TFT', 'ViT']:
        for scenario_id in DataConfig.SCENARIOS.keys():
            if all_results[model_name][scenario_id] is not None:
                cm = all_results[model_name][scenario_id]['confusion_matrix']
                export_confusion_matrix(cm, model_name, scenario_id, output_dir)
    
    # Export summaries
    export_evaluation_summary(all_results, output_dir)
    export_per_class_metrics(all_results, output_dir)
    
    # Save complete results
    results_file = Path("outputs/results/evaluation_results.pkl")
    with open(results_file, 'wb') as f:
        pickle.dump(all_results, f)
    
    print(f"\nComplete results saved: {results_file}")
    
    print("\n" + "=" * 70)
    print("EVALUATION COMPLETED")
    print("=" * 70)
    print("\nNext step: Generate R visualizations")
    print("  Rscript scripts/generate_all_figures.R")


if __name__ == "__main__":
    main()