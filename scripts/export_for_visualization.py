"""
Export training results for R visualization.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pickle
import pandas as pd
import json
from datetime import datetime

from config.paths import DATA_EXPORTS, METADATA_EXPORTS
from config.model_config import DataConfig


def export_training_history(training_results, output_dir):
    """
    Export training history curves for all models.
    
    Parameters
    ----------
    training_results : dict
        Dictionary containing training histories
    output_dir : Path
        Output directory
    """
    records = []
    
    for model_name in ['TFT', 'ViT']:
        for scenario_id in DataConfig.SCENARIOS.keys():
            if training_results[model_name][scenario_id] is not None:
                history = training_results[model_name][scenario_id]
                
                for epoch in range(len(history['loss'])):
                    records.append({
                        'model': model_name,
                        'scenario': scenario_id,
                        'scenario_name': DataConfig.SCENARIOS[scenario_id]['name'],
                        'epoch': epoch + 1,
                        'train_loss': history['loss'][epoch],
                        'train_accuracy': history['accuracy'][epoch],
                        'val_loss': history['val_loss'][epoch],
                        'val_accuracy': history['val_accuracy'][epoch],
                        'train_precision': history.get('precision', [None] * len(history['loss']))[epoch],
                        'train_recall': history.get('recall', [None] * len(history['loss']))[epoch],
                        'val_precision': history.get('val_precision', [None] * len(history['loss']))[epoch],
                        'val_recall': history.get('val_recall', [None] * len(history['loss']))[epoch]
                    })
    
    df = pd.DataFrame(records)
    output_path = output_dir / "training_history.csv"
    df.to_csv(output_path, index=False)
    print(f"Exported: {output_path}")
    
    return output_path


def export_model_comparison(training_results, output_dir):
    """
    Export model performance comparison summary.
    
    Parameters
    ----------
    training_results : dict
        Dictionary containing training histories
    output_dir : Path
        Output directory
    """
    records = []
    
    for model_name in ['TFT', 'ViT']:
        for scenario_id in DataConfig.SCENARIOS.keys():
            if training_results[model_name][scenario_id] is not None:
                history = training_results[model_name][scenario_id]
                
                records.append({
                    'model': model_name,
                    'scenario': scenario_id,
                    'scenario_name': DataConfig.SCENARIOS[scenario_id]['name'],
                    'timesteps': DataConfig.SCENARIOS[scenario_id]['weeks'],
                    'best_val_accuracy': max(history['val_accuracy']),
                    'best_val_loss': min(history['val_loss']),
                    'final_train_accuracy': history['accuracy'][-1],
                    'final_train_loss': history['loss'][-1],
                    'best_epoch': history['val_accuracy'].index(max(history['val_accuracy'])) + 1,
                    'total_epochs': len(history['val_accuracy'])
                })
    
    df = pd.DataFrame(records)
    output_path = output_dir / "model_comparison.csv"
    df.to_csv(output_path, index=False)
    print(f"Exported: {output_path}")
    
    return output_path


def export_best_models_info(best_models, output_dir):
    """
    Export information about best saved models.
    
    Parameters
    ----------
    best_models : dict
        Dictionary containing model paths
    output_dir : Path
        Output directory
    """
    records = []
    
    for model_name in ['TFT', 'ViT']:
        for scenario_id in DataConfig.SCENARIOS.keys():
            if best_models[model_name][scenario_id] is not None:
                records.append({
                    'model': model_name,
                    'scenario': scenario_id,
                    'scenario_name': DataConfig.SCENARIOS[scenario_id]['name'],
                    'model_path': best_models[model_name][scenario_id]
                })
    
    df = pd.DataFrame(records)
    output_path = output_dir / "best_models.csv"
    df.to_csv(output_path, index=False)
    print(f"Exported: {output_path}")
    
    return output_path


def main():
    """Execute export for R visualization."""
    
    print("\n" + "=" * 70)
    print("EXPORTING TRAINING RESULTS FOR R VISUALIZATION")
    print("=" * 70)
    
    # Load training results
    results_path = Path("outputs/results/training_results.pkl")
    
    if not results_path.exists():
        print("\nError: Training results not found!")
        print("Please run training first:")
        print("  python scripts/run_training.py")
        return
    
    with open(results_path, 'rb') as f:
        results = pickle.load(f)
    
    training_results = results['training_results']
    best_models = results['best_models']
    
    # Setup output directory
    output_dir = DATA_EXPORTS / "training"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Export data
    print("\nExporting training data...")
    export_training_history(training_results, output_dir)
    export_model_comparison(training_results, output_dir)
    export_best_models_info(best_models, output_dir)
    
    # Create manifest
    manifest = {
        "export_timestamp": datetime.now().isoformat(),
        "exports": {
            "training_history": str(output_dir / "training_history.csv"),
            "model_comparison": str(output_dir / "model_comparison.csv"),
            "best_models": str(output_dir / "best_models.csv")
        }
    }
    
    manifest_path = METADATA_EXPORTS / "training_export_manifest.json"
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)
    
    print(f"\nManifest saved: {manifest_path}")
    
    print("\n" + "=" * 70)
    print("EXPORT COMPLETED")
    print("=" * 70)
    print("\nExported files are ready for R visualization:")
    print(f"  {output_dir}")


if __name__ == "__main__":
    main()