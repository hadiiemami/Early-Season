"""
Run complete Phase 3 evaluation pipeline
Includes: Test evaluation, confusion matrices, per-class analysis, uncertainty
"""

import sys
from pathlib import Path
import pickle
import numpy as np
from tensorflow import keras

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from models.tft import TemporalFusionTransformer
from models.vit import VisionTransformerTS

from evaluation.evaluator import Evaluator
from config.paths import PATHS
from config.model_config import MODEL_CONFIG


def load_data_and_models():
    """Load preprocessed data and trained models"""
    
    print("\n" + "="*70)
    print("LOADING DATA AND MODELS")
    print("="*70)
    
    # Load preprocessed data
    preprocessed_path = PATHS['preprocessed_data']
    print(f"\nLoading preprocessed data from: {preprocessed_path}")
    
    try:
        with open(preprocessed_path, 'rb') as f:
            data = pickle.load(f)
        print("  ✓ Preprocessed data loaded successfully")
        print(f"    Keys: {list(data.keys())}")
    except FileNotFoundError:
        print(f"  ✗ Error: File not found: {preprocessed_path}")
        sys.exit(1)
    
    # Load trained models from .keras files
    models_dir = PATHS['models_dir']
    print(f"\nLoading trained models from: {models_dir}")
    
    # Custom objects for model loading
    custom_objects = {
        'TemporalFusionTransformer': TemporalFusionTransformer,
        'VisionTransformerTS': VisionTransformerTS
    }
    
    models = {
        'TFT': {},
        'ViT': {}
    }
    
    for model_type in ['TFT', 'ViT']:
        for scenario_id in ['S1', 'S2', 'S3', 'S4']:
            model_path = models_dir / model_type / scenario_id
            
            # Find the latest .keras file
            keras_files = list(model_path.glob('*.keras'))
            
            if keras_files:
                # Sort by modification time, get latest
                latest_model = max(keras_files, key=lambda p: p.stat().st_mtime)
                
                try:
                    # Load WITHOUT compile (skip loss/optimizer)
                    model = keras.models.load_model(
                        latest_model,
                        custom_objects=custom_objects,
                        compile=False  # 
                    )
                    models[model_type][scenario_id] = model
                    print(f"  ✓ Loaded {model_type}-{scenario_id}: {latest_model.name}")
                except Exception as e:
                    print(f"  ✗ Error loading {model_type}-{scenario_id}: {str(e)}")
            else:
                print(f"  ✗ No model found for {model_type}-{scenario_id}")
    
    # Verify models loaded
    print("\n  Summary:")
    for model_type in models.keys():
        loaded = list(models[model_type].keys())
        print(f"    {model_type}: {loaded if loaded else 'None'}")
    
    return data, models


def prepare_test_data(data):
    """Prepare test data for evaluation"""
    
    print("\n" + "="*70)
    print("PREPARING TEST DATA")
    print("="*70)
    
    test_data = {
        'sequences': data['X_test_sequences'],
        'labels': data['y_test']
    }
    
    print(f"\nTest data prepared:")
    print(f"  Number of test samples: {len(test_data['labels'])}")
    print(f"  Scenarios available: {list(test_data['sequences'].keys())}")
    
    for scenario_id, X_test in test_data['sequences'].items():
        print(f"    {scenario_id}: {X_test.shape}")
    
    return test_data


def main():
    """Run full evaluation pipeline"""
    
    print("="*70)
    print("PHASE 3: FULL EVALUATION PIPELINE")
    print("="*70)
    
    # Load data and models
    data, models = load_data_and_models()
    
    # Check if any models loaded
    total_models = sum(len(models[m]) for m in models)
    if total_models == 0:
        print("\n✗ No models loaded! Cannot proceed with evaluation.")
        sys.exit(1)
    
    # Prepare test data
    test_data = prepare_test_data(data)
    
    # Initialize evaluator
    print("\n" + "="*70)
    print("INITIALIZING EVALUATOR")
    print("="*70)
    
    evaluator = Evaluator(
        models=models,
        test_data=test_data,
        config=MODEL_CONFIG
    )
    
    print("  ✓ Evaluator initialized")
    
    # Run evaluation
    print("\n" + "="*70)
    print("RUNNING EVALUATION")
    print("="*70)
    
    try:
        results = evaluator.evaluate_all(
            models_to_eval=['TFT', 'ViT'],
            scenarios_to_eval=['S1', 'S2', 'S3', 'S4'],
            run_uncertainty=True  # Set to True for MC Dropout (much slower)
        )
        
        print("\n✓ Evaluation completed successfully")
        
    except Exception as e:
        print(f"\n✗ Error during evaluation: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Export results
    print("\n" + "="*70)
    print("EXPORTING RESULTS")
    print("="*70)
    
    try:
        output_dir = PATHS['exports_eval']
        evaluator.export_results(output_dir)
        
        print(f"\n✓ Results exported to: {output_dir}")
        
    except Exception as e:
        print(f"\n✗ Error exporting results: {str(e)}")
        import traceback
        traceback.print_exc()
    
    # Print summary
    evaluator.print_summary()
    
    print("\n" + "="*70)
    print("✅ EVALUATION PIPELINE COMPLETED")
    print("="*70)
    
    print("\nNext steps:")
    print("  1. Check CSV files in: exports/data/evaluation/")
    print("  2. Run XAI analysis: python scripts/run_xai_analysis.py")
    print("  3. Generate visualizations with R scripts")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Evaluation interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n✗ Fatal error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)