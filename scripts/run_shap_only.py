"""
Run SHAP analysis only
Separate script for running just SHAP (slow but thorough)
"""

import sys
from pathlib import Path
import pickle
import numpy as np
from tensorflow import keras

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import custom models
from models.tft import TemporalFusionTransformer
from models.vit import VisionTransformerTS

from explainability.shap_analyzer import ShapAnalyzer
from config.paths import PATHS
from config.model_config import MODEL_CONFIG


def main():
    """Run SHAP analysis only"""
    
    print("="*70)
    print("SHAP ANALYSIS (Standalone)")
    print("="*70)
    
    # Load data
    print("\nLoading preprocessed data...")
    try:
        with open(PATHS['preprocessed_data'], 'rb') as f:
            data = pickle.load(f)
        print("  ✓ Data loaded")
    except FileNotFoundError:
        print("  ✗ Error: preprocessed_data.pkl not found")
        sys.exit(1)
    
    # Load ViT-S3 model
    print("\nLoading ViT-S3 model...")
    model_path = PATHS['models_dir'] / 'ViT' / 'S3'
    keras_files = list(model_path.glob('*.keras'))
    
    if not keras_files:
        print("  ✗ Error: No ViT-S3 model found")
        sys.exit(1)
    
    latest_model = max(keras_files, key=lambda p: p.stat().st_mtime)
    
    custom_objects = {
        'TemporalFusionTransformer': TemporalFusionTransformer,
        'VisionTransformerTS': VisionTransformerTS
    }
    
    try:
        model = keras.models.load_model(
            latest_model,
            custom_objects=custom_objects,
            compile=False
        )
        print(f"  ✓ Model loaded: {latest_model.name}")
    except Exception as e:
        print(f"  ✗ Error loading model: {str(e)}")
        sys.exit(1)
    
    # Prepare test data
    X_test = data['X_test_sequences']['S3']
    y_test = data['y_test']
    
    print(f"\nTest data: {X_test.shape}")
    
    # Initialize SHAP analyzer
    print("\nInitializing SHAP analyzer...")
    analyzer = ShapAnalyzer(MODEL_CONFIG)
    
    if not analyzer.shap_available:
        print("\n✗ SHAP library not available!")
        print("   Install with: pip install shap")
        sys.exit(1)
    
    print("  ✓ SHAP library available")
    
    # Prepare data
    print("\nPreparing data samples...")
    n_samples = min(500, len(y_test))
    indices = np.random.choice(len(y_test), n_samples, replace=False)
    
    n_background = 400
    n_explain = 100
    
    X_background = X_test[indices[:n_background]]
    X_explain = X_test[indices[n_background:n_background+n_explain]]
    y_explain = y_test[indices[n_background:n_background+n_explain]]
    
    print(f"  Background samples: {X_background.shape}")
    print(f"  Explain samples: {X_explain.shape}")
    
    # Create SHAP explainer
    print("\n" + "="*70)
    print("CREATING SHAP EXPLAINER")
    print("="*70)
    print("\nThis may take 5-10 minutes...")
    
    try:
        explainer = analyzer.create_explainer(
            model, 
            X_background, 
            n_background=100
        )
        print("  ✓ Explainer created successfully")
    except Exception as e:
        print(f"\n✗ Error creating explainer: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Calculate SHAP values
    print("\n" + "="*70)
    print("CALCULATING SHAP VALUES")
    print("="*70)
    print("\nThis may take 15-30 minutes...")
    print("Progress will be shown by SHAP library...")
    
    try:
        shap_values = analyzer.calculate_shap_values(
            explainer, 
            X_explain, 
            n_samples=50
        )
        print("\n  ✓ SHAP values calculated successfully")
    except Exception as e:
        print(f"\n✗ Error calculating SHAP values: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Format and export
    print("\n" + "="*70)
    print("FORMATTING AND EXPORTING RESULTS")
    print("="*70)
    
    try:
        # Format for export
        sample_shap = analyzer.format_shap_values_for_export(
            shap_values, 
            X_explain[:50], 
            y_explain[:50], 
            'ViT', 
            'S3'
        )
        
        results = {
            'sample_shap': {'ViT_S3': sample_shap},
            'feature_aggregation': {'ViT_S3': analyzer.aggregate_shap_by_feature(sample_shap)},
            'temporal_feature_heatmap': {'ViT_S3': analyzer.aggregate_shap_temporal_feature(sample_shap)},
            'statistics': {'ViT_S3': analyzer.calculate_shap_statistics(sample_shap)}
        }
        
        # Export
        output_dir = Path(PATHS['exports_xai'])
        analyzer.export_to_csv(output_dir, results)
        
        print("\n✓ Results exported successfully")
        
    except Exception as e:
        print(f"\n✗ Error exporting results: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Summary
    print("\n" + "="*70)
    print("✅ SHAP ANALYSIS COMPLETED")
    print("="*70)
    
    print(f"\nResults saved to: {PATHS['exports_xai']}")
    print("\nGenerated files:")
    print("  - shap_sample_values.csv")
    print("  - shap_feature_importance.csv")
    print("  - shap_temporal_feature_heatmap.csv")
    print("  - shap_statistics.csv")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  SHAP analysis interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n✗ Fatal error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)