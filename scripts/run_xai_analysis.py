"""
Run complete XAI analysis pipeline
Coordinates all explainability methods and exports results
"""

import sys
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from tensorflow import keras

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import custom models FIRST
from models.tft import TemporalFusionTransformer
from models.vit import VisionTransformerTS

from explainability.attention_analyzer import AttentionAnalyzer
from explainability.permutation_importance import PermutationImportanceAnalyzer
from explainability.integrated_gradients import IntegratedGradientsAnalyzer
from explainability.shap_analyzer import ShapAnalyzer
from explainability.temporal_analyzer import TemporalAnalyzer
from config.paths import PATHS
from config.model_config import MODEL_CONFIG


def load_data_and_models():
    """Load preprocessed data and trained models"""
    
    print("\n" + "="*70)
    print("LOADING DATA AND MODELS")
    print("="*70)
    
    # Load preprocessed data
    print("\nLoading preprocessed data...")
    try:
        with open(PATHS['preprocessed_data'], 'rb') as f:
            data = pickle.load(f)
        print("  ✓ Preprocessed data loaded")
    except FileNotFoundError:
        print(f"  ✗ Error: File not found")
        sys.exit(1)
    
    # Load models from .keras files
    models_dir = PATHS['models_dir']
    print(f"\nLoading trained models from: {models_dir}")
    
    custom_objects = {
        'TemporalFusionTransformer': TemporalFusionTransformer,
        'VisionTransformerTS': VisionTransformerTS
    }
    
    models = {'TFT': {}, 'ViT': {}}
    
    for model_type in ['TFT', 'ViT']:
        for scenario_id in ['S1', 'S2', 'S3', 'S4']:
            model_path = models_dir / model_type / scenario_id
            keras_files = list(model_path.glob('*.keras'))
            
            if keras_files:
                latest_model = max(keras_files, key=lambda p: p.stat().st_mtime)
                try:
                    model = keras.models.load_model(
                        latest_model,
                        custom_objects=custom_objects,
                        compile=False
                    )
                    models[model_type][scenario_id] = model
                    print(f"  ✓ Loaded {model_type}-{scenario_id}")
                except Exception as e:
                    print(f"  ✗ Error loading {model_type}-{scenario_id}: {str(e)}")
    
    print(f"\n  Models loaded: TFT={list(models['TFT'].keys())}, ViT={list(models['ViT'].keys())}")
    
    return data, models


def run_attention_analysis(models, test_data, config, output_dir):
    """Run attention mechanism analysis"""
    
    print("\n" + "="*70)
    print("1. ATTENTION ANALYSIS")
    print("="*70)
    
    analyzer = AttentionAnalyzer(config)
    results = {
        'temporal_attention': {},
        'aggregated_attention': {},
        'attention_entropy': {}
    }
    
    for scenario_id in ['S1', 'S2', 'S3', 'S4']:
        if scenario_id in models['ViT']:
            print(f"\nAnalyzing {scenario_id}...")
            
            model = models['ViT'][scenario_id]
            X_test = test_data['sequences'][scenario_id]
            y_test = test_data['labels']
            
            temporal_attn = analyzer.analyze_temporal_attention(
                model, X_test, y_test, 'ViT', scenario_id, n_samples_per_class=50
            )
            
            key = f"ViT_{scenario_id}"
            results['temporal_attention'][key] = temporal_attn
            results['aggregated_attention'][key] = analyzer.aggregate_attention_by_crop(temporal_attn)
            results['attention_entropy'][key] = analyzer.analyze_attention_entropy(temporal_attn)
    
    results['scenario_comparison'] = analyzer.compare_attention_across_scenarios(
        results['temporal_attention']
    )
    
    analyzer.export_to_csv(output_dir, results)
    print("\n✓ Attention analysis completed")
    
    return results


def run_permutation_importance(models, test_data, config, output_dir):
    """Run permutation importance analysis"""
    
    print("\n" + "="*70)
    print("2. PERMUTATION IMPORTANCE ANALYSIS")
    print("="*70)
    
    analyzer = PermutationImportanceAnalyzer(config)
    results = {
        'feature_importance': {},
        'temporal_importance': {}
    }
    
    for model_name in ['ViT']:
        for scenario_id in ['S1', 'S2', 'S3']:
            if scenario_id in models[model_name]:
                print(f"\nAnalyzing {model_name}-{scenario_id}...")
                
                model = models[model_name][scenario_id]
                X_test = test_data['sequences'][scenario_id]
                y_test = test_data['labels']
                
                key = f"{model_name}_{scenario_id}"
                
                results['feature_importance'][key] = analyzer.calculate_importance(
                    model, X_test, y_test, model_name, scenario_id, n_repeats=10
                )
                
                results['temporal_importance'][key] = analyzer.calculate_temporal_importance(
                    model, X_test, y_test, model_name, scenario_id
                )
    
    results['scenario_comparison'] = analyzer.compare_importance_across_scenarios(
        results['feature_importance']
    )
    
    results['stable_features'] = analyzer.identify_stable_features(
        results['feature_importance']
    )
    
    analyzer.export_to_csv(output_dir, results)
    print("\n✓ Permutation importance completed")
    
    return results


def run_integrated_gradients(models, test_data, config, output_dir):
    """Run Integrated Gradients analysis"""
    
    print("\n" + "="*70)
    print("3. INTEGRATED GRADIENTS ANALYSIS")
    print("="*70)
    
    analyzer = IntegratedGradientsAnalyzer(config)
    results = {
        'sample_attributions': {},
        'feature_aggregation': {},
        'temporal_feature_heatmap': {},
        'crop_comparison': {},
        'statistics': {}
    }
    
    for scenario_id in ['S2', 'S3']:
        if scenario_id in models['ViT']:
            print(f"\nAnalyzing ViT-{scenario_id}...")
            
            model = models['ViT'][scenario_id]
            X_test = test_data['sequences'][scenario_id]
            y_test = test_data['labels']
            
            key = f"ViT_{scenario_id}"
            
            sample_attr = analyzer.calculate_attributions_batch(
                model, X_test, y_test, 'ViT', scenario_id, n_samples_per_class=20
            )
            
            results['sample_attributions'][key] = sample_attr
            results['feature_aggregation'][key] = analyzer.aggregate_attributions_by_feature(sample_attr)
            results['temporal_feature_heatmap'][key] = analyzer.aggregate_attributions_temporal_feature(sample_attr)
            results['crop_comparison'][key] = analyzer.compare_attributions_across_crops(sample_attr)
            results['statistics'][key] = analyzer.calculate_attribution_statistics(sample_attr)
    
    analyzer.export_to_csv(output_dir, results)
    print("\n✓ Integrated Gradients completed")
    
    return results


def run_shap_analysis(models, test_data, config, output_dir):
    """Run SHAP analysis (optional)"""
    
    print("\n" + "="*70)
    print("4. SHAP ANALYSIS")
    print("="*70)
    
    analyzer = ShapAnalyzer(config)
    
    if not analyzer.shap_available:
        print("\n SHAP library not available. Skipping.")
        print("   Install with: pip install shap")
        return None
    
    results = {
        'sample_shap': {},
        'feature_aggregation': {},
        'temporal_feature_heatmap': {},
        'statistics': {}
    }
    
    # Analyze S3 only (SHAP is slow)
    scenario_id = 'S3'
    if scenario_id in models['ViT']:
        print(f"\nAnalyzing ViT-{scenario_id} (this may take 15-30 minutes)...")
        
        model = models['ViT'][scenario_id]
        X_test = test_data['sequences'][scenario_id]
        y_test = test_data['labels']
        
        # Sample data
        indices = np.random.choice(len(y_test), min(500, len(y_test)), replace=False)
        X_background = X_test[indices[:min(400, len(indices))]]
        X_explain = X_test[indices[min(400, len(indices)):]]
        y_explain = y_test[indices[min(400, len(indices)):]]
        
        try:
            # Create explainer
            print("  Creating SHAP explainer...")
            explainer = analyzer.create_explainer(model, X_background, n_background=100)
            
            # Calculate SHAP values
            print("  Calculating SHAP values...")
            shap_values = analyzer.calculate_shap_values(explainer, X_explain, n_samples=50)
            
            # Format for export
            key = f"ViT_{scenario_id}"
            sample_shap = analyzer.format_shap_values_for_export(
                shap_values, X_explain[:50], y_explain[:50], 'ViT', scenario_id
            )
            
            results['sample_shap'][key] = sample_shap
            results['feature_aggregation'][key] = analyzer.aggregate_shap_by_feature(sample_shap)
            results['temporal_feature_heatmap'][key] = analyzer.aggregate_shap_temporal_feature(sample_shap)
            results['statistics'][key] = analyzer.calculate_shap_statistics(sample_shap)
            
            # Export
            analyzer.export_to_csv(output_dir, results)
            
            print("\n✓ SHAP analysis completed")
            
        except Exception as e:
            print(f"\n✗ Error in SHAP calculation: {str(e)}")
            import traceback
            traceback.print_exc()
            return None
    
    return results


def run_temporal_analysis(models, test_data, config, output_dir):
    """Run temporal window analysis"""
    
    print("\n" + "="*70)
    print("5. TEMPORAL WINDOW ANALYSIS")
    print("="*70)
    
    analyzer = TemporalAnalyzer(config)
    results = {
        'ablation_importance': {},
        'progressive_accuracy': {},
        'permutation_importance': {},
        'per_crop_temporal': {}
    }
    
    for scenario_id in ['S2', 'S3', 'S4']:
        if scenario_id in models['ViT']:
            print(f"\nAnalyzing ViT-{scenario_id}...")
            
            model = models['ViT'][scenario_id]
            X_test = test_data['sequences'][scenario_id]
            y_test = test_data['labels']
            
            key = f"ViT_{scenario_id}"
            
            results['ablation_importance'][key] = analyzer.calculate_window_importance_ablation(
                model, X_test, y_test, 'ViT', scenario_id
            )
            
            results['progressive_accuracy'][key] = analyzer.calculate_progressive_accuracy(
                model, X_test, y_test, 'ViT', scenario_id
            )
            
            results['permutation_importance'][key] = analyzer.calculate_window_importance_permutation(
                model, X_test, y_test, 'ViT', scenario_id, n_repeats=10
            )
            
            results['per_crop_temporal'][key] = analyzer.analyze_temporal_patterns_per_crop(
                model, X_test, y_test, 'ViT', scenario_id
            )
    
    all_ablation = [df for df in results['ablation_importance'].values()]
    if all_ablation:
        ablation_combined = pd.concat(all_ablation, ignore_index=True)
        results['critical_windows'] = analyzer.identify_critical_windows(ablation_combined)
    
    results['scenario_comparison'] = analyzer.compare_temporal_importance_across_scenarios(
        results['ablation_importance']
    )
    
    results['consistency'] = analyzer.calculate_temporal_consistency(
        results['ablation_importance']
    )
    
    analyzer.export_to_csv(output_dir, results)
    print("\n✓ Temporal analysis completed")
    
    return results


def main():
    """Run complete XAI analysis pipeline"""
    
    print("="*70)
    print("EXPLAINABILITY ANALYSIS (XAI) PIPELINE")
    print("="*70)
    
    # Load data and models
    data, models = load_data_and_models()
    
    test_data = {
        'sequences': data['X_test_sequences'],
        'labels': data['y_test']
    }
    
    output_dir = Path(PATHS['exports_xai'])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Run analyses
    results = {}
    
    try:
        results['attention'] = run_attention_analysis(models, test_data, MODEL_CONFIG, output_dir)
    except Exception as e:
        print(f"\n✗ Error in attention: {str(e)}")
        results['attention'] = None
    
    try:
        results['permutation'] = run_permutation_importance(models, test_data, MODEL_CONFIG, output_dir)
    except Exception as e:
        print(f"\n✗ Error in permutation: {str(e)}")
        results['permutation'] = None
    
    try:
        results['integrated_gradients'] = run_integrated_gradients(models, test_data, MODEL_CONFIG, output_dir)
    except Exception as e:
        print(f"\n✗ Error in IG: {str(e)}")
        results['integrated_gradients'] = None
    
    try:
        results['shap'] = run_shap_analysis(models, test_data, MODEL_CONFIG, output_dir)
    except Exception as e:
        print(f"\n✗ Error in SHAP: {str(e)}")
        results['shap'] = None
    
    try:
        results['temporal'] = run_temporal_analysis(models, test_data, MODEL_CONFIG, output_dir)
    except Exception as e:
        print(f"\n✗ Error in temporal: {str(e)}")
        results['temporal'] = None
    
    # Save complete results
    results_pkl = output_dir / 'xai_complete_results.pkl'
    with open(results_pkl, 'wb') as f:
        pickle.dump(results, f)
    
    print("\n" + "="*70)
    print("✅ XAI ANALYSIS COMPLETED")
    print("="*70)
    
    print(f"\nResults summary:")
    print(f"  Attention: {'✓' if results.get('attention') else '✗'}")
    print(f"  Permutation: {'✓' if results.get('permutation') else '✗'}")
    print(f"  Integrated Gradients: {'✓' if results.get('integrated_gradients') else '✗'}")
    print(f"  SHAP: {'✓' if results.get('shap') else '✗ (skipped)'}")
    print(f"  Temporal: {'✓' if results.get('temporal') else '✗'}")
    
    print(f"\nAll CSV files saved to: {output_dir}")
    
    csv_files = list(output_dir.glob('*.csv'))
    print(f"Total CSV files: {len(csv_files)}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Analysis interrupted")
    except Exception as e:
        print(f"\n\n✗ Fatal error: {str(e)}")
        import traceback
        traceback.print_exc()