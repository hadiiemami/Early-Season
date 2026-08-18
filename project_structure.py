"""
Setup script for Phase 3: Evaluation & XAI Analysis
Creates necessary directory structure for modular evaluation pipeline
"""

import os
from pathlib import Path

def create_directory_structure(base_dir="E:/xAI/Early-Season"):
    """
    Create directory structure for evaluation and explainability modules
    
    Parameters:
    - base_dir: Base project directory
    """
    
    base_path = Path(base_dir)
    
    # Directory structure definition
    directories = {
        # Evaluation module
        "evaluation": [
            "__init__.py",
            "evaluator.py",
            "metrics_calculator.py", 
            "confusion_matrix.py",
            "per_class_analyzer.py",
            "uncertainty_quantifier.py"
        ],
        
        # Explainability module  
        "explainability": [
            "__init__.py",
            "attention_analyzer.py",
            "shap_analyzer.py",
            "integrated_gradients.py",
            "permutation_importance.py",
            "temporal_analyzer.py"
        ],
        
        # Updated exports structure for Phase 3
        "exports/data/evaluation": [],
        "exports/data/explainability": [],
        
        # R visualization scripts for Phase 3
        "visualization/r/scripts/evaluation": [
            "01_confusion_matrices.R",
            "02_per_class_metrics.R",
            "03_uncertainty_plots.R"
        ],
        
        "visualization/r/scripts/explainability": [
            "01_attention_heatmaps.R",
            "02_shap_plots.R",
            "03_feature_importance.R",
            "04_temporal_analysis.R"
        ],
        
        # Scripts for running evaluation
        "scripts": [
            # These will be added to existing scripts/
        ]
    }
    
    print("=" * 70)
    print("CREATING DIRECTORY STRUCTURE - PHASE 3")
    print("=" * 70)
    print(f"\nBase directory: {base_path}\n")
    
    created_dirs = []
    created_files = []
    
    for dir_path, files in directories.items():
        # Create directory
        full_dir_path = base_path / dir_path
        full_dir_path.mkdir(parents=True, exist_ok=True)
        created_dirs.append(str(full_dir_path))
        print(f"✓ Created directory: {dir_path}/")
        
        # Create files (if they don't exist)
        for file_name in files:
            file_path = full_dir_path / file_name
            
            if not file_path.exists():
                if file_name.endswith('.py'):
                    # Create Python file with basic structure
                    create_python_file(file_path, dir_path, file_name)
                elif file_name.endswith('.R'):
                    # Create R file with basic structure
                    create_r_file(file_path, file_name)
                
                created_files.append(str(file_path))
                print(f"  → Created file: {file_name}")
            else:
                print(f"  → File exists: {file_name}")
    
    print("\n" + "=" * 70)
    print("DIRECTORY STRUCTURE CREATED SUCCESSFULLY")
    print("=" * 70)
    print(f"\nCreated {len(created_dirs)} directories")
    print(f"Created {len(created_files)} files")
    
    return created_dirs, created_files


def create_python_file(file_path, module_name, file_name):
    """Create Python file with basic header"""
    
    # Determine module purpose from filename
    module_map = {
        "evaluator.py": "Main evaluation orchestrator",
        "metrics_calculator.py": "Metrics calculation and export",
        "confusion_matrix.py": "Confusion matrix analysis",
        "per_class_analyzer.py": "Per-class detailed analysis",
        "uncertainty_quantifier.py": "MC Dropout uncertainty quantification",
        "attention_analyzer.py": "Attention mechanism analysis",
        "shap_analyzer.py": "SHAP values computation",
        "integrated_gradients.py": "Integrated Gradients implementation",
        "permutation_importance.py": "Permutation feature importance",
        "temporal_analyzer.py": "Temporal window analysis"
    }
    
    description = module_map.get(file_name, "Module description")
    
    content = f'''"""
{description}

This module is part of Phase 3: Model Evaluation & Explainability
Data is exported to CSV for visualization in R
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import tensorflow as tf


class {Path(file_name).stem.title().replace('_', '')}:
    """
    {description}
    
    Exports results to CSV for R visualization
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize {Path(file_name).stem.replace('_', ' ')}
        
        Parameters:
        - config: Configuration dictionary
        """
        self.config = config
        self.results = {{}}
    
    def process(self):
        """Main processing method"""
        raise NotImplementedError("Subclass must implement process()")
    
    def export_to_csv(self, output_dir: Path):
        """
        Export results to CSV files
        
        Parameters:
        - output_dir: Output directory for CSV files
        """
        raise NotImplementedError("Subclass must implement export_to_csv()")


# TODO: Implement specific functionality
'''
    
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)


def create_r_file(file_path, file_name):
    """Create R file with basic header"""
    
    script_name = file_name.replace('.R', '').replace('_', ' ').title()
    
    content = f'''# {script_name}
# Part of Phase 3: Model Evaluation & Explainability
# Publication-quality visualizations

library(tidyverse)
library(ggplot2)
library(viridis)
library(patchwork)

# Set publication theme
source("visualization/r/themes/publication_theme.R")

# Configuration
INPUT_DIR <- "exports/data/"
OUTPUT_DIR <- "outputs/figures/"

# Load data
# TODO: Implement data loading

# Create visualizations
# TODO: Implement plotting

cat("✓ {script_name} completed\\n")
'''
    
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)


def create_run_scripts(base_dir="E:/xAI/Early-Season"):
    """Create main run scripts for evaluation"""
    
    base_path = Path(base_dir)
    scripts_dir = base_path / "scripts"
    
    # Run evaluation script
    eval_script = scripts_dir / "run_full_evaluation.py"
    eval_content = '''"""
Run complete Phase 3 evaluation pipeline
Includes: Test evaluation, confusion matrices, per-class analysis, uncertainty
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from evaluation.evaluator import Evaluator
from config.paths import PATHS
from config.model_config import MODEL_CONFIG
import pickle


def main():
    """Run full evaluation pipeline"""
    
    print("=" * 70)
    print("PHASE 3: FULL EVALUATION PIPELINE")
    print("=" * 70)
    
    # Load preprocessed data and trained models
    print("\\nLoading data and models...")
    
    with open(PATHS['preprocessed_data'], 'rb') as f:
        data = pickle.load(f)
    
    with open(PATHS['trained_models'], 'rb') as f:
        models = pickle.load(f)
    
    # Initialize evaluator
    evaluator = Evaluator(
        models=models,
        test_data=data['test'],
        config=MODEL_CONFIG
    )
    
    # Run evaluation
    print("\\nRunning evaluation...")
    results = evaluator.evaluate_all()
    
    # Export results
    print("\\nExporting results to CSV...")
    evaluator.export_results(PATHS['exports_eval'])
    
    print("\\n✓ Evaluation completed successfully")
    print(f"Results saved to: {PATHS['exports_eval']}")


if __name__ == "__main__":
    main()
'''
    
    with open(eval_script, 'w', encoding='utf-8') as f:
        f.write(eval_content)
    
    print(f"\n✓ Created: {eval_script.name}")
    
    # Run XAI script
    xai_script = scripts_dir / "run_xai_analysis.py"
    xai_content = '''"""
Run complete XAI analysis pipeline
Includes: Attention, SHAP, IG, Permutation Importance, Temporal Analysis
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from explainability.attention_analyzer import AttentionAnalyzer
from explainability.shap_analyzer import ShapAnalyzer
from config.paths import PATHS
from config.model_config import MODEL_CONFIG
import pickle


def main():
    """Run full XAI analysis pipeline"""
    
    print("=" * 70)
    print("PHASE 3: EXPLAINABILITY ANALYSIS (XAI)")
    print("=" * 70)
    
    # Load data and models
    print("\\nLoading data and models...")
    
    with open(PATHS['preprocessed_data'], 'rb') as f:
        data = pickle.load(f)
    
    with open(PATHS['trained_models'], 'rb') as f:
        models = pickle.load(f)
    
    # Run attention analysis
    print("\\n" + "=" * 70)
    print("1. ATTENTION ANALYSIS")
    print("=" * 70)
    
    attention_analyzer = AttentionAnalyzer(models['ViT'], data['test'], MODEL_CONFIG)
    attention_results = attention_analyzer.analyze()
    attention_analyzer.export_to_csv(PATHS['exports_xai'])
    
    # Run SHAP analysis
    print("\\n" + "=" * 70)
    print("2. SHAP ANALYSIS")
    print("=" * 70)
    
    shap_analyzer = ShapAnalyzer(models['ViT'], data['test'], MODEL_CONFIG)
    shap_results = shap_analyzer.analyze()
    shap_analyzer.export_to_csv(PATHS['exports_xai'])
    
    print("\\n✓ XAI analysis completed successfully")
    print(f"Results saved to: {PATHS['exports_xai']}")


if __name__ == "__main__":
    main()
'''
    
    with open(xai_script, 'w', encoding='utf-8') as f:
        f.write(xai_content)
    
    print(f"✓ Created: {xai_script.name}")


def print_next_steps():
    """Print next steps for development"""
    
    print("\n" + "=" * 70)
    print("NEXT STEPS")
    print("=" * 70)
    
    print("""
📋 Development Order:

1. evaluation/ module:
   □ evaluator.py              (Main orchestrator)
   □ metrics_calculator.py     (Compute & export metrics)
   □ confusion_matrix.py       (CM analysis)
   □ per_class_analyzer.py     (Detailed per-class)
   □ uncertainty_quantifier.py (MC Dropout)

2. explainability/ module:
   □ attention_analyzer.py        (Attention maps)
   □ permutation_importance.py    (Feature importance)
   □ integrated_gradients.py      (IG)
   □ shap_analyzer.py             (SHAP - heavy)
   □ temporal_analyzer.py         (Temporal windows)

3. R visualization scripts:
   □ Confusion matrices plots
   □ Per-class metrics plots
   □ Uncertainty visualizations
   □ XAI visualizations

4. Integration:
   □ Update config/paths.py with new paths
   □ Test run_full_evaluation.py
   □ Test run_xai_analysis.py

Ready to start coding! 🚀
    """)


if __name__ == "__main__":
    # Create directory structure
    created_dirs, created_files = create_directory_structure()
    
    # Create run scripts
    create_run_scripts()
    
    # Print next steps
    print_next_steps()
    
    print("\n" + "=" * 70)
    print("✅ SETUP COMPLETED")
    print("=" * 70)