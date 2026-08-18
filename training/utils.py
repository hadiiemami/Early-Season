"""
Training utility functions.
"""

import os
import numpy as np
from datetime import datetime
from pathlib import Path


def setup_training_directories(base_dir):
    """
    Create directory structure for saving models and logs.
    
    Parameters
    ----------
    base_dir : str
        Base directory path
    
    Returns
    -------
    tuple
        (models_dir, logs_dir, results_dir)
    """
    models_dir = os.path.join(base_dir, "outputs", "models")
    logs_dir = os.path.join(base_dir, "outputs", "logs")
    results_dir = os.path.join(base_dir, "outputs", "results")
    
    for directory in [models_dir, logs_dir, results_dir]:
        os.makedirs(directory, exist_ok=True)
    
    print("\nDirectory structure created:")
    print(f"  Models: {models_dir}")
    print(f"  Logs: {logs_dir}")
    print(f"  Results: {results_dir}")
    
    return models_dir, logs_dir, results_dir


class TrainingTracker:
    """
    Track training progress across multiple experiments.
    
    Parameters
    ----------
    total_experiments : int
        Total number of experiments to run
    """
    
    def __init__(self, total_experiments):
        self.total = total_experiments
        self.completed = 0
        self.start_time = datetime.now()
        self.experiment_times = []
    
    def start_experiment(self, model_name, scenario_id):
        """
        Start tracking a new experiment.
        
        Parameters
        ----------
        model_name : str
            Model identifier
        scenario_id : str
            Scenario identifier
        """
        self.current_start = datetime.now()
        print(f"\n{'=' * 70}")
        print(f"Experiment {self.completed + 1}/{self.total}")
        print(f"Model: {model_name} | Scenario: {scenario_id}")
        print(f"{'=' * 70}")
    
    def end_experiment(self):
        """End tracking current experiment."""
        duration = (datetime.now() - self.current_start).total_seconds()
        self.experiment_times.append(duration)
        self.completed += 1
        
        if self.experiment_times:
            avg_time = np.mean(self.experiment_times)
            remaining = self.total - self.completed
            estimated_remaining = avg_time * remaining
            
            print(f"\nExperiment completed in {duration:.0f} seconds")
            print(f"Progress: {self.completed}/{self.total}")
            print(f"Estimated remaining: {estimated_remaining/60:.1f} minutes")
    
    def summary(self):
        """Print training summary."""
        total_time = (datetime.now() - self.start_time).total_seconds()
        print(f"\n{'=' * 70}")
        print("TRAINING COMPLETE")
        print(f"{'=' * 70}")
        print(f"Total experiments: {self.total}")
        print(f"Total time: {total_time/60:.1f} minutes")
        print(f"Average per experiment: {np.mean(self.experiment_times)/60:.1f} minutes")