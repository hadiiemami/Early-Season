"""
Main training logic and pipeline execution.
"""

import numpy as np
import tensorflow as tf
from datetime import datetime
import pickle

from models.tft import TemporalFusionTransformer
from models.vit import VisionTransformerTS
from models.base import compile_model
from training.callbacks import create_callbacks
from training.losses import compute_class_weights, create_weighted_loss
from training.utils import setup_training_directories, TrainingTracker
from config.model_config import DataConfig, ModelConfig, TrainingConfig


def train_single_model(model, model_name, scenario_id, X_train_seq, y_train_cat,
                       X_val_seq, y_val_cat, callbacks, verbose=1):
    """
    Train model for a specific scenario.
    
    Parameters
    ----------
    model : tf.keras.Model
        Model instance
    model_name : str
        Model identifier
    scenario_id : str
        Scenario identifier
    X_train_seq : np.ndarray
        Training sequences
    y_train_cat : np.ndarray
        Training labels (one-hot)
    X_val_seq : np.ndarray
        Validation sequences
    y_val_cat : np.ndarray
        Validation labels (one-hot)
    callbacks : list
        Training callbacks
    verbose : int
        Verbosity level
    
    Returns
    -------
    tf.keras.callbacks.History
        Training history
    """
    print(f"\nTraining {model_name}-{scenario_id}")
    print(f"  Training samples: {X_train_seq.shape[0]}")
    print(f"  Validation samples: {X_val_seq.shape[0]}")
    
    start_time = datetime.now()
    
    history = model.fit(
        X_train_seq, y_train_cat,
        batch_size=TrainingConfig.BATCH_SIZE,
        epochs=TrainingConfig.INITIAL_EPOCHS,
        validation_data=(X_val_seq, y_val_cat),
        callbacks=callbacks,
        verbose=verbose,
        shuffle=True
    )
    
    duration = datetime.now() - start_time
    
    best_epoch = np.argmax(history.history['val_accuracy']) + 1
    best_val_acc = max(history.history['val_accuracy'])
    
    print(f"\nTraining completed in {duration}")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    
    return history


def execute_training_pipeline(train_sequences, val_sequences, y_train, y_val, base_dir):
    """
    Execute complete model training pipeline for all scenarios.
    
    Parameters
    ----------
    train_sequences : dict
        Training sequences for all scenarios
    val_sequences : dict
        Validation sequences for all scenarios
    y_train : np.ndarray
        Training labels
    y_val : np.ndarray
        Validation labels
    base_dir : str
        Base directory for outputs
    
    Returns
    -------
    dict
        Training results and model paths
    """
    print("\n" + "=" * 70)
    print("MODEL TRAINING PIPELINE")
    print("=" * 70)
    
    models_dir, logs_dir, results_dir = setup_training_directories(base_dir)
    
    y_train_cat = tf.keras.utils.to_categorical(y_train, num_classes=5)
    y_val_cat = tf.keras.utils.to_categorical(y_val, num_classes=5)
    
    class_weights_dict = compute_class_weights(y_train)
    weighted_loss = create_weighted_loss(class_weights_dict)
    
    np.random.seed(TrainingConfig.RANDOM_SEED)
    tf.random.set_seed(TrainingConfig.RANDOM_SEED)
    
    training_results = {'TFT': {}, 'ViT': {}}
    best_models = {'TFT': {}, 'ViT': {}}
    
    tracker = TrainingTracker(total_experiments=8)
    
    print("\n" + "=" * 70)
    print("TRAINING TEMPORAL FUSION TRANSFORMER")
    print("=" * 70)
    
    for scenario_id in DataConfig.SCENARIOS.keys():
        tracker.start_experiment('TFT', scenario_id)
        
        tft_model = TemporalFusionTransformer(
            n_classes=ModelConfig.N_CLASSES,
            d_model=ModelConfig.D_MODEL,
            num_heads=ModelConfig.NUM_HEADS,
            lstm_units=ModelConfig.LSTM_UNITS,
            dropout_rate=ModelConfig.DROPOUT_RATE
        )
        
        _ = tft_model(train_sequences[scenario_id][:1], training=False)
        tft_model = compile_model(tft_model, TrainingConfig.INITIAL_LR, weighted_loss)
        
        callbacks, checkpoint_path = create_callbacks(
            'TFT', scenario_id, models_dir, logs_dir
        )
        
        try:
            history = train_single_model(
                tft_model, 'TFT', scenario_id,
                train_sequences[scenario_id], y_train_cat,
                val_sequences[scenario_id], y_val_cat,
                callbacks, verbose=1
            )
            
            training_results['TFT'][scenario_id] = history.history
            best_models['TFT'][scenario_id] = checkpoint_path
            
            print(f"TFT-{scenario_id} completed successfully")
            
        except Exception as e:
            print(f"Error training TFT-{scenario_id}: {str(e)}")
            training_results['TFT'][scenario_id] = None
            best_models['TFT'][scenario_id] = None
        
        tracker.end_experiment()
        tf.keras.backend.clear_session()
    
    print("\n" + "=" * 70)
    print("TRAINING VISION TRANSFORMER")
    print("=" * 70)
    
    for scenario_id in DataConfig.SCENARIOS.keys():
        tracker.start_experiment('ViT', scenario_id)
        
        vit_model = VisionTransformerTS(
            n_classes=ModelConfig.N_CLASSES,
            d_model=ModelConfig.D_MODEL,
            num_heads=ModelConfig.NUM_HEADS,
            num_layers=ModelConfig.NUM_LAYERS,
            ff_dim=ModelConfig.FF_DIM,
            dropout_rate=ModelConfig.DROPOUT_RATE
        )
        
        _ = vit_model(train_sequences[scenario_id][:1], training=False)
        vit_model = compile_model(vit_model, TrainingConfig.INITIAL_LR, weighted_loss)
        
        callbacks, checkpoint_path = create_callbacks(
            'ViT', scenario_id, models_dir, logs_dir
        )
        
        try:
            history = train_single_model(
                vit_model, 'ViT', scenario_id,
                train_sequences[scenario_id], y_train_cat,
                val_sequences[scenario_id], y_val_cat,
                callbacks, verbose=1
            )
            
            training_results['ViT'][scenario_id] = history.history
            best_models['ViT'][scenario_id] = checkpoint_path
            
            print(f"ViT-{scenario_id} completed successfully")
            
        except Exception as e:
            print(f"Error training ViT-{scenario_id}: {str(e)}")
            training_results['ViT'][scenario_id] = None
            best_models['ViT'][scenario_id] = None
        
        tracker.end_experiment()
        tf.keras.backend.clear_session()
    
    tracker.summary()
    
    results_file = f"{results_dir}/training_results.pkl"
    with open(results_file, 'wb') as f:
        pickle.dump({
            'training_results': training_results,
            'best_models': best_models,
            'class_weights': class_weights_dict
        }, f)
    
    print(f"\nResults saved to: {results_file}")
    
    return {
        'training_results': training_results,
        'best_models': best_models,
        'class_weights': class_weights_dict
    }