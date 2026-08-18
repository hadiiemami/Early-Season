"""
Training callbacks for model monitoring and control.
"""

import os
from datetime import datetime
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau,
    TensorBoard, CSVLogger
)

from config.model_config import TrainingConfig


def create_callbacks(model_name, scenario_name, models_dir, logs_dir):
    """
    Create comprehensive training callbacks.
    
    Parameters
    ----------
    model_name : str
        Model identifier ('TFT' or 'ViT')
    scenario_name : str
        Scenario identifier ('S1', 'S2', 'S3', 'S4')
    models_dir : str
        Models save directory
    logs_dir : str
        Logs directory
    
    Returns
    -------
    tuple
        (callbacks_list, checkpoint_path)
    """
    model_save_dir = os.path.join(models_dir, model_name, scenario_name)
    os.makedirs(model_save_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    checkpoint_path = os.path.join(model_save_dir, f"best_model_{timestamp}.keras")
    checkpoint = ModelCheckpoint(
        filepath=checkpoint_path,
        monitor='val_accuracy',
        mode='max',
        save_best_only=True,
        save_weights_only=False,
        verbose=1
    )
    
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=TrainingConfig.PATIENCE_EARLY_STOP,
        min_delta=TrainingConfig.MIN_DELTA,
        mode='min',
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=TrainingConfig.REDUCE_LR_FACTOR,
        patience=TrainingConfig.PATIENCE_REDUCE_LR,
        min_lr=TrainingConfig.MIN_LR,
        mode='min',
        verbose=1
    )
    
    tensorboard_dir = os.path.join(logs_dir, model_name, scenario_name, timestamp)
    tensorboard = TensorBoard(
        log_dir=tensorboard_dir,
        histogram_freq=1,
        write_graph=True,
        update_freq='epoch'
    )
    
    csv_path = os.path.join(model_save_dir, f"training_log_{timestamp}.csv")
    csv_logger = CSVLogger(filename=csv_path, separator=',', append=False)
    
    callbacks = [checkpoint, early_stop, reduce_lr, tensorboard, csv_logger]
    
    return callbacks, checkpoint_path