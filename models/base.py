"""
Base utilities for model building and management.
"""

import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import CategoricalAccuracy, Precision, Recall, AUC

from models.tft import TemporalFusionTransformer
from models.vit import VisionTransformerTS
from config.model_config import ModelConfig, TrainingConfig


def create_tft_model():
    """
    Create Temporal Fusion Transformer model with default configuration.
    
    Returns
    -------
    TemporalFusionTransformer
        Instantiated TFT model
    """
    model = TemporalFusionTransformer(
        n_classes=ModelConfig.N_CLASSES,
        d_model=ModelConfig.D_MODEL,
        num_heads=ModelConfig.NUM_HEADS,
        lstm_units=ModelConfig.LSTM_UNITS,
        dropout_rate=ModelConfig.DROPOUT_RATE
    )
    return model


def create_vit_model():
    """
    Create Vision Transformer model with default configuration.
    
    Returns
    -------
    VisionTransformerTS
        Instantiated ViT model
    """
    model = VisionTransformerTS(
        n_classes=ModelConfig.N_CLASSES,
        d_model=ModelConfig.D_MODEL,
        num_heads=ModelConfig.NUM_HEADS,
        num_layers=ModelConfig.NUM_LAYERS,
        ff_dim=ModelConfig.FF_DIM,
        dropout_rate=ModelConfig.DROPOUT_RATE
    )
    return model


def compile_model(model, learning_rate, loss_fn):
    """
    Compile model with optimizer, loss, and metrics.
    
    Parameters
    ----------
    model : tf.keras.Model
        Model to compile
    learning_rate : float
        Learning rate
    loss_fn : callable
        Loss function
    
    Returns
    -------
    tf.keras.Model
        Compiled model
    """
    optimizer = Adam(
        learning_rate=learning_rate,
        beta_1=TrainingConfig.BETA_1,
        beta_2=TrainingConfig.BETA_2,
        epsilon=TrainingConfig.EPSILON
    )
    
    metrics = [
        CategoricalAccuracy(name='accuracy'),
        Precision(name='precision'),
        Recall(name='recall'),
        AUC(name='auc', curve='ROC')
    ]
    
    model.compile(optimizer=optimizer, loss=loss_fn, metrics=metrics)
    
    return model


def build_and_compile_model(model_type, learning_rate, loss_fn, input_shape):
    """
    Build and compile a model in one step.
    
    Parameters
    ----------
    model_type : str
        Either 'TFT' or 'ViT'
    learning_rate : float
        Learning rate
    loss_fn : callable
        Loss function
    input_shape : tuple
        Input shape for building the model
    
    Returns
    -------
    tf.keras.Model
        Built and compiled model
    """
    if model_type == 'TFT':
        model = create_tft_model()
    elif model_type == 'ViT':
        model = create_vit_model()
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    dummy_input = tf.zeros((1,) + input_shape)
    _ = model(dummy_input, training=False)
    
    model = compile_model(model, learning_rate, loss_fn)
    
    return model