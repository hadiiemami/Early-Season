"""
Temporal Fusion Transformer model.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model


class TemporalFusionTransformer(Model):
    """
    Temporal Fusion Transformer combining LSTM and multi-head attention.
    
    Architecture inspired by temporal pattern recognition in crop growth cycles.
    The hybrid approach captures both sequential dependencies (LSTM) and 
    temporal relationships (attention) essential for phenological monitoring.
    
    Parameters
    ----------
    n_classes : int
        Number of output classes
    d_model : int
        Model dimension
    num_heads : int
        Number of attention heads
    lstm_units : int
        LSTM hidden units
    dropout_rate : float
        Dropout rate
    name : str
        Model name
    """
    
    def __init__(self, n_classes=5, d_model=64, num_heads=4, 
                 lstm_units=64, dropout_rate=0.2, name="TFT", **kwargs):
        # Filter out base class params
        filtered_kwargs = {k: v for k, v in kwargs.items() 
                          if k not in ['trainable', 'dtype']}
        super(TemporalFusionTransformer, self).__init__(name=name, **filtered_kwargs)
        
        # Store config parameters
        self.n_classes = n_classes
        self.d_model = d_model
        self.num_heads = num_heads
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        
        # Build layers
        self.feature_projection = layers.Dense(d_model, activation='relu')
        
        self.lstm_encoder = layers.LSTM(
            lstm_units, return_sequences=True, dropout=dropout_rate
        )
        
        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=d_model // num_heads, dropout=dropout_rate
        )
        
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        
        self.ffn = keras.Sequential([
            layers.Dense(d_model * 2, activation='relu'),
            layers.Dropout(dropout_rate),
            layers.Dense(d_model)
        ])
        
        self.global_pool = layers.GlobalAveragePooling1D()
        self.dropout_final = layers.Dropout(dropout_rate)
        self.dense1 = layers.Dense(32, activation='relu')
        self.dropout2 = layers.Dropout(dropout_rate)
        self.output_layer = layers.Dense(n_classes, activation='softmax')
    
    def call(self, inputs, training=False):
        """
        Forward pass.
        
        Parameters
        ----------
        inputs : tf.Tensor
            Input tensor
        training : bool
            Whether in training mode
        
        Returns
        -------
        tf.Tensor
            Output predictions
        """
        x = self.feature_projection(inputs)
        
        lstm_out = self.lstm_encoder(x, training=training)
        
        attn_out = self.attention(
            query=lstm_out, key=lstm_out, value=lstm_out, training=training
        )
        x1 = self.layernorm1(lstm_out + attn_out)
        
        ffn_out = self.ffn(x1, training=training)
        x2 = self.layernorm2(x1 + ffn_out)
        
        pooled = self.global_pool(x2)
        x3 = self.dropout_final(pooled, training=training)
        x4 = self.dense1(x3)
        x5 = self.dropout2(x4, training=training)
        outputs = self.output_layer(x5)
        
        return outputs
    
    def call_with_attention(self, inputs, training=False):
        """
        Extended forward pass returning attention weights for explainability.
        
        Parameters
        ----------
        inputs : tf.Tensor
            Input tensor
        training : bool
            Whether in training mode
        
        Returns
        -------
        tuple
            (outputs, attention_weights)
        """
        x = self.feature_projection(inputs)
        lstm_out = self.lstm_encoder(x, training=training)
        
        attn_out, attn_weights = self.attention(
            query=lstm_out, key=lstm_out, value=lstm_out,
            training=training, return_attention_scores=True
        )
        
        x1 = self.layernorm1(lstm_out + attn_out)
        ffn_out = self.ffn(x1, training=training)
        x2 = self.layernorm2(x1 + ffn_out)
        
        pooled = self.global_pool(x2)
        x3 = self.dropout_final(pooled, training=training)
        x4 = self.dense1(x3)
        x5 = self.dropout2(x4, training=training)
        outputs = self.output_layer(x5)
        
        return outputs, attn_weights
    
    def get_config(self):
        """Return model configuration for serialization."""
        config = super().get_config()
        config.update({
            'n_classes': self.n_classes,
            'd_model': self.d_model,
            'num_heads': self.num_heads,
            'lstm_units': self.lstm_units,
            'dropout_rate': self.dropout_rate
        })
        return config
    
    @classmethod
    def from_config(cls, config):
        """Create model from configuration."""
        # Remove base class params that aren't in __init__
        config = {k: v for k, v in config.items() 
                  if k in ['n_classes', 'd_model', 'num_heads', 
                          'lstm_units', 'dropout_rate', 'name']}
        return cls(**config)