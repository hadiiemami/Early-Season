"""
Attention mechanism layers.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class TransformerBlock(layers.Layer):
    """
    Standard transformer encoder block with multi-head attention.
    
    Parameters
    ----------
    d_model : int
        Model dimension
    num_heads : int
        Number of attention heads
    ff_dim : int
        Feed-forward dimension
    dropout_rate : float
        Dropout rate
    """
    
    def __init__(self, d_model=64, num_heads=4, ff_dim=128, dropout_rate=0.2, **kwargs):
        super(TransformerBlock, self).__init__(**kwargs)
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout_rate
        
        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads, 
            key_dim=d_model // num_heads, 
            dropout=dropout_rate
        )
        
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation='relu'),
            layers.Dropout(dropout_rate),
            layers.Dense(d_model)
        ])
        
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(dropout_rate)
        self.dropout2 = layers.Dropout(dropout_rate)
    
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
            Output tensor
        """
        attn_output = self.attention(
            query=inputs, key=inputs, value=inputs, training=training
        )
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        
        ffn_output = self.ffn(out1, training=training)
        ffn_output = self.dropout2(ffn_output, training=training)
        out2 = self.layernorm2(out1 + ffn_output)
        
        return out2
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "dropout_rate": self.dropout_rate
        })
        return config