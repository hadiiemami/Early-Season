"""
Positional encoding for transformer models.
"""

import tensorflow as tf
from tensorflow.keras import layers


class PositionalEncoding(layers.Layer):
    """
    Add learnable positional information to sequences.
    
    Parameters
    ----------
    d_model : int
        Dimension of the model
    max_len : int
        Maximum sequence length
    """
    
    def __init__(self, d_model=64, max_len=10, **kwargs):
        super(PositionalEncoding, self).__init__(**kwargs)
        self.d_model = d_model
        self.max_len = max_len
        self.pos_encoding = self.create_positional_encoding(max_len, d_model)
    
    def create_positional_encoding(self, max_len, d_model):
        """
        Generate sinusoidal positional encodings.
        
        Parameters
        ----------
        max_len : int
            Maximum sequence length
        d_model : int
            Model dimension
        
        Returns
        -------
        tf.Tensor
            Positional encoding tensor
        """
        position = tf.range(max_len, dtype=tf.float32)[:, tf.newaxis]
        div_term = tf.exp(
            tf.range(0, d_model, 2, dtype=tf.float32) * 
            -(tf.math.log(10000.0) / d_model)
        )
        
        sin_values = tf.sin(position * div_term)
        cos_values = tf.cos(position * div_term)
        
        pos_encoding_list = []
        for i in range(d_model):
            if i % 2 == 0:
                pos_encoding_list.append(sin_values[:, i // 2:i // 2 + 1])
            else:
                pos_encoding_list.append(cos_values[:, i // 2:i // 2 + 1])
        
        pos_encoding = tf.concat(pos_encoding_list, axis=1)
        return tf.cast(pos_encoding[tf.newaxis, ...], dtype=tf.float32)
    
    def call(self, x):
        """
        Add positional encoding to input.
        
        Parameters
        ----------
        x : tf.Tensor
            Input tensor
        
        Returns
        -------
        tf.Tensor
            Input with positional encoding added
        """
        seq_len = tf.shape(x)[1]
        return x + self.pos_encoding[:, :seq_len, :]
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "d_model": self.d_model,
            "max_len": self.max_len
        })
        return config