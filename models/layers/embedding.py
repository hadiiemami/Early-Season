"""
Embedding layers for temporal sequences.
"""

import tensorflow as tf
from tensorflow.keras import layers


class PatchEmbedding(layers.Layer):
    """
    Convert temporal sequences into patch embeddings.
    
    Parameters
    ----------
    d_model : int
        Dimension of the model
    """
    
    def __init__(self, d_model=64, **kwargs):
        super(PatchEmbedding, self).__init__(**kwargs)
        self.d_model = d_model
        self.projection = layers.Dense(d_model)
    
    def call(self, x):
        """
        Forward pass.
        
        Parameters
        ----------
        x : tf.Tensor
            Input tensor of shape (batch, timesteps, features)
        
        Returns
        -------
        tf.Tensor
            Embedded tensor of shape (batch, timesteps, d_model)
        """
        return self.projection(x)
    
    def get_config(self):
        config = super().get_config()
        config.update({"d_model": self.d_model})
        return config