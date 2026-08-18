"""
Vision Transformer adapted for time-series classification.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model

from models.layers.embedding import PatchEmbedding
from models.layers.positional import PositionalEncoding
from models.layers.attention import TransformerBlock


class VisionTransformerTS(Model):
    """
    Vision Transformer adapted for time-series classification.
    
    Pure attention-based architecture treating temporal windows as image patches.
    Each timestep becomes a token, enabling the model to learn complex temporal
    relationships without recurrence.
    
    Parameters
    ----------
    n_classes : int
        Number of output classes
    d_model : int
        Model dimension
    num_heads : int
        Number of attention heads
    num_layers : int
        Number of transformer blocks
    ff_dim : int
        Feed-forward dimension
    dropout_rate : float
        Dropout rate
    name : str
        Model name
    """
    
    def __init__(self, n_classes=5, d_model=64, num_heads=4, num_layers=3,
                 ff_dim=128, dropout_rate=0.3, name="ViT_TS", **kwargs):
        # Filter out base class params
        filtered_kwargs = {k: v for k, v in kwargs.items() 
                          if k not in ['trainable', 'dtype']}
        super(VisionTransformerTS, self).__init__(name=name, **filtered_kwargs)
        
        # Store config parameters
        self.n_classes = n_classes
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.ff_dim = ff_dim
        self.dropout_rate = dropout_rate
        
        # Build layers
        self.patch_embed = PatchEmbedding(d_model=d_model)
        self.pos_encoding = PositionalEncoding(d_model=d_model, max_len=10)
        
        self.transformer_blocks = [
            TransformerBlock(d_model, num_heads, ff_dim, dropout_rate)
            for _ in range(num_layers)
        ]
        
        self.class_token = self.add_weight(
            shape=(1, 1, d_model), initializer='random_normal',
            trainable=True, name='class_token'
        )
        
        self.global_pool = layers.GlobalAveragePooling1D()
        self.dropout = layers.Dropout(dropout_rate)
        self.mlp_head = keras.Sequential([
            layers.Dense(64, activation='relu'),
            layers.Dropout(dropout_rate),
            layers.Dense(32, activation='relu'),
            layers.Dropout(dropout_rate),
            layers.Dense(n_classes, activation='softmax')
        ])
    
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
        batch_size = tf.shape(inputs)[0]
        
        x = self.patch_embed(inputs)
        x = self.pos_encoding(x)
        
        class_tokens = tf.repeat(self.class_token, repeats=batch_size, axis=0)
        x = tf.concat([class_tokens, x], axis=1)
        
        for block in self.transformer_blocks:
            x = block(x, training=training)
        
        pooled = self.global_pool(x)
        pooled = self.dropout(pooled, training=training)
        outputs = self.mlp_head(pooled, training=training)
        
        return outputs
    
    def call_with_attention(self, inputs, training=False):
        """
        Extended forward pass capturing all attention weights for explainability.
        
        Parameters
        ----------
        inputs : tf.Tensor
            Input tensor
        training : bool
            Whether in training mode
        
        Returns
        -------
        tuple
            (outputs, attention_weights_list)
        """
        batch_size = tf.shape(inputs)[0]
        
        x = self.patch_embed(inputs)
        x = self.pos_encoding(x)
        
        class_tokens = tf.repeat(self.class_token, repeats=batch_size, axis=0)
        x = tf.concat([class_tokens, x], axis=1)
        
        attention_weights = []
        
        for block in self.transformer_blocks:
            attn_output, attn_w = block.attention(
                query=x, key=x, value=x, 
                training=training, return_attention_scores=True
            )
            attention_weights.append(attn_w)
            
            attn_output = block.dropout1(attn_output, training=training)
            out1 = block.layernorm1(x + attn_output)
            ffn_output = block.ffn(out1, training=training)
            ffn_output = block.dropout2(ffn_output, training=training)
            x = block.layernorm2(out1 + ffn_output)
        
        pooled = self.global_pool(x)
        pooled = self.dropout(pooled, training=training)
        outputs = self.mlp_head(pooled, training=training)
        
        return outputs, attention_weights
    
    def get_config(self):
        """Return model configuration for serialization."""
        config = super().get_config()
        config.update({
            'n_classes': self.n_classes,
            'd_model': self.d_model,
            'num_heads': self.num_heads,
            'num_layers': self.num_layers,
            'ff_dim': self.ff_dim,
            'dropout_rate': self.dropout_rate
        })
        return config
    
    @classmethod
    def from_config(cls, config):
        """Create model from configuration."""
        # Remove base class params that aren't in __init__
        config = {k: v for k, v in config.items() 
                  if k in ['n_classes', 'd_model', 'num_heads', 
                          'num_layers', 'ff_dim', 'dropout_rate', 'name']}
        return cls(**config)