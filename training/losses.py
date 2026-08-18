"""
Loss functions for training.
"""

import tensorflow as tf
import numpy as np
from sklearn.utils.class_weight import compute_class_weight


def compute_class_weights(y_train):
    """
    Calculate balanced class weights for imbalanced datasets.
    
    Parameters
    ----------
    y_train : np.ndarray
        Training labels
    
    Returns
    -------
    dict
        Class weights mapping
    """
    class_weights_array = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    
    class_weights_dict = {i: weight for i, weight in enumerate(class_weights_array)}
    
    print("\nClass weights computed:")
    for class_id, weight in class_weights_dict.items():
        count = np.sum(y_train == class_id)
        percentage = (count / len(y_train)) * 100
        print(f"  Class {class_id}: {count:5} samples ({percentage:5.2f}%) -> weight: {weight:.4f}")
    
    return class_weights_dict


def create_weighted_loss(class_weights):
    """
    Create weighted categorical crossentropy loss function.
    
    Parameters
    ----------
    class_weights : dict
        Dictionary of class weights
    
    Returns
    -------
    callable
        Loss function
    """
    def loss(y_true, y_pred):
        weights = tf.constant(
            [class_weights[i] for i in range(len(class_weights))],
            dtype=tf.float32
        )
        
        y_true_class = tf.argmax(y_true, axis=-1)
        sample_weights = tf.gather(weights, y_true_class)
        
        cce = tf.keras.losses.categorical_crossentropy(y_true, y_pred)
        weighted_loss = cce * sample_weights
        
        return tf.reduce_mean(weighted_loss)
    
    return loss


class FocalLoss(tf.keras.losses.Loss):
    """
    Focal Loss for handling hard-to-classify examples.
    
    Focuses training on difficult samples by down-weighting easy examples.
    Particularly effective for imbalanced datasets with confusable classes.
    
    Parameters
    ----------
    alpha : float
        Balancing factor
    gamma : float
        Focusing parameter
    class_weights : dict, optional
        Class weights
    name : str
        Loss name
    """
    
    def __init__(self, alpha=0.25, gamma=2.0, class_weights=None, name='focal_loss'):
        super(FocalLoss, self).__init__(name=name)
        self.alpha = alpha
        self.gamma = gamma
        self.class_weights = class_weights
    
    def call(self, y_true, y_pred):
        """
        Compute focal loss.
        
        Parameters
        ----------
        y_true : tf.Tensor
            True labels
        y_pred : tf.Tensor
            Predicted probabilities
        
        Returns
        -------
        tf.Tensor
            Loss value
        """
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        
        ce = -y_true * tf.math.log(y_pred)
        focal_weight = tf.pow(1 - y_pred, self.gamma)
        focal_loss = self.alpha * focal_weight * ce
        
        if self.class_weights is not None:
            weights = tf.constant(
                [self.class_weights[i] for i in range(len(self.class_weights))],
                dtype=tf.float32
            )
            y_true_class = tf.argmax(y_true, axis=-1)
            sample_weights = tf.gather(weights, y_true_class)
            sample_weights = tf.expand_dims(sample_weights, axis=-1)
            focal_loss = focal_loss * sample_weights
        
        return tf.reduce_mean(tf.reduce_sum(focal_loss, axis=-1))