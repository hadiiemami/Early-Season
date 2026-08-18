"""
Custom metrics for model evaluation.
"""

import tensorflow as tf
from tensorflow.keras.metrics import Precision, Recall


class F1Score(tf.keras.metrics.Metric):
    """
    F1 score metric combining precision and recall.
    
    Parameters
    ----------
    name : str
        Metric name
    """
    
    def __init__(self, name='f1_score', **kwargs):
        super(F1Score, self).__init__(name=name, **kwargs)
        self.precision_metric = Precision()
        self.recall_metric = Recall()
    
    def update_state(self, y_true, y_pred, sample_weight=None):
        """
        Update metric state.
        
        Parameters
        ----------
        y_true : tf.Tensor
            True labels
        y_pred : tf.Tensor
            Predicted probabilities
        sample_weight : tf.Tensor, optional
            Sample weights
        """
        self.precision_metric.update_state(y_true, y_pred, sample_weight)
        self.recall_metric.update_state(y_true, y_pred, sample_weight)
    
    def result(self):
        """
        Compute F1 score.
        
        Returns
        -------
        tf.Tensor
            F1 score value
        """
        precision = self.precision_metric.result()
        recall = self.recall_metric.result()
        return 2 * ((precision * recall) / 
                   (precision + recall + tf.keras.backend.epsilon()))
    
    def reset_state(self):
        """Reset metric state."""
        self.precision_metric.reset_state()
        self.recall_metric.reset_state()