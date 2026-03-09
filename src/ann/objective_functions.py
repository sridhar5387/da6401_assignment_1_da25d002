import numpy as np
from .activations import softmax

def cross_entropy(logits, labels):
    probs = softmax(logits)
    probs = np.clip(probs, 1e-12, 1.0)
    log_probs = np.log(probs)
    loss = -np.mean(log_probs[np.arange(len(labels)), labels])
    return loss

def mean_squared_error(logits, labels):
    probs = softmax(logits)
    one_hot_labels = np.zeros_like(probs)
    one_hot_labels[np.arange(len(labels)), labels] = 1
    loss = np.mean((probs - one_hot_labels) ** 2)
    return loss